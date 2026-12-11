"""Unified LLM client supporting Ollama, vLLM, and any OpenAI-compatible endpoint."""
from __future__ import annotations

from dataclasses import dataclass
import os
import re
import time
from typing import Any

import httpx

from rightsize_llm.config import EndpointConfig

_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_THOUGHT_RE = re.compile(r"<\|thought\|>[\s\S]*?<\|/thought\|>", re.IGNORECASE)


def strip_thoughts(text: str) -> str:
    """Remove reasoning/thinking tags from model replies."""
    cleaned = _THINK_RE.sub("", text or "")
    cleaned = _THOUGHT_RE.sub("", cleaned)
    return cleaned.strip()


@dataclass
class ChatResult:
    text: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient:
    """Thread-safe HTTP client for Ollama, vLLM, and OpenAI-compatible APIs."""

    def __init__(self, config: EndpointConfig):
        self.config = config
        self._client = httpx.Client(timeout=config.timeout_sec)
        self._no_think_models: set[str] = set()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _is_native_ollama(self) -> bool:
        return self.config.provider == "ollama"

    def _ollama_root(self) -> str:
        base = self.config.base_url.rstrip("/")
        root = base[:-3] if base.endswith("/v1") else base
        env_host = os.environ.get("OLLAMA_HOST", "").strip()
        if env_host and ("127.0.0.1" in root or "localhost" in root):
            return env_host if env_host.startswith("http") else f"http://{env_host}"
        return root

    def unload_model(self, model: str | None = None) -> None:
        """Ask local Ollama to immediately evict a model from GPU VRAM (keep_alive=0)."""
        if not self._is_native_ollama():
            return
        target = model or self.config.model
        if not target or target == "auto":
            return
        try:
            self._client.post(
                f"{self._ollama_root()}/api/generate",
                json={"model": target, "keep_alive": 0},
                timeout=15.0,
            )
        except Exception:
            pass

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        disable_thinking: bool = True,
        retries: int = 2,
    ) -> ChatResult:
        target_model = model or self.config.model
        temp = self.config.temperature if temperature is None else temperature
        max_tok = self.config.max_tokens if max_tokens is None else max_tokens

        last_exc: Exception | None = None
        for attempt in range(max(1, retries + 1)):
            t0 = time.perf_counter()
            try:
                if self._is_native_ollama():
                    payload: dict[str, Any] = {
                        "model": target_model,
                        "messages": messages,
                        "stream": False,
                        "options": {
                            "temperature": temp,
                            "num_predict": max_tok,
                            "num_ctx": self.config.num_ctx,
                        },
                    }
                    if disable_thinking and target_model not in self._no_think_models:
                        payload["think"] = False
                    resp = self._client.post(f"{self._ollama_root()}/api/chat", json=payload)
                    if resp.status_code == 400 and "think" in payload and "think" in resp.text.lower():
                        self._no_think_models.add(target_model)
                        payload.pop("think", None)
                        resp = self._client.post(f"{self._ollama_root()}/api/chat", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    raw_text = (data.get("message") or {}).get("content", "")
                    return ChatResult(
                        text=strip_thoughts(raw_text),
                        latency_ms=round(elapsed_ms, 2),
                        prompt_tokens=int(data.get("prompt_eval_count") or 0),
                        completion_tokens=int(data.get("eval_count") or 0),
                    )

                base = self.config.base_url.rstrip("/")
                url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
                headers = {"Content-Type": "application/json"}
                if self.config.api_key and self.config.api_key != "EMPTY":
                    headers["Authorization"] = f"Bearer {self.config.api_key}"
                payload = {
                    "model": target_model,
                    "messages": messages,
                    "temperature": temp,
                    "max_tokens": max_tok,
                }
                resp = self._client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                raw_text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
                usage = data.get("usage") or {}
                return ChatResult(
                    text=strip_thoughts(raw_text),
                    latency_ms=round(elapsed_ms, 2),
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=int(usage.get("completion_tokens") or 0),
                )
            except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                    raise
                if attempt < retries:
                    time.sleep(min(2.0 * (attempt + 1), 6.0))
                    continue
                raise
        assert last_exc is not None
        raise last_exc

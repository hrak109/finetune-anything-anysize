"""Model registry mapping short keys and Ollama tags to trainable HuggingFace repos."""
from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_repo: str
    ollama_tag: str
    params_b: float
    family: str
    instruction_part: str
    response_part: str
    use_vision_model: bool = False
    est_train_vram_gb: float = 12.0
    est_q4_size_gb: float = 2.0
    recommended_role: str = "student"  # "student", "teacher", or "both"


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "qwen2.5-0.5b": ModelSpec(
        key="qwen2.5-0.5b",
        hf_repo="unsloth/Qwen2.5-0.5B-Instruct",
        ollama_tag="qwen2.5:0.5b",
        params_b=0.5,
        family="qwen2.5",
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        est_train_vram_gb=6.0,
        est_q4_size_gb=0.4,
    ),
    "llama3.2-1b": ModelSpec(
        key="llama3.2-1b",
        hf_repo="unsloth/Llama-3.2-1B-Instruct",
        ollama_tag="llama3.2:1b",
        params_b=1.2,
        family="llama3",
        instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
        response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
        est_train_vram_gb=8.0,
        est_q4_size_gb=0.9,
    ),
    "qwen2.5-1.5b": ModelSpec(
        key="qwen2.5-1.5b",
        hf_repo="unsloth/Qwen2.5-1.5B-Instruct",
        ollama_tag="qwen2.5:1.5b",
        params_b=1.5,
        family="qwen2.5",
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        est_train_vram_gb=8.0,
        est_q4_size_gb=1.1,
    ),
    "gemma4-e2b": ModelSpec(
        key="gemma4-e2b",
        hf_repo="unsloth/gemma-4-E2B-it",
        ollama_tag="gemma4:e2b",
        params_b=2.3,
        family="gemma4",
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
        use_vision_model=True,
        est_train_vram_gb=14.0,
        est_q4_size_gb=3.2,
    ),
    "llama3.2-3b": ModelSpec(
        key="llama3.2-3b",
        hf_repo="unsloth/Llama-3.2-3B-Instruct",
        ollama_tag="llama3.2:3b",
        params_b=3.2,
        family="llama3",
        instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
        response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
        est_train_vram_gb=12.0,
        est_q4_size_gb=2.0,
        recommended_role="both",
    ),
    "qwen2.5-3b": ModelSpec(
        key="qwen2.5-3b",
        hf_repo="unsloth/Qwen2.5-3B-Instruct",
        ollama_tag="qwen2.5:3b",
        params_b=3.1,
        family="qwen2.5",
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        est_train_vram_gb=12.0,
        est_q4_size_gb=2.0,
        recommended_role="both",
    ),
    "phi4-mini": ModelSpec(
        key="phi4-mini",
        hf_repo="unsloth/Phi-4-mini-instruct",
        ollama_tag="phi4-mini:latest",
        params_b=3.8,
        family="phi4",
        instruction_part="<|user|>\n",
        response_part="<|assistant|>\n",
        est_train_vram_gb=14.0,
        est_q4_size_gb=2.5,
        recommended_role="both",
    ),
    "gemma3-4b": ModelSpec(
        key="gemma3-4b",
        hf_repo="unsloth/gemma-3-4b-it",
        ollama_tag="gemma3:4b",
        params_b=4.3,
        family="gemma3",
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
        use_vision_model=True,
        est_train_vram_gb=16.0,
        est_q4_size_gb=3.3,
        recommended_role="both",
    ),
    "gemma4-e4b": ModelSpec(
        key="gemma4-e4b",
        hf_repo="unsloth/gemma-4-E4B-it",
        ollama_tag="gemma4:e4b",
        params_b=4.5,
        family="gemma4",
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
        use_vision_model=True,
        est_train_vram_gb=18.0,
        est_q4_size_gb=4.6,
        recommended_role="both",
    ),
    "qwen2.5-7b": ModelSpec(
        key="qwen2.5-7b",
        hf_repo="unsloth/Qwen2.5-7B-Instruct",
        ollama_tag="qwen2.5:7b",
        params_b=7.6,
        family="qwen2.5",
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        est_train_vram_gb=20.0,
        est_q4_size_gb=4.7,
        recommended_role="both",
    ),
    "llama3.1-8b": ModelSpec(
        key="llama3.1-8b",
        hf_repo="unsloth/Meta-Llama-3.1-8B-Instruct",
        ollama_tag="llama3.1:8b",
        params_b=8.0,
        family="llama3",
        instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
        response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
        est_train_vram_gb=22.0,
        est_q4_size_gb=4.9,
        recommended_role="both",
    ),
    "gemma3-12b": ModelSpec(
        key="gemma3-12b",
        hf_repo="unsloth/gemma-3-12b-it",
        ollama_tag="gemma3:12b",
        params_b=12.2,
        family="gemma3",
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
        use_vision_model=True,
        est_train_vram_gb=28.0,
        est_q4_size_gb=7.5,
        recommended_role="both",
    ),
    "qwen2.5-14b": ModelSpec(
        key="qwen2.5-14b",
        hf_repo="unsloth/Qwen2.5-14B-Instruct",
        ollama_tag="qwen2.5:14b",
        params_b=14.8,
        family="qwen2.5",
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        est_train_vram_gb=32.0,
        est_q4_size_gb=9.0,
        recommended_role="both",
    ),
    "gemma3-27b": ModelSpec(
        key="gemma3-27b",
        hf_repo="unsloth/gemma-3-27b-it",
        ollama_tag="gemma3:27b",
        params_b=27.4,
        family="gemma3",
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
        use_vision_model=True,
        est_train_vram_gb=48.0,
        est_q4_size_gb=17.0,
        recommended_role="teacher",
    ),
    "gemma4-31b": ModelSpec(
        key="gemma4-31b",
        hf_repo="unsloth/gemma-4-31B-it",
        ollama_tag="gemma4:31b",
        params_b=31.0,
        family="gemma4",
        instruction_part="<|turn>user\n",
        response_part="<|turn>model\n",
        use_vision_model=True,
        est_train_vram_gb=48.0,
        est_q4_size_gb=19.5,
        recommended_role="teacher",
    ),
    "qwen2.5-32b": ModelSpec(
        key="qwen2.5-32b",
        hf_repo="unsloth/Qwen2.5-32B-Instruct",
        ollama_tag="qwen2.5:32b",
        params_b=32.5,
        family="qwen2.5",
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        est_train_vram_gb=48.0,
        est_q4_size_gb=19.8,
        recommended_role="teacher",
    ),
    "llama3.3-70b": ModelSpec(
        key="llama3.3-70b",
        hf_repo="unsloth/Llama-3.3-70B-Instruct",
        ollama_tag="llama3.3:70b",
        params_b=70.6,
        family="llama3",
        instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
        response_part="<|start_header_id|>assistant<|end_header_id|>\n\n",
        est_train_vram_gb=80.0,
        est_q4_size_gb=43.0,
        recommended_role="teacher",
    ),
    "qwen2.5-72b": ModelSpec(
        key="qwen2.5-72b",
        hf_repo="unsloth/Qwen2.5-72B-Instruct",
        ollama_tag="qwen2.5:72b",
        params_b=72.7,
        family="qwen2.5",
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
        est_train_vram_gb=80.0,
        est_q4_size_gb=44.0,
        recommended_role="teacher",
    ),
}

_PARAM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[bB]\b")


def _infer_params_b(identifier: str) -> float:
    m = _PARAM_RE.search(identifier.replace("-", " ").replace(":", " ").replace("_", " "))
    return float(m.group(1)) if m else 7.0


def _infer_template(identifier: str) -> tuple[str, str, bool]:
    low = identifier.lower()
    if "gemma-4" in low or "gemma4" in low:
        return "<|turn>user\n", "<|turn>model\n", True
    if "gemma-3" in low or "gemma3" in low:
        return "<start_of_turn>user\n", "<start_of_turn>model\n", True
    if "llama-3" in low or "llama3" in low:
        return "<|start_header_id|>user<|end_header_id|>\n\n", "<|start_header_id|>assistant<|end_header_id|>\n\n", False
    if "phi-4" in low or "phi4" in low:
        return "<|user|>\n", "<|assistant|>\n", False
    return "<|im_start|>user\n", "<|im_start|>assistant\n", False


def resolve_model(identifier: str, params_b: float | None = None) -> ModelSpec:
    """Resolve a registry key, Ollama tag (e.g. 'ollama/gemma4:e2b'), or HF repo ID ('hf/org/model')."""
    clean = identifier.strip()
    for prefix in ("ollama/", "hf/", "huggingface/"):
        if clean.lower().startswith(prefix):
            clean = clean[len(prefix) :]
            break

    norm = clean.lower().replace("_", "-")
    if norm in MODEL_REGISTRY:
        return MODEL_REGISTRY[norm]

    for spec in MODEL_REGISTRY.values():
        if clean.lower() in {spec.ollama_tag.lower(), spec.hf_repo.lower()}:
            return spec

    inferred_b = params_b if params_b is not None else _infer_params_b(clean)
    inst_part, resp_part, is_vision = _infer_template(clean)
    safe_key = re.sub(r"[^a-zA-Z0-9._-]+", "-", clean).strip("-").lower()
    is_hf = "/" in clean
    return ModelSpec(
        key=safe_key,
        hf_repo=clean,
        ollama_tag=safe_key if is_hf else clean,
        params_b=inferred_b,
        family="custom",
        instruction_part=inst_part,
        response_part=resp_part,
        use_vision_model=is_vision,
        est_train_vram_gb=max(8.0, round(inferred_b * 2.2, 1)),
        est_q4_size_gb=max(0.5, round(inferred_b * 0.65, 2)),
        recommended_role="both",
    )


def list_models(role: str | None = None, max_params_b: float | None = None) -> list[ModelSpec]:
    """List curated models sorted by ascending parameter count."""
    items = list(MODEL_REGISTRY.values())
    if role in {"student", "teacher"}:
        items = [m for m in items if m.recommended_role in {role, "both"}]
    if max_params_b is not None:
        items = [m for m in items if m.params_b <= max_params_b]
    return sorted(items, key=lambda m: m.params_b)


def recommend_teacher_for_vram(vram_gb: float) -> ModelSpec | None:
    """Return the largest curated teacher model whose Q4 footprint + KV headroom fits in `vram_gb`."""
    usable_gb = vram_gb * 0.85
    teachers = [m for m in list_models(role="teacher") if m.est_q4_size_gb <= usable_gb]
    return teachers[-1] if teachers else None


def select_student_range(
    min_bound: str | float | None = None,
    max_bound: str | float | None = None,
) -> tuple[list[ModelSpec], float | None]:
    """Select curated student models between a smallest and largest key/tag or param size (in B)."""
    def _to_params_b(val: str | float | None) -> float | None:
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return float(val)
        s = val.strip()
        if not s:
            return None
        try:
            return float(s.rstrip("bB"))
        except ValueError:
            return resolve_model(s).params_b

    min_b = _to_params_b(min_bound)
    max_b = _to_params_b(max_bound)
    if min_b is not None and max_b is not None and min_b > max_b:
        min_b, max_b = max_b, min_b
    students = list_models(role="student", max_params_b=max_b)
    if min_b is not None:
        students = [m for m in students if m.params_b >= min_b]
    return students, max_b


def order_students_by_size(
    student_ids: list[str],
    max_params_b: float | None = None,
) -> list[ModelSpec]:
    """Resolve and order candidate student models from smallest to largest parameter count."""
    specs = [resolve_model(sid) for sid in student_ids]
    if max_params_b is not None:
        specs = [s for s in specs if s.params_b <= max_params_b]
    return sorted(specs, key=lambda s: s.params_b)

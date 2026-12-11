"""Task specification interface and plugin loader."""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import json
from pathlib import Path
import re
from typing import Any

from rightsize_llm.config import ExperimentConfig, expand_path

JSON_BLOCK_RE = re.compile(r"```json\s*([\s\S]*?)\s*```", re.IGNORECASE)
_LEAKED_SPECIAL_TOKEN_RE = re.compile(
    r"<\|(?:im_start|im_end|eot_id|start_header_id|end_header_id|assistant|user|system|turn)\|>|"
    r"<\|turn>|<turn\|>|<start_of_turn>|<end_of_turn>|</s>|</?think>",
    re.IGNORECASE,
)
_GARBLED_CTRL_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")


def _has_degeneration_loop(text: str) -> bool:
    """Detect repetitive token/phrase/line degeneration loops common in small fine-tuned LLMs."""
    words = text.lower().split()
    if len(words) >= 24:
        counts: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - 3):
            ng = (words[i], words[i + 1], words[i + 2], words[i + 3])
            counts[ng] = counts.get(ng, 0) + 1
            if counts[ng] >= 5:
                return True
    lines = [ln.strip().lower() for ln in text.splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 6 and (len(lines) - len(set(lines))) / len(lines) >= 0.5:
        return True
    return False


def _gold_expects_json(answer: str | None) -> bool:
    """Return True if the gold reference answer contains a ```json block or is standalone JSON."""
    if not answer:
        return False
    stripped = answer.strip()
    if JSON_BLOCK_RE.search(stripped):
        return True
    if (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
        _, err = extract_json_payload(stripped)
        return err is None
    return False


@dataclass
class TaskSample:
    prompt: str
    answer: str | None = None
    category: str = "general"
    history: list[dict[str, str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    system_prompt: str | None = None


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    parsed_json: Any = None


def extract_json_payload(text: str) -> tuple[Any | None, str | None]:
    """Extract JSON from either a ```json ... ``` fence or raw JSON text."""
    stripped = (text or "").strip()
    m = JSON_BLOCK_RE.search(stripped)
    raw = m.group(1).strip() if m else stripped
    try:
        return json.loads(raw), None
    except json.JSONDecodeError as exc:
        return None, f"json_decode_error:{exc.msg}"


class TaskSpec:
    """Default TaskSpec driven by ExperimentConfig.

    Subclass in a Python module and reference via `task_plugin: path/to/file.py:ClassName`
    to add custom deterministic validators or teacher reference lookups.
    """

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self._ref_chunks: list[dict[str, str]] | None = None

    def get_reference_context(self, sample: TaskSample) -> str:
        """Optional grounding context injected ONLY into the teacher prompt (context distillation)."""
        ref_path = self.config.data.reference_knowledge_path
        if not ref_path:
            return ""
        if self._ref_chunks is None:
            from rightsize_llm.data.dataset_validator import load_domain_knowledge

            rep = load_domain_knowledge(expand_path(ref_path))
            self._ref_chunks = rep.chunks if rep.ok else []
        if not self._ref_chunks:
            return ""
        from rightsize_llm.data.dataset_validator import retrieve_reference_context

        return retrieve_reference_context(sample.prompt, self._ref_chunks)

    def build_teacher_messages(self, sample: TaskSample) -> list[dict[str, str]]:
        base_sys = (sample.system_prompt or self.config.system_prompt).strip()
        sys_parts = [base_sys]
        if self.config.data.goal_description.strip():
            sys_parts.append(f"DATASET ROLE & CONTEXT:\n{self.config.data.goal_description.strip()}")
        ref = self.get_reference_context(sample).strip()
        if ref:
            note = self.config.data.reference_knowledge_note.strip()
            header = f"VERIFIED REFERENCE KNOWLEDGE ({note}):" if note else "VERIFIED REFERENCE KNOWLEDGE:"
            sys_parts.append(f"{header}\n{ref}")
        if self.config.validation.require_json and self.config.validation.json_required_keys:
            keys_str = ", ".join(self.config.validation.json_required_keys)
            sys_parts.append(f"OUTPUT FORMAT: Include valid JSON containing keys: [{keys_str}].")
        return [
            {"role": "system", "content": "\n\n".join(sys_parts)},
            *sample.history,
            {"role": "user", "content": sample.prompt},
        ]

    def build_student_messages(self, sample: TaskSample) -> list[dict[str, str]]:
        base_sys = (sample.system_prompt or self.config.effective_student_prompt()).strip()
        return [
            {"role": "system", "content": base_sys},
            *sample.history,
            {"role": "user", "content": sample.prompt},
        ]

    def validate_deterministic(self, reply: str, sample: TaskSample) -> ValidationResult:
        """Gate-1 deterministic checks configured via YAML (or overridden in a custom plugin)."""
        vcfg = self.config.validation
        errors: list[str] = []
        text = (reply or "").strip()

        if len(text) < vcfg.min_response_chars:
            errors.append("empty_or_too_short")
            return ValidationResult(ok=False, errors=errors)
        if vcfg.max_response_chars is not None and len(text) > vcfg.max_response_chars:
            errors.append("exceeds_max_chars")

        # Universal generic Gate-1 checks (individually toggleable in ValidationConfig)
        if vcfg.check_garbled and _GARBLED_CTRL_RE.search(text):
            errors.append("garbled_or_control_chars")
        if vcfg.check_special_tokens and _LEAKED_SPECIAL_TOKEN_RE.search(text):
            errors.append("leaked_special_token")
        if vcfg.check_repetition and _has_degeneration_loop(text):
            errors.append("repetition_loop")
        if vcfg.check_prompt_echo and len((sample.prompt or "").strip()) >= 25:
            if " ".join(text.lower().split()) == " ".join(sample.prompt.lower().split()):
                errors.append("prompt_echo_collapse")
        if vcfg.check_balanced_fences and text.count("```") % 2 != 0:
            errors.append("unclosed_code_fence")
        if (
            vcfg.max_length_ratio is not None
            and sample.answer
            and len(sample.answer.strip()) >= 40
            and len(text) > len(sample.answer.strip()) * vcfg.max_length_ratio
        ):
            errors.append("exceeds_gold_length_ratio")

        for pat in vcfg.forbidden_patterns:
            if re.search(pat, text, re.IGNORECASE):
                errors.append(f"forbidden_pattern:{pat}")

        for pat in vcfg.required_patterns:
            if not re.search(pat, text, re.IGNORECASE):
                errors.append(f"missing_required_pattern:{pat}")

        parsed = None
        enforce_json = vcfg.require_json or (vcfg.auto_json and _gold_expects_json(sample.answer))
        if enforce_json:
            parsed, err = extract_json_payload(text)
            if err:
                errors.append(err)
            elif vcfg.require_json and vcfg.json_required_keys:
                objs = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
                if not objs:
                    errors.append("json_not_object_or_list")
                else:
                    for idx, obj in enumerate(objs):
                        if not isinstance(obj, dict):
                            errors.append(f"item_{idx}_not_dict")
                            continue
                        for req_k in vcfg.json_required_keys:
                            if req_k not in obj:
                                errors.append(f"item_{idx}_missing_key:{req_k}")

        return ValidationResult(ok=len(errors) == 0, errors=errors, parsed_json=parsed)

    def build_semantic_rubric(self, sample: TaskSample) -> str:
        """Gate-2 rubric used when `validation.semantic_judge` is enabled."""
        return self.config.validation.semantic_rubric

    def build_synthetic_negative(self, chosen: str, sample: TaskSample) -> str | None:
        """Optional domain-specific hard negative for DPO when on-policy mining passes."""
        if self.config.validation.require_json:
            parsed, err = extract_json_payload(chosen)
            if not err and isinstance(parsed, dict) and parsed:
                bad = dict(parsed)
                first_k = next(iter(bad))
                bad.pop(first_k, None)
                return f"```json\n{json.dumps(bad, ensure_ascii=False)}\n```"
        return None


def load_task_spec(config: ExperimentConfig) -> TaskSpec:
    """Instantiate the default TaskSpec or load a custom subclass from `config.task_plugin`."""
    if not config.task_plugin:
        return TaskSpec(config)

    spec_str = config.task_plugin.strip()
    if ":" in spec_str:
        file_part, cls_name = spec_str.rsplit(":", 1)
    else:
        file_part, cls_name = spec_str, "CustomTask"

    plugin_path = Path(file_part).resolve()
    if not plugin_path.exists():
        raise FileNotFoundError(f"Task plugin file not found: {plugin_path}")

    mod_spec = importlib.util.spec_from_file_location("rightsize_llm_user_plugin", plugin_path)
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"Could not load task plugin module from {plugin_path}")
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)

    cls = getattr(module, cls_name, None)
    if cls is None or not issubclass(cls, TaskSpec):
        raise TypeError(f"Plugin '{spec_str}' must expose a subclass of rightsize_llm.task.TaskSpec")
    return cls(config)

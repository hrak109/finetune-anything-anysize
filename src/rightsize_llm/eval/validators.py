"""Two-Gate Verification Engine: Gate-1 Deterministic + Optional Gate-2 Semantic LLM Judge."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Callable

from rightsize_llm.task import TaskSample, TaskSpec

_JSON_OBJ_RE = re.compile(r"\{[\s\S]*\}")


@dataclass
class GateVerdict:
    passed: bool
    gate1_ok: bool
    gate1_errors: list[str] = field(default_factory=list)
    gate2_ok: bool = True
    gate2_reason: str = ""
    gate2_details: dict = field(default_factory=dict)


def parse_judge_json(raw: str) -> tuple[bool, dict]:
    """Parse strict binary JSON verdict from a semantic judge LLM."""
    m = _JSON_OBJ_RE.search(raw or "")
    if not m:
        return False, {"pass": False, "reason": "judge_unparseable_output"}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return False, {"pass": False, "reason": "judge_json_decode_error"}
    passed = bool(obj.get("pass", False))
    return passed, obj


def build_gate2_messages(
    sample: TaskSample,
    student_reply: str,
    rubric: str,
) -> list[dict[str, str]]:
    sys_ctx = f"System Instructions:\n{sample.system_prompt}\n\n" if sample.system_prompt else ""
    ref_block = f"\nTeacher-verified ground-truth answer (benchmark):\n{sample.answer}\n" if sample.answer else ""
    sys_msg = (
        "You are an impartial, practical binary QA judge evaluating a candidate AI response.\n"
        "Treat the teacher-verified ground-truth answer as a quality & factual benchmark, NOT a verbatim string to match word-for-word:\n"
        "- PASS if the response follows the System Instructions (role, tone, language, schema), is factually sound, and accomplishes the user's request.\n"
        "- ALLOW valid paraphrases, equivalent creative/conversational choices (e.g. different appropriate titles, phrasing, or quotes/examples), and reasonable numeric estimation tolerance (~±20%) when exact numbers are not given in the prompt.\n"
        "- FAIL only for genuine factual errors, wrong/missing required schema fields, wrong language or contradictory tone, hallucinated intent/facts, or incomplete/off-topic answers.\n"
        f"RUBRIC:\n{rubric}\n"
        'Reply ONLY with JSON: {"pass": true/false, "factual_ok": true/false, "instruction_ok": true/false, "reason": "short specific reason"}.'
    )
    usr_msg = (
        f"Category: {sample.category}\n"
        f"{sys_ctx}"
        f"User Prompt:\n{sample.prompt}\n"
        f"{ref_block}"
        f"\nCandidate Response:\n{student_reply}"
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}]


def evaluate_two_gate(
    task: TaskSpec,
    sample: TaskSample,
    student_reply: str,
    judge_fn: Callable[[list[dict[str, str]]], str] | None = None,
    use_semantic_judge: bool = False,
) -> GateVerdict:
    """Run Gate-1 deterministic validation, followed by optional Gate-2 LLM judge."""
    g1 = task.validate_deterministic(student_reply, sample)
    if not g1.ok:
        return GateVerdict(
            passed=False,
            gate1_ok=False,
            gate1_errors=g1.errors,
            gate2_ok=False,
            gate2_reason="failed_gate1_deterministic",
        )

    if not use_semantic_judge or judge_fn is None:
        return GateVerdict(passed=True, gate1_ok=True, gate2_ok=True, gate2_reason="gate2_disabled")

    rubric = task.build_semantic_rubric(sample)
    msgs = build_gate2_messages(sample, student_reply, rubric)
    try:
        raw_judge = judge_fn(msgs)
        g2_ok, g2_meta = parse_judge_json(raw_judge)
    except Exception as exc:
        return GateVerdict(
            passed=False,
            gate1_ok=True,
            gate2_ok=False,
            gate2_reason=f"judge_error:{exc}",
        )

    return GateVerdict(
        passed=g1.ok and g2_ok,
        gate1_ok=True,
        gate2_ok=g2_ok,
        gate2_reason=str(g2_meta.get("reason", "")),
        gate2_details=g2_meta,
    )

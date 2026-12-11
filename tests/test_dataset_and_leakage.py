"""Tests for all 4 dataset modes, LeakageGuard, and Two-Gate validators."""
from __future__ import annotations

import json
from pathlib import Path

from rightsize_llm.config import DataConfig, ExperimentConfig, ValidationConfig
from rightsize_llm.data.dataset_builder import (
    build_or_load_dataset,
    generate_dataset_shard,
    merge_dataset_shards,
    preview_goal_examples,
)
from rightsize_llm.eval.leakage import LeakageGuard
from rightsize_llm.eval.validators import evaluate_two_gate
from rightsize_llm.task import TaskSample, TaskSpec


def test_leakage_guard_catches_exact_and_fuzzy_overlaps():
    guard = LeakageGuard(["Extract receipt total for Coffee Shop on March 14"], jaccard_threshold=0.75)
    assert guard.is_overlap("extract receipt total for coffee shop on march 14")[0] is True
    assert guard.is_overlap("Extract receipt total for Coffee Shop on March 15")[0] is True
    assert guard.is_overlap("Summarize quarterly financial report for Acme Corp")[0] is False

    rep = guard.audit(["Extract receipt total for Coffee Shop on March 14", "Completely unrelated prompt here"])
    assert rep.exact_overlaps == 1
    assert rep.passed is False


def test_goal_description_preview_and_build(tmp_path: Path):
    cfg = ExperimentConfig(
        name="goal-mode",
        output_dir=str(tmp_path / "run"),
        data=DataConfig(
            mode="goal_description",
            goal_description="Return JSON with key answer.",
            num_synthetic_train=4,
            num_synthetic_eval=2,
            num_preview_examples=3,
        ),
        validation=ValidationConfig(require_json=True, json_required_keys=["answer"]),
    )
    task = TaskSpec(cfg)
    counter = {"n": 0}

    def fake_teacher(msgs: list[dict[str, str]]) -> str:
        if "dataset designer" in msgs[0]["content"].lower():
            items = []
            for _ in range(6):
                counter["n"] += 1
                items.append({"prompt": f"Unique math problem number {counter['n']}?", "category": "math"})
            return json.dumps(items)
        return '```json\n{"answer": 42}\n```'

    preview = preview_goal_examples(cfg, task, fake_teacher, count=3)
    assert len(preview) == 3
    assert all(p.answer and "42" in p.answer for p in preview)

    bundle = build_or_load_dataset(cfg, task, teacher_fn=fake_teacher, work_dir=tmp_path / "run")
    assert bundle.train_count >= 3
    assert bundle.eval_count == 2
    assert bundle.leakage.passed is True


def test_prompts_only_and_two_gate_evaluation(tmp_path: Path):
    src = tmp_path / "prompts.jsonl"
    src.write_text(
        "\n".join(json.dumps({"prompt": f"Summarize unique article topic #{i}", "category": "news"}) for i in range(8))
        + "\n",
        encoding="utf-8",
    )
    cfg = ExperimentConfig(
        name="prompts-only",
        output_dir=str(tmp_path / "run"),
        data=DataConfig(mode="prompts_only", train_path=str(src), eval_split_ratio=0.25),
        validation=ValidationConfig(min_response_chars=5, semantic_judge=True),
    )
    task = TaskSpec(cfg)
    bundle = build_or_load_dataset(cfg, task, teacher_fn=lambda _: "Clean concise summary.", work_dir=tmp_path / "run")
    assert bundle.train_count == 6
    assert bundle.eval_count == 2
    assert bundle.leakage.passed is True

    sample = TaskSample(prompt="Summarize unique article topic #1", answer="Clean concise summary.")
    v_pass = evaluate_two_gate(
        task,
        sample,
        "Clean concise summary.",
        judge_fn=lambda _: '{"pass": true, "factual_ok": true, "instruction_ok": true, "reason": "accurate"}',
        use_semantic_judge=True,
    )
    assert v_pass.passed is True

    v_fail = evaluate_two_gate(
        task,
        sample,
        "Off-topic answer.",
        judge_fn=lambda _: '{"pass": false, "factual_ok": false, "instruction_ok": false, "reason": "off topic"}',
        use_semantic_judge=True,
    )
    assert v_fail.gate1_ok is True
    assert v_fail.gate2_ok is False
    assert v_fail.passed is False


def test_multi_shard_generation_and_merge(tmp_path: Path):
    src = tmp_path / "prompts.jsonl"
    src.write_text(
        "\n".join(json.dumps({"prompt": f"Extract invoice item #{i} for client {i}", "category": "billing"}) for i in range(10))
        + "\n",
        encoding="utf-8",
    )
    cfg = ExperimentConfig(
        name="shard-test",
        output_dir=str(tmp_path / "run_shards"),
        data=DataConfig(mode="prompts_only", train_path=str(src), eval_split_ratio=0.2),
        validation=ValidationConfig(require_json=True, json_required_keys=["ok"]),
    )
    task = TaskSpec(cfg)
    for sid in range(3):
        p = generate_dataset_shard(
            cfg,
            task,
            teacher_fn=lambda _: '```json\n{"ok": true}\n```',
            shard_id=sid,
            num_shards=3,
        )
        assert p.exists()

    bundle = merge_dataset_shards(cfg, task)
    assert bundle.train_count == 8
    assert bundle.eval_count == 2
    assert bundle.leakage.passed is True


def test_universal_gate1_checks_and_toggleability():
    cfg = ExperimentConfig(name="g1-defaults")
    task = TaskSpec(cfg)

    # 1. Clean plain-text sample passes (even without JSON)
    plain = TaskSample(
        prompt="Give me a quick encouraging quote for my exam tomorrow.",
        answer="You've got this! Stay calm and focused.",
    )
    assert task.validate_deterministic("Stay calm and trust your prep!", plain).ok is True

    # 2. Leaked special token caught
    assert "leaked_special_token" in task.validate_deterministic("Hello there <|im_end|>", plain).errors

    # 3. Garbled replacement char caught
    assert "garbled_or_control_chars" in task.validate_deterministic("Hello \ufffd world", plain).errors

    # 4. Repetition degeneration loop caught
    loop_txt = " ".join(["this is a loop"] * 7)
    assert "repetition_loop" in task.validate_deterministic(loop_txt, plain).errors

    # 5. Verbatim prompt echo caught
    assert "prompt_echo_collapse" in task.validate_deterministic(plain.prompt, plain).errors

    # 6. Unclosed code fence caught
    assert "unclosed_code_fence" in task.validate_deterministic("Here is code:\n```python\nprint(1)", plain).errors

    # 7. Auto-JSON: enforces valid JSON ONLY when gold answer has JSON
    json_sample = TaskSample(prompt="Log 2 eggs", answer='Logged!\n```json\n[{"type":"calorie_event"}]\n```')
    assert task.validate_deterministic('Done!\n```json\n[{"type":"calorie_event"}]\n```', json_sample).ok is True
    assert task.validate_deterministic("Done, no json here!", json_sample).ok is False

    # 8. Every check is individually toggleable
    relaxed_cfg = ExperimentConfig(
        name="g1-relaxed",
        validation=ValidationConfig(
            check_repetition=False,
            check_special_tokens=False,
            check_garbled=False,
            check_prompt_echo=False,
            check_balanced_fences=False,
            auto_json=False,
            max_length_ratio=None,
        ),
    )
    relaxed = TaskSpec(relaxed_cfg)
    assert relaxed.validate_deterministic("Hello <|im_end|>", plain).ok is True
    assert relaxed.validate_deterministic(loop_txt, plain).ok is True
    assert relaxed.validate_deterministic("Done, no json here!", json_sample).ok is True


def test_gate2_messages_include_system_instructions_and_benchmark_tolerance():
    from rightsize_llm.eval.validators import build_gate2_messages

    sample = TaskSample(
        prompt="Had a banana",
        answer="Logged banana (105 kcal).",
        category="calorie",
        system_prompt="Role: cal_tracker | Tone: casual | Lang: English",
    )
    msgs = build_gate2_messages(sample, "Sure thing! Banana is ~100 kcal.", "Verify accuracy and tone.")
    assert "benchmark" in msgs[0]["content"].lower()
    assert "paraphrases" in msgs[0]["content"].lower()
    assert "System Instructions:\nRole: cal_tracker | Tone: casual | Lang: English" in msgs[1]["content"]

"""Tests for deterministic dataset validation, domain knowledge loading, teacher preview, and per-sample system prompts."""
from __future__ import annotations

import json
from pathlib import Path

from rightsize_llm.cli import slurm_gen_preview
from rightsize_llm.config import DataConfig, ExperimentConfig
from rightsize_llm.data.dataset_builder import build_or_load_dataset
from rightsize_llm.data.dataset_validator import (
    load_domain_knowledge,
    run_dataset_preview,
    validate_dataset_file,
)
from rightsize_llm.task import TaskSpec


def test_validate_openai_chat_multiturn_and_per_sample_system(tmp_path: Path):
    p = tmp_path / "chat.jsonl"
    rows = [
        {
            "messages": [
                {"role": "system", "content": "Role: notes | Tone: casual"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "Save milk to groceries"},
                {"role": "assistant", "content": "Saved milk!"},
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "Role: calendar | Tone: formal"},
                {"role": "user", "content": "Add dentist at 3pm"},
                {"role": "assistant", "content": "Added dentist at 3pm."},
            ]
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rep = validate_dataset_file(p, require_answers=True, small_threshold=300)
    assert rep.ok is True
    assert rep.detected_format == "openai_chat"
    assert rep.valid_rows == 2
    assert rep.has_multiturn is True
    assert rep.has_per_sample_system is True
    assert rep.is_small is True

    # Ensure build_or_load_dataset preserves each row's per-sample system prompt
    cfg = ExperimentConfig(
        name="preserve-sys",
        output_dir=str(tmp_path / "run"),
        system_prompt="GLOBAL_FALLBACK",
        data=DataConfig(mode="direct_dataset", train_path=str(p), eval_split_ratio=0.5),
    )
    bundle = build_or_load_dataset(cfg, TaskSpec(cfg), work_dir=tmp_path / "run")
    sft_rows = [json.loads(line) for line in bundle.train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(sft_rows) == 1
    sys_content = sft_rows[0]["messages"][0]["content"]
    assert sys_content != "GLOBAL_FALLBACK"
    assert sys_content.startswith("Role:")


def test_validate_catches_bad_jsonl_and_missing_fields(tmp_path: Path):
    p = tmp_path / "broken.jsonl"
    p.write_text('{"prompt": "hi", "response": "ok"}\nnot-json\n{"prompt": ""}\n', encoding="utf-8")
    rep = validate_dataset_file(p, require_answers=True, small_threshold=300)
    assert rep.ok is False
    assert rep.valid_rows == 1
    assert any("Line 2" in e for e in rep.errors)
    assert any("Row 3" in e for e in rep.errors)


def test_domain_knowledge_loading_preview_and_build(tmp_path: Path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "guide.md").write_text("# Widget Guide\nReset the widget by holding Power for 5 seconds.\n", encoding="utf-8")
    (docs_dir / "faq.txt").write_text("Battery lasts 12 hours on a full charge.\n", encoding="utf-8")

    doc_rep = load_domain_knowledge(docs_dir)
    assert doc_rep.ok is True
    assert len(doc_rep.files_loaded) == 2
    assert len(doc_rep.chunks) >= 2

    counter = {"n": 0}

    def fake_teacher(_msgs: list[dict[str, str]]) -> str:
        items = []
        for _ in range(4):
            counter["n"] += 1
            items.append(
                {
                    "prompt": f"How does feature #{counter['n']} work on the widget?",
                    "response": f"Hold Power for 5 seconds (detail #{counter['n']}).",
                    "category": "guide",
                }
            )
        return json.dumps(items)

    spec = {
        "mode": "domain_knowledge",
        "context_path": str(docs_dir),
        "goal_description": "Generate widget troubleshooting pairs.",
        "teacher_model": "gemma4:31b",
    }
    prev = run_dataset_preview(spec, fake_teacher, count=3)
    assert prev["ok"] is True
    assert len(prev["samples"]) == 3

    cfg = ExperimentConfig(
        name="dk-test",
        output_dir=str(tmp_path / "dk_run"),
        data=DataConfig(
            mode="domain_knowledge",
            context_path=str(docs_dir),
            goal_description="Widget Q&A",
            num_synthetic_train=6,
            num_synthetic_eval=2,
        ),
    )
    bundle = build_or_load_dataset(cfg, TaskSpec(cfg), teacher_fn=fake_teacher, work_dir=tmp_path / "dk_run")
    assert bundle.train_count >= 5
    assert bundle.eval_count >= 1
    assert bundle.leakage.passed is True


def test_slurm_gen_preview_creates_short_batch_script(tmp_path: Path):
    spec_p = tmp_path / "dataset_spec.json"
    spec_p.write_text(json.dumps({"mode": "domain_knowledge", "teacher_model": "gemma4:31b"}), encoding="utf-8")
    out_sb = slurm_gen_preview(
        spec_path=spec_p,
        preview_out=tmp_path / "dataset_preview.json",
        out=tmp_path / "preview_dataset.sbatch",
        gpu="l40s:1",
        count=10,
        ollama_models_dir=tmp_path / "ollama_models",
    )
    text = out_sb.read_text(encoding="utf-8")
    assert "rightsize dataset-preview" in text
    assert "--count 10" in text
    assert "gemma4:31b" in text
    assert "OLLAMA_MODELS" in text


def test_reference_knowledge_addon_context_distillation_and_gate2(tmp_path: Path):
    from rightsize_llm.eval.validators import evaluate_two_gate
    from rightsize_llm.task import TaskSample

    ref_csv = tmp_path / "usda_calories.csv"
    ref_csv.write_text(
        "food,calories_kcal,protein_g\nbanana_medium,105,1.3\nchicken_breast_100g,165,31\n",
        encoding="utf-8",
    )
    cfg = ExperimentConfig(
        name="ref-addon",
        output_dir=str(tmp_path / "run"),
        data=DataConfig(
            mode="goal_description",
            goal_description="Calorie tracker assistant",
            reference_knowledge_path=str(ref_csv),
            reference_knowledge_note="USDA calorie lookup",
        ),
    )
    task = TaskSpec(cfg)
    sample = TaskSample(prompt="How many calories in a medium banana?", answer="A medium banana has 105 kcal.")

    # Strict context distillation: ONLY the teacher sees the USDA reference row & dataset role context
    teacher_msgs = task.build_teacher_messages(sample)
    student_msgs = task.build_student_messages(sample)
    assert "105" in teacher_msgs[0]["content"]
    assert "USDA calorie lookup" in teacher_msgs[0]["content"]
    assert "Calorie tracker assistant" in teacher_msgs[0]["content"]
    assert "105" not in student_msgs[0]["content"]

    # Gate-2 judge treats teacher-verified sample.answer as ground truth (does NOT receive reference addon)
    seen_judge_prompts: list[str] = []

    def fake_judge(msgs: list[dict[str, str]]) -> str:
        seen_judge_prompts.append(msgs[-1]["content"])
        return '{"pass": true, "factual_ok": true, "instruction_ok": true, "reason": "matches teacher truth"}'

    verdict = evaluate_two_gate(task, sample, "105 kcal", judge_fn=fake_judge, use_semantic_judge=True)
    assert verdict.passed is True
    assert any("Teacher-verified ground-truth answer" in p and "Verified Reference Knowledge" not in p for p in seen_judge_prompts)


def test_teacher_parsed_messy_file_preview(tmp_path: Path):
    messy = tmp_path / "messy_notes.txt"
    messy.write_text("Q: reset password -> go to settings\nQ: export csv -> click export\n", encoding="utf-8")

    def fake_teacher(_msgs: list[dict[str, str]]) -> str:
        return json.dumps(
            [{"prompt": f"Clean prompt #{i}", "response": f"Clean response #{i}", "category": "support"} for i in range(10)]
        )

    spec = {
        "mode": "teacher_parsed_file",
        "train_path": str(messy),
        "goal_description": "Parse Q -> A lines cleanly",
        "teacher_model": "gemma4:31b",
    }
    res = run_dataset_preview(spec, fake_teacher, count=10)
    assert res["ok"] is True
    assert len(res["samples"]) == 10

"""Tests for model registry, config loading/saving, and custom TaskSpec plugin loading."""
from __future__ import annotations

from pathlib import Path

from rightsize_llm.config import ExperimentConfig, ValidationConfig
from rightsize_llm.models.registry import list_models, order_students_by_size, recommend_teacher_for_vram, resolve_model, select_student_range
from rightsize_llm.task import TaskSample, load_task_spec


def test_registry_resolves_ollama_hf_and_custom_models():
    g4 = resolve_model("ollama/gemma4:e2b")
    assert g4.key == "gemma4-e2b"
    assert g4.hf_repo == "unsloth/gemma-4-E2B-it"
    assert g4.use_vision_model is True

    q7 = resolve_model("unsloth/Qwen2.5-7B-Instruct")
    assert q7.key == "qwen2.5-7b"
    assert q7.params_b == 7.6

    custom = resolve_model("hf/myorg/custom-llama3-6b")
    assert custom.params_b == 6.0
    assert custom.hf_repo == "myorg/custom-llama3-6b"


def test_order_students_by_size_and_max_params_filter():
    ordered = order_students_by_size(["qwen2.5-14b", "llama3.2-3b", "qwen2.5-0.5b", "gemma4-e2b"], max_params_b=8.0)
    assert [m.key for m in ordered] == ["qwen2.5-0.5b", "gemma4-e2b", "llama3.2-3b"]
    assert all(m.params_b <= 8.0 for m in ordered)
    assert len(list_models(role="teacher")) >= 3
    assert recommend_teacher_for_vram(48.0).key == "qwen2.5-32b"
    assert recommend_teacher_for_vram(80.0).key == "qwen2.5-72b"
    assert recommend_teacher_for_vram(6.0).key == "llama3.1-8b"
    assert recommend_teacher_for_vram(4.0).key == "gemma3-4b"
    ranged, max_b = select_student_range("gemma4-e2b", "gemma4-e4b")
    assert max_b == 4.5 and ranged[0].key == "gemma4-e2b" and ranged[-1].key == "gemma4-e4b"
    swapped, max_b2 = select_student_range("gemma4-e4b", "gemma4-e2b")
    assert max_b2 == 4.5 and [m.key for m in swapped] == [m.key for m in ranged]


def test_config_roundtrip_json_and_custom_task_plugin(tmp_path: Path):
    cfg = ExperimentConfig(
        name="receipt-test",
        output_dir=str(tmp_path / "run"),
        validation=ValidationConfig(require_json=True, json_required_keys=["merchant", "total", "currency", "date"]),
        task_plugin=str(
            Path(__file__).resolve().parents[1] / "examples/receipt_extractor/custom_validator.py:ReceiptTaskSpec"
        ),
    )
    cfg_path = cfg.save(tmp_path / "experiment.json")
    loaded = ExperimentConfig.load(cfg_path)
    assert loaded.name == "receipt-test"

    task = load_task_spec(loaded)
    sample = TaskSample(prompt="Coffee Shop $5.50 USD on 2026-03-14")
    good = '```json\n{"merchant": "Coffee Shop", "total": 5.5, "currency": "USD", "date": "2026-03-14"}\n```'
    bad_total = '```json\n{"merchant": "Coffee Shop", "total": -2, "currency": "USD", "date": "2026-03-14"}\n```'
    bad_date = '```json\n{"merchant": "Coffee Shop", "total": 5.5, "currency": "USD", "date": "03/14/2026"}\n```'

    assert task.validate_deterministic(good, sample).ok is True
    assert "total_must_be_positive" in task.validate_deterministic(bad_total, sample).errors
    assert "invalid_iso_date" in task.validate_deterministic(bad_date, sample).errors

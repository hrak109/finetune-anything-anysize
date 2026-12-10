"""End-to-end tests for AdaptiveSizingEngine (ascending & binary search, pruning, stopping, stats, router calibration)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rightsize_llm.config import DataConfig, ExperimentConfig, SizingTargets, ValidationConfig
from rightsize_llm.engine.orchestrator import AdaptiveSizingEngine
from rightsize_llm.models.registry import ModelSpec
from rightsize_llm.reporting.stats import bootstrap_ci, mcnemar_test
from rightsize_llm.router.onnx_router import calibrate_temperature, sweep_routing_threshold


class _MockBackend:
    """Deterministic mock backend simulating per-(model, loop) accuracy and latency."""

    def __init__(self, acc_schedule: dict[tuple[str, int], float], latency_by_model: dict[str, float]):
        self.acc_schedule = acc_schedule
        self.latency_by_model = latency_by_model
        self.eval_call_counts: dict[str, int] = {}

    def preflight_check(self, spec: ModelSpec, eval_rows: list[dict]) -> tuple[bool, float, str]:
        lat = self.latency_by_model.get(spec.key, 500.0)
        if lat > 4000.0:
            return False, lat, "preflight_too_slow"
        return True, lat, "ok"

    def train_sft(self, spec: ModelSpec, train_jsonl: Path, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def train_dpo(self, spec: ModelSpec, dpo_jsonl: Path, base_adapter: Path, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def export_student(self, spec: ModelSpec, adapter_dir: Path, out_dir: Path, tag: str) -> tuple[str, float]:
        out_dir.mkdir(parents=True, exist_ok=True)
        return tag, spec.est_q4_size_gb

    def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
        # Extract model key and loop from tag "<name>-<model_key>-l<loop>"
        base, loop_part = served_tag.rsplit("-l", 1)
        loop_idx = int(loop_part)
        model_key = next(k for k in self.latency_by_model if base.endswith(k))
        target_acc = self.acc_schedule.get((model_key, loop_idx), 0.5)

        idx = self.eval_call_counts.get(served_tag, 0)
        self.eval_call_counts[served_tag] = idx + 1
        # Deterministic pass/fail matching target_acc over 10 eval prompts
        passes = (idx % 10) < int(round(target_acc * 10))
        reply = '```json\n{"ok": true}\n```' if passes else "invalid non-json output"
        return reply, self.latency_by_model[model_key]


def _make_sample_dataset(tmp_path: Path, n: int = 20) -> Path:
    p = tmp_path / "pairs.jsonl"
    rows = [
        {"prompt": f"Process unique record #{i} for customer {i}", "answer": '```json\n{"ok": true}\n```', "category": "ops"}
        for i in range(n)
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_ascending_sizing_early_escalates_and_finds_smallest_winner(tmp_path: Path):
    data_path = _make_sample_dataset(tmp_path, n=20)
    cfg = ExperimentConfig(
        name="asc-test",
        output_dir=str(tmp_path / "run_asc"),
        students=["qwen2.5-0.5b", "qwen2.5-1.5b", "llama3.2-3b", "qwen2.5-7b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(data_path), eval_split_ratio=0.5),
        validation=ValidationConfig(require_json=True, json_required_keys=["ok"]),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=3000.0,
            max_params_b=8.0,
            search_strategy="ascending",
            max_loops_per_model=3,
            early_escalate_gap_pct=25.0,
        ),
        workers=1,
    )
    backend = _MockBackend(
        acc_schedule={
            ("qwen2.5-0.5b", 0): 0.4,  # 40% -> early_escalate_too_far!
            ("qwen2.5-1.5b", 0): 0.7,  # 70% -> continue
            ("qwen2.5-1.5b", 1): 0.7,  # +0% -> marginal_continue
            ("qwen2.5-1.5b", 2): 0.7,  # +0% -> marginal_stop!
            ("llama3.2-3b", 0): 0.8,   # 80% -> continue
            ("llama3.2-3b", 1): 1.0,   # 100% -> SLA_MET!
        },
        latency_by_model={"qwen2.5-0.5b": 200.0, "qwen2.5-1.5b": 400.0, "llama3.2-3b": 800.0, "qwen2.5-7b": 1500.0},
    )
    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "", judge_fn=lambda _: "", progress_cb=lambda _: None)
    summary = engine.run()

    assert summary["winner_model"] == "llama3.2-3b"
    assert summary["winner_loop"] == 1
    assert any(h["model_key"] == "qwen2.5-0.5b" and h["decision"] == "early_escalate_too_far" for h in summary["history"])
    assert not any(h["model_key"] == "qwen2.5-7b" for h in summary["history"])  # Never wasted GPU on 7B!
    assert (tmp_path / "run_asc" / "REPORT.md").exists()
    assert (tmp_path / "run_asc" / "LEADERBOARD.md").exists()
    assert (tmp_path / "run_asc" / "eval_outputs.jsonl").exists()

    # Verify --resume skips completed models cleanly without re-evaluating
    prev_len = len(summary["history"])
    resumed = engine.run(resume=True)
    assert resumed["winner_model"] == "llama3.2-3b"
    assert len(resumed["history"]) == prev_len


def test_binary_search_finds_smallest_passing_student(tmp_path: Path):
    data_path = _make_sample_dataset(tmp_path, n=20)
    cfg = ExperimentConfig(
        name="bin-test",
        output_dir=str(tmp_path / "run_bin"),
        students=["qwen2.5-0.5b", "qwen2.5-1.5b", "llama3.2-3b", "qwen2.5-7b"],
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(data_path), eval_split_ratio=0.5),
        validation=ValidationConfig(require_json=True, json_required_keys=["ok"]),
        targets=SizingTargets(
            min_accuracy_pct=90.0,
            max_p95_latency_ms=3000.0,
            max_params_b=8.0,
            search_strategy="binary",
            max_loops_per_model=2,
        ),
        workers=1,
    )
    backend = _MockBackend(
        acc_schedule={
            ("qwen2.5-0.5b", 0): 0.5,
            ("qwen2.5-1.5b", 0): 0.9,  # Smallest passing!
            ("llama3.2-3b", 0): 1.0,
            ("qwen2.5-7b", 0): 1.0,
        },
        latency_by_model={"qwen2.5-0.5b": 200.0, "qwen2.5-1.5b": 400.0, "llama3.2-3b": 800.0, "qwen2.5-7b": 1500.0},
    )
    engine = AdaptiveSizingEngine(cfg, backend=backend, teacher_fn=lambda _: "", judge_fn=lambda _: "", progress_cb=lambda _: None)
    summary = engine.run()
    assert summary["winner_model"] == "qwen2.5-1.5b"


def test_stats_and_router_calibration():
    mean_pct, lo, hi = bootstrap_ci([True] * 8 + [False] * 2)
    assert mean_pct == 80.0 and lo < 80.0 < hi

    mc = mcnemar_test([False] * 10 + [True] * 10, [True] * 20)
    assert mc["improved"] == 10 and mc["regressed"] == 0 and mc["significant_05"] == 1

    # Overconfident logits (high magnitude with ~25% label noise) calibrated by temperature scaling
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 2, size=300).astype(np.float64)
    logits = (labels * 2.0 - 1.0) * 4.0 + rng.normal(0, 6.0, size=300)
    t, ece_before, ece_after, _ = calibrate_temperature(logits, labels)
    assert t > 1.0 and ece_after <= ece_before
    tau, offload, e2e = sweep_routing_threshold(1.0 / (1.0 + np.exp(-logits / t)), labels, target_e2e_quality_pct=95.0)
    assert 0.05 <= tau <= 0.99 and e2e >= 95.0 and offload >= 0.0


def test_cli_doctor_inspect_and_slurm_gen(tmp_path: Path):
    from typer.testing import CliRunner
    from rightsize_llm.cli import app

    runner = CliRunner()
    data_path = _make_sample_dataset(tmp_path, n=6)
    cfg = ExperimentConfig(
        name="cli-test",
        output_dir=str(tmp_path / "run_cli"),
        data=DataConfig(mode="prompt_answer_pairs", train_path=str(data_path)),
    )
    cfg_path = cfg.save(tmp_path / "exp.json")

    res_doc = runner.invoke(app, ["doctor", str(cfg_path)])
    assert res_doc.exit_code == 0
    assert "Config schema" in res_doc.output

    sbatch_out = tmp_path / "cluster.sbatch"
    res_slurm = runner.invoke(app, ["slurm-gen", str(cfg_path), "--out", str(sbatch_out), "--shards", "2"])
    assert res_slurm.exit_code == 0
    assert sbatch_out.exists()
    assert (tmp_path / "cluster_shards.sbatch").exists()
    assert "OLLAMA_PORT=" in sbatch_out.read_text(encoding="utf-8")

    eval_out = tmp_path / "run_cli" / "eval_outputs.jsonl"
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(
        json.dumps({"model_key": "qwen2.5-1.5b", "loop": 0, "category": "ops", "prompt": "p1", "reply": "ok", "passed": True, "latency_ms": 120.0})
        + "\n",
        encoding="utf-8",
    )
    res_insp = runner.invoke(app, ["inspect", str(tmp_path / "run_cli"), "--status", "pass"])
    assert res_insp.exit_code == 0
    assert "PASS" in res_insp.output


def test_final_turn_only_loss_masking_excludes_poisoned_prior_turns():
    from rightsize_llm.train.qlora import mask_to_final_response_only

    # Simulate a 2-turn conversation with response header [99, 100]:
    # Turn 1 (poisoned assistant): [1, 2, 99, 100, 10, 11]
    # Turn 2 (clean final assistant): [3, 4, 99, 100, 20, 21]
    input_ids = [1, 2, 99, 100, 10, 11, 3, 4, 99, 100, 20, 21]
    labels = [-100, -100, -100, -100, 10, 11, -100, -100, -100, -100, 20, 21]
    masked = mask_to_final_response_only(input_ids, labels, response_token_ids=[99, 100])
    assert masked == [-100, -100, -100, -100, -100, -100, -100, -100, -100, -100, 20, 21]

"""End-to-end local automated tests exercising all CLI commands and TUI menu flows (Steps 1-10) without GPU/ICE."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from rich.console import Console
from typer.testing import CliRunner

from rightsize_llm import cli, tui
from rightsize_llm.config import DataConfig, EndpointConfig, ExperimentConfig, SizingTargets, ValidationConfig
from rightsize_llm.engine.orchestrator import AdaptiveSizingEngine, ModelBackend
from rightsize_llm.models.registry import ModelSpec

runner = CliRunner()


class _FastMockBackend(ModelBackend):
    """Zero-GPU mock backend that simulates SFT -> DPO improvement and fast inference."""

    def __init__(self) -> None:
        self.sft_calls = 0
        self.dpo_calls = 0
        self._l0_calls = 0

    def preflight_check(self, spec: ModelSpec, eval_rows: list[dict]) -> tuple[bool, float, str]:
        return True, 120.0, "ok"

    def train_sft(self, spec: ModelSpec, train_jsonl: Path, out_dir: Path) -> Path:
        self.sft_calls += 1
        final = out_dir / "final"
        final.mkdir(parents=True, exist_ok=True)
        return final

    def train_dpo(self, spec: ModelSpec, dpo_jsonl: Path, base_adapter: Path, out_dir: Path) -> Path:
        self.dpo_calls += 1
        final = out_dir / "final"
        final.mkdir(parents=True, exist_ok=True)
        return final

    def export_student(self, spec: ModelSpec, adapter_dir: Path, out_dir: Path, tag: str) -> tuple[str, float]:
        out_dir.mkdir(parents=True, exist_ok=True)
        return tag, spec.est_q4_size_gb

    def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
        # Loop 0 fails 1 of every 4 calls (75% -> above early_escalate, triggers DPO); Loop 1 passes 100%
        if served_tag.endswith("-l0"):
            self._l0_calls += 1
            return ('{"answer": "ok"}' if self._l0_calls % 4 != 1 else "not json"), 150.0
        return '{"answer": "ok"}', 140.0


def _make_tiny_chat_dataset(path: Path, n: int = 12) -> Path:
    rows = []
    for i in range(n):
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": f"Role: assistant_{i % 3} | Format: JSON"},
                    {"role": "user", "content": f"Unique question number {i} about item_{i}"},
                    {"role": "assistant", "content": '{"answer": "ok"}'},
                ]
            }
        )
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_e2e_tui_step4_upload_confirm_and_step5_init(tmp_path: Path, monkeypatch):
    """Test TUI Step 4 (upload OpenAI chat + reference addon + confirm) -> Step 5 (init) -> Step 6 (doctor)."""
    monkeypatch.chdir(tmp_path)
    ds = _make_tiny_chat_dataset(tmp_path / "tiny_chat.jsonl", n=12)
    ref = tmp_path / "usda.csv"
    ref.write_text("food,kcal\nbanana,105\n", encoding="utf-8")

    state: dict[str, str] = {"teacher": "gemma4:31b", "students": "llama3.2-1b,gemma4-e2b", "max_params_b": "4.5"}
    console = Console(record=True)

    # Sequence of prompts for Step 4:
    # 1. Optional dataset description
    # 2. Dataset type = "1" (Prompt:Response)
    # 3. Source = "1" (existing file)
    # 4. Path to dataset file
    # 5. Small dataset (<300) action = "3" (continue as-is)
    # 6. Confirm: optional teacher spot-check = False
    # 7. Confirm: attach reference knowledge addon = True
    # 8. Path to reference file
    # 9. Reference usage note
    # 10. Confirm validated dataset = True
    prompt_answers = iter(
        [
            "Multi-role JSON assistant",
            "1",
            "1",
            str(ds),
            "3",
            str(ref),
            "exact calorie table",
        ]
    )
    confirm_answers = iter([False, True, True])

    with (
        patch.object(tui.Prompt, "ask", side_effect=lambda *a, **kw: next(prompt_answers)),
        patch.object(tui.Confirm, "ask", side_effect=lambda *a, **kw: next(confirm_answers)),
    ):
        tui._configure_dataset_step(console, cli, state)

    assert state["dataset_confirmed"] == "yes"
    assert state["dataset_file_path"] == str(ds)
    assert state["dataset_goal"] == "Multi-role JSON assistant"
    spec = json.loads((tmp_path / "dataset_spec.json").read_text(encoding="utf-8"))
    assert spec["mode"] == "direct_dataset"
    assert spec["has_per_sample_system"] is True
    assert spec["reference_knowledge_path"] == str(ref)
    assert spec["reference_knowledge_note"] == "exact calorie table"

    # Now test Step 5 (cli.init) consuming dataset_spec.json (note: global system prompt auto-skipped!)
    init_prompts = iter(
        [
            "tiny-e2e",  # Experiment name
            "1-5, 7",  # Gate-1 multi-select (universal checks + strict JSON)
            "answer",  # Required JSON keys (since 7 selected)
            "1-4",  # Gate-2 multi-select criteria
            "llama3.3:70b",  # Dedicated Gate-2 judge model
            "90.0",  # Min accuracy
            "30",  # Min tokens/sec
        ]
    )
    init_confirms = iter(
        [
            True,  # Enable semantic judge (Gate 2)
            False,  # Use same teacher as judge? -> No (pick separate judge)
            False,  # Configure advanced options? -> No
        ]
    )
    out_cfg = tmp_path / "experiment.json"
    with (
        patch("typer.prompt", side_effect=lambda *a, **kw: next(init_prompts)),
        patch("typer.confirm", side_effect=lambda *a, **kw: next(init_confirms)),
    ):
        cli.init(
            out=out_cfg,
            preview=False,
            default_teacher=state["teacher"],
            default_students=state["students"],
            default_max_params=4.5,
            dataset_spec_path=tmp_path / "dataset_spec.json",
        )

    cfg = ExperimentConfig.load(out_cfg)
    assert cfg.name == "tiny-e2e"
    assert cfg.data.mode == "direct_dataset"
    assert cfg.data.has_per_sample_system is True
    assert cfg.data.reference_knowledge_path == str(ref)
    assert cfg.judge is not None and cfg.judge.model == "llama3.3:70b"

    # Step 6: doctor CLI check
    doc_res = runner.invoke(cli.app, ["doctor", str(out_cfg)])
    assert doc_res.exit_code == 0
    assert "PASS" in doc_res.stdout
    assert "llama3.3:70b" in doc_res.stdout


def test_e2e_pipeline_run_resume_slurm_report_and_inspect(tmp_path: Path, monkeypatch):
    """Test Steps 7-10 end-to-end: run -> resume -> slurm-gen -> report -> inspect."""
    monkeypatch.chdir(tmp_path)
    ds = _make_tiny_chat_dataset(tmp_path / "tiny.jsonl", n=16)
    cfg = ExperimentConfig(
        name="local-smoke",
        output_dir=str(tmp_path / "runs" / "local-smoke"),
        teacher=EndpointConfig(provider="ollama", model="gemma4:31b"),
        judge=EndpointConfig(provider="ollama", model="llama3.3:70b"),
        students=["llama3.2-1b", "gemma4-e2b"],
        data=DataConfig(mode="direct_dataset", train_path=str(ds), eval_split_ratio=0.25),
        validation=ValidationConfig(require_json=True, json_required_keys=["answer"], semantic_judge=True),
        targets=SizingTargets(min_accuracy_pct=90.0, max_p95_latency_ms=5000.0, max_params_b=4.5),
    )
    cfg_path = cfg.save(tmp_path / "experiment.json")

    backend = _FastMockBackend()
    judge_calls = {"n": 0}

    def fake_judge(_msgs: list[dict[str, str]]) -> str:
        judge_calls["n"] += 1
        return '{"pass": true, "factual_ok": true, "instruction_ok": true, "reason": "ok"}'

    engine = AdaptiveSizingEngine(
        cfg,
        backend=backend,
        teacher_fn=lambda _: '{"answer": "ok"}',
        judge_fn=fake_judge,
        progress_cb=lambda _: None,
    )
    summary = engine.run(resume=False)
    assert summary["winner_model"] == "llama3.2-1b"
    assert summary["winner_loop"] == 1
    assert backend.sft_calls == 1
    assert backend.dpo_calls == 1
    assert judge_calls["n"] > 0

    run_dir = Path(cfg.output_dir)
    assert (run_dir / "run_summary.json").exists()
    assert (run_dir / "LEADERBOARD.md").exists()
    assert (run_dir / "REPORT.md").exists()
    assert (run_dir / "eval_outputs.jsonl").exists()

    # Verify resume skips already-completed SLA_MET model
    backend2 = _FastMockBackend()
    engine2 = AdaptiveSizingEngine(
        cfg,
        backend=backend2,
        teacher_fn=lambda _: '{"answer": "ok"}',
        judge_fn=fake_judge,
        progress_cb=lambda _: None,
    )
    summary2 = engine2.run(resume=True)
    assert summary2["winner_model"] == "llama3.2-1b"
    assert backend2.sft_calls == 0

    # Step 8: slurm-gen (single GPU + multi-shard)
    sb_out = tmp_path / "run_slurm.sbatch"
    r_sb = runner.invoke(cli.app, ["slurm-gen", str(cfg_path), "--out", str(sb_out), "--shards", "1"])
    assert r_sb.exit_code == 0
    sb_txt = sb_out.read_text(encoding="utf-8")
    assert "OLLAMA_CONTEXT_LENGTH=8192" in sb_txt
    assert "OLLAMA_KV_CACHE_TYPE=q8_0" in sb_txt
    assert "llama3.3:70b" in sb_txt

    # Step 9: report
    r_rep = runner.invoke(cli.app, ["report", str(run_dir / "run_summary.json")])
    assert r_rep.exit_code == 0
    assert "llama3.2-1b" in r_rep.stdout

    # Step 10: inspect
    r_ins = runner.invoke(cli.app, ["inspect", str(run_dir), "--status", "all", "--limit", "5"])
    assert r_ins.exit_code == 0


def test_e2e_tui_step4_domain_knowledge_preview_and_review(tmp_path: Path, monkeypatch):
    """Test Step 4 domain_knowledge -> Slurm preview command -> re-enter Step 4 to review & confirm."""
    monkeypatch.chdir(tmp_path)
    doc = tmp_path / "handbook.md"
    doc.write_text("# Policy\nAll returns are accepted within 30 days with a receipt.\n", encoding="utf-8")

    state: dict[str, str] = {"teacher": "gemma4:31b"}
    console = Console(record=True)

    # First pass: configure domain knowledge + choose option 2 (show preview command, no sbatch)
    prompts_1 = iter(["", "2", str(doc), "Generate policy Q&A", "2"])
    confirms_1 = iter([False, False])  # no ref addon, no sbatch template
    ints_1 = iter([400])
    with (
        patch.object(tui.Prompt, "ask", side_effect=lambda *a, **kw: next(prompts_1)),
        patch.object(tui.Confirm, "ask", side_effect=lambda *a, **kw: next(confirms_1)),
        patch.object(tui.IntPrompt, "ask", side_effect=lambda *a, **kw: next(ints_1)),
    ):
        tui._configure_dataset_step(console, cli, state)

    assert state.get("dataset_preview_pending") == "yes"
    assert not state.get("dataset_confirmed")

    # Simulate dataset-preview finishing on GPU node
    (tmp_path / "dataset_preview.json").write_text(
        json.dumps(
            {
                "ok": True,
                "mode": "domain_knowledge",
                "notes": ["Generated 10 preview pairs."],
                "samples": [
                    {"prompt": f"What is return rule #{i}?", "response": "30 days with receipt.", "category": "policy"}
                    for i in range(10)
                ],
            }
        ),
        encoding="utf-8",
    )

    # Second pass: re-enter Step 4 -> auto-detects dataset_preview.json -> review -> confirm!
    with (
        patch.object(tui.Prompt, "ask", return_value="review"),
        patch.object(tui.Confirm, "ask", return_value=True),
    ):
        tui._configure_dataset_step(console, cli, state)

    assert state.get("dataset_confirmed") == "yes"
    assert "dataset_preview_pending" not in state


def test_expand_path_and_mid_model_adapter_reuse(tmp_path: Path, monkeypatch):
    """Verify expand_path expands env vars/~ and --resume reuses saved SFT adapters without retraining."""
    from rightsize_llm.config import expand_path

    monkeypatch.setenv("CUSTOM_DATA_DIR", str(tmp_path))
    assert expand_path("$CUSTOM_DATA_DIR/tiny.jsonl") == tmp_path / "tiny.jsonl"

    _make_tiny_chat_dataset(tmp_path / "tiny.jsonl", n=16)
    cfg = ExperimentConfig(
        name="resume-sft-adapter",
        output_dir=str(tmp_path / "runs" / "resume-sft-adapter"),
        teacher=EndpointConfig(provider="ollama", model="gemma4:31b"),
        students=["llama3.2-1b"],
        data=DataConfig(mode="direct_dataset", train_path="$CUSTOM_DATA_DIR/tiny.jsonl", eval_split_ratio=0.25),
        validation=ValidationConfig(require_json=True, json_required_keys=["answer"]),
        targets=SizingTargets(min_accuracy_pct=90.0, min_tokens_per_sec=10.0, max_p95_latency_ms=None, max_params_b=4.5),
    )

    # Pre-populate a saved Loop-0 SFT adapter as if a previous run died after SFT but before GGUF export
    saved_sft = Path(cfg.output_dir) / "models" / "llama3.2-1b" / "loop_0" / "sft" / "final"
    saved_sft.mkdir(parents=True, exist_ok=True)
    (saved_sft / "adapter_config.json").write_text("{}", encoding="utf-8")

    # Simulate an empty history in run_summary.json so Loop 0 runs under --resume
    (Path(cfg.output_dir) / "run_summary.json").write_text(json.dumps({"history": []}), encoding="utf-8")

    backend = _FastMockBackend()
    engine = AdaptiveSizingEngine(
        cfg,
        backend=backend,
        teacher_fn=lambda _: '{"answer": "ok"}',
        progress_cb=lambda _: None,
    )
    summary = engine.run(resume=True)
    assert backend.sft_calls == 0  # Reused saved adapter without re-running Loop 0 SFT
    assert summary["winner_model"] == "llama3.2-1b"

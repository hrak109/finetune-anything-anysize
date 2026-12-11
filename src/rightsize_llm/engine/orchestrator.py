"""Adaptive model-sizing and iterative SFT/DPO orchestration."""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable, Protocol

from rightsize_llm.config import ExperimentConfig, expand_path
from rightsize_llm.data.dataset_builder import DatasetBundle, build_or_load_dataset
from rightsize_llm.eval.validators import evaluate_two_gate
from rightsize_llm.llm.client import LLMClient
from rightsize_llm.models.registry import ModelSpec, order_students_by_size
from rightsize_llm.reporting.report import render_leaderboard_md, render_research_report_md
from rightsize_llm.reporting.stats import bootstrap_ci, latency_summary, mcnemar_test
from rightsize_llm.router.onnx_router import format_router_input, train_and_export_router
from rightsize_llm.task import TaskSample, TaskSpec, load_task_spec
from rightsize_llm.train.qlora import run_in_subprocess


@dataclass
class EvalOutput:
    pass_rate_pct: float
    ci_low_pct: float
    ci_high_pct: float
    gate1_pct: float
    gate2_pct: float
    p95_latency_ms: float
    avg_latency_ms: float
    outcomes: list[bool]
    by_category: dict[str, dict[str, Any]]
    error_breakdown: dict[str, int]
    sample_failures: list[dict[str, Any]]
    all_rows: list[dict[str, Any]] = field(default_factory=list)
    avg_tokens_per_sec: float = 0.0


@dataclass
class LoopRecord:
    model_key: str
    params_b: float
    quant: str
    loop: int
    pass_rate_pct: float
    ci_low_pct: float
    ci_high_pct: float
    gate1_pct: float
    gate2_pct: float
    p95_latency_ms: float
    avg_latency_ms: float
    weights_gb: float
    decision: str
    avg_tokens_per_sec: float = 0.0
    delta_pct: float = 0.0
    mcnemar: dict[str, Any] | None = None
    by_category: dict[str, dict[str, Any]] = field(default_factory=dict)
    error_breakdown: dict[str, int] = field(default_factory=dict)
    sample_failures: list[dict[str, Any]] = field(default_factory=list)
    artifact_dir: str = ""


class ModelBackend(Protocol):
    """Pluggable backend for training, exporting, and evaluating student models."""

    def preflight_check(self, spec: ModelSpec, eval_rows: list[dict]) -> tuple[bool, float, str]:
        """Return (feasible, p95_latency_ms, reason) before spending GPU time training."""
        ...

    def train_sft(self, spec: ModelSpec, train_jsonl: Path, out_dir: Path) -> Path:
        """Train Loop-0 SFT adapter and return adapter_dir."""
        ...

    def train_dpo(self, spec: ModelSpec, dpo_jsonl: Path, base_adapter: Path, out_dir: Path) -> Path:
        """Train Loop-k DPO adapter and return adapter_dir."""
        ...

    def export_student(self, spec: ModelSpec, adapter_dir: Path, out_dir: Path, tag: str) -> tuple[str, float]:
        """Export GGUF/model and register for inference. Returns (served_model_tag, weights_gb)."""
        ...

    def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
        """Generate a reply from the served student model. Returns (text, latency_ms)."""
        ...


class LocalQLoRABackend:
    """Default NVIDIA QLoRA + Unsloth GGUF + Ollama/vLLM inference backend."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.client = LLMClient(config.student_inference)

    def preflight_check(self, spec: ModelSpec, eval_rows: list[dict]) -> tuple[bool, float, str]:
        if self.config.targets.max_weights_gb and spec.est_q4_size_gb > self.config.targets.max_weights_gb:
            return False, 0.0, f"est_weights_{spec.est_q4_size_gb}gb_exceeds_{self.config.targets.max_weights_gb}gb"
        if not self.config.targets.preflight_latency_check or not eval_rows:
            return True, 0.0, "ok"
        if self.config.student_inference.provider != "ollama":
            return True, 0.0, "ok"
        # Quick 5-sample latency probe if base tag is already present in Ollama
        lats: list[float] = []
        for row in eval_rows[:5]:
            try:
                res = self.client.chat(row["student_messages"], model=spec.ollama_tag, temperature=0.0)
                lats.append(res.latency_ms)
            except Exception:
                return True, 0.0, "base_not_pulled_skip_preflight"
        p95 = latency_summary(lats)["p95_ms"]
        if self.config.targets.max_p95_latency_ms is not None and p95 > self.config.targets.max_p95_latency_ms * 1.25:
            return False, p95, f"preflight_p95_{p95}ms_exceeds_limit"
        return True, p95, "ok"

    def train_sft(self, spec: ModelSpec, train_jsonl: Path, out_dir: Path) -> Path:
        res = run_in_subprocess(
            "sft",
            {
                "model_spec": asdict(spec),
                "train_cfg": self.config.training.model_dump(mode="json"),
                "train_jsonl": str(train_jsonl),
                "out_dir": str(out_dir),
            },
        )
        return Path(res["adapter_dir"])

    def train_dpo(self, spec: ModelSpec, dpo_jsonl: Path, base_adapter: Path, out_dir: Path) -> Path:
        res = run_in_subprocess(
            "dpo",
            {
                "model_spec": asdict(spec),
                "train_cfg": self.config.training.model_dump(mode="json"),
                "dpo_jsonl": str(dpo_jsonl),
                "base_adapter": str(base_adapter),
                "out_dir": str(out_dir),
            },
        )
        return Path(res["adapter_dir"])

    def export_student(self, spec: ModelSpec, adapter_dir: Path, out_dir: Path, tag: str) -> tuple[str, float]:
        res = run_in_subprocess(
            "export",
            {
                "model_spec": asdict(spec),
                "train_cfg": self.config.training.model_dump(mode="json"),
                "adapter_dir": str(adapter_dir),
                "out_dir": str(out_dir),
            },
        )
        if self.config.student_inference.provider == "ollama":
            scratch_bin = Path(os.environ.get("SCRATCH", str(Path.home() / "scratch"))) / "ollama" / "bin" / "ollama"
            local_bin = Path.home() / ".local" / "ollama" / "bin" / "ollama"
            ollama_bin = (
                os.environ.get("OLLAMA_BIN")
                or shutil.which("ollama")
                or (str(scratch_bin) if scratch_bin.exists() else None)
                or (str(local_bin) if local_bin.exists() else None)
                or "ollama"
            )
            proc = subprocess.run(
                [ollama_bin, "create", tag, "-f", "Modelfile"],
                cwd=str(out_dir),
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"ollama create '{tag}' failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
        return tag, float(res["weights_gb"])

    def generate_reply(self, served_tag: str, messages: list[dict[str, str]]) -> tuple[str, float]:
        res = self.client.chat(messages, model=served_tag, temperature=0.1)
        return res.text, res.latency_ms


class AdaptiveSizingEngine:
    """Orchestrates dataset prep, iterative SFT/DPO sizing, verification, reporting, and optional routing."""

    def __init__(
        self,
        config: ExperimentConfig,
        task: TaskSpec | None = None,
        backend: ModelBackend | None = None,
        teacher_fn: Callable[[list[dict[str, str]]], str] | None = None,
        judge_fn: Callable[[list[dict[str, str]]], str] | None = None,
        progress_cb: Callable[[str], None] | None = None,
    ):
        self.config = config
        self.task = task or load_task_spec(config)
        self.backend = backend or LocalQLoRABackend(config)
        self._teacher_client = None if teacher_fn else LLMClient(config.teacher)
        self._judge_client = None if judge_fn else LLMClient(config.effective_judge())
        self.teacher_fn = teacher_fn or (lambda msgs: self._teacher_client.chat(msgs).text)  # type: ignore[union-attr]
        self.judge_fn = judge_fn or (lambda msgs: self._judge_client.chat(msgs, temperature=0.0).text)  # type: ignore[union-attr]
        self.progress = progress_cb or print
        self.run_dir = Path(config.output_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def _free_ollama_vram(self, extra_tag: str | None = None) -> None:
        """Evict loaded Ollama models from GPU VRAM before PyTorch training or switching models."""
        if self._teacher_client:
            self._teacher_client.unload_model(self.config.teacher.model)
        if self._judge_client:
            self._judge_client.unload_model(self.config.effective_judge().model)
        if extra_tag and hasattr(self.backend, "client") and isinstance(getattr(self.backend, "client"), LLMClient):
            getattr(self.backend, "client").unload_model(extra_tag)

    def _evaluate_served_model(self, served_tag: str, eval_rows: list[dict]) -> EvalOutput:
        # Phase 1: Generate all student replies while student stays hot in VRAM (zero model-swapping)
        def _gen_one(idx: int, row: dict) -> tuple[int, str, float]:
            reply, lat_ms = self.backend.generate_reply(served_tag, row["student_messages"])
            return idx, reply, lat_ms

        replies_by_idx: dict[int, tuple[str, float]] = {}
        with ThreadPoolExecutor(max_workers=max(1, self.config.workers)) as pool:
            futs = [pool.submit(_gen_one, idx, r) for idx, r in enumerate(eval_rows)]
            for fut in as_completed(futs):
                idx, reply, lat_ms = fut.result()
                replies_by_idx[idx] = (reply, lat_ms)

        # Free student VRAM and give Ollama a moment to reclaim GPU before loading Gate-2 judge
        if self.config.validation.semantic_judge and hasattr(self.backend, "client") and isinstance(getattr(self.backend, "client"), LLMClient):
            getattr(self.backend, "client").unload_model(served_tag)
            time.sleep(1.0)

        # Phase 2: Grade all replies (Gate 1 deterministic + optional Gate 2 judge)
        def _grade_one(idx: int, row: dict) -> tuple[int, dict[str, Any]]:
            s_msgs = row.get("student_messages") or []
            sys_p = s_msgs[0]["content"] if (s_msgs and s_msgs[0].get("role") == "system") else None
            sample = TaskSample(
                prompt=row["prompt"],
                answer=row.get("answer"),
                category=row.get("category", "general"),
                history=row.get("history") or [],
                metadata=row.get("metadata") or {},
                system_prompt=sys_p,
            )
            reply, lat_ms = replies_by_idx[idx]
            verdict = evaluate_two_gate(
                self.task,
                sample,
                reply,
                judge_fn=self.judge_fn if self.config.validation.semantic_judge else None,
                use_semantic_judge=self.config.validation.semantic_judge,
            )
            return idx, {
                "prompt": sample.prompt,
                "category": sample.category,
                "reply": reply,
                "latency_ms": lat_ms,
                "passed": verdict.passed,
                "gate1_ok": verdict.gate1_ok,
                "gate2_ok": verdict.gate2_ok,
                "errors": verdict.gate1_errors + ([verdict.gate2_reason] if not verdict.gate2_ok and verdict.gate1_ok else []),
            }

        results_by_idx: dict[int, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=max(1, self.config.workers)) as pool:
            futs = [pool.submit(_grade_one, idx, r) for idx, r in enumerate(eval_rows)]
            for fut in as_completed(futs):
                idx, res = fut.result()
                results_by_idx[idx] = res

        # Preserve exact deterministic row ordering (supports duplicate prompts across different roles/tones)
        ordered = [results_by_idx[idx] for idx in range(len(eval_rows)) if idx in results_by_idx]

        outcomes = [bool(r["passed"]) for r in ordered]
        mean_pct, lo_pct, hi_pct = bootstrap_ci(outcomes)
        g1_pct = round(100.0 * sum(1 for r in ordered if r["gate1_ok"]) / max(len(ordered), 1), 2)
        g2_pct = round(100.0 * sum(1 for r in ordered if r["gate2_ok"]) / max(len(ordered), 1), 2)
        lats = latency_summary([r["latency_ms"] for r in ordered])
        tps_vals = [
            max(1.0, len(str(r.get("reply", "")).strip()) / 4.0) / max(float(r["latency_ms"]) / 1000.0, 0.001)
            for r in ordered
        ]
        avg_tps = round(sum(tps_vals) / max(len(tps_vals), 1), 1)

        cat_map: dict[str, list[bool]] = defaultdict(list)
        err_counter: Counter[str] = Counter()
        fails: list[dict[str, Any]] = []
        judge_err_count = 0
        for r in ordered:
            cat_map[r["category"]].append(bool(r["passed"]))
            if not r["passed"]:
                for e in r["errors"]:
                    err_k = e.split(":")[0]
                    err_counter[err_k] += 1
                    if err_k == "judge_error":
                        judge_err_count += 1
                fails.append(r)

        if ordered and judge_err_count > (len(ordered) * 0.5):
            self.progress(
                f"[WARN] Gate-2 judge failed on {judge_err_count}/{len(ordered)} eval rows for {served_tag} "
                "(Ollama HTTP 500 / timeout) — pass rate reflects judge outage, not model quality."
            )

        by_cat = {
            k: {
                "passed": sum(v),
                "total": len(v),
                "pass_rate_pct": round(100.0 * sum(v) / max(len(v), 1), 2),
            }
            for k, v in sorted(cat_map.items())
        }
        return EvalOutput(
            pass_rate_pct=mean_pct,
            ci_low_pct=lo_pct,
            ci_high_pct=hi_pct,
            gate1_pct=g1_pct,
            gate2_pct=g2_pct,
            p95_latency_ms=lats["p95_ms"],
            avg_latency_ms=lats["avg_ms"],
            avg_tokens_per_sec=avg_tps,
            outcomes=outcomes,
            by_category=by_cat,
            error_breakdown=dict(err_counter.most_common()),
            sample_failures=fails[:15],
            all_rows=ordered,
        )

    def _mine_dpo_pairs(
        self,
        served_tag: str,
        train_rows: list[dict],
        out_path: Path,
        max_prompts: int = 200,
    ) -> int:
        subset = train_rows[:max_prompts]

        # Phase 1: Generate all student replies while student stays hot in VRAM
        def _gen_one(idx: int, row: dict) -> tuple[int, str]:
            reply, _ = self.backend.generate_reply(served_tag, row["messages"][:-1])
            return idx, reply

        replies_by_idx: dict[int, str] = {}
        with ThreadPoolExecutor(max_workers=max(1, self.config.workers)) as pool:
            futs = [pool.submit(_gen_one, idx, r) for idx, r in enumerate(subset)]
            for fut in as_completed(futs):
                idx, reply = fut.result()
                replies_by_idx[idx] = reply

        if self.config.validation.semantic_judge and hasattr(self.backend, "client") and isinstance(getattr(self.backend, "client"), LLMClient):
            getattr(self.backend, "client").unload_model(served_tag)

        # Phase 2: Grade all replies (Gate 1 + optional Gate 2 judge) and collect DPO pairs
        def _grade_one(idx: int, row: dict) -> tuple[int, dict | None]:
            msgs = row["messages"]
            prompt_msgs = msgs[:-1]
            chosen = msgs[-1]["content"]
            meta = row.get("meta") or {}
            sys_p = msgs[0]["content"] if (msgs and msgs[0].get("role") == "system") else None
            sample = TaskSample(
                prompt=meta.get("prompt", msgs[-2]["content"]),
                answer=chosen,
                category=meta.get("category", "general"),
                system_prompt=sys_p,
            )
            reply = replies_by_idx[idx]
            verdict = evaluate_two_gate(
                self.task,
                sample,
                reply,
                judge_fn=self.judge_fn if self.config.validation.semantic_judge else None,
                use_semantic_judge=self.config.validation.semantic_judge,
            )
            rejected = None
            if not verdict.passed and reply.strip() and reply.strip() != chosen.strip():
                rejected = reply.strip()
            else:
                syn = self.task.build_synthetic_negative(chosen, sample)
                if syn and syn.strip() != chosen.strip():
                    rejected = syn.strip()
            if not rejected:
                return idx, None
            return idx, {
                "prompt": prompt_msgs,
                "chosen": [{"role": "assistant", "content": chosen}],
                "rejected": [{"role": "assistant", "content": rejected}],
                "meta": meta,
            }

        graded_by_idx: dict[int, dict | None] = {}
        with ThreadPoolExecutor(max_workers=max(1, self.config.workers)) as pool:
            futs = [pool.submit(_grade_one, idx, r) for idx, r in enumerate(subset)]
            for fut in as_completed(futs):
                idx, pair = fut.result()
                graded_by_idx[idx] = pair

        pairs: list[dict] = [graded_by_idx[i] for i in range(len(subset)) if graded_by_idx.get(i) is not None]  # type: ignore[misc]

        extra_path = self.config.training.extra_dpo_path
        if extra_path:
            ep = expand_path(extra_path)
            if ep.exists():
                extra_rows = [json.loads(line) for line in ep.read_text(encoding="utf-8").splitlines() if line.strip()]
                for _ in range(max(1, self.config.training.extra_dpo_repeat)):
                    pairs.extend(extra_rows)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for p in pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        return len(pairs)

    def _evaluate_student_candidate(
        self,
        spec: ModelSpec,
        bundle: DatasetBundle,
        train_rows: list[dict],
        eval_rows: list[dict],
        history: list[LoopRecord],
        completed_map: dict[tuple[str, int], LoopRecord] | None = None,
        resume: bool = False,
    ) -> tuple[bool, LoopRecord | None, str]:
        """Run SFT + iterative DPO loops for one student model. Returns (met_sla, best_record, best_tag)."""
        targets = self.config.targets
        completed = completed_map or {}

        # Reuse cached records if resuming an interrupted run
        prior_for_model = sorted(
            [rec for (mk, _), rec in completed.items() if mk == spec.key],
            key=lambda r: r.loop,
        )
        if prior_for_model:
            best_prev = max(prior_for_model, key=lambda r: r.pass_rate_pct)
            last_prev = prior_for_model[-1]
            if last_prev.decision == "SLA_MET":
                tag = f"{self.config.name}-{spec.key}-l{best_prev.loop}".lower().replace("_", "-")
                self.progress(f"[RESUME] {spec.key} already met SLA at loop {best_prev.loop} ({best_prev.pass_rate_pct}%).")
                return True, best_prev, tag
            if last_prev.decision in {"early_escalate_too_far", "marginal_stop", "max_loops_reached"} or last_prev.decision.startswith("pruned:"):
                tag = f"{self.config.name}-{spec.key}-l{best_prev.loop}".lower().replace("_", "-")
                self.progress(f"[RESUME] Skipping completed {spec.key} (decision={last_prev.decision}).")
                return False, best_prev, tag

        feasible, pre_p95, pre_reason = self.backend.preflight_check(spec, eval_rows)
        if not feasible:
            rec = LoopRecord(
                model_key=spec.key,
                params_b=spec.params_b,
                quant=self.config.training.quants[0],
                loop=0,
                pass_rate_pct=0.0,
                ci_low_pct=0.0,
                ci_high_pct=0.0,
                gate1_pct=0.0,
                gate2_pct=0.0,
                p95_latency_ms=pre_p95,
                avg_latency_ms=pre_p95,
                weights_gb=spec.est_q4_size_gb,
                decision=f"pruned:{pre_reason}",
            )
            history.append(rec)
            self._persist_reports(bundle, history, None, None)
            self.progress(f"[PRUNED] {spec.key} ({spec.params_b}B): {pre_reason}")
            return False, None, ""

        model_root = self.run_dir / "models" / spec.key
        best_rec: LoopRecord | None = None
        best_tag = ""
        best_outcomes: list[bool] | None = None
        current_adapter: Path | None = None
        no_improve_streak = 0
        start_loop = 0

        if prior_for_model:
            last_prev = prior_for_model[-1]
            best_prev = max(prior_for_model, key=lambda r: r.pass_rate_pct)
            cand_adapter = model_root / f"loop_{last_prev.loop}" / ("sft" if last_prev.loop == 0 else "dpo") / "final"
            if cand_adapter.exists():
                start_loop = last_prev.loop + 1
                current_adapter = cand_adapter
                best_rec = best_prev
                best_tag = f"{self.config.name}-{spec.key}-l{best_prev.loop}".lower().replace("_", "-")
                self.progress(f"[RESUME] Continuing {spec.key} from loop {start_loop} (prior best={best_prev.pass_rate_pct}%).")

        for loop_idx in range(start_loop, targets.max_loops_per_model):
            loop_dir = model_root / f"loop_{loop_idx}"
            tag = f"{self.config.name}-{spec.key}-l{loop_idx}".lower().replace("_", "-")
            if loop_idx == 0:
                saved_sft = loop_dir / "sft" / "final"
                if resume and (saved_sft / "adapter_config.json").exists():
                    self.progress(f"[RESUME] [{spec.key} | Loop 0] Reusing existing SFT adapter -> {saved_sft}")
                    current_adapter = saved_sft
                else:
                    self._free_ollama_vram(extra_tag=best_tag or None)
                    self.progress(f"[{spec.key} | Loop 0] Running QLoRA SFT...")
                    current_adapter = self.backend.train_sft(spec, bundle.train_path, loop_dir / "sft")
            else:
                assert current_adapter is not None
                saved_dpo = loop_dir / "dpo" / "final"
                if resume and (saved_dpo / "adapter_config.json").exists():
                    self.progress(f"[RESUME] [{spec.key} | Loop {loop_idx}] Reusing existing DPO adapter -> {saved_dpo}")
                    current_adapter = saved_dpo
                else:
                    dpo_path = loop_dir / "dpo_pairs.jsonl"
                    n_pairs = self._mine_dpo_pairs(best_tag, train_rows, dpo_path)
                    if n_pairs == 0:
                        self.progress(f"[{spec.key} | Loop {loop_idx}] No DPO failure pairs mined; stopping loops.")
                        break
                    self._free_ollama_vram(extra_tag=best_tag or None)
                    self.progress(f"[{spec.key} | Loop {loop_idx}] Running DPO on {n_pairs} mined/hard pairs...")
                    current_adapter = self.backend.train_dpo(spec, dpo_path, current_adapter, loop_dir / "dpo")

            served_tag, weights_gb = self.backend.export_student(spec, current_adapter, loop_dir / "gguf", tag)
            ev = self._evaluate_served_model(served_tag, eval_rows)

            delta_pct = round(ev.pass_rate_pct - best_rec.pass_rate_pct, 2) if best_rec else 0.0
            mc = mcnemar_test(best_outcomes, ev.outcomes) if best_outcomes else None

            meets_acc = ev.pass_rate_pct >= targets.min_accuracy_pct
            meets_tps = (targets.min_tokens_per_sec is None) or (ev.avg_tokens_per_sec >= targets.min_tokens_per_sec)
            meets_lat = (targets.max_p95_latency_ms is None) or (ev.p95_latency_ms <= targets.max_p95_latency_ms)
            meets_size = (targets.max_weights_gb is None) or (weights_gb <= targets.max_weights_gb)

            if meets_acc and meets_tps and meets_lat and meets_size:
                decision = "SLA_MET"
            elif loop_idx == 0 and ev.pass_rate_pct < (targets.min_accuracy_pct - targets.early_escalate_gap_pct):
                decision = "early_escalate_too_far"
            elif best_rec and delta_pct < targets.min_marginal_gain_pct:
                no_improve_streak += 1
                decision = "marginal_stop" if no_improve_streak >= targets.patience else "marginal_continue"
            else:
                no_improve_streak = 0
                decision = "continue" if loop_idx + 1 < targets.max_loops_per_model else "max_loops_reached"

            rec = LoopRecord(
                model_key=spec.key,
                params_b=spec.params_b,
                quant=self.config.training.quants[0],
                loop=loop_idx,
                pass_rate_pct=ev.pass_rate_pct,
                ci_low_pct=ev.ci_low_pct,
                ci_high_pct=ev.ci_high_pct,
                gate1_pct=ev.gate1_pct,
                gate2_pct=ev.gate2_pct,
                p95_latency_ms=ev.p95_latency_ms,
                avg_latency_ms=ev.avg_latency_ms,
                avg_tokens_per_sec=ev.avg_tokens_per_sec,
                weights_gb=weights_gb,
                decision=decision,
                delta_pct=delta_pct,
                mcnemar=mc,
                by_category=ev.by_category,
                error_breakdown=ev.error_breakdown,
                sample_failures=ev.sample_failures,
                artifact_dir=str(loop_dir / "gguf"),
            )
            history.append(rec)
            self._persist_reports(bundle, history, rec if decision == "SLA_MET" else None, best_rec or rec)
            self.progress(
                f"[{spec.key} | Loop {loop_idx}] Pass={ev.pass_rate_pct}% [{ev.ci_low_pct}-{ev.ci_high_pct}%] "
                f"| Speed={ev.avg_tokens_per_sec} tok/s | P95={ev.p95_latency_ms}ms | Size={weights_gb}GB -> {decision}"
            )

            if best_rec is None or ev.pass_rate_pct >= best_rec.pass_rate_pct:
                best_rec = rec
                best_tag = served_tag
                best_outcomes = ev.outcomes
                eval_out_path = self.run_dir / "eval_outputs.jsonl"
                with eval_out_path.open("w", encoding="utf-8") as ef:
                    for er in ev.all_rows:
                        ef.write(
                            json.dumps(
                                {
                                    "model_key": spec.key,
                                    "loop": loop_idx,
                                    **er,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

            if decision == "SLA_MET":
                return True, best_rec, best_tag
            if decision in {"early_escalate_too_far", "marginal_stop"}:
                break

        return False, best_rec, best_tag

    def _persist_reports(
        self,
        bundle: DatasetBundle,
        history: list[LoopRecord],
        winner: LoopRecord | None,
        selected: LoopRecord | None,
        router_metrics: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "name": self.config.name,
            "teacher": self.config.teacher.model,
            "search_strategy": self.config.targets.search_strategy,
            "targets": self.config.targets.model_dump(mode="json"),
            "dataset_sha256": bundle.dataset_sha256,
            "train_count": bundle.train_count,
            "eval_count": bundle.eval_count,
            "leakage": asdict(bundle.leakage),
            "winner_model": winner.model_key if winner else None,
            "winner_loop": winner.loop if winner else None,
            "best_record": asdict(selected) if selected else None,
            "history": [asdict(h) for h in history],
            "router_metrics": router_metrics,
        }
        (self.run_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (self.run_dir / "LEADERBOARD.md").write_text(render_leaderboard_md(summary), encoding="utf-8")
        (self.run_dir / "REPORT.md").write_text(render_research_report_md(summary), encoding="utf-8")
        return summary

    def _close_clients(self) -> None:
        if self._teacher_client:
            self._teacher_client.close()
        if self._judge_client:
            self._judge_client.close()
        if isinstance(self.backend, LocalQLoRABackend):
            self.backend.client.close()

    def run(self, resume: bool = False) -> dict[str, Any]:
        """Execute full constraint-driven sizing pipeline and write verifiable reports."""
        try:
            return self._run_pipeline(resume=resume)
        finally:
            self._close_clients()

    def _run_pipeline(self, resume: bool = False) -> dict[str, Any]:
        bundle = build_or_load_dataset(self.config, self.task, teacher_fn=self.teacher_fn, work_dir=self.run_dir)
        train_rows = [json.loads(line) for line in bundle.train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        eval_rows = [json.loads(line) for line in bundle.eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]

        candidates = order_students_by_size(self.config.students, max_params_b=self.config.targets.max_params_b)
        if not candidates:
            raise ValueError("No candidate student models fit within targets.max_params_b.")

        history: list[LoopRecord] = []
        completed_map: dict[tuple[str, int], LoopRecord] = {}
        summary_path = self.run_dir / "run_summary.json"
        if resume and summary_path.exists():
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            valid_fields = set(LoopRecord.__dataclass_fields__.keys())
            for item in prev.get("history", []):
                rec = LoopRecord(**{k: v for k, v in item.items() if k in valid_fields})
                history.append(rec)
                completed_map[(rec.model_key, rec.loop)] = rec
            self.progress(f"[RESUME] Loaded {len(history)} prior loop record(s) from {summary_path}")

        winner: LoopRecord | None = None
        winner_tag = ""
        overall_best: LoopRecord | None = None
        overall_best_tag = ""

        if self.config.targets.search_strategy == "binary" and len(candidates) > 2:
            lo, hi = 0, len(candidates) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                met, best_r, best_t = self._evaluate_student_candidate(
                    candidates[mid], bundle, train_rows, eval_rows, history, completed_map=completed_map, resume=resume
                )
                if best_r and (overall_best is None or best_r.pass_rate_pct > overall_best.pass_rate_pct):
                    overall_best, overall_best_tag = best_r, best_t
                if met and best_r:
                    winner, winner_tag = best_r, best_t
                    hi = mid - 1
                else:
                    lo = mid + 1
                self._persist_reports(bundle, history, winner, winner or overall_best)
        else:
            for spec in candidates:
                met, best_r, best_t = self._evaluate_student_candidate(
                    spec, bundle, train_rows, eval_rows, history, completed_map=completed_map, resume=resume
                )
                if best_r and (overall_best is None or best_r.pass_rate_pct > overall_best.pass_rate_pct):
                    overall_best, overall_best_tag = best_r, best_t
                if met and best_r:
                    winner, winner_tag = best_r, best_t
                    self._persist_reports(bundle, history, winner, winner)
                    break
                self._persist_reports(bundle, history, winner, overall_best)

        selected = winner or overall_best
        selected_tag = winner_tag or overall_best_tag

        router_metrics_dict = None
        if self.config.router.enabled and selected and selected_tag:
            self.progress(f"[Router] Probing {selected.model_key} to train optional ONNX INT8 complexity router...")
            probe_rows = train_rows[: self.config.router.max_probes]
            labels_path = self.run_dir / "router" / "router_labels.jsonl"
            labels_path.parent.mkdir(parents=True, exist_ok=True)
            already_probed: set[str] = set()
            if resume and labels_path.exists():
                for line in labels_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        already_probed.add(json.loads(line).get("prompt", ""))
            pending_rows = [
                row
                for row in probe_rows
                if (row.get("meta") or {}).get("prompt", row["messages"][-2]["content"]) not in already_probed
            ]
            # Phase 1: Student replies (hot in VRAM)
            probe_replies: list[tuple[dict, str]] = []
            for row in pending_rows:
                reply, _ = self.backend.generate_reply(selected_tag, row["messages"][:-1])
                probe_replies.append((row, reply))
            if self.config.validation.semantic_judge and hasattr(self.backend, "client") and isinstance(getattr(self.backend, "client"), LLMClient):
                getattr(self.backend, "client").unload_model(selected_tag)

            # Phase 2: Grade & write labels, then free Ollama VRAM before PyTorch router training
            mode_open = "a" if (resume and labels_path.exists()) else "w"
            with labels_path.open(mode_open, encoding="utf-8") as f:
                for row, reply in probe_replies:
                    msgs = row["messages"]
                    meta = row.get("meta") or {}
                    p_txt = meta.get("prompt", msgs[-2]["content"])
                    sys_p = msgs[0]["content"] if (msgs and msgs[0].get("role") == "system") else None
                    sample = TaskSample(
                        prompt=p_txt,
                        answer=msgs[-1]["content"],
                        category=meta.get("category", "general"),
                        system_prompt=sys_p,
                    )
                    verdict = evaluate_two_gate(
                        self.task,
                        sample,
                        reply,
                        judge_fn=self.judge_fn if self.config.validation.semantic_judge else None,
                        use_semantic_judge=self.config.validation.semantic_judge,
                    )
                    f.write(
                        json.dumps(
                            {
                                "category": sample.category,
                                "prompt": sample.prompt,
                                "router_input": format_router_input(sample.category, sample.prompt),
                                "label": 1 if verdict.passed else 0,
                                "student_reply": reply,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    f.flush()
            self._free_ollama_vram(extra_tag=selected_tag)
            rm = train_and_export_router(
                labels_jsonl=labels_path,
                out_dir=self.run_dir / "router" / "onnx",
                encoder_name=self.config.router.encoder,
                max_length=self.config.router.max_length,
                target_e2e_quality_pct=self.config.router.target_e2e_quality_pct,
                seed=self.config.training.seed,
            )
            router_metrics_dict = asdict(rm)

        return self._persist_reports(bundle, history, winner, selected, router_metrics=router_metrics_dict)

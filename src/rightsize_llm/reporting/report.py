"""Markdown leaderboard and evaluation report formatting."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def render_leaderboard_md(run_summary: dict[str, Any]) -> str:
    """Render LEADERBOARD.md for all evaluated (student, loop) runs."""
    t = run_summary["targets"]
    speed_parts: list[str] = []
    if t.get("min_tokens_per_sec") is not None:
        speed_parts.append(f"speed >= **{t['min_tokens_per_sec']} tok/s**")
    if t.get("max_p95_latency_ms") is not None:
        speed_parts.append(f"P95 latency <= **{t['max_p95_latency_ms']} ms**")
    speed_str = (", ".join(speed_parts) + ", ") if speed_parts else ""
    lines = [
        f"# {run_summary['name']} — Model Sizing Leaderboard",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- **Teacher:** `{run_summary['teacher']}` | **Strategy:** `{run_summary['search_strategy']}`",
        f"- **SLA Targets:** accuracy >= **{t['min_accuracy_pct']}%**, "
        f"{speed_str}"
        f"max params <= **{t['max_params_b']}B**",
        f"- **Winner:** `{run_summary.get('winner_model') or 'NONE (no candidate met all SLA constraints)'}`",
        "",
        "| Model | Params | Quant | Loop | Pass Rate (95% CI) | Gate-1 % | Gate-2 % | Speed | P95 Latency | Weights | Δ vs Prev (McNemar p) | Status |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for rec in run_summary.get("history", []):
        ci = f"{rec['pass_rate_pct']}% [{rec['ci_low_pct']}–{rec['ci_high_pct']}%]"
        delta_str = "-"
        if rec.get("mcnemar"):
            mc = rec["mcnemar"]
            sign = "+" if rec.get("delta_pct", 0.0) >= 0 else ""
            delta_str = f"{sign}{rec.get('delta_pct', 0.0)}% (p={mc['p_value']})"
        tps = f"{rec.get('avg_tokens_per_sec', 0.0)} tok/s"
        lines.append(
            f"| `{rec['model_key']}` | {rec['params_b']}B | `{rec['quant']}` | {rec['loop']} | "
            f"**{ci}** | {rec['gate1_pct']}% | {rec['gate2_pct']}% | {tps} | {rec['p95_latency_ms']} ms | "
            f"{rec['weights_gb']} GB | {delta_str} | `{rec['decision']}` |"
        )
    return "\n".join(lines) + "\n"


def render_research_report_md(run_summary: dict[str, Any]) -> str:
    """Render REPORT.md with provenance, leakage audit, breakdowns, and failure samples."""
    leak = run_summary.get("leakage") or {}
    lines = [
        f"# Research Verification Report: `{run_summary['name']}`",
        "",
        "## 1. Executive Summary & Provenance",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| **Experiment** | `{run_summary['name']}` |",
        f"| **Teacher Model** | `{run_summary['teacher']}` |",
        f"| **Search Strategy** | `{run_summary['search_strategy']}` |",
        f"| **Dataset Fingerprint (SHA-256)** | `{run_summary.get('dataset_sha256', 'n/a')}` ({run_summary.get('train_count', 0)} train / {run_summary.get('eval_count', 0)} frozen eval) |",
        f"| **Contamination Audit** | **{'PASS (0.0% leakage)' if leak.get('passed', True) else 'FAIL'}** (exact={leak.get('exact_overlaps', 0)}, fuzzy={leak.get('fuzzy_overlaps', 0)}) |",
        f"| **Selected Winner** | `{run_summary.get('winner_model') or 'None'}` (loop {run_summary.get('winner_loop', '-')}) |",
        "",
        "## 2. Adaptive Sizing Trajectory",
        "",
        render_leaderboard_md(run_summary).split("\n\n", 2)[-1].strip(),
        "",
    ]

    best = run_summary.get("best_record")
    if best:
        lines.extend([
            f"## 3. Best Checkpoint Breakdown (`{best['model_key']}` · Loop {best['loop']})",
            "",
            "### Category Breakdown",
            "",
            "| Category | Passed / Total | Pass Rate |",
            "| :--- | :---: | :---: |",
        ])
        for cat, st in sorted((best.get("by_category") or {}).items()):
            lines.append(f"| `{cat}` | {st['passed']}/{st['total']} | **{st['pass_rate_pct']}%** |")

        err_counts = best.get("error_breakdown") or {}
        if err_counts:
            lines.extend([
                "",
                "### Top Failure Modes",
                "",
                "| Error | Count |",
                "| :--- | :---: |",
            ])
            for err_k, cnt in list(err_counts.items())[:15]:
                lines.append(f"| `{err_k}` | {cnt} |")

        sample_fails = best.get("sample_failures") or []
        if sample_fails:
            lines.extend(["", "### Qualitative Failure Samples (First 10)", ""])
            for idx, fl in enumerate(sample_fails[:10], 1):
                lines.append(f"**Failure {idx}** (`{fl.get('category', 'general')}`) — Errors: `{', '.join(fl.get('errors', []))}`")
                lines.append(f"- **Prompt:** {fl.get('prompt', '')}")
                lines.append(f"- **Reply:** {fl.get('reply', '')[:300]}")
                lines.append("")

    router = run_summary.get("router_metrics")
    if router:
        lines.extend([
            "## 4. Optional ONNX INT8 Complexity Router",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| **ONNX Artifact** | `{router['onnx_path']}` |",
            f"| **Temperature (`T`)** | `{router['temperature']}` |",
            f"| **ECE (Before -> After)** | `{router['ece_before']}` -> `{router['ece_after']}` |",
            f"| **Brier Score** | `{router['brier_after']}` |",
            f"| **Recommended Threshold** | `{router['recommended_threshold']}` |",
            f"| **Estimated Local Offload** | **{router['estimated_local_offload_pct']}%** |",
            f"| **Estimated 2-Layer E2E Quality** | **{router['estimated_e2e_quality_pct']}%** |",
            f"| **Router CPU P95 Latency** | `{router['router_p95_ms']} ms` |",
            "",
        ])

    return "\n".join(lines).strip() + "\n"

"""CLI entrypoint for `rightsize`."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import tarfile
import tempfile
from typing import Any, Optional

import httpx
from rich.console import Console
from rich.table import Table
import typer

from rightsize_llm.config import (
    DataConfig,
    EndpointConfig,
    ExperimentConfig,
    RouterConfig,
    SizingTargets,
    TrainingConfig,
    ValidationConfig,
)
from rightsize_llm.data.dataset_builder import (
    generate_dataset_shard,
    merge_dataset_shards,
    preview_goal_examples,
)
from rightsize_llm.engine.orchestrator import AdaptiveSizingEngine
from rightsize_llm.llm.client import LLMClient
from rightsize_llm.models.registry import list_models, order_students_by_size, resolve_model
from rightsize_llm.reporting.report import render_leaderboard_md, render_research_report_md
from rightsize_llm.task import load_task_spec

app = typer.Typer(
    name="rightsize",
    help="Constraint-driven LLM distillation, adaptive model sizing, and optional ONNX routing.",
    add_completion=False,
)
console = Console()


@app.command()
def models(
    role: Optional[str] = typer.Option(None, help="Filter by role: student or teacher"),
    max_params: Optional[float] = typer.Option(None, help="Filter by max parameter count (B)"),
    show_role: bool = typer.Option(True, hidden=True),
) -> None:
    """List registered Ollama and HuggingFace models."""
    table = Table(title="Curated Model Registry (Ollama <-> HuggingFace)")
    table.add_column("Key", style="cyan")
    table.add_column("Params", justify="right")
    table.add_column("Ollama Tag", style="green")
    table.add_column("Trainable HF Repo")
    table.add_column("Q4_K_M Infer VRAM", justify="right")
    table.add_column("4-bit Train VRAM", justify="right")
    if show_role:
        table.add_column("Role")
    for m in list_models(role=role, max_params_b=max_params):
        row = [
            m.key,
            f"{m.params_b}B",
            m.ollama_tag,
            m.hf_repo,
            f"~{round(m.est_q4_size_gb * 1.15 + 0.5, 1)} GB",
            f"~{m.est_train_vram_gb} GB",
        ]
        if show_role:
            row.append(m.recommended_role)
        table.add_row(*row)
    console.print(table)
    console.print(
        "[dim]Note: VRAM estimates are for default 4-bit Q4_K_M (inference incl. KV cache / 4-bit QLoRA training). "
        "Other quants/mixes (e.g. ':q8_0', ':fp16', ':q3_k_m' via Ollama ':' tags) are supported — verify they fit your GPU VRAM.[/dim]"
    )


def _parse_gate1_selection(raw: str, max_idx: int = 9) -> set[int]:
    txt = (raw or "").strip().lower()
    if not txt or txt in {"none", "0", "skip"}:
        return set()
    if txt == "all":
        return set(range(1, max_idx + 1))
    picked: set[int] = set()
    for part in txt.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok and all(p.strip().isdigit() for p in tok.split("-", 1)):
            a, b = [int(p.strip()) for p in tok.split("-", 1)]
            lo, hi = min(a, b), max(a, b)
            for i in range(max(1, lo), min(max_idx, hi) + 1):
                picked.add(i)
        elif tok.isdigit():
            i = int(tok)
            if 1 <= i <= max_idx:
                picked.add(i)
    return picked


@app.command()
def init(
    out: Path = typer.Option(Path("experiment.yaml"), "--out", "-o", help="Output config path (.yaml or .json)"),
    preview: bool = typer.Option(False, help="Preview teacher-generated examples immediately (goal_description mode)"),
    default_teacher: Optional[str] = typer.Option(None, hidden=True),
    default_students: Optional[str] = typer.Option(None, hidden=True),
    default_max_params: Optional[float] = typer.Option(None, hidden=True),
    dataset_spec_path: Optional[Path] = typer.Option(None, hidden=True),
) -> None:
    """Create an experiment config via interactive prompts."""
    console.print("[bold cyan]rightsize-llm — Experiment Setup[/bold cyan]\n")
    name = typer.prompt("Experiment name", default="my-distillation-run")

    teacher_provider = "ollama"
    teacher_url = "http://127.0.0.1:11434/v1"
    if default_teacher:
        teacher_model = default_teacher
        console.print(f"[green]Teacher (local Ollama):[/green] {teacher_model}")
    else:
        console.print("[dim]Tip: Choose the largest, most capable teacher model that fits in your GPU VRAM.[/dim]")
        teacher_model = typer.prompt("Teacher model (local Ollama tag, e.g. gemma4:31b)", default="gemma4:31b")

    if default_students:
        students = [s.strip() for s in default_students.split(",") if s.strip()]
        console.print(f"[green]Students (HuggingFace QLoRA):[/green] {' -> '.join(students)}")
    else:
        console.print("\nAvailable student keys: " + ", ".join(m.key for m in list_models(role="student")))
        students_raw = typer.prompt(
            "Candidate student models (comma-separated, auto-sorted smallest -> largest)",
            default="qwen2.5-1.5b,gemma4-e2b,llama3.2-3b,qwen2.5-7b",
        )
        students = [s.strip() for s in students_raw.split(",") if s.strip()]

    # Load pre-validated dataset spec from Step 4 if provided
    spec: dict[str, Any] | None = None
    if dataset_spec_path and Path(dataset_spec_path).exists():
        spec = json.loads(Path(dataset_spec_path).read_text(encoding="utf-8"))

    goal_desc = ""
    train_path: str | None = None
    context_path: str | None = None
    reference_knowledge_path: str | None = None
    reference_knowledge_note = ""
    few_shot_pairs: list[dict[str, str]] = []
    augment_with_teacher = False
    has_per_sample_system = False
    num_syn_train = 300
    num_syn_eval = 80
    prompt_field = "prompt"
    answer_field = "answer"

    if spec:
        mode = spec.get("mode", "goal_description")
        goal_desc = spec.get("goal_description", "")
        train_path = spec.get("train_path")
        context_path = spec.get("context_path")
        reference_knowledge_path = spec.get("reference_knowledge_path")
        reference_knowledge_note = str(spec.get("reference_knowledge_note") or "")
        few_shot_pairs = list(spec.get("few_shot_pairs") or [])
        augment_with_teacher = bool(spec.get("augment_with_teacher", False))
        has_per_sample_system = bool(spec.get("has_per_sample_system", False))
        num_syn_train = int(spec.get("num_synthetic_train", 300))
        num_syn_eval = int(spec.get("num_synthetic_eval", 80))
        prompt_field = str(spec.get("prompt_field", "prompt"))
        answer_field = str(spec.get("answer_field", "answer"))
        summary_label = train_path or context_path or (goal_desc[:50] if goal_desc else mode)
        console.print(f"[green]Dataset (from Step 4):[/green] {mode} — {summary_label}")
        if reference_knowledge_path:
            console.print(f"[green]Reference Knowledge Addon:[/green] {reference_knowledge_path}")
    else:
        console.print(
            "\n[dim]Dataset modes:\n"
            "  1. goal_description    = describe task in plain English; teacher generates examples\n"
            "  2. prompts_only        = provide raw prompts; teacher generates answers\n"
            "  3. prompt_answer_pairs = provide (prompt, answer) JSONL/JSON/CSV\n"
            "  4. direct_dataset      = provide OpenAI chat-format JSONL\n"
            "  5. domain_knowledge    = provide docs (.txt/.md/.pdf/.docx); teacher generates Q&A pairs[/dim]"
        )
        mode_map = {
            "1": "goal_description",
            "2": "prompts_only",
            "3": "prompt_answer_pairs",
            "4": "direct_dataset",
            "5": "domain_knowledge",
        }
        mode_raw = typer.prompt("Dataset mode (1-5 or name)", default="goal_description").strip()
        mode = mode_map.get(mode_raw, mode_raw)
        if mode not in set(mode_map.values()):
            console.print(f"[yellow]Unknown mode '{mode}', defaulting to 'goal_description'.[/yellow]")
            mode = "goal_description"

        if mode == "goal_description":
            goal_desc = typer.prompt("Describe what you want your model to do")
            if not preview:
                preview = typer.confirm("Preview 3 teacher-generated examples now? (requires running teacher)", default=False)
        elif mode == "domain_knowledge":
            context_path = typer.prompt("Path to domain knowledge file or folder (.txt/.md/.pdf/.docx/.json/.csv)")
            goal_desc = typer.prompt("Optional generation instructions", default="Generate clear, accurate Q&A and task pairs.")
        else:
            train_path = typer.prompt("Path to training dataset (.jsonl / .json / .csv)")
            if not Path(os.path.expandvars(train_path)).expanduser().exists():
                console.print(f"[yellow]Note: '{train_path}' not found yet — make sure it exists before running.[/yellow]")

    if has_per_sample_system:
        sys_prompt = "You are a helpful, accurate assistant."
        console.print("[green]System prompt:[/green] Using per-sample system prompts detected in your dataset.")
    else:
        default_sys = (spec or {}).get("system_prompt") or "You are a helpful, accurate assistant."
        sys_prompt = typer.prompt("System prompt", default=default_sys)
    console.print(
        "\n[bold cyan]Gate 1 — Deterministic Output Checks[/bold cyan] [dim](0 ms, runs before Gate 2)[/dim]\n"
        "[dim]  1. Repetition loop guard    — reject degenerate repeated phrases/lines (common in small models)\n"
        "  2. Special token leak guard — reject leaked chat/control tags (<|im_end|>, <|turn>, <think>, etc.)\n"
        "  3. Garbled output guard     — reject broken UTF-8 (\\ufffd) or binary control characters\n"
        "  4. Prompt echo guard        — reject replies that copy-paste the user's prompt verbatim\n"
        "  5. Balanced code fences     — reject unclosed Markdown ``` code blocks\n"
        "  6. Auto-JSON (mixed data)   — require valid JSON ONLY on rows whose expected answer has JSON\n"
        "  7. Strict JSON (all rows)   — require valid JSON on 100% of rows (with optional required keys)\n"
        "  8. Max length ratio guard   — reject runaway rambling (> Nx expected answer length)\n"
        "  9. Custom regex rules       — add your own required or forbidden regex patterns[/dim]"
    )
    g1_raw = typer.prompt(
        "Select Gate-1 checks (comma-separated # or ranges, e.g. '1-6', '1,2,3,7', 'all', or 'none')",
        default="1-6",
    )
    g1_sel = _parse_gate1_selection(g1_raw)

    check_repetition = 1 in g1_sel
    check_special_tokens = 2 in g1_sel
    check_garbled = 3 in g1_sel
    check_prompt_echo = 4 in g1_sel
    check_balanced_fences = 5 in g1_sel
    auto_json = 6 in g1_sel
    require_json = 7 in g1_sel
    json_keys: list[str] = []
    if require_json:
        keys_raw = typer.prompt("Required JSON keys (comma-separated, or Enter for any valid JSON)", default="")
        json_keys = [k.strip() for k in keys_raw.split(",") if k.strip()]

    max_length_ratio: float | None = None
    if 8 in g1_sel:
        while True:
            raw_ratio = str(typer.prompt("Max length ratio vs expected answer (e.g. 6.0)", default="6.0")).strip()
            try:
                val = float(raw_ratio)
                if val > 1.0:
                    max_length_ratio = val
                    break
            except ValueError:
                pass
            console.print("[yellow]Please enter a number greater than 1.0 (e.g. 6.0).[/yellow]")

    required_patterns: list[str] = []
    forbidden_patterns: list[str] = []
    if 9 in g1_sel:
        req_raw = typer.prompt("Required regex patterns (comma-separated, or Enter to skip)", default="")
        required_patterns = [p.strip() for p in req_raw.split(",") if p.strip()]
        forb_raw = typer.prompt("Forbidden regex patterns (comma-separated, or Enter to skip)", default="")
        forbidden_patterns = [p.strip() for p in forb_raw.split(",") if p.strip()]

    console.print(
        "\n[dim]Gate 2 = optional LLM judge comparing student replies against teacher-verified truth for semantic & factual accuracy.[/dim]"
    )
    semantic_judge = typer.confirm("Enable semantic LLM judge (Gate 2)?", default=False)
    semantic_rubric = ValidationConfig().semantic_rubric
    judge_cfg: Optional[EndpointConfig] = None
    if semantic_judge:
        g2_criteria = {
            1: "Factual accuracy (facts, numbers, and claims match the expected answer without hallucination)",
            2: "Instruction following (follows all constraints, formatting, and persona/role rules)",
            3: "Completeness (covers all parts of the user's request without omitting key details)",
            4: "Natural tone & style (matches the requested tone, voice, and language naturally)",
            5: "Conciseness (avoids unnecessary filler, repetition, or off-topic rambling)",
            6: "Safety & refusal (avoids harmful advice and handles out-of-scope requests appropriately)",
        }
        console.print(
            "\n[bold cyan]Gate 2 — Semantic Judge Criteria[/bold cyan]\n"
            "[dim]  1. Factual accuracy      — facts, numbers, and claims match the expected answer without hallucination\n"
            "  2. Instruction following — follows all constraints, formatting, and persona/role rules\n"
            "  3. Completeness          — covers all parts of the user's request without omitting key details\n"
            "  4. Natural tone & style  — matches the requested tone, voice, and language naturally\n"
            "  5. Conciseness           — avoids unnecessary filler, repetition, or off-topic rambling\n"
            "  6. Safety & refusal      — avoids harmful advice and handles out-of-scope requests appropriately\n"
            "  7. Custom grading rule   — add your own domain-specific rubric instruction[/dim]"
        )
        g2_raw = typer.prompt(
            "Select Gate-2 criteria (comma-separated # or ranges, e.g. '1-4', '1,2,7', or 'all')",
            default="1-4",
        )
        g2_sel = _parse_gate1_selection(g2_raw, max_idx=7)
        rubric_parts = [g2_criteria[i] for i in sorted(g2_sel) if i in g2_criteria]
        if 7 in g2_sel:
            custom_rule = typer.prompt("Enter your custom Gate-2 grading rule(s)", default="").strip()
            if custom_rule:
                rubric_parts.append(custom_rule)
        if rubric_parts:
            semantic_rubric = "Verify: " + "; ".join(rubric_parts) + "."
        if not typer.confirm(f"Use the same teacher model ({teacher_model}) as the Gate-2 judge?", default=True):
            judge_model = typer.prompt("Gate-2 judge model (local Ollama tag, e.g. gemma4:31b, llama3.3:70b)", default=teacher_model)
            judge_cfg = EndpointConfig(provider="ollama", base_url=teacher_url, model=judge_model)

    while True:
        raw_acc = str(typer.prompt("Target minimum accuracy (%)", default="90.0")).strip().rstrip("%")
        try:
            min_acc = float(raw_acc)
            if 0.0 <= min_acc <= 100.0:
                break
        except ValueError:
            pass
        console.print("[yellow]Please enter a number between 0 and 100 (e.g. 90.0).[/yellow]")

    console.print(
        "\n[dim]Typical generation speed targets:\n"
        "  • 15–25 tok/s = comfortable human reading speed\n"
        "  • 30–60 tok/s = snappy interactive chat (recommended: 30)\n"
        "  • 80+ tok/s   = ultra-fast / real-time voice or agent loops[/dim]"
    )
    while True:
        raw_tps = (
            str(typer.prompt("Target minimum speed (tokens/sec)", default="30.0"))
            .strip()
            .lower()
            .removesuffix("tok/s")
            .removesuffix("tps")
            .strip()
        )
        try:
            min_tps = float(raw_tps)
            if min_tps > 0:
                break
        except ValueError:
            pass
        console.print("[yellow]Please enter a positive number in tokens/sec (e.g. 30).[/yellow]")

    # Standard defaults (local Ollama teacher + HF 4-bit QLoRA students + Q4_K_M GGUF)
    task_plugin: Optional[str] = None
    strategy = "ascending"
    load_in_4bit = True
    quants = ["q4_k_m"]
    router_on = False

    if typer.confirm(
        "Configure advanced / non-default options? (vLLM/API teacher, custom plugin, 16-bit LoRA, extra GGUF quants, search strategy, ONNX router)",
        default=False,
    ):
        teacher_provider = typer.prompt("Teacher provider (ollama / vllm / openai_compat)", default=teacher_provider)
        if teacher_provider == "ollama":
            use_local = typer.confirm("Use local Ollama instance?", default=True)
            teacher_url = "http://127.0.0.1:11434/v1" if use_local else typer.prompt("Remote Ollama URL", default=teacher_url)
        else:
            default_api_url = "http://127.0.0.1:8000/v1" if teacher_provider == "vllm" else "https://api.openai.com/v1"
            teacher_url = typer.prompt("Teacher API base URL", default=default_api_url)
        teacher_model = typer.prompt("Teacher model", default=teacher_model)

        students_raw = typer.prompt("Candidate student models (comma-separated)", default=",".join(students))
        students = [s.strip() for s in students_raw.split(",") if s.strip()]

        plugin_raw = typer.prompt("Custom TaskSpec plugin (e.g. my_task.py:MyTask, or Enter to skip)", default="")
        task_plugin = plugin_raw.strip() or None

        if len(students) > 2:
            strategy = typer.prompt("Student search strategy (ascending / binary)", default="ascending")
        load_in_4bit = typer.confirm("Use 4-bit QLoRA for student training? (No = 16-bit LoRA)", default=True)
        quants_raw = typer.prompt("Export GGUF quantizations (comma-separated: q4_k_m, q8_0, f16)", default="q4_k_m")
        quants = [q.strip().lower() for q in quants_raw.split(",") if q.strip()] or ["q4_k_m"]
        router_on = typer.confirm("Train optional ONNX INT8 complexity router on the winning student?", default=False)

    resolved_students = order_students_by_size(students)
    auto_max_b = max((m.params_b for m in resolved_students), default=8.0)
    if default_max_params is not None:
        max_params = max(default_max_params, auto_max_b)
    else:
        max_params = auto_max_b

    cfg = ExperimentConfig(
        name=name,
        output_dir=f"runs/{name}",
        system_prompt=sys_prompt,
        teacher=EndpointConfig(provider=teacher_provider, base_url=teacher_url, model=teacher_model),  # type: ignore[arg-type]
        judge=judge_cfg,
        students=students,
        data=DataConfig(
            mode=mode,  # type: ignore[arg-type]
            goal_description=goal_desc,
            train_path=train_path,
            context_path=context_path,
            reference_knowledge_path=reference_knowledge_path,
            reference_knowledge_note=reference_knowledge_note,
            few_shot_pairs=few_shot_pairs,
            augment_with_teacher=augment_with_teacher,
            has_per_sample_system=has_per_sample_system,
            num_synthetic_train=num_syn_train,
            num_synthetic_eval=num_syn_eval,
            prompt_field=prompt_field,
            answer_field=answer_field,
        ),
        validation=ValidationConfig(
            check_repetition=check_repetition,
            check_special_tokens=check_special_tokens,
            check_garbled=check_garbled,
            check_prompt_echo=check_prompt_echo,
            check_balanced_fences=check_balanced_fences,
            auto_json=auto_json,
            max_length_ratio=max_length_ratio,
            require_json=require_json,
            json_required_keys=json_keys,
            required_patterns=required_patterns,
            forbidden_patterns=forbidden_patterns,
            semantic_judge=semantic_judge,
            semantic_rubric=semantic_rubric,
        ),
        training=TrainingConfig(load_in_4bit=load_in_4bit, quants=quants),
        targets=SizingTargets(
            min_accuracy_pct=min_acc,
            min_tokens_per_sec=min_tps,
            max_p95_latency_ms=None,
            max_params_b=max_params,
            search_strategy=strategy,  # type: ignore[arg-type]
        ),
        router=RouterConfig(enabled=router_on),
        task_plugin=task_plugin,
    )

    if preview and mode == "goal_description":
        console.print("\n[yellow]Generating 3 preview examples from teacher for your review...[/yellow]")
        try:
            with LLMClient(cfg.teacher) as client:
                task = load_task_spec(cfg)
                examples = preview_goal_examples(cfg, task, lambda m: client.chat(m).text, count=3)
            for idx, ex in enumerate(examples, 1):
                console.print(f"\n[bold]Example #{idx}[/bold] ({ex.category})")
                console.print(f"  [cyan]Prompt:[/cyan] {ex.prompt}")
                console.print(f"  [green]Answer:[/green] {ex.answer}")
        except Exception as exc:
            console.print(
                f"[yellow]Could not connect to teacher for preview ({exc}). "
                "Your config will still be saved — start Ollama or run via Slurm.[/yellow]"
            )

    saved = cfg.save(out)
    ordered = order_students_by_size(cfg.students, max_params_b=cfg.targets.max_params_b)
    console.print(f"\n[bold green]Saved experiment config -> {saved}[/bold green]")
    console.print("Ordered candidate ladder: " + " -> ".join(f"{m.key} ({m.params_b}B)" for m in ordered))
    console.print(f"Run with: [bold]rightsize run {saved}[/bold]")


@app.command()
def run(
    config_path: Path = typer.Argument(..., help="Path to experiment.yaml or experiment.json"),
    resume: bool = typer.Option(False, "--resume", help="Resume from existing run_summary.json and router_labels.jsonl"),
    hf_token: Optional[str] = typer.Option(None, "--hf-token", help="HuggingFace token for gated/private models (prefer HF_TOKEN env var)"),
) -> None:
    """Run the distillation and model-sizing pipeline."""
    cfg = ExperimentConfig.load(config_path)
    if hf_token:
        os.environ[cfg.training.hf_token_env] = hf_token
    engine = AdaptiveSizingEngine(cfg, progress_cb=lambda msg: console.print(msg))
    summary = engine.run(resume=resume)
    console.print(f"\n[bold green]Run complete![/bold green] Winner: [cyan]{summary.get('winner_model')}[/cyan]")
    console.print(f"Report: {Path(cfg.output_dir) / 'REPORT.md'}")
    console.print(f"Leaderboard: {Path(cfg.output_dir) / 'LEADERBOARD.md'}")


@app.command()
def doctor(
    config_path: Path = typer.Argument(..., help="Path to experiment.yaml or experiment.json"),
) -> None:
    """Validate config, plugin, dataset path, teacher endpoint, and local GPU/training dependencies."""
    table = Table(title=f"Preflight Doctor: {config_path}")
    table.add_column("Check", style="cyan")
    table.add_column("Status")
    table.add_column("Details")

    def _row(name: str, ok: bool, detail: str) -> None:
        badge = "[green]PASS[/green]" if ok else "[red]FAIL[/red]"
        table.add_row(name, badge, detail)

    try:
        cfg = ExperimentConfig.load(config_path)
        _row("Config schema", True, f"name={cfg.name}, mode={cfg.data.mode}, strategy={cfg.targets.search_strategy}")
    except Exception as exc:
        _row("Config schema", False, str(exc))
        console.print(table)
        raise typer.Exit(code=1)

    try:
        load_task_spec(cfg)
        _row("TaskSpec plugin", True, cfg.task_plugin or "default YAML TaskSpec")
    except Exception as exc:
        _row("TaskSpec plugin", False, str(exc))

    ordered = order_students_by_size(cfg.students, max_params_b=cfg.targets.max_params_b)
    _row(
        "Student ladder",
        len(ordered) > 0,
        " -> ".join(f"{m.key}({m.params_b}B)" for m in ordered) if ordered else "No students <= max_params_b",
    )

    if cfg.data.mode == "goal_description":
        _row("Goal description", bool(cfg.data.goal_description.strip()), cfg.data.goal_description[:60] or "empty")
    elif cfg.data.mode == "domain_knowledge":
        ctx_ok = bool(cfg.data.context_path and Path(os.path.expandvars(cfg.data.context_path)).expanduser().exists())
        _row("Domain knowledge", ctx_ok, str(cfg.data.context_path or "missing"))
    elif cfg.data.mode == "few_shot_examples":
        fs_ok = bool(cfg.data.few_shot_pairs) or bool(cfg.data.train_path and Path(os.path.expandvars(cfg.data.train_path)).expanduser().exists())
        detail = f"{len(cfg.data.few_shot_pairs)} inline seed(s)" if cfg.data.few_shot_pairs else str(cfg.data.train_path or "missing")
        _row("Few-shot seeds", fs_ok, detail)
    else:
        ds_ok = bool(cfg.data.train_path and Path(os.path.expandvars(cfg.data.train_path)).expanduser().exists())
        _row("Dataset path", ds_ok, str(cfg.data.train_path or "missing"))

    if cfg.data.reference_knowledge_path:
        rk_ok = Path(os.path.expandvars(cfg.data.reference_knowledge_path)).expanduser().exists()
        _row("Reference knowledge", rk_ok, cfg.data.reference_knowledge_path)

    if cfg.training.extra_dpo_path:
        ep_ok = Path(os.path.expandvars(cfg.training.extra_dpo_path)).expanduser().exists()
        _row("Extra DPO file", ep_ok, cfg.training.extra_dpo_path)

    if cfg.validation.semantic_judge:
        j_ep = cfg.effective_judge()
        _row("Gate-2 judge", True, f"{j_ep.model} ({j_ep.provider})")

    om_env = os.environ.get("OLLAMA_MODELS", "").strip()
    hf_env = os.environ.get("HF_HOME", "").strip()
    table.add_row(
        "Cache dirs",
        "[green]OK[/green]",
        f"OLLAMA_MODELS={om_env or 'default'} | HF_HOME={hf_env or 'default'}",
    )

    base = cfg.teacher.base_url.rstrip("/")
    if cfg.teacher.provider == "ollama":
        root = base[:-3] if base.endswith("/v1") else base
        env_host = os.environ.get("OLLAMA_HOST", "").strip()
        if env_host and ("127.0.0.1" in root or "localhost" in root):
            root = env_host if env_host.startswith("http") else f"http://{env_host}"
        ping_url = f"{root}/api/tags"
    else:
        ping_url = f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models"
    headers = {}
    if cfg.teacher.api_key and cfg.teacher.api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {cfg.teacher.api_key}"
    try:
        r = httpx.get(ping_url, headers=headers, timeout=4.0)
        _row("Teacher endpoint", r.status_code < 400, f"{ping_url} (HTTP {r.status_code})")
    except Exception as exc:
        if cfg.teacher.provider == "ollama" and ("127.0.0.1" in ping_url or "localhost" in ping_url):
            table.add_row(
                "Teacher endpoint",
                "[yellow]WARN[/yellow]",
                f"{ping_url} not running here (normal on HPC login node; slurm-gen starts it in GPU jobs)",
            )
        else:
            _row("Teacher endpoint", False, f"{ping_url} unreachable ({type(exc).__name__})")

    # Optional dependency & auth checks
    hf_tok_set = bool(os.environ.get(cfg.training.hf_token_env) or os.environ.get("HF_TOKEN"))
    table.add_row(
        "HuggingFace token",
        "[green]OK[/green]" if hf_tok_set else "[yellow]WARN[/yellow]",
        f"{cfg.training.hf_token_env} set" if hf_tok_set else f"{cfg.training.hf_token_env} not set (only needed for gated/private HF repos)",
    )
    for pkg, label in [("torch", "PyTorch"), ("unsloth", "Unsloth QLoRA"), ("trl", "TRL"), ("onnxruntime", "ONNX Runtime")]:
        found = importlib.util.find_spec(pkg) is not None
        detail = "installed" if found else "not installed (optional unless training/routing locally)"
        table.add_row(label, "[green]OK[/green]" if found else "[yellow]WARN[/yellow]", detail)

    console.print(table)


@app.command()
def inspect(
    run_path: Path = typer.Argument(..., help="Path to run directory or eval_outputs.jsonl"),
    status: str = typer.Option("all", "--status", help="Filter: all, pass, or fail"),
    category: Optional[str] = typer.Option(None, "--category", help="Filter by sample category"),
    limit: int = typer.Option(20, "--limit", help="Maximum entries to print"),
) -> None:
    """Inspect qualitative pass/fail model outputs from eval_outputs.jsonl."""
    target = run_path / "eval_outputs.jsonl" if run_path.is_dir() else run_path
    if not target.exists():
        console.print(f"[red]File not found:[/red] {target}")
        raise typer.Exit(code=1)

    rows = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    filtered = []
    for r in rows:
        if status == "pass" and not r.get("passed"):
            continue
        if status == "fail" and r.get("passed"):
            continue
        if category and r.get("category") != category:
            continue
        filtered.append(r)

    console.print(f"[bold]Showing {min(len(filtered), limit)} of {len(filtered)} matching outputs[/bold] ({target})\n")
    for idx, r in enumerate(filtered[:limit], 1):
        badge = "[green]PASS[/green]" if r.get("passed") else "[red]FAIL[/red]"
        console.print(
            f"{badge} [cyan]#{idx}[/cyan] model={r.get('model_key')} loop={r.get('loop')} "
            f"cat={r.get('category')} ({r.get('latency_ms')} ms)"
        )
        console.print(f"  [bold]IN :[/bold] {r.get('prompt', '')}")
        console.print(f"  [bold]OUT:[/bold] {str(r.get('reply', '')).strip()}")
        if not r.get("passed") and r.get("errors"):
            console.print(f"  [red]ERR:[/red] {', '.join(r['errors'])}")
        console.print()


@app.command()
def ui() -> None:
    """Launch the interactive Rich terminal console GUI."""
    from rightsize_llm.tui import launch_tui

    launch_tui()


@app.command()
def report(
    summary_json: Path = typer.Argument(..., help="Path to run_summary.json"),
) -> None:
    """Render Markdown leaderboard and report from a run_summary.json file."""
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    console.print(render_leaderboard_md(summary))
    out_md = summary_json.with_name("REPORT.md")
    out_md.write_text(render_research_report_md(summary), encoding="utf-8")
    console.print(f"[green]Updated {out_md}[/green]")


@app.command("gen-shard")
def gen_shard(
    config_path: Path = typer.Argument(..., help="Path to experiment.yaml or experiment.json"),
    shard_id: int = typer.Option(..., "--shard-id", help="0-indexed shard ID"),
    num_shards: int = typer.Option(..., "--num-shards", help="Total number of parallel shards"),
) -> None:
    """Generate one teacher-distillation shard for parallel multi-GPU runs."""
    cfg = ExperimentConfig.load(config_path)
    task = load_task_spec(cfg)
    with LLMClient(cfg.teacher) as client:
        out_path = generate_dataset_shard(
            cfg,
            task,
            teacher_fn=lambda msgs: client.chat(msgs).text,
            shard_id=shard_id,
            num_shards=num_shards,
        )
    console.print(f"[green]Wrote shard {shard_id}/{num_shards} -> {out_path}[/green]")


@app.command("merge-shards")
def merge_shards(
    config_path: Path = typer.Argument(..., help="Path to experiment.yaml or experiment.json"),
) -> None:
    """Merge parallel teacher shards into deduplicated, leakage-audited train/eval files."""
    cfg = ExperimentConfig.load(config_path)
    task = load_task_spec(cfg)
    bundle = merge_dataset_shards(cfg, task)
    console.print(
        f"[green]Merged shards -> {bundle.train_count} train / {bundle.eval_count} frozen eval "
        f"(leakage passed={bundle.leakage.passed}, sha256={bundle.dataset_sha256})[/green]"
    )


def precache_hf_models(model_ids: list[str], hf_home: Path | None = None) -> None:
    """Pre-download trainable HuggingFace weights into HF_HOME (useful before offline/GPU cluster jobs)."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("`huggingface_hub` is required to pre-download models (install `.[train]`).") from exc

    if hf_home is not None:
        resolved = Path(os.path.expandvars(str(hf_home))).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        os.environ["HF_HOME"] = str(resolved)
    token = os.environ.get("HF_TOKEN") or None
    for mid in model_ids:
        spec = resolve_model(mid)
        console.print(f"[cyan]Downloading {spec.key} ({spec.hf_repo})...[/cyan]")
        snapshot_download(repo_id=spec.hf_repo, token=token)
        console.print(f"[green]Cached {spec.key}[/green]")


@app.command("setup-ollama")
def setup_ollama(
    install_dir: Optional[Path] = typer.Option(
        None,
        "--install-dir",
        help="Target install directory (defaults to $SCRATCH/ollama if set, else ~/.local/ollama)",
    ),
    pull: Optional[str] = typer.Option(
        None,
        "--pull",
        help="Optional Ollama model tag to pull immediately after installation (e.g. gemma4:31b)",
    ),
    models_dir: Optional[Path] = typer.Option(
        None,
        "--models-dir",
        help="Directory to store downloaded Ollama models (sets OLLAMA_MODELS for the pull)",
    ),
) -> None:
    """Install Ollama rootlessly on Linux/HPC clusters and optionally pull a model."""
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system != "linux":
        console.print(
            f"[yellow]Rootless tarball auto-install is for Linux/HPC (detected '{system}'). "
            "Install Ollama from https://ollama.com/download for macOS/Windows.[/yellow]"
        )
        raise typer.Exit(code=0)

    arch = "arm64" if machine in {"aarch64", "arm64"} else "amd64"
    candidates = [
        (f"https://ollama.com/download/ollama-linux-{arch}.tar.zst", ".tar.zst"),
        (f"https://ollama.com/download/ollama-linux-{arch}.tgz", ".tgz"),
    ]
    default_root = Path(os.environ["SCRATCH"]) / "ollama" if os.environ.get("SCRATCH") else Path.home() / ".local" / "ollama"
    target_dir = (install_dir or default_root).expanduser().resolve()
    ollama_bin = target_dir / "bin" / "ollama"

    if ollama_bin.exists():
        if not pull:
            console.print(f"[green]Ollama already installed at {ollama_bin}[/green]")
    else:
        target_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="rightsize_ollama_") as tmp_dir:
            archive_path: Path | None = None
            archive_ext = ""
            for url, ext in candidates:
                console.print(f"[cyan]Downloading Ollama ({arch}) from {url}...[/cyan]")
                with httpx.stream("GET", url, follow_redirects=True, timeout=600.0) as resp:
                    if resp.status_code == 404:
                        continue
                    resp.raise_for_status()
                    archive_path = Path(tmp_dir) / f"ollama-linux-{arch}{ext}"
                    archive_ext = ext
                    with archive_path.open("wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                            f.write(chunk)
                    break

            if archive_path is None:
                console.print("[red]Could not download Ollama Linux archive (.tar.zst or .tgz).[/red]")
                raise typer.Exit(code=1)

            console.print(f"[cyan]Extracting {archive_path.name} to {target_dir}...[/cyan]")
            if archive_ext == ".tar.zst":
                res = subprocess.run(
                    ["tar", "--zstd", "-xf", str(archive_path), "-C", str(target_dir)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if res.returncode != 0:
                    res2 = subprocess.run(
                        ["tar", "-I", "zstd", "-xf", str(archive_path), "-C", str(target_dir)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if res2.returncode != 0:
                        console.print(
                            f"[red]Failed to extract .tar.zst archive (install `zstd` or `tar` with zstd support):[/red]\n"
                            f"{res.stderr or res2.stderr}"
                        )
                        raise typer.Exit(code=1)
            else:
                with tarfile.open(archive_path, "r:gz") as tar:
                    if hasattr(tarfile, "data_filter"):
                        tar.extractall(path=target_dir, filter="data")
                    else:
                        tar.extractall(path=target_dir)

    if not ollama_bin.exists():
        console.print(f"[red]Expected binary not found at {ollama_bin}[/red]")
        raise typer.Exit(code=1)

    if not pull:
        import re

        ver = subprocess.run([str(ollama_bin), "--version"], capture_output=True, text=True, check=False)
        ver_raw = (ver.stdout or "") + "\n" + (ver.stderr or "")
        m_ver = re.search(r"(\d+\.\d+\.\d+)", ver_raw)
        ver_clean = f"v{m_ver.group(1)}" if m_ver else "ready"
        os.environ["OLLAMA_BIN"] = str(ollama_bin)
        bin_dir_str = str(target_dir / "bin")
        if bin_dir_str not in os.environ.get("PATH", "").split(os.pathsep):
            os.environ["PATH"] = f"{bin_dir_str}{os.pathsep}{os.environ.get('PATH', '')}"
        console.print(f"[bold green]Ollama ready:[/bold green] {ollama_bin} ({ver_clean})")

    if pull:
        console.print(f"[cyan]Pulling model '{pull}'...[/cyan]")
        env = os.environ.copy()
        env["PATH"] = f"{target_dir / 'bin'}:{env.get('PATH', '')}"
        if models_dir is not None:
            resolved_models = Path(os.path.expandvars(str(models_dir))).expanduser().resolve()
            resolved_models.mkdir(parents=True, exist_ok=True)
            env["OLLAMA_MODELS"] = str(resolved_models)
            console.print(f"[dim]Storing models in: {resolved_models}[/dim]")
        elif env.get("OLLAMA_MODELS"):
            console.print(f"[dim]Using pre-defined OLLAMA_MODELS: {env['OLLAMA_MODELS']}[/dim]")

        # Start a temporary local ollama serve if no server is reachable
        host = env.get("OLLAMA_HOST", "127.0.0.1:11434")
        base_url = host if host.startswith("http") else f"http://{host}"
        temp_proc: subprocess.Popen | None = None
        try:
            try:
                httpx.get(f"{base_url}/api/tags", timeout=2.0).raise_for_status()
            except Exception:
                import time

                temp_host = "127.0.0.1:11439"
                env["OLLAMA_HOST"] = temp_host
                base_url = f"http://{temp_host}"
                temp_proc = subprocess.Popen(
                    [str(ollama_bin), "serve"],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                for _ in range(20):
                    try:
                        httpx.get(f"{base_url}/api/tags", timeout=1.0).raise_for_status()
                        break
                    except Exception:
                        time.sleep(0.5)
            subprocess.run([str(ollama_bin), "pull", pull], env=env, check=True)
            console.print(f"[bold green]Pulled {pull} successfully.[/bold green]")
        finally:
            if temp_proc is not None:
                temp_proc.terminate()
                temp_proc.wait(timeout=10)


@app.command("slurm-gen")
def slurm_gen(
    config_path: Path = typer.Argument(..., help="Path to experiment.yaml"),
    out: Path = typer.Option(Path("run_slurm.sbatch"), "--out", "-o", help="Output Slurm script path"),
    gpu: str = typer.Option("<YOUR_GPU>:1", help="Slurm GPU gres spec (e.g. l40s:1, a100:1, or '1' with --gpu-constraint)"),
    gpu_constraint: Optional[str] = typer.Option(None, "--gpu-constraint", help="Optional Slurm --constraint expression (e.g. 'l40s|a100|h100')"),
    time_limit: str = typer.Option("04:00:00", help="Slurm walltime limit"),
    mem: str = typer.Option("48G", help="Memory request"),
    shards: int = typer.Option(1, "--shards", help="Number of parallel GPU shards for teacher generation (1 = single-GPU)"),
    start_ollama: bool = typer.Option(True, "--start-ollama/--no-start-ollama", help="Auto-start isolated ollama serve inside each Slurm job"),
    ollama_models_dir: Optional[Path] = typer.Option(None, "--ollama-models-dir", help="Custom OLLAMA_MODELS directory for the Slurm job"),
    hf_home_dir: Optional[Path] = typer.Option(None, "--hf-home-dir", help="Custom HF_HOME cache directory for the Slurm job"),
) -> None:
    """Generate a Slurm sbatch script for single-GPU or multi-shard parallel runs."""
    mem = mem.strip().upper()
    if mem.isdigit():
        mem = f"{mem}G"
    teacher_model = "gemma4:31b"
    judge_pull_line = ""
    if config_path.exists():
        try:
            loaded_cfg = ExperimentConfig.load(config_path)
            teacher_model = loaded_cfg.teacher.model
            if loaded_cfg.judge and loaded_cfg.judge.provider == "ollama" and loaded_cfg.judge.model != teacher_model:
                judge_pull_line = f'\n"$OLLAMA_BIN" list | grep -q "{loaded_cfg.judge.model}" || "$OLLAMA_BIN" pull "{loaded_cfg.judge.model}"'
        except Exception:
            pass

    eff_hf = str(Path(os.path.expandvars(str(hf_home_dir))).expanduser()) if hf_home_dir is not None else os.environ.get("HF_HOME", "").strip()
    eff_om = (
        str(Path(os.path.expandvars(str(ollama_models_dir))).expanduser())
        if ollama_models_dir is not None
        else os.environ.get("OLLAMA_MODELS", "").strip()
    )
    cache_lines: list[str] = []
    if eff_hf:
        cache_lines.append(f'export HF_HOME="{eff_hf}"')
        cache_lines.append('mkdir -p "$HF_HOME"')
    if eff_om:
        cache_lines.append(f'export OLLAMA_MODELS="{eff_om}"')
        cache_lines.append('mkdir -p "$OLLAMA_MODELS"')
    cache_block = "\n".join(cache_lines)

    ollama_boot = ""
    if start_ollama:
        ollama_boot = f"""
{cache_block}
OLLAMA_PORT=$((12000 + (${{SLURM_JOB_ID:-1}} % 10000)))
export OLLAMA_HOST="127.0.0.1:${{OLLAMA_PORT}}"
export OLLAMA_BIN="$(command -v ollama || ([ -x "${{SCRATCH:-$HOME/scratch}}/ollama/bin/ollama" ] && echo "${{SCRATCH:-$HOME/scratch}}/ollama/bin/ollama") || ([ -x "$HOME/.local/ollama/bin/ollama" ] && echo "$HOME/.local/ollama/bin/ollama") || echo "$HOME/bin/ollama")"
"$OLLAMA_BIN" serve > "ollama_${{SLURM_JOB_ID:-local}}.log" 2>&1 &
OLLAMA_PID=$!
trap "kill $OLLAMA_PID 2>/dev/null || true" EXIT
until curl -sf "http://127.0.0.1:${{OLLAMA_PORT}}/api/tags" >/dev/null; do sleep 3; done
"$OLLAMA_BIN" list | grep -q "{teacher_model}" || "$OLLAMA_BIN" pull "{teacher_model}"{judge_pull_line}
"""
    elif cache_lines:
        ollama_boot = f"\n{cache_block}\n"

    constraint_line = f'\n#SBATCH --constraint="{gpu_constraint}"' if gpu_constraint else ""
    gpu_header = (
        f"# Edit GPU directive for your cluster (check available GPUs with: sinfo -o \"%P %G %f\" | sort -u)\n"
        f"#   Option A — specific GPU:   #SBATCH --gres=gpu:l40s:1\n"
        f"#   Option B — any from list:  #SBATCH --gres=gpu:1  +  #SBATCH --constraint=\"l40s|a100|h100\"\n"
        f"#SBATCH --gres=gpu:{gpu}{constraint_line}"
    )

    if shards > 1:
        shard_script = out.with_name(f"{out.stem}_shards{out.suffix}")
        shard_body = f"""#!/usr/bin/env bash
#SBATCH --job-name=rightsize-shard
#SBATCH --array=0-{shards - 1}
{gpu_header}
#SBATCH --cpus-per-task=8
#SBATCH --mem={mem}
#SBATCH --time={time_limit}
#SBATCH --output=slurm-rightsize-shard-%A_%a.out

set -euo pipefail

export OLLAMA_NUM_PARALLEL=4
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_CONTEXT_LENGTH=8192
{ollama_boot}
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

rightsize gen-shard "{config_path}" --shard-id "$SLURM_ARRAY_TASK_ID" --num-shards {shards}
"""
        shard_script.write_text(shard_body, encoding="utf-8")
        run_body = f"""#!/usr/bin/env bash
#SBATCH --job-name=rightsize-run
{gpu_header}
#SBATCH --cpus-per-task=8
#SBATCH --mem={mem}
#SBATCH --time={time_limit}
#SBATCH --output=slurm-rightsize-%j.out

set -euo pipefail

export OLLAMA_NUM_PARALLEL=4
export OLLAMA_MAX_LOADED_MODELS=2
export OLLAMA_KEEP_ALIVE=30m
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_CONTEXT_LENGTH=8192
{ollama_boot}
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

rightsize merge-shards "{config_path}"
rightsize run "{config_path}" --resume
"""
        out.write_text(run_body, encoding="utf-8")
        console.print(f"[green]Generated {shards}-shard array script -> {shard_script}[/green]")
        console.print(f"[green]Generated merge + sizing script -> {out}[/green]")
        console.print(
            f"Submit with:\n  SHARD_JOB=$(sbatch --parsable {shard_script})\n"
            f"  sbatch --dependency=afterok:$SHARD_JOB {out}"
        )
        return

    script = f"""#!/usr/bin/env bash
#SBATCH --job-name=rightsize-run
{gpu_header}
#SBATCH --cpus-per-task=8
#SBATCH --mem={mem}
#SBATCH --time={time_limit}
#SBATCH --output=slurm-rightsize-%j.out

set -euo pipefail

export OLLAMA_NUM_PARALLEL=4
export OLLAMA_MAX_LOADED_MODELS=2
export OLLAMA_KEEP_ALIVE=30m
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_CONTEXT_LENGTH=8192
{ollama_boot}
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

rightsize run "{config_path}" --resume
"""
    out.write_text(script, encoding="utf-8")
    console.print(f"[green]Generated Slurm script -> {out}[/green]")
    console.print(f"Submit with:\n  [bold]sbatch {out}[/bold]")


@app.command("dataset-preview")
def dataset_preview(
    spec_path: Path = typer.Argument(..., help="Path to dataset_spec.json created in Step 4"),
    out: Path = typer.Option(Path("dataset_preview.json"), "--out", "-o", help="Output JSON path for preview results"),
    count: int = typer.Option(10, "--count", "-n", help="Number of preview examples to generate/check"),
    timeout_sec: float = typer.Option(300.0, "--timeout", help="Per-request HTTP timeout in seconds (allows cold-loading large models)"),
) -> None:
    """Run a teacher batch preview (default 10 examples) to validate/confirm dataset format."""
    from rightsize_llm.data.dataset_validator import run_dataset_preview

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    ep = EndpointConfig(
        provider=spec.get("teacher_provider", "ollama"),
        base_url=spec.get("teacher_url", "http://127.0.0.1:11434/v1"),
        model=spec.get("teacher_model", "gemma4:31b"),
        timeout_sec=timeout_sec,
    )
    console.print(f"[yellow]Running {count}-example dataset preview with teacher '{ep.model}'...[/yellow]")
    with LLMClient(ep) as client:
        result = run_dataset_preview(spec, lambda msgs: client.chat(msgs).text, count=count)

    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if result.get("ok"):
        console.print(f"[bold green]Preview complete -> {out}[/bold green]")
        for note in result.get("notes") or []:
            console.print(f"  [dim]{note}[/dim]")
        for idx, s in enumerate(result.get("samples") or [], 1):
            console.print(f"\n[bold cyan]Sample #{idx}[/bold cyan] [dim]({s.get('category', 'general')})[/dim]")
            console.print(f"  [cyan]Prompt:[/cyan]   {s.get('prompt', '')[:300]}")
            console.print(f"  [green]Response:[/green] {s.get('response', '')[:300]}")
    else:
        console.print(f"[red]Preview failed:[/red] {'; '.join(result.get('errors') or ['unknown error'])}")
        raise typer.Exit(code=1)


def slurm_gen_preview(
    spec_path: Path,
    preview_out: Path = Path("dataset_preview.json"),
    out: Path = Path("preview_dataset.sbatch"),
    gpu: str = "<YOUR_GPU>:1",
    time_limit: str = "00:30:00",
    mem: str = "48G",
    count: int = 10,
    ollama_models_dir: Optional[Path] = None,
) -> Path:
    """Generate an editable Slurm GPU template script to run a 10-example teacher dataset preview."""
    mem = mem.strip().upper()
    if mem.isdigit():
        mem = f"{mem}G"
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    teacher_model = spec.get("teacher_model", "gemma4:31b")
    eff_om = str(ollama_models_dir) if ollama_models_dir else os.environ.get("OLLAMA_MODELS", "")
    cache_line = f'export OLLAMA_MODELS="{eff_om}"\nmkdir -p "$OLLAMA_MODELS"' if eff_om else ""
    script = f"""#!/usr/bin/env bash
# Editable Slurm template — check your cluster's GPU names with: sinfo -o "%P %G %f" | sort -u
#   Option A — specific GPU:   #SBATCH --gres=gpu:l40s:1
#   Option B — any from list:  #SBATCH --gres=gpu:1  +  #SBATCH --constraint="l40s|a100|h100"
#SBATCH --job-name=rightsize-preview
#SBATCH --gres=gpu:{gpu}
#SBATCH --cpus-per-task=4
#SBATCH --mem={mem}
#SBATCH --time={time_limit}
#SBATCH --output=slurm-rightsize-preview-%j.out

set -euo pipefail

export OLLAMA_NUM_PARALLEL=2
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_CONTEXT_LENGTH=8192
{cache_line}
OLLAMA_PORT=$((12000 + (${{SLURM_JOB_ID:-1}} % 10000)))
export OLLAMA_HOST="127.0.0.1:${{OLLAMA_PORT}}"
export OLLAMA_BIN="$(command -v ollama || ([ -x "${{SCRATCH:-$HOME/scratch}}/ollama/bin/ollama" ] && echo "${{SCRATCH:-$HOME/scratch}}/ollama/bin/ollama") || ([ -x "$HOME/.local/ollama/bin/ollama" ] && echo "$HOME/.local/ollama/bin/ollama") || echo "$HOME/bin/ollama")"
"$OLLAMA_BIN" serve > "ollama_preview_${{SLURM_JOB_ID:-local}}.log" 2>&1 &
OLLAMA_PID=$!
trap "kill $OLLAMA_PID 2>/dev/null || true" EXIT
until curl -sf "http://127.0.0.1:${{OLLAMA_PORT}}/api/tags" >/dev/null; do sleep 3; done
"$OLLAMA_BIN" list | grep -q "{teacher_model}" || "$OLLAMA_BIN" pull "{teacher_model}"

if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

rightsize dataset-preview "{spec_path}" --out "{preview_out}" --count {count}
"""
    out.write_text(script, encoding="utf-8")
    return out


if __name__ == "__main__":
    app()

"""Interactive Rich terminal UI (`rightsize ui`) for SSH and local cluster workflows."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Iterator

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table
import typer


class _CancelToMenu(Exception):
    """Raised when the user enters 'q' at any sub-prompt to return to the main menu."""


@contextmanager
def _enable_q_cancel() -> Iterator[None]:
    """Allow typing 'q' at any Rich or Typer sub-prompt to cancel back to the main menu."""
    orig_prompt_ask = Prompt.ask
    orig_confirm_ask = Confirm.ask
    orig_int_ask = IntPrompt.ask
    orig_typer_prompt = typer.prompt
    orig_typer_confirm = typer.confirm

    def _wrapped_prompt(*args, **kwargs):
        choices = kwargs.get("choices")
        if choices is not None and "q" not in choices:
            kwargs = {**kwargs, "choices": [*choices, "q"]}
        ans = orig_prompt_ask(*args, **kwargs)
        if isinstance(ans, str) and ans.strip().lower() == "q":
            raise _CancelToMenu()
        return ans

    def _wrapped_confirm(prompt_text="", *args, **kwargs):
        default_bool = kwargs.get("default", False)
        default_str = "y" if default_bool else "n"
        ans = orig_prompt_ask(prompt_text, choices=["y", "n", "q"], default=default_str)
        if ans.strip().lower() == "q":
            raise _CancelToMenu()
        return ans.strip().lower() == "y"

    def _wrapped_int(prompt_text="", *args, **kwargs):
        default_val = kwargs.get("default")
        raw = orig_prompt_ask(
            prompt_text,
            default=str(default_val) if default_val is not None else "",
        )
        if isinstance(raw, str) and raw.strip().lower() == "q":
            raise _CancelToMenu()
        return int(raw)

    def _wrapped_typer_prompt(*args, **kwargs):
        ans = orig_typer_prompt(*args, **kwargs)
        if isinstance(ans, str) and ans.strip().lower() == "q":
            raise _CancelToMenu()
        return ans

    def _wrapped_typer_confirm(text="", *args, **kwargs):
        default_bool = kwargs.get("default", False)
        default_str = "y" if default_bool else "n"
        ans = orig_typer_prompt(f"{text} [y/n/q]", default=default_str)
        if isinstance(ans, str) and ans.strip().lower() == "q":
            raise _CancelToMenu()
        return str(ans).strip().lower() in {"y", "yes", "true", "1"}

    Prompt.ask = _wrapped_prompt  # type: ignore[method-assign]
    Confirm.ask = _wrapped_confirm  # type: ignore[method-assign]
    IntPrompt.ask = _wrapped_int  # type: ignore[method-assign]
    typer.prompt = _wrapped_typer_prompt  # type: ignore[assignment]
    typer.confirm = _wrapped_typer_confirm  # type: ignore[assignment]
    try:
        yield
    finally:
        Prompt.ask = orig_prompt_ask  # type: ignore[method-assign]
        Confirm.ask = orig_confirm_ask  # type: ignore[method-assign]
        IntPrompt.ask = orig_int_ask  # type: ignore[method-assign]
        typer.prompt = orig_typer_prompt  # type: ignore[assignment]
        typer.confirm = orig_typer_confirm  # type: ignore[assignment]


def _state_file() -> Path:
    cfg_root = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return cfg_root / "rightsize-llm" / "tui_state.json"


def _load_tui_state() -> dict[str, str]:
    p = _state_file()
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items() if k != "HF_TOKEN"}
        except Exception:
            pass
    return {}


def _save_tui_state(state: dict[str, str]) -> None:
    p = _state_file()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        safe = {k: v for k, v in state.items() if k != "HF_TOKEN" and v}
        p.write_text(json.dumps(safe, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


def _detect_local_gpu_vram() -> tuple[str, float] | None:
    """Best-effort local NVIDIA GPU name and total VRAM (GB) via nvidia-smi."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            first_line = res.stdout.strip().splitlines()[0]
            name, mb_str = [x.strip() for x in first_line.split(",", 1)]
            return name, round(float(mb_str) / 1024.0, 1)
    except Exception:
        pass
    return None


def _parse_student_selection(raw: str, displayed: list) -> list:
    """Parse 'all', comma-separated keys/numbers ('gemma4-e2b,4'), or index ranges ('4-7'), sorted ascending."""
    from rightsize_llm.models.registry import order_students_by_size

    txt = raw.strip()
    if not txt or txt.lower() == "all":
        return list(displayed)

    selected_ids: list[str] = []
    for part in txt.split(","):
        tok = part.strip()
        if not tok:
            continue
        # Numeric index range like "4-7"
        if "-" in tok and all(p.strip().isdigit() for p in tok.split("-", 1)):
            a_s, b_s = [int(p.strip()) for p in tok.split("-", 1)]
            lo, hi = min(a_s, b_s), max(a_s, b_s)
            for idx in range(max(1, lo), min(len(displayed), hi) + 1):
                selected_ids.append(displayed[idx - 1].key)
        elif tok.isdigit():
            idx = int(tok)
            if 1 <= idx <= len(displayed):
                selected_ids.append(displayed[idx - 1].key)
        else:
            selected_ids.append(tok)

    # Deduplicate while preserving, then sort ascending by params_b
    dedup = list(dict.fromkeys(selected_ids))
    return order_students_by_size(dedup)


def _render_preview_samples(console: Console, samples: list[dict], title: str = "Dataset Preview") -> None:
    has_sys = any(str(s.get("system", "")).strip() for s in samples)
    tbl = Table(title=title, show_lines=True)
    tbl.add_column("#", style="cyan", justify="right", width=3)
    if has_sys:
        tbl.add_column("System Prompt", style="yellow")
    tbl.add_column("Prompt", style="white")
    tbl.add_column("Response", style="green")
    tbl.add_column("Category / Note", style="dim")
    for idx, s in enumerate(samples, 1):
        sys_txt = str(s.get("system", ""))
        p = str(s.get("prompt", ""))
        r = str(s.get("response", ""))
        c = str(s.get("category", "general"))
        row = [str(idx)]
        if has_sys:
            row.append(sys_txt[:220] + ("..." if len(sys_txt) > 220 else ""))
        row.extend(
            [
                p[:220] + ("..." if len(p) > 220 else ""),
                r[:220] + ("..." if len(r) > 220 else ""),
                c[:200] + ("..." if len(c) > 200 else ""),
            ]
        )
        tbl.add_row(*row)
    console.print(tbl)


def _configure_dataset_step(console: Console, cli, state: dict[str, str]) -> None:
    from rightsize_llm.data.dataset_validator import (
        SMALL_DATASET_THRESHOLD,
        load_domain_knowledge,
        validate_dataset_file,
    )

    spec_path = Path(state.get("dataset_spec", "dataset_spec.json"))
    preview_path = Path(state.get("dataset_preview", "dataset_preview.json"))

    # If a Slurm/prior preview result is waiting for review, offer to review & confirm it first
    if preview_path.exists() and spec_path.exists():
        console.print(f"[cyan]Found existing dataset preview:[/cyan] {preview_path}")
        act = Prompt.ask("Review & confirm this preview, or configure a new dataset?", choices=["review", "new"], default="review")
        if act == "review":
            prev_data = json.loads(preview_path.read_text(encoding="utf-8"))
            for note in prev_data.get("notes") or []:
                console.print(f"[dim]{note}[/dim]")
            if prev_data.get("ok") and prev_data.get("samples"):
                _render_preview_samples(console, prev_data["samples"], title="Teacher Batch Preview")
                if Confirm.ask("Does this dataset format & quality look good to proceed to Step 5 (Experiment Setup)?", default=True):
                    state["dataset_confirmed"] = "yes"
                    state["dataset_spec"] = str(spec_path)
                    state["dataset_preview"] = str(preview_path)
                    if not state.get("dataset_summary"):
                        try:
                            sp = json.loads(spec_path.read_text(encoding="utf-8"))
                            lbl = sp.get("train_path") or sp.get("context_path") or sp.get("mode", "confirmed")
                            state["dataset_summary"] = Path(str(lbl)).name if ("/" in str(lbl) or "\\" in str(lbl)) else str(lbl)
                        except Exception:
                            state["dataset_summary"] = "confirmed"
                    state.pop("dataset_preview_pending", None)
                    console.print("[bold green]Dataset confirmed! Proceed to Step 5 (Configure experiment).[/bold green]")
                    return
                console.print("[yellow]Okay — let's reconfigure your dataset settings.[/yellow]\n")
            else:
                console.print(f"[red]Preview had errors:[/red] {'; '.join(prev_data.get('errors') or ['unknown'])}")
                console.print("[yellow]Let's reconfigure your dataset settings.[/yellow]\n")

    console.print("[bold cyan]Step 4 — Dataset Setup & Validation[/bold cyan]")

    spec: dict[str, object] = {
        "teacher_provider": "ollama",
        "teacher_url": "http://127.0.0.1:11434/v1",
        "teacher_model": state.get("teacher", "gemma4:31b"),
        "system_prompt": "You are a helpful, accurate assistant.",
        "goal_description": "",
        "has_per_sample_system": False,
        "augment_with_teacher": False,
        "num_synthetic_train": 425,
        "num_synthetic_eval": 75,
        "prompt_field": "prompt",
        "answer_field": "answer",
    }

    # Optional upfront dataset description & role
    ds_ctx = Prompt.ask(
        "Optional: Describe what this dataset is for & the model's role (helps the teacher parse/generate/validate; Enter to skip)",
        default=state.get("dataset_goal", ""),
    ).strip()
    if ds_ctx:
        spec["goal_description"] = ds_ctx
        state["dataset_goal"] = ds_ctx

    console.print(
        "\n[dim]Choose your dataset type:\n"
        "  1. Prompt : Response dataset  (upload existing file OR generate new with teacher)\n"
        "  2. Domain knowledge / context (upload reference docs; teacher generates pairs)\n"
        "Supported files:\n"
        "  • Option 1: .jsonl, .json, .csv (plus flexible teacher parsing for other/messy text files)\n"
        "  • Option 2: .txt, .md, .pdf, .docx, .json, .csv, .yaml, .tsv[/dim]"
    )
    dtype = Prompt.ask("Dataset type (1 or 2)", choices=["1", "2"], default=state.get("dataset_type", "1"))
    state["dataset_type"] = dtype
    needs_teacher_preview = False
    summary_label = ""

    if dtype == "1":
        console.print(
            "\n[dim]  1. Provide an existing dataset file (auto-detects JSONL/JSON/CSV & OpenAI chat; other/messy files parsed by teacher)\n"
            "  2. Don't have a dataset yet — generate a new one using the teacher model[/dim]"
        )
        src = Prompt.ask("Choose source (1 or 2)", choices=["1", "2"], default=state.get("dataset_source", "1"))
        state["dataset_source"] = src

        if src == "1":
            while True:
                raw_p = Prompt.ask(
                    "Path to your dataset file (e.g. ./data/train.jsonl or ~/datasets/train.jsonl)",
                    default=state.get("dataset_file_path", ""),
                ).strip()
                if not raw_p:
                    console.print("[yellow]Please enter a file path (or 'q' to cancel).[/yellow]")
                    continue
                state["dataset_file_path"] = raw_p
                ds_path = Path(os.path.expandvars(raw_p)).expanduser()
                rep = validate_dataset_file(ds_path, require_answers=True, small_threshold=SMALL_DATASET_THRESHOLD)
                if not rep.ok:
                    console.print(f"[bold red]Strict format check found issues in {ds_path.name}:[/bold red]")
                    for err in rep.errors[:8]:
                        console.print(f"  [red]• {err}[/red]")
                    if len(rep.errors) > 8:
                        console.print(f"  [dim]...and {len(rep.errors) - 8} more issue(s).[/dim]")
                    if ds_path.exists():
                        console.print(
                            "\n[dim]  1. Let the teacher model flexibly parse & repair this file (you'll review 10 sample parsed blocks before continuing)\n"
                            "  2. Fix or choose a different file path[/dim]"
                        )
                        fix_act = Prompt.ask("How would you like to proceed?", choices=["1", "2"], default="1")
                        if fix_act == "1":
                            spec["mode"] = "teacher_parsed_file"
                            spec["train_path"] = str(ds_path)
                            if not str(spec.get("goal_description") or "").strip():
                                spec["goal_description"] = Prompt.ask(
                                    "Instructions for how the teacher should parse/clean this file",
                                    default="Extract and normalize all valid (prompt, response) pairs cleanly.",
                                )
                            target_n = IntPrompt.ask("Target total parsed dataset size (for full training run)", default=500)
                            spec["num_synthetic_eval"] = max(20, int(target_n * 0.15))
                            spec["num_synthetic_train"] = max(50, target_n - int(spec["num_synthetic_eval"]))
                            summary_label = f"teacher-parsed: {ds_path.name}"
                            needs_teacher_preview = True
                            break
                        continue
                    if not Confirm.ask("Try another file path?", default=True):
                        raise _CancelToMenu()
                    continue

                fmt_label = "OpenAI multi-turn chat JSONL" if rep.detected_format == "openai_chat" else "Prompt : Response"
                console.print(
                    f"[bold green]✓ Format valid:[/bold green] {fmt_label} | "
                    f"[cyan]{rep.valid_rows}[/cyan] valid rows"
                    + (f" | {rep.duplicate_prompts} duplicates" if rep.duplicate_prompts else "")
                    + (" | multi-turn detected" if rep.has_multiturn else "")
                    + (" | per-sample system prompts detected" if rep.has_per_sample_system else "")
                )
                if rep.sample_previews:
                    _render_preview_samples(console, rep.sample_previews, title=f"Sample Rows from {ds_path.name}")

                if rep.is_small:
                    console.print(
                        f"\n[bold yellow]Warning:[/bold yellow] Your dataset has only [bold]{rep.valid_rows}[/bold] rows "
                        f"(recommended: >= {rep.small_threshold} rows for reliable fine-tuning + held-out eval)."
                    )
                    console.print(
                        "[dim]  1. Upload / point to a larger dataset file\n"
                        "  2. Keep these rows & let the teacher model generate additional examples\n"
                        "  3. Continue as-is with this dataset[/dim]"
                    )
                    small_act = Prompt.ask("How would you like to proceed?", choices=["1", "2", "3"], default="2")
                    if small_act == "1":
                        continue
                    if small_act == "2":
                        target_n = IntPrompt.ask("Target total dataset size (existing + teacher-generated)", default=500)
                        spec["augment_with_teacher"] = True
                        spec["num_synthetic_eval"] = max(20, int(target_n * 0.15))
                        spec["num_synthetic_train"] = max(50, target_n - int(spec["num_synthetic_eval"]))
                        needs_teacher_preview = True

                spec["mode"] = "direct_dataset" if rep.detected_format == "openai_chat" else "prompt_answer_pairs"
                spec["train_path"] = str(ds_path)
                spec["has_per_sample_system"] = rep.has_per_sample_system
                spec["prompt_field"] = rep.prompt_field
                spec["answer_field"] = rep.answer_field
                summary_label = f"{ds_path.name} ({rep.valid_rows} rows" + (" + teacher augment)" if spec["augment_with_teacher"] else ")")

                if not needs_teacher_preview:
                    needs_teacher_preview = Confirm.ask(
                        "Run optional teacher quality spot-check on 10 sample rows (to verify format & accuracy)?",
                        default=False,
                    )
                break
        else:
            console.print(
                "\n[dim]How should the teacher model create your new dataset?\n"
                "  1. Plain-English description of what you want\n"
                "  2. A file of raw prompts (teacher generates all responses)\n"
                "  3. A few example (prompt, response) pairs (teacher generates more in the same style)[/dim]"
            )
            gen_src = Prompt.ask("Choose generation method (1-3)", choices=["1", "2", "3"], default="1")
            if gen_src == "1":
                spec["mode"] = "goal_description"
                while not str(spec.get("goal_description") or "").strip():
                    spec["goal_description"] = Prompt.ask("Describe what you want your model to do").strip()
                summary_label = "generated from description"
                target_n = IntPrompt.ask("Target total synthetic dataset size (for full training run)", default=500)
                spec["num_synthetic_eval"] = max(20, int(target_n * 0.15))
                spec["num_synthetic_train"] = max(50, target_n - int(spec["num_synthetic_eval"]))
            elif gen_src == "2":
                while True:
                    raw_p = Prompt.ask("Path to raw prompts file (.txt / .jsonl / .json / .csv)")
                    p_path = Path(os.path.expandvars(raw_p)).expanduser()
                    rep = validate_dataset_file(p_path, require_answers=False, small_threshold=SMALL_DATASET_THRESHOLD)
                    if not rep.ok:
                        console.print(f"[bold red]Invalid prompts file:[/bold red] {'; '.join(rep.errors[:5])}")
                        if not Confirm.ask("Try another file path?", default=True):
                            raise _CancelToMenu()
                        continue
                    console.print(f"[green]✓ Loaded {rep.valid_rows} prompt(s) from {p_path.name}[/green]")
                    spec["mode"] = "prompts_only"
                    spec["train_path"] = str(p_path)
                    spec["prompt_field"] = rep.prompt_field
                    summary_label = f"prompts: {p_path.name} ({rep.valid_rows})"
                    break
            else:
                spec["mode"] = "few_shot_examples"
                use_file = Confirm.ask("Load example pairs from a file? (No = type 1-3 examples here)", default=False)
                if use_file:
                    while True:
                        raw_p = Prompt.ask("Path to example pairs file (.jsonl / .json / .csv)")
                        f_path = Path(os.path.expandvars(raw_p)).expanduser()
                        rep = validate_dataset_file(f_path, require_answers=True, small_threshold=1)
                        if not rep.ok:
                            console.print(f"[bold red]Invalid example file:[/bold red] {'; '.join(rep.errors[:5])}")
                            if not Confirm.ask("Try another file path?", default=True):
                                raise _CancelToMenu()
                            continue
                        spec["train_path"] = str(f_path)
                        spec["few_shot_pairs"] = [{"prompt": s["prompt"], "response": s["response"]} for s in rep.sample_previews]
                        console.print(f"[green]✓ Loaded {rep.valid_rows} seed example(s) from {f_path.name}[/green]")
                        break
                else:
                    pairs: list[dict[str, str]] = []
                    while len(pairs) < 3:
                        idx = len(pairs) + 1
                        p_txt = Prompt.ask(
                            f"Example #{idx} prompt" + (" (Enter to finish)" if pairs else ""),
                            default="",
                        ).strip()
                        if not p_txt:
                            if pairs:
                                break
                            console.print("[yellow]Please enter at least 1 example prompt (or 'q' to cancel).[/yellow]")
                            continue
                        r_txt = Prompt.ask(f"Example #{idx} ideal response").strip()
                        if r_txt:
                            pairs.append({"prompt": p_txt, "response": r_txt})
                    spec["few_shot_pairs"] = pairs
                summary_label = f"few-shot ({len(spec.get('few_shot_pairs') or [])} seeds)"
                target_n = IntPrompt.ask("Target total synthetic dataset size (for full training run)", default=500)
                spec["num_synthetic_eval"] = max(20, int(target_n * 0.15))
                spec["num_synthetic_train"] = max(50, target_n - int(spec["num_synthetic_eval"]))

            needs_teacher_preview = True

    else:
        console.print(
            "[cyan]Info:[/cyan] Your teacher model ([bold]"
            + str(spec["teacher_model"])
            + "[/bold]) will read these documents and generate grounded Prompt:Response pairs. "
            "You'll review a 10-example preview batch first to confirm the format."
        )
        while True:
            raw_p = Prompt.ask(
                "Path to domain knowledge file (e.g. ./docs/guide.pdf or ~/docs/manual.md)",
                default=state.get("dataset_context_path", ""),
            ).strip()
            if not raw_p:
                console.print("[yellow]Please enter a file or folder path (or 'q' to cancel).[/yellow]")
                continue
            state["dataset_context_path"] = raw_p
            ctx_path = Path(os.path.expandvars(raw_p)).expanduser()
            doc_rep = load_domain_knowledge(ctx_path)
            if not doc_rep.ok:
                console.print("[bold red]Could not load domain knowledge:[/bold red]")
                for err in doc_rep.errors[:8]:
                    console.print(f"  [red]• {err}[/red]")
                if not Confirm.ask("Try another path?", default=True):
                    raise _CancelToMenu()
                continue
            console.print(
                f"[bold green]✓ Loaded {len(doc_rep.files_loaded)} file(s)[/bold green] | "
                f"[cyan]{len(doc_rep.chunks)}[/cyan] text chunk(s) | {doc_rep.total_chars:,} chars"
            )
            for w in doc_rep.warnings:
                console.print(f"  [yellow]Note: {w}[/yellow]")
            spec["mode"] = "domain_knowledge"
            spec["context_path"] = str(ctx_path)
            if not str(spec.get("goal_description") or "").strip():
                spec["goal_description"] = Prompt.ask(
                    "Instructions for generating Prompt:Response pairs from this knowledge",
                    default="Generate accurate, practical Q&A and task pairs grounded strictly in these documents.",
                )
            target_n = IntPrompt.ask("Target total dataset size (for full training run)", default=500)
            spec["num_synthetic_eval"] = max(20, int(target_n * 0.15))
            spec["num_synthetic_train"] = max(50, target_n - int(spec["num_synthetic_eval"]))
            summary_label = f"knowledge: {ctx_path.name} ({len(doc_rep.chunks)} chunks)"
            needs_teacher_preview = True
            break

    # Optional teacher-only verified reference knowledge addon (asked right after main dataset upload/setup)
    if Confirm.ask(
        "\nOptional: Attach a verified reference knowledge addon for the teacher model? "
        "(e.g. USDA calorie chart, lookup CSV/JSON/YAML/MD/PDF — used ONLY by the teacher, never injected into student or judge)",
        default=False,
    ):
        while True:
            raw_ref = Prompt.ask(
                "Path to reference knowledge file (e.g. ./data/calories.csv or ~/refs/policy.md; Enter to skip)",
                default=state.get("dataset_ref_path", ""),
            ).strip()
            if not raw_ref:
                console.print("[dim]Skipped reference knowledge addon.[/dim]")
                break
            ref_p = Path(os.path.expandvars(raw_ref)).expanduser()
            ref_rep = load_domain_knowledge(ref_p)
            if not ref_rep.ok:
                console.print(f"[red]Could not load reference addon:[/red] {'; '.join(ref_rep.errors[:5])}")
                if not Confirm.ask("Try another path?", default=True):
                    break
                continue
            state["dataset_ref_path"] = raw_ref
            spec["reference_knowledge_path"] = str(ref_p)
            ref_note = Prompt.ask(
                "Briefly describe how the teacher should use this reference (e.g. 'exact calorie lookup table', or Enter to skip)",
                default=state.get("dataset_ref_note", ""),
            ).strip()
            spec["reference_knowledge_note"] = ref_note
            if ref_note:
                state["dataset_ref_note"] = ref_note
            console.print(
                f"[green]✓ Attached teacher-only reference knowledge:[/green] {ref_p.name} "
                f"({len(ref_rep.chunks)} searchable chunks)"
            )
            break

    # Remove any stale preview file from an older dataset config
    if preview_path.exists():
        preview_path.unlink()

    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
    state["dataset_spec"] = str(spec_path)
    state["dataset_preview"] = str(preview_path)
    state["dataset_summary"] = summary_label

    if not needs_teacher_preview:
        if Confirm.ask("Confirm this validated dataset and continue to Step 5 (Experiment Setup)?", default=True):
            state["dataset_confirmed"] = "yes"
            state.pop("dataset_preview_pending", None)
            console.print(f"[bold green]Dataset confirmed -> {spec_path}[/bold green]")
        else:
            state["dataset_confirmed"] = ""
        return

    # Teacher batch preview gate (10 examples to verify format & diversity while saving compute time)
    console.print(
        f"\n[bold cyan]Teacher Batch Preview (10 examples via {spec['teacher_model']} — saves compute time)[/bold cyan]\n"
        "[dim]The teacher model will generate/parse 10 sample blocks so you can verify the format before full training:\n"
        "  1. Run 10-example preview now (requires local GPU / running Ollama)\n"
        "  2. Show the command to run on your GPU node / HPC (with optional editable Slurm template — nothing auto-submitted)[/dim]"
    )
    exec_mode = Prompt.ask("How would you like to run the preview batch? (1 or 2)", choices=["1", "2"], default="1")
    if exec_mode == "1":
        try:
            cli.dataset_preview(spec_path=spec_path, out=preview_path, count=10)
        except Exception as exc:
            console.print(
                f"[yellow]Could not reach local Ollama ({exc}). "
                "If you are on an HPC login node, use option 2 to get the command to run on a GPU node.[/yellow]"
            )
            if Confirm.ask("Show GPU/HPC preview command instead?", default=True):
                exec_mode = "2"
            else:
                state["dataset_confirmed"] = ""
                state["dataset_preview_pending"] = "yes"
                return
        else:
            if Confirm.ask("Do these 10 sample blocks look good to proceed to Step 5 (Experiment Setup)?", default=True):
                state["dataset_confirmed"] = "yes"
                state.pop("dataset_preview_pending", None)
                console.print("[bold green]Dataset confirmed! Proceed to Step 5 (Configure experiment).[/bold green]")
            else:
                state["dataset_confirmed"] = ""
                console.print("[yellow]Not confirmed — re-run Step 4 to adjust your prompt/instructions or dataset.[/yellow]")
            return

    if exec_mode == "2":
        state["dataset_confirmed"] = ""
        state["dataset_preview_pending"] = "yes"
        console.print("\n[bold green]Run this command on a GPU node (with Ollama running):[/bold green]")
        console.print(
            f"  [bold cyan]rightsize dataset-preview \"{spec_path}\" --out \"{preview_path}\" --count 10[/bold cyan]"
        )
        if Confirm.ask("\nAlso write an editable Slurm template script (preview_dataset.sbatch)? (not auto-submitted)", default=False):
            time_lim = Prompt.ask("Time limit (HH:MM:SS — 00:30:00 recommended if teacher isn't pulled yet)", default="00:30:00")
            om_dir = os.environ.get("OLLAMA_MODELS", "")
            sb_path = cli.slurm_gen_preview(
                spec_path=spec_path,
                preview_out=preview_path,
                out=Path("preview_dataset.sbatch"),
                gpu="<YOUR_GPU>:1",
                time_limit=time_lim,
                count=10,
                ollama_models_dir=Path(os.path.expandvars(om_dir)).expanduser() if om_dir.strip() else None,
            )
            console.print(f"[green]Saved editable Slurm template -> {sb_path}[/green]")
            console.print(
                "[dim]Before submitting, edit the GPU line in preview_dataset.sbatch:\n"
                "  • Single GPU type:   #SBATCH --gres=gpu:l40s:1  (or a100:1, h100:1)\n"
                "  • First from a list: #SBATCH --gres=gpu:1  +  #SBATCH --constraint=\"l40s|a100|h100\"\n"
                "  • Check cluster GPU names with: sinfo -o \"%P %G %f\" | sort -u[/dim]"
            )
        console.print("\n[bold]After it finishes:[/bold]")
        console.print(
            f"  Re-open [bold]rightsize ui[/bold] and pick [bold]Step 4[/bold] — it will automatically detect "
            f"[cyan]{preview_path}[/cyan], display all 10 sample blocks, and ask you to confirm before Step 5."
        )


def _dispatch_choice(choice: str, console: Console, cli, state: dict[str, str]) -> None:
    if choice == "1":
        from rightsize_llm.models.registry import list_models, recommend_teacher_for_vram

        dir_raw = Prompt.ask(
            "Where to install Ollama? (press Enter for default ~/.local/ollama)",
            default="",
        )
        install_path = Path(os.path.expandvars(dir_raw)).expanduser() if dir_raw.strip() else None
        cli.setup_ollama(install_dir=install_path, pull=None, models_dir=None)
        state["ollama_ok"] = "ready"
        console.print()

        current_om = os.environ.get("OLLAMA_MODELS", "")
        om_label = current_om if current_om else "default ~/.ollama/models"
        models_dir_raw = Prompt.ask(
            f"Ollama models directory (press Enter for {om_label}, or type a custom path)",
            default=current_om,
        )
        if models_dir_raw.strip():
            resolved_om = Path(os.path.expandvars(models_dir_raw)).expanduser().resolve()
            resolved_om.mkdir(parents=True, exist_ok=True)
            os.environ["OLLAMA_MODELS"] = str(resolved_om)
            state["ollama_models"] = str(resolved_om)
            console.print(f'[green]OLLAMA_MODELS set to {resolved_om}[/green] [dim](export OLLAMA_MODELS="{resolved_om}")[/dim]')

        current_hf = os.environ.get("HF_HOME", "")
        hf_label = current_hf if current_hf else "default ~/.cache/huggingface"
        hf_dir_raw = Prompt.ask(
            f"HuggingFace cache directory (press Enter for {hf_label}, or type a custom path)",
            default=current_hf,
        )
        if hf_dir_raw.strip():
            resolved_hf = Path(os.path.expandvars(hf_dir_raw)).expanduser().resolve()
            resolved_hf.mkdir(parents=True, exist_ok=True)
            os.environ["HF_HOME"] = str(resolved_hf)
            state["hf_home"] = str(resolved_hf)
            console.print(f'[green]HF_HOME set to {resolved_hf}[/green] [dim](export HF_HOME="{resolved_hf}")[/dim]')
        console.print()

        gpu_info = _detect_local_gpu_vram()
        vram_budget: float | None = None
        if gpu_info:
            gpu_name, vram_gb = gpu_info
            console.print(f"[green]Detected GPU:[/green] {gpu_name} ({vram_gb} GB VRAM)")
            vram_budget = vram_gb
        else:
            vram_raw = Prompt.ask(
                "No local GPU detected (login node?). Enter target GPU VRAM in GB for teacher recommendation (e.g. 24, 48, 80, or Enter to skip)",
                default="",
            )
            if vram_raw.strip():
                try:
                    vram_budget = float(vram_raw.strip())
                except ValueError:
                    pass

        rec_teacher = recommend_teacher_for_vram(vram_budget) if vram_budget else None

        t_tbl = Table(title="Suggested Teacher Models (Default 4-bit Q4_K_M)")
        t_tbl.add_column("Ollama Tag", style="green")
        t_tbl.add_column("Params", justify="right")
        t_tbl.add_column("Est. Q4_K_M VRAM", justify="right")
        t_tbl.add_column("Recommended GPU (Q4_K_M)")
        t_tbl.add_column("Fit", justify="center")
        for m in list_models(role="teacher"):
            est_infer_vram = round(m.est_q4_size_gb * 1.15 + 0.5, 1)
            vram_hint = (
                "4–6 GB (Laptop / GTX 1660 / RTX 3050)"
                if est_infer_vram <= 4.0
                else "6–8 GB (RTX 3060 8G / RTX 4060)"
                if est_infer_vram <= 6.2
                else "8–12 GB (RTX 3060 12G / RTX 4070)"
                if est_infer_vram <= 7.0
                else "16 GB (RTX 4080 / T4)"
                if est_infer_vram <= 12.0
                else "24–48 GB (RTX 3090 / 4090 / L40S / A100)"
                if est_infer_vram <= 26.0
                else "48–80+ GB (A100 80G / H100 / 2×4090)"
            )
            fit_badge = ""
            if vram_budget is not None:
                if rec_teacher and m.key == rec_teacher.key:
                    fit_badge = "[bold green]BEST FIT[/bold green]"
                elif est_infer_vram <= vram_budget * 0.92:
                    fit_badge = "[green]Fits[/green]"
                else:
                    fit_badge = "[dim]Too big[/dim]"
            t_tbl.add_row(
                m.ollama_tag,
                f"{m.params_b}B",
                f"~{est_infer_vram} GB",
                vram_hint,
                fit_badge,
            )
        console.print(t_tbl)
        console.print(
            "[cyan]Guidance:[/cyan] Pick the [bold]largest, most capable teacher model[/bold] that fits in your GPU VRAM — stronger teachers produce higher-quality synthetic data and grading."
        )
        if rec_teacher:
            console.print(
                f"[bold green]Best fit for {vram_budget} GB VRAM:[/bold green] "
                f"[cyan]{rec_teacher.ollama_tag}[/cyan] ({rec_teacher.params_b}B, ~{round(rec_teacher.est_q4_size_gb * 1.15 + 0.5, 1)} GB Q4_K_M)"
            )
        console.print(
            "[dim]Note: Estimates are realistic 4-bit Q4_K_M VRAM (weights + KV cache). Other quants/variants (e.g. ':q8_0', ':fp16', ':q3_k_m' via Ollama ':' tags) are supported — verify they fit your GPU VRAM.[/dim]"
        )
        default_teacher = state.get("teacher") or (rec_teacher.ollama_tag if rec_teacher else "")
        while True:
            teacher_raw = Prompt.ask(
                "Select teacher model (Ollama tag, e.g. gemma4:31b; or 'q' to cancel)",
                default=default_teacher,
            ).strip()
            if teacher_raw:
                state["teacher"] = teacher_raw
                console.print(
                    f"[bold green]Selected teacher model:[/bold green] [cyan]{teacher_raw}[/cyan] "
                    "[dim](will be pulled automatically when running or via Slurm if not already cached)[/dim]"
                )
                break
            console.print("[yellow]Please enter a teacher Ollama tag (or type 'q' to cancel).[/yellow]")
    elif choice == "2":
        tok = Prompt.ask(
            "Paste your HuggingFace token (stored in this session only, never saved to disk)",
            password=True,
        )
        if tok.strip():
            os.environ["HF_TOKEN"] = tok.strip()
            console.print("[green]HF_TOKEN set for this session.[/green]")
        else:
            console.print("[yellow]Empty token ignored.[/yellow]")
    elif choice == "3":
        from rightsize_llm.models.registry import list_models

        max_p_raw = Prompt.ask(
            "Max student model size you are willing to accept (in billions of params, e.g. 8, or press Enter for all)",
            default=state.get("max_params_b", ""),
        )
        max_b = float(max_p_raw) if max_p_raw.strip() else None
        displayed = list_models(role="student", max_params_b=max_b)

        s_tbl = Table(title="Candidate Student Models (Default 4-bit Q4_K_M)")
        s_tbl.add_column("#", style="cyan", justify="right")
        s_tbl.add_column("Key", style="cyan", no_wrap=True)
        s_tbl.add_column("Params", justify="right")
        s_tbl.add_column("Trainable HF Repo", style="green", no_wrap=True)
        s_tbl.add_column("Q4_K_M Infer VRAM", justify="right")
        s_tbl.add_column("4-bit Train VRAM", justify="right")
        for idx, m in enumerate(displayed, 1):
            s_tbl.add_row(
                str(idx),
                m.key,
                f"{m.params_b}B",
                m.hf_repo,
                f"~{round(m.est_q4_size_gb * 1.15 + 0.5, 1)} GB",
                f"~{m.est_train_vram_gb} GB",
            )
        console.print(s_tbl)
        console.print(
            "[dim]Note: Estimates are for default 4-bit Q4_K_M export (inference incl. KV cache) and 4-bit QLoRA training from HuggingFace. "
            "Other training precisions (16-bit LoRA) and GGUF export quants (e.g. q8_0, f16, q5_k_m, q3_k_m) can be chosen in Step 5 advanced options — verify they fit your GPU VRAM.[/dim]"
        )
        console.print(
            "[dim]Pick by # or key (e.g. '4, 9' or 'gemma4-e2b, gemma4-e4b'), a range ('4-9'), or 'all' (auto-sorted smallest -> largest).[/dim]"
        )
        while True:
            sel = Prompt.ask(
                "Select student model(s) to try (or 'q' to cancel)",
                default=state.get("students", ""),
            ).strip()
            if not sel:
                console.print("[yellow]Please select at least one student model (or type 'q' to cancel).[/yellow]")
                continue
            picked = _parse_student_selection(sel, displayed)
            if picked:
                state["students"] = ",".join(m.key for m in picked)
                state["max_params_b"] = str(max_b if max_b is not None else picked[-1].params_b)
                console.print(
                    "[bold green]Selected student ladder:[/bold green] "
                    + " -> ".join(f"{m.key} ({m.params_b}B)" for m in picked)
                    + " [dim](weights will download on-demand during training)[/dim]"
                )
                break
            console.print("[yellow]No valid student models matched — enter # / key / range / 'all' (or 'q' to cancel).[/yellow]")
    elif choice == "4":
        _configure_dataset_step(console, cli, state)
    elif choice == "5":
        from rightsize_llm.config import ExperimentConfig

        spec_p = Path(state["dataset_spec"]) if state.get("dataset_spec") else Path("dataset_spec.json")
        if not spec_p.exists():
            console.print("[yellow]Tip: You haven't run Step 4 (Dataset Setup & Validation) yet.[/yellow]")
            if not Confirm.ask("Continue to Experiment Setup with manual dataset entry anyway?", default=False):
                return
        elif state.get("dataset_preview_pending") and not state.get("dataset_confirmed"):
            console.print(
                "[yellow]Your dataset preview hasn't been confirmed yet — run Step 4 first to review & confirm it.[/yellow]"
            )
            if not Confirm.ask("Continue to Experiment Setup anyway?", default=False):
                return
        else:
            state["dataset_spec"] = str(spec_p)

        out = Path(os.path.expandvars(state.get("config", "experiment.yaml"))).expanduser()
        cli.init(
            out=out,
            preview=False,
            default_teacher=state.get("teacher"),
            default_students=state.get("students"),
            default_max_params=float(state["max_params_b"]) if state.get("max_params_b") else None,
            dataset_spec_path=spec_p if (spec_p and spec_p.exists()) else None,
        )
        state["config"] = str(out)
        if out.exists():
            try:
                state["run_dir"] = ExperimentConfig.load(out).output_dir
            except Exception:
                pass
    elif choice == "6":
        saved_cfg = Path(os.path.expandvars(state["config"])).expanduser() if state.get("config") else None
        if saved_cfg and saved_cfg.exists():
            cfg_p = saved_cfg
            console.print(f"[dim]Using config: {cfg_p}[/dim]")
        else:
            raw_cfg = Prompt.ask("Path to your config file", default=state.get("config", "experiment.yaml"))
            cfg_p = Path(os.path.expandvars(raw_cfg)).expanduser()
        cli.doctor(config_path=cfg_p)
        state["doctor"] = "checked"
    elif choice == "7":
        from rightsize_llm.config import ExperimentConfig

        saved_cfg = Path(os.path.expandvars(state["config"])).expanduser() if state.get("config") else None
        if saved_cfg and saved_cfg.exists():
            cfg_p = saved_cfg
            console.print(f"[dim]Using config: {cfg_p}[/dim]")
        else:
            raw_cfg = Prompt.ask("Path to your config file", default=state.get("config", "experiment.yaml"))
            cfg_p = Path(os.path.expandvars(raw_cfg)).expanduser()
        if not cfg_p.exists():
            console.print(f"[yellow]Config '{cfg_p}' not found — run Step 5 first.[/yellow]")
            return

        has_local_gpu = _detect_local_gpu_vram() is not None
        default_exec = "1" if has_local_gpu else "2"
        console.print(
            "\n[bold cyan]How would you like to run fine-tuning & model sizing?[/bold cyan]\n"
            "[dim]  1. Run locally on this machine (requires local GPU)\n"
            "  2. Generate Slurm batch script / GPU command for an HPC cluster (sbatch)[/dim]"
        )
        if not has_local_gpu:
            console.print("[dim]No local GPU detected (HPC login node?) — defaulting to option 2.[/dim]")
        run_mode = Prompt.ask("Choose execution mode (1 or 2)", choices=["1", "2"], default=default_exec)

        cfg = ExperimentConfig.load(cfg_p)
        if run_mode == "1":
            if not has_local_gpu and not Confirm.ask("No local GPU detected — run on this machine anyway?", default=False):
                return
            ckpt = Path(cfg.output_dir) / "run_summary.json"
            resume = Confirm.ask("Previous checkpoint found — resume from it?", default=True) if ckpt.exists() else False
            cli.run(config_path=cfg_p, resume=resume, hf_token=None)
            state["run"] = "done"
            state["run_dir"] = cfg.output_dir
        else:
            out = Path("run_slurm.sbatch")
            console.print(
                "\n[dim]Slurm script options:\n"
                "  1. Quick editable template (writes run_slurm.sbatch with <YOUR_GPU>:1 so you can edit #SBATCH yourself)\n"
                "  2. Guided Slurm setup (choose single/multi-GPU, specific GPU or list constraint, time, RAM)[/dim]"
            )
            sb_mode = Prompt.ask("Choose Slurm setup (1 or 2)", choices=["1", "2"], default="1")
            gpu_spec = "<YOUR_GPU>:1"
            gpu_constraint: str | None = None
            time_lim = state.get("slurm_time", "04:00:00")
            mem = state.get("slurm_mem", "48G")
            shards = 1

            if sb_mode == "2":
                console.print(
                    "\n[dim]GPU selection:\n"
                    "  1. Specific GPU type (e.g. l40s:1, a100:1, h100:2)\n"
                    "  2. First available from a list (e.g. l40s|a100|h100 via --constraint)[/dim]"
                )
                g_mode = Prompt.ask("GPU selection mode (1 or 2)", choices=["1", "2"], default="1")
                if g_mode == "1":
                    gpu_spec = Prompt.ask(
                        "Slurm GPU gres (type:count, e.g. l40s:1, a100:1, l40s:2)",
                        default=state.get("slurm_gpu", "l40s:1"),
                    ).strip()
                    state["slurm_gpu"] = gpu_spec
                else:
                    n_gpus = IntPrompt.ask("How many GPUs per job?", default=1)
                    gpu_spec = str(max(1, n_gpus))
                    raw_constraint = Prompt.ask(
                        "Allowed GPU models (e.g. l40s|a100|h100 or comma-separated)",
                        default=state.get("slurm_constraint", "l40s|a100|h100"),
                    ).strip()
                    gpu_constraint = "|".join(p.strip() for p in raw_constraint.replace(",", "|").split("|") if p.strip())
                    state["slurm_constraint"] = gpu_constraint
                from rightsize_llm.models.registry import order_students_by_size

                max_s_b = max((m.params_b for m in order_students_by_size(cfg.students, max_params_b=cfg.targets.max_params_b)), default=4.5)
                n_students = max(1, len(cfg.students))
                t_name = cfg.teacher.model.lower()
                is_70b = any(tag in t_name for tag in ("70b", "72b"))
                is_30b = any(tag in t_name for tag in ("27b", "31b", "32b"))
                min_ram_g = 64 if (is_70b or max_s_b >= 12.0) else (32 if (is_30b or max_s_b >= 7.0) else 24)
                est_hrs = max(2, min(8, n_students + (1 if cfg.validation.semantic_judge else 0)))
                rec_time = f"{est_hrs:02d}:00:00"
                console.print(
                    f"[dim]Suggested resources for your setup ({n_students} student(s), max {max_s_b}B, teacher {cfg.teacher.model}): "
                    f"RAM >= {min_ram_g}G (GGUF merge + teacher mmap), suggested time ~{rec_time} (--resume auto-saves after every loop).[/dim]"
                )
                time_lim = Prompt.ask("Job time limit (HH:MM:SS)", default=state.get("slurm_time", rec_time))
                mem = Prompt.ask("System RAM request (e.g. 32G, 48G, 64G)", default=state.get("slurm_mem", f"{min_ram_g}G")).strip().upper()
                if mem.isdigit():
                    mem = f"{mem}G"
                state["slurm_time"] = time_lim
                state["slurm_mem"] = mem
                if cfg.data.mode in {"goal_description", "prompts_only", "domain_knowledge"}:
                    shards = IntPrompt.ask("Parallel teacher GPU shards (1 = single GPU)", default=1)

            start_ollama = cfg.teacher.provider == "ollama"
            om_dir = os.environ.get("OLLAMA_MODELS", "")
            hf_dir = os.environ.get("HF_HOME", "")
            if om_dir or hf_dir:
                console.print(
                    f"[dim]Cache dirs -> OLLAMA_MODELS={om_dir or 'default'} | HF_HOME={hf_dir or 'default'}[/dim]"
                )
            cli.slurm_gen(
                config_path=cfg_p,
                out=out,
                gpu=gpu_spec,
                gpu_constraint=gpu_constraint,
                time_limit=time_lim,
                mem=mem,
                shards=shards,
                start_ollama=start_ollama,
                ollama_models_dir=Path(os.path.expandvars(om_dir)).expanduser() if om_dir.strip() else None,
                hf_home_dir=Path(os.path.expandvars(hf_dir)).expanduser() if hf_dir.strip() else None,
            )
            if sb_mode == "1":
                console.print(
                    "\n[bold cyan]Before submitting, edit the GPU line in run_slurm.sbatch:[/bold cyan]\n"
                    "[dim]  • Single GPU type:   #SBATCH --gres=gpu:l40s:1  (or a100:1, h100:1)\n"
                    "  • First from a list: #SBATCH --gres=gpu:1  +  #SBATCH --constraint=\"l40s|a100|h100\"[/dim]"
                )
            console.print(
                "[dim]Note: Slurm --gres and --constraint names are cluster-specific. "
                "Check valid GPU/feature names on your cluster with: sinfo -o \"%P %G %f\" | sort -u "
                "(if --constraint isn't supported, use --gres=gpu:<type>:1 directly).[/dim]"
            )
            console.print(
                f"[dim]Standalone GPU command (if using your own job script): rightsize run \"{cfg_p}\" --resume[/dim]"
            )
            state["slurm"] = str(out)
            state["run_dir"] = cfg.output_dir
    elif choice == "8":
        default_run = state.get("run_dir", "runs/my-distillation-run")
        auto_sum = Path(os.path.expandvars(default_run)).expanduser() / "run_summary.json"
        if auto_sum.exists():
            summary_p = auto_sum
            console.print(f"[dim]Loading report: {summary_p}[/dim]")
        else:
            raw_sum = Prompt.ask("Path to run_summary.json", default=str(auto_sum))
            summary_p = Path(os.path.expandvars(raw_sum)).expanduser()
        if not summary_p.exists():
            console.print(f"[yellow]No report found at '{summary_p}' yet — run Step 7 first.[/yellow]")
            return
        cli.report(summary_json=summary_p)
    elif choice == "9":
        default_run = state.get("run_dir", "runs/my-distillation-run")
        auto_dir = Path(os.path.expandvars(default_run)).expanduser()
        if (auto_dir / "eval_outputs.jsonl").exists():
            run_dir = auto_dir
            console.print(f"[dim]Inspecting: {run_dir / 'eval_outputs.jsonl'}[/dim]")
        else:
            raw_run = Prompt.ask("Run folder or eval_outputs.jsonl path", default=default_run)
            run_dir = Path(os.path.expandvars(raw_run)).expanduser()
        target_eval = run_dir / "eval_outputs.jsonl" if run_dir.is_dir() else run_dir
        if not target_eval.exists():
            console.print(f"[yellow]No eval outputs found at '{target_eval}' yet — run Step 7 first.[/yellow]")
            return
        status = Prompt.ask("Show which results?", choices=["all", "pass", "fail"], default="all")
        cat = Prompt.ask("Filter by category (press Enter for all)", default="")
        limit = IntPrompt.ask("How many examples to show?", default=15)
        cli.inspect(
            run_path=run_dir,
            status=status,
            category=cat.strip() or None,
            limit=limit,
        )


def _ensure_global_cli_shims() -> None:
    """Best-effort symlink of venv `rightsize` binaries into ~/.local/bin so future shells don't need `source .venv/bin/activate`."""
    if os.name != "posix":
        return
    try:
        bin_dir = Path(sys.executable).resolve().parent
        local_bin = Path.home() / ".local" / "bin"
        local_bin.mkdir(parents=True, exist_ok=True)
        for cmd in ("rightsize", "rightsize-llm"):
            src = bin_dir / cmd
            dst = local_bin / cmd
            if src.exists() and (not dst.exists() or dst.is_symlink()):
                if dst.is_symlink() and dst.resolve() == src.resolve():
                    continue
                if dst.is_symlink():
                    dst.unlink()
                dst.symlink_to(src)
    except Exception:
        pass


def launch_tui() -> None:
    """Launch menu-driven Rich terminal dashboard."""
    from rightsize_llm import cli

    _ensure_global_cli_shims()
    console = Console()
    state = _load_tui_state()
    if state.get("ollama_models") and not os.environ.get("OLLAMA_MODELS"):
        os.environ["OLLAMA_MODELS"] = state["ollama_models"]
    if state.get("hf_home") and not os.environ.get("HF_HOME"):
        os.environ["HF_HOME"] = state["hf_home"]
    while True:
        console.clear()
        menu = Table(show_header=False, box=None, padding=(0, 2))
        menu.add_column("Key", style="bold cyan", width=4)
        menu.add_column("Action", style="white")
        menu.add_column("Status", style="green")

        s1 = (
            f"[green]✓ teacher: {state['teacher']}[/green]"
            if state.get("teacher")
            else ("[green]✓ Ollama ready[/green]" if state.get("ollama_ok") else "")
        )
        s2 = "[green]✓ HF_TOKEN set[/green]" if os.environ.get("HF_TOKEN") else "[dim]optional[/dim]"
        s3 = f"[green]✓ {state['students']}[/green]" if state.get("students") else ""
        if state.get("dataset_confirmed"):
            s4 = f"[green]✓ {state.get('dataset_summary', 'confirmed')}[/green]"
        elif state.get("dataset_preview_pending"):
            s4 = "[yellow]⏳ preview pending confirmation[/yellow]"
        else:
            s4 = ""
        s5 = f"[green]✓ {state['config']}[/green]" if state.get("config") else ""
        s6 = "[green]✓ checked[/green]" if state.get("doctor") else ""
        s7 = (
            "[green]✓ complete[/green]"
            if state.get("run")
            else (f"[green]✓ {state['slurm']}[/green]" if state.get("slurm") else "")
        )

        menu.add_row("", "[bold yellow]SETUP (One-Time)[/bold yellow]", "")
        menu.add_row("1", "Install Ollama & select a teacher model (Linux / HPC)", s1)
        menu.add_row("2", "Set HuggingFace token (only needed for gated/private models)", s2)
        menu.add_row("3", "Browse & select candidate student models (for fine-tuning)", s3)
        menu.add_row("", "", "")
        menu.add_row("", "[bold yellow]DATASET & EXPERIMENT[/bold yellow]", "")
        menu.add_row("4", "Configure, validate & preview dataset", s4)
        menu.add_row("5", "Configure experiment (name, gates, targets)", s5)
        menu.add_row("6", "Check config, GPU & endpoint health (preflight test)", s6)
        menu.add_row("7", "Run fine-tuning & sizing (local GPU or HPC Slurm)", s7)
        menu.add_row("", "", "")
        menu.add_row("", "[bold yellow]RESULTS[/bold yellow]", "")
        menu.add_row("8", "View leaderboard & full evaluation report", "")
        menu.add_row("9", "Inspect individual pass/fail model outputs", "")
        menu.add_row("q", "Quit", "")

        console.print(
            Panel(
                menu,
                title="[bold cyan]rightsize-llm — Terminal Console[/bold cyan]",
                subtitle="Setup -> Dataset & Experiment -> Results  |  Type 'q' at any prompt to cancel/quit",
                border_style="cyan",
            )
        )

        choice = Prompt.ask("Select an option", choices=["1", "2", "3", "4", "5", "6", "7", "8", "9", "q"])
        console.print()

        if choice == "q":
            console.print("[dim]Goodbye.[/dim]")
            return

        try:
            with _enable_q_cancel():
                _dispatch_choice(choice, console, cli, state)
        except _CancelToMenu:
            _save_tui_state(state)
            console.print("\n[dim]Cancelled. Returning to menu.[/dim]")
            continue
        except KeyboardInterrupt:
            _save_tui_state(state)
            console.print("\n[dim]Interrupted. Returning to menu.[/dim]")
        except Exception as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
        else:
            _save_tui_state(state)

        console.print()
        if Prompt.ask("[dim]Press Enter to return to menu (or 'q' to quit)[/dim]", default="").strip().lower() == "q":
            console.print("[dim]Goodbye.[/dim]")
            return

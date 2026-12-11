<div align="center">

# rightsize-llm

**Grounded LLM distillation, iterative Two-Gate + DPO refinement, automated model right-sizing, and optional ONNX complexity routing.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](pyproject.toml)
[![CI](https://github.com/hrak109/rightsize-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/hrak109/rightsize-llm/actions/workflows/ci.yml)
[![CLI](https://img.shields.io/badge/CLI-rightsize-2ea44f.svg)](#quickstart-interactive-tui-or-cli)

</div>

---

Give **`rightsize-llm`** a teacher model, an optional verified reference knowledge file, a candidate student ladder (`0.5B–72B`), and your SLA constraints (`min_accuracy_pct`, `max_p95_latency_ms`, `max_params_b`). Inspired by **Dr. Alexander Wong et al.'s Generative Synthesis** framework (generator–inquisitor synthesis under operational constraints), it automatically distills, validates, refines via on-policy DPO, and discovers the **smallest student model** that clears your bar — outputting quantized GGUF weights, a reproducible leakage-audited report, and an optional `<10ms` CPU ONNX router.

### Why `rightsize-llm`?

| Capability | What It Does |
| :--- | :--- |
| **Grounded Distillation** | Attach verified domain reference files (`.csv`, `.json`, `.yaml`, `.md`, `.pdf`) injected **only into the teacher** at data-gen time — baking factual accuracy into the student with **zero runtime RAG latency**. |
| **Automated Model Right-Sizing** | Searches your candidate student ladder (`ascending` or `binary`) with pre-flight latency/VRAM pruning, early escalation, and marginal-gain stopping to find the smallest passing model. |
| **Two-Gate Verification & DPO Loop** | Combines toggleable deterministic Gate-1 checks (JSON schema, repetition, garbled text, echo, length bounds) with an optional Gate-2 semantic judge, mining real student failures into on-policy DPO rounds. |
| **Zero-Leakage Statistical Reports** | Freezes a held-out eval split audited for `0.0%` exact & fuzzy Jaccard overlap, reporting **Bootstrap 95% CIs**, **McNemar's paired `p`-values**, category breakdowns, and qualitative failure logs. |
| **Local GPU & Slurm HPC Ready** | Includes a 9-step SSH-friendly Terminal Console (`rightsize ui`), rootless Linux Ollama setup (`setup-ollama`), and single-GPU or multi-shard **Slurm** job generation (`slurm-gen`). |

---

## Table of Contents

1. [Architecture & Pipeline Flow](#architecture--pipeline-flow)
2. [Grounded Distillation (Beat the Base Teacher)](#grounded-distillation-beat-the-base-teacher)
3. [Installation & Hardware Support](#installation--hardware-support)
4. [Quickstart: Interactive TUI or CLI](#quickstart-interactive-tui-or-cli)
5. [Dataset Input Modes & Validation](#dataset-input-modes--validation)
6. [Two-Gate Verification & Custom `TaskSpec`](#two-gate-verification--custom-taskspec)
7. [Single-GPU & Multi-Shard Slurm HPC](#single-gpu--multi-shard-slurm-hpc)
8. [Optional ONNX INT8 Complexity Router](#optional-onnx-int8-complexity-router)
9. [Reports & Statistical Rigor](#reports--statistical-rigor)
10. [Warnings, Limitations & Best Practices](#warnings-limitations--best-practices)
11. [Inspiration & References](#inspiration--references)
12. [License](#license)

---

## Architecture & Pipeline Flow

```mermaid
flowchart LR
    REF["Verified Reference DB<br/>(CSV / JSON / MD / PDF)<br/>Teacher-Only Grounding"] -.->|"RAG at data-gen time"| D
    D["Dataset Setup<br/>(7 Modes + Format Check<br/>+ Optional Preview)"] --> L["Leakage Guard<br/>(Frozen Eval Split<br/>0% Exact & Fuzzy Overlap)"]
    L --> S["Student Ladder<br/>(0.5B -> 72B<br/>Ascending or Binary)"]
    S --> P["Pre-Flight Pruning<br/>(Weight Size & Latency)"]
    P -->|"Pass"| T["Loop 0: 4-bit QLoRA SFT<br/>Loop 1..N: On-Policy DPO"]
    T --> G["GGUF Export<br/>(Q4_K_M / Q8_0 / F16<br/>+ Ollama Modelfile)"]
    G --> V["Two-Gate Eval<br/>(Gate 1 Deterministic<br/>+ Opt. Gate 2 Judge)"]
    V -->|"SLA Met"| R["LEADERBOARD.md + REPORT.md<br/>+ Optional ONNX INT8 Router"]
    V -->|"Early Escalate / Plateau"| S
```

1. **Dataset Setup & Leakage Audit (Run Once):** Validates uploaded datasets or synthesizes training + frozen eval splits from prompts, few-shot examples, plain-English goals, or domain documents. Audits for `0` exact and `0` fuzzy Jaccard (`>= 0.80`) train/eval overlaps.
2. **Pre-Flight Pruning:** Checks estimated weight size and optional base inference latency before spending GPU hours on a candidate that cannot satisfy your SLA.
3. **Adaptive Sizing Loop (`ascending` or `binary`):**
   - **Loop 0 (Response-Only QLoRA SFT):** Trains a 4-bit QLoRA adapter (`train_final_turn_only: true` by default so multi-turn or poisoned prior assistant turns never leak into loss), exports quantized GGUF (`Q4_K_M`, etc.), and evaluates on the frozen eval set.
   - **Early Escalation:** If Loop 0 lands catastrophically below target (`< min_accuracy_pct - early_escalate_gap_pct`), skips DPO rounds and immediately promotes to the next larger student.
   - **Loops 1..N (On-Policy DPO Refinement):** Runs the student on training prompts, collects real Gate-1/Gate-2 failures (plus optional `extra_dpo_path` hard cases), aligns with DPO, re-exports, and re-evaluates.
   - **Stopping Criteria:** Stops immediately once accuracy, latency, and size targets are met, or advances to the next candidate when `max_loops_per_model` is reached or marginal gain stays below `min_marginal_gain_pct` for `patience` loops.
4. **Optional ONNX INT8 Router:** When `router.enabled: true`, probes the winning student, trains a calibrated `<10ms` CPU classifier predicting `P(local_pass | prompt)`, and exports `router_int8.onnx` + `calibration.json`.

---

## Grounded Distillation (Beat the Base Teacher)

A common misconception is that a distilled student can only ever match its teacher. By attaching a **verified reference knowledge file** (`data.reference_knowledge_path`) — such as a nutrition lookup table, pricing catalog, API specification, or policy handbook — `rightsize-llm` retrieves relevant facts **exclusively during teacher generation and DPO mining**:

```mermaid
flowchart LR
    Q["User Prompt"] --> T["Teacher LLM +<br/>Retrieved Reference Facts"]
    T -->|"Grounded Gold Answers"| DS["Distilled SFT / DPO Dataset"]
    DS --> ST["Compact Student (2B-8B)<br/>Zero Runtime RAG Overhead"]
    Q --> ST
```

- **Zero inference overhead:** The fine-tuned student internalizes the grounded behavior without needing a vector DB or retrieval pipeline at runtime.
- **No judge contamination:** Reference context is never leaked into the student prompt or evaluation judge.

---

## Installation & Hardware Support

### 1. Create a Python 3.10+ Environment

<details open>
<summary><b>Standard Linux / macOS / WSL2 (Python 3.10+ installed)</b></summary>

```bash
git clone https://github.com/hrak109/rightsize-llm.git
cd rightsize-llm
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```
</details>

<details>
<summary><b>HPC Cluster with Environment Modules (system python3 &lt; 3.10)</b></summary>

```bash
module load anaconda3   # or: module load python/3.10
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```
</details>

<details>
<summary><b>Rootless Setup via <code>uv</code> (no Python 3.10+, no modules, no sudo)</b></summary>

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
```
</details>

### 2. Install Package Extras

Pick **one** install command based on your workload:

```bash
pip install -e .                            # Core CLI, TUI, config, eval, reporting (no GPU required)
pip install -e ".[train]"                   # + NVIDIA QLoRA SFT/DPO & GGUF export (torch, unsloth, trl)
pip install -e ".[router]"                  # + Optional ONNX INT8 complexity router (onnxruntime, sklearn)
pip install -e ".[docs]"                    # + PDF & DOCX parsing for domain knowledge files
pip install -e ".[train,router,docs,dev]"   # Full install (training + router + docs + pytest)
```

*(Optional — run `rightsize ui` from any future shell without re-running `source .venv/bin/activate`:)*
```bash
mkdir -p ~/.local/bin
ln -sf "$(pwd)/.venv/bin/rightsize" ~/.local/bin/rightsize
ln -sf "$(pwd)/.venv/bin/rightsize-llm" ~/.local/bin/rightsize-llm
grep -q '.local/bin' ~/.bashrc || echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
export PATH="$HOME/.local/bin:$PATH"
```
*(Launching `rightsize ui` once also creates these `~/.local/bin` symlinks automatically on Linux/macOS.)*

### 3. Platform & GPU Tier Matrix

| Platform & Arch | Core CLI / TUI / Eval / Router | `setup-ollama` | QLoRA SFT/DPO + GGUF Export |
| :--- | :---: | :---: | :---: |
| **Linux `amd64` (x86_64) + NVIDIA GPU** | Full | Rootless (`amd64`) | Full (Unsloth + CUDA) |
| **Linux `arm64` (aarch64)** | Full | Rootless (`arm64`) | Requires CUDA ARM64 PyTorch wheels |
| **macOS (Apple Silicon / Intel)** | Full | `brew install ollama` or [ollama.com](https://ollama.com/download) | Use remote Linux/Slurm GPU (`slurm-gen`) |
| **Windows (`amd64`)** | Full | [ollama.com](https://ollama.com/download) | Use **WSL2 (Ubuntu)** + NVIDIA CUDA |

| GPU Tier | Example Hardware | Recommended Workflow |
| :--- | :--- | :--- |
| **Consumer Single GPU (8–16 GB)** | RTX 3060 / 4060 Ti / 4070 | Cloud API teacher or local 7B–14B teacher; right-size students **0.5B–4B** (`rightsize run`). |
| **Workstation / Cloud GPU (24–48 GB)** | RTX 3090 / 4090 / L40S / A100 | Local 27B–32B Ollama/vLLM teacher; right-size students **0.5B–14B** (`rightsize run`). |
| **Multi-GPU / Slurm HPC Cluster** | 2–8× L40S / A100 / H100 | Parallel teacher synthesis (`rightsize slurm-gen --shards 4`) → auto-merge → sizing loop. |

> [!NOTE]
> **Ollama vs. HuggingFace:** Teacher inference supports **Ollama, vLLM, or any OpenAI-compatible API**. Student **fine-tuning** requires HuggingFace base weights (LoRA backprop cannot run on quantized GGUF blobs). `rightsize-llm` automatically maps Ollama tags (e.g. `gemma4:e2b`, `llama3.2:3b`) to their trainable HuggingFace repos via `models/registry.py`, fine-tunes them, and exports quantized GGUF + Ollama `Modelfile`s.

---

## Quickstart: Interactive TUI or CLI

### Option A: Interactive Terminal Console (Recommended for SSH & HPC)

```bash
rightsize ui
```

```text
╭──────────────────── rightsize-llm — Terminal Console ─────────────────────╮
│   SETUP (One-Time)                                                        │
│   1   Install Ollama & select a teacher model (Linux / HPC)   ✓ gemma4:31b│
│   2   Set HuggingFace token (gated/private models)            optional    │
│   3   Browse & select candidate student models                ✓ 3 models  │
│                                                                           │
│   DATASET & EXPERIMENT                                                    │
│   4   Configure, validate & preview dataset                   ✓ validated │
│   5   Configure experiment (name, gates, targets)             ✓ ready     │
│   6   Check config, GPU & endpoint health (preflight test)    ✓ checked   │
│   7   Run fine-tuning & sizing (local GPU or HPC Slurm)                   │
│                                                                           │
│   RESULTS                                                                 │
│   8   View leaderboard & full evaluation report                           │
│   9   Inspect individual pass/fail model outputs                          │
│   q   Quit                                                                │
╰───────────────────────────────────────────────────────────────────────────╯
```

- **Persistent state:** Remembers your teacher, students, dataset, config, and cache dirs across restarts (`~/.config/rightsize-llm/tui_state.json`).
- **Smart VRAM guidance:** Auto-detects local GPU VRAM via `nvidia-smi`, badges the **`BEST FIT`** teacher model, and displays realistic **4-bit `Q4_K_M`** inference & training VRAM estimates.
- **Zero boilerplate:** Steps 5–9 automatically reuse your Step 1–4 choices; non-default providers (`vLLM`, OpenAI API, custom `TaskSpec` plugins, 16-bit LoRA, extra GGUF quants, ONNX router) live behind a single opt-in advanced prompt.

### Option B: Direct CLI Commands

```bash
# 1. (Optional, Linux/HPC) Rootless Ollama install + teacher pull
rightsize setup-ollama --pull gemma4:31b

# 2. Browse curated teacher & student models (0.5B–72B)
rightsize models --role student --max-params 8

# 3. Create config interactively & run preflight checks
rightsize init --out experiment.yaml
rightsize doctor experiment.yaml

# 4. (Optional) Preview teacher-generated examples from Step 4's dataset_spec.json
rightsize dataset-preview dataset_spec.json --count 10

# 5. Run (or resume) the adaptive sizing pipeline
rightsize run experiment.yaml
rightsize run experiment.yaml --resume

# 6. Inspect qualitative pass/fail outputs & re-render reports
rightsize inspect runs/<name> --status fail --limit 20
rightsize report runs/<name>/run_summary.json
```

> [!TIP]
> You can also pass any unlisted HuggingFace repo (`hf/org/model-name`) or Ollama tag (`ollama/model:tag`) directly in your config.

---

## Dataset Input Modes & Validation

Step 4 (`rightsize ui`) and `data.mode` in `experiment.yaml` support **7 workflows**, all with upfront deterministic format validation, small-dataset warnings (with optional `augment_with_teacher: true`), and optional teacher preview:

| Mode | Best For | Input Format |
| :--- | :--- | :--- |
| **`prompt_answer_pairs`** | Existing single-turn QA / extraction pairs | `.jsonl`, `.json`, or `.csv` (`prompt`, `answer`, optional `category`) |
| **`direct_dataset`** | Multi-turn conversations or per-sample system prompts | OpenAI chat `.jsonl` (`{"messages": [...]}`) — auto-detected |
| **`prompts_only`** | You have real user prompts; let the teacher write gold answers | `.jsonl`, `.json`, or `.csv` (`prompt`, optional `category`) |
| **`goal_description`** | Zero data yet — describe your task in plain English | Plain-English `goal_description` string |
| **`few_shot_examples`** | Zero dataset, but you have 2–5 ideal example pairs | Inline `few_shot_pairs` list expanded by teacher |
| **`domain_knowledge`** | Turn docs, manuals, or tables into fine-tuning QA pairs | `.txt`, `.md`, `.json`, `.csv`, `.pdf`, `.docx`, or a folder (`context_path`) |
| **`teacher_parsed_file`** | Messy/unstructured text file parsed into training pairs | Raw file parsed & structured by the teacher (`train_path`) |

#### Example: Grounded Distillation with Reference Knowledge Addon

```yaml
data:
  mode: prompts_only
  train_path: data/user_prompts.jsonl
  reference_knowledge_path: data/verified_lookup.json   # Injected ONLY into teacher
  reference_knowledge_note: "Anchor numeric estimates to the verified lookup table."
  eval_split_ratio: 0.15
```

---

## Two-Gate Verification & Custom `TaskSpec`

### Gate 1 (Deterministic) & Gate 2 (Semantic Judge) — Zero Code Required

All Gate-1 sanity checks are enabled by default and individually toggleable in `experiment.yaml` (or via Step 5 in `rightsize ui`):

| Check | Config Key | Default | Purpose |
| :--- | :--- | :---: | :--- |
| **Repetition Guard** | `check_repetition` | `true` | Catches degenerate token/phrase loops |
| **Special Token Leak** | `check_special_tokens` | `true` | Catches leaked `<|eot_id|>`, `<end_of_turn>`, etc. |
| **Garbled Output** | `check_garbled` | `true` | Catches broken UTF-8 / replacement chars / mojibake |
| **Prompt Echo** | `check_prompt_echo` | `true` | Catches models parroting the user/system prompt |
| **Balanced Fences** | `check_balanced_fences` | `true` | Ensures markdown/JSON code blocks are properly closed |
| **Auto JSON Check** | `auto_json` | `true` | Enforces valid JSON on rows whose expected answer contains JSON |
| **Length Ratio Cap** | `max_length_ratio` | `6.0` | Prevents runaway rambling vs. expected length (`null` to disable) |
| **Strict Schema / Regex** | `require_json`, `json_required_keys`, `required_patterns`, `forbidden_patterns` | `false` / `[]` | Custom structural & regex enforcement |
| **Gate 2 Semantic Judge** | `semantic_judge`, `semantic_rubric` | `false` | Optional LLM-as-a-Judge grading factual accuracy & tone |

### Custom Python `TaskSpec` Plugin (Optional)

For domain-specific math checks, SQL/code execution, or custom retrieval logic, subclass `TaskSpec` (see [examples/receipt_extractor/custom_validator.py](examples/receipt_extractor/custom_validator.py)):

```python
from rightsize_llm.task import TaskSample, TaskSpec, ValidationResult

class MyTask(TaskSpec):
    def get_reference_context(self, sample: TaskSample) -> str:
        # Optional: inject grounding facts ONLY into the teacher prompt
        return ""

    def validate_deterministic(self, reply: str, sample: TaskSample) -> ValidationResult:
        base = super().validate_deterministic(reply, sample)
        # Add custom schema, arithmetic, or unit-test verification
        return base
```

Wire it in `experiment.yaml`:
```yaml
task_plugin: path/to/my_task.py:MyTask
```

---

## Single-GPU & Multi-Shard Slurm HPC

On HPC clusters where login nodes have no GPU, `rightsize-llm` generates ready-to-submit `sbatch` scripts with isolated per-job `OLLAMA_PORT`, automatic `.venv` activation, and `OLLAMA_MODELS` / `HF_HOME` exports:

```bash
# Single-GPU Slurm job (with optional GPU type constraint):
rightsize slurm-gen experiment.yaml --gpu l40s:1 --time-limit 02:00:00

# Flexible GPU allocation using Slurm --gpu-constraint:
rightsize slurm-gen experiment.yaml --gpu 1 --gpu-constraint "l40s|a100|h100" --time-limit 04:00:00

# 4-GPU parallel teacher shard array + automatic merge & sizing job:
rightsize slurm-gen experiment.yaml --shards 4 --gpu l40s:1 --time-limit 01:00:00
```

#### Manual Multi-Machine Sharding
```bash
# Run on GPUs 0..3 in parallel:
rightsize gen-shard experiment.yaml --shard-id 0 --num-shards 4
rightsize gen-shard experiment.yaml --shard-id 1 --num-shards 4
rightsize gen-shard experiment.yaml --shard-id 2 --num-shards 4
rightsize gen-shard experiment.yaml --shard-id 3 --num-shards 4

# Merge, deduplicate, freeze eval split, and verify 0% leakage:
rightsize merge-shards experiment.yaml

# Run sizing loop (automatically reuses merged dataset):
rightsize run experiment.yaml
```

---

## Optional ONNX INT8 Complexity Router

Disabled by default (`router.enabled: false`). Enable it for hybrid **local-edge + cloud-fallback** serving:

```yaml
router:
  enabled: true
  encoder: distilbert-base-multilingual-cased
  max_length: 64
  max_probes: 600
  target_e2e_quality_pct: 98.0
  max_router_p95_ms: 15.0
```

After selecting the winning student, `rightsize` probes it, trains a binary encoder predicting `P(local_pass | prompt)`, calibrates confidence via **temperature scaling** (minimizing NLL / ECE), sweeps the optimal offload threshold, and exports:
- `runs/<name>/router/onnx/router_int8.onnx`
- `runs/<name>/router/onnx/calibration.json` (`temperature`, recommended threshold, ECE, Brier score, CPU P95 latency)
- Tokenizer assets ready for `onnxruntime` production deployment.

---

## Reports & Statistical Rigor

Every run writes reproducible artifacts under `runs/<name>/`:

| File | Contents |
| :--- | :--- |
| `LEADERBOARD.md` | Model × Quant × Loop comparison table with pass rates, **Bootstrap 95% CIs**, **McNemar's `p`-values**, P95 latency, and GGUF size. |
| `REPORT.md` | Full evaluation report: **0.0% Leakage Certificate**, per-category pass rates, Gate-1/Gate-2 error breakdown, and qualitative failure samples. |
| `run_summary.json` | Complete machine-readable provenance and checkpoint state (used by `--resume` and `rightsize report`). |
| `eval_outputs.jsonl` | Every frozen-eval prompt, model reply, and pass/fail verdict for the best checkpoint (browse with `rightsize inspect`). |
| `models/<key>/loop_<k>/gguf/` | Exported quantized GGUF weights + ready-to-import Ollama `Modelfile`. |

---

## Warnings, Limitations & Best Practices

> [!WARNING]
> Keep these practical boundaries in mind before deploying distilled small models in production:

1. **Creative Humor & Nuanced Open-Ended Writing Ceiling (0.5B–3B):** Small quantized models (`Q4_K_M`) excel at structured extraction, tool calling, classification, grounded estimation, and concise support replies, but hit a capacity ceiling on creative comedy, sarcasm, or nuanced long-form prose. Bump `max_params_b` (7B–14B+) or route creative categories to a cloud model via the ONNX router.
2. **Audit Your Semantic Judge (Gate 2):** Open-weight LLM judges (27B–32B) are strong on factual/structural checks but can be lenient on subtle tone or non-English naturalness. Spot-check 20–30 passing rows via `rightsize inspect` before shipping.
3. **Binary Search Assumption:** `search_strategy: binary` assumes accuracy scales monotonically with parameter count. When mixing different model families (e.g., Gemma, Llama, Qwen, Phi), stick with the default **`ascending`** strategy.
4. **Teacher Licensing & Distillation Terms:** Verify the license and Terms of Service of your teacher model before distilling its outputs into commercial student weights.
5. **Data Privacy & PII:** Never send unredacted PII or confidential data to external cloud teacher APIs — use a local Ollama/vLLM teacher or scrub PII beforehand.
6. **Quantization Trade-Offs:** Aggressive quantizations (`Q3_K_M`, `Q2_K`) degrade JSON adherence and arithmetic on models under 4B. **`Q4_K_M`** is the recommended default.

---

## Inspiration & References

The iterative **generator–inquisitor** refinement and constraint-driven model-sizing design in `rightsize-llm` is inspired by **Dr. Alexander Wong et al.'s Generative Synthesis** framework:

- Alexander Wong, Mohammad Javad Shafiee, Brendan Chwyl, and Francis Li, *"Fermi Nets: Generative Synthesis of Deep Neural Networks"* (2018), [arXiv:1809.05904](https://arxiv.org/abs/1809.05904).

---

## License

Licensed under the [Apache License 2.0](LICENSE).

# rightsize-llm

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

**Grounded LLM distillation, iterative Two-Gate + DPO refinement, automated model right-sizing, and optional ONNX complexity routing.**

Give `rightsize-llm` a teacher model, an ordered list of candidate student models (Ollama or HuggingFace), your dataset (or a plain-English goal description), and SLA constraints (`min_accuracy_pct`, `max_p95_latency_ms`, `max_params_b`). Inspired by **Dr. Alexander Wong et al.'s Generative Synthesis** framework (generator–inquisitor synthesis under operational constraints), it automatically finds the **smallest student model** that meets your targets through iterative QLoRA SFT + DPO refinement and outputs a reproducible, leakage-audited evaluation report.

---

## Table of Contents

1. [How It Works](#how-it-works)
2. [Installation & GPU Tier Guide](#installation--gpu-tier-guide)
3. [Step-by-Step Tutorial](#step-by-step-tutorial)
4. [4 Dataset Input Modes](#4-dataset-input-modes)
5. [Zero-Code YAML vs. Custom Python `TaskSpec`](#zero-code-yaml-vs-custom-python-taskspec)
6. [Single-GPU vs. Multi-Shard Parallel Teacher Generation](#single-gpu-vs-multi-shard-parallel-teacher-generation)
7. [Optional ONNX INT8 Complexity Router](#optional-onnx-int8-complexity-router)
8. [Understanding the Reports & Statistics](#understanding-the-reports--statistics)
9. [Warnings, Limitations & When NOT to Use Small Students](#warnings-limitations--when-not-to-use-small-students)
10. [Inspiration & References](#inspiration--references)
11. [License](#license)

---

## How It Works

```mermaid
flowchart LR
    D["Dataset / Goal<br/>(4 input modes)"] --> L["Leakage Guard<br/>(Frozen Eval Split)"]
    L --> S["Student Ladder<br/>(Smallest -> Largest)"]
    S --> P["Pre-Flight Check<br/>(Latency / Weight Size)"]
    P -->|Pass| T["Loop 0: QLoRA SFT<br/>Loop 1..N: DPO Mining"]
    T --> G["GGUF Export<br/>(Ollama / vLLM)"]
    G --> V["Two-Gate Eval<br/>(Gate 1 + Opt. Gate 2)"]
    V -->|"SLA Met"| R["LEADERBOARD.md + REPORT.md<br/>(+ Optional ONNX Router)"]
    V -->|"Plateau / Early Escalate"| S
```

1. **Dataset Prep (Run Once):** Ingests or synthesizes your dataset, freezes a held-out evaluation split, and runs exact + fuzzy Jaccard contamination auditing (`0.0%` leakage).
2. **Pre-Flight Pruning:** Checks estimated weight size and optional base inference latency before spending GPU time training a model that cannot meet your SLA.
3. **Adaptive Sizing Loop (`ascending` or `binary`):**
   - **Loop 0 (QLoRA SFT):** Trains a response-only 4-bit QLoRA adapter (with `training.train_final_turn_only: true` by default so multi-turn or poisoned prior assistant turns never leak into loss; set `false` to train on all assistant turns), exports quantized GGUF (`Q4_K_M`, etc.), and evaluates on the frozen eval set.
   - **Early Escalation:** If Loop 0 is catastrophically below target (`< min_accuracy_pct - early_escalate_gap_pct`), skips DPO loops and immediately bumps to the next larger student.
   - **Loops 1..N (DPO Refinement):** Mines real student failures (plus optional synthetic hard negatives), runs DPO alignment, re-exports, and evaluates.
   - **Stopping Criteria:** Stops immediately when SLA is met, or bumps to the next larger student when `max_loops_per_model` is reached or marginal gain stays below `min_marginal_gain_pct` for `patience` loops.
4. **Optional ONNX Router:** If `router.enabled: true`, probes the winning student, trains a lightweight CPU `<10ms` ONNX INT8 complexity router with temperature scaling, and exports `router_int8.onnx` + `calibration.json`.

---

## Installation & GPU Tier Guide

### Install
Requires **Python 3.10+**. Check `python3 --version` first, then create and activate a virtual environment:

- **Standard (Python 3.10+ already installed):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```
- **HPC cluster with environment modules (if system `python3` is < 3.10):**
```bash
module load anaconda3   # or: module load python/3.10
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```
- **No Python 3.10+, no modules, and no `sudo` (rootless via [`uv`](https://docs.astral.sh/uv/)):**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
```

Then pick **ONE** install command depending on what you need:
```bash
pip install -e .                       # Core only (CLI, TUI, config, eval, reporting — no GPU required)
pip install -e ".[train]"              # Core + NVIDIA QLoRA SFT/DPO & GGUF export (torch, unsloth, trl)
pip install -e ".[router]"             # Core + optional ONNX INT8 complexity router (onnxruntime, sklearn)
pip install -e ".[train,router,dev]"   # Full install (core + training + router + pytest)
```

### Platform & Architecture Support

| Platform & Arch | Core CLI / TUI / Eval / ONNX Router | `setup-ollama` | QLoRA SFT/DPO + GGUF Export |
| :--- | :---: | :---: | :---: |
| **Linux `amd64` (x86_64) + NVIDIA GPU** | Full | Rootless (`amd64`) | Full (Unsloth + CUDA) |
| **Linux `arm64` (aarch64)** | Full | Rootless (`arm64`) | Requires CUDA ARM64 PyTorch wheels |
| **macOS (Apple Silicon `arm64` / Intel)** | Full | Use `brew install ollama` or [ollama.com](https://ollama.com/download) | Not yet (use remote Linux/Slurm GPU via `slurm-gen`) |
| **Windows (`amd64`)** | Full | Use [ollama.com](https://ollama.com/download) | Use **WSL2 (Ubuntu)** + NVIDIA CUDA |

### Hardware & GPU Tier Recommendations

| GPU Tier | Example Hardware | Recommended Workflow |
| :--- | :--- | :--- |
| **Consumer Single GPU (8–16 GB VRAM)** | RTX 3060 / 4060 Ti / 4070 | Use a cloud API teacher (OpenAI/Gemini/OpenRouter) or smaller local teacher (7B–14B), and size students up to **0.5B–4B** (`rightsize run`). |
| **Workstation / Single Cloud GPU (24–48 GB VRAM)** | RTX 3090 / 4090 / L40S / A100 | Run a local 27B–32B Ollama/vLLM teacher + size students from **0.5B–14B** (`rightsize run`). |
| **Multi-GPU / Slurm HPC Cluster** | 2–8× L40S / A100 / H100 | Use **multi-shard parallel teacher generation** (`rightsize slurm-gen --shards 4`) to split teacher synthesis across GPUs, merge once, then run the sizing loop. |

> **Important Note on Ollama vs. HuggingFace:**
> Teacher models can run on **Ollama, vLLM, or any OpenAI-compatible API**.
> Student **training** requires HuggingFace base weights (LoRA backprop cannot run on quantized Ollama GGUF blobs). `rightsize` automatically maps Ollama tags (like `gemma4:e2b` or `llama3.2:3b`) to their trainable HuggingFace repos via `models/registry.py`, fine-tunes them, and exports quantized GGUF + Ollama `Modelfile`s for deployment.

---

## Step-by-Step Tutorial

### Option A: Interactive Terminal Console GUI (Recommended for SSH / Clusters)
```bash
rightsize ui
```
Launches a menu-driven Rich terminal dashboard over SSH where you can browse models, create configs, run preflight checks, generate Slurm cluster scripts, launch/resume runs, and inspect pass/fail outputs without memorizing flags.

### Option B: Direct CLI Commands

#### Step 1: Browse Registered Models
```bash
rightsize models
rightsize models --role student --max-params 8
```
You can also pass **any** unlisted HuggingFace repo (`hf/org/model-name`) or Ollama tag (`ollama/model:tag`) directly in your config.

#### Step 2: Create an Experiment Config & Run Preflight Doctor
```bash
rightsize init --out experiment.yaml --preview
rightsize doctor experiment.yaml
```
`doctor` validates your YAML/JSON schema, `task_plugin` import, dataset path, teacher endpoint reachability, and local PyTorch/Unsloth/ONNX packages in 2 seconds before you commit GPU time.

#### Step 3: Run (or Resume) the Adaptive Sizing Loop
```bash
rightsize run experiment.yaml
# If preempted or timed out mid-run, resume from the last completed checkpoint:
rightsize run experiment.yaml --resume
```
Optionally drop a curated JSONL of stubborn `(prompt, chosen, rejected)` edge cases into `training.extra_dpo_path` (with `extra_dpo_repeat: 3`) to reinforce every DPO loop with zero code changes.

After every candidate finishes, the engine writes:
- `runs/<name>/run_summary.json` — machine-readable provenance & full loop history
- `runs/<name>/LEADERBOARD.md` — table comparing every `(model, quant, loop)` with 95% CIs and McNemar `p`-values
- `runs/<name>/REPORT.md` — full evaluation report, leakage audit, category breakdown, error counts, and qualitative failure samples
- `runs/<name>/eval_outputs.jsonl` — all eval prompts + replies + pass/fail verdicts for the best checkpoint
- `runs/<name>/models/<model>/loop_<k>/gguf/` — exported GGUF weights + Ollama `Modelfile`

#### Step 4: Inspect Qualitative Outputs & Re-Render Reports
```bash
rightsize inspect runs/<name> --status all --category dining --limit 20
rightsize report runs/<name>/run_summary.json
```

---

## 4 Dataset Input Modes

Configure `data.mode` in `experiment.yaml`:

1. **`goal_description`** — Describe your task in plain English; the teacher synthesizes train & frozen eval sets:
   ```yaml
   data:
     mode: goal_description
     goal_description: "Extract merchant, total, currency, and ISO date from receipt text into JSON."
     num_synthetic_train: 300
     num_synthetic_eval: 80
   ```
2. **`prompts_only`** — Provide raw prompts (`.jsonl`, `.json`, or `.csv`); the teacher generates validated answers:
   ```yaml
   data:
     mode: prompts_only
     train_path: my_prompts.jsonl   # {"prompt": "...", "category": "..."}
     eval_split_ratio: 0.15
   ```
3. **`prompt_answer_pairs`** — Provide `(prompt, answer)` pairs directly (skips teacher generation):
   ```yaml
   data:
     mode: prompt_answer_pairs
     train_path: examples/receipt_extractor/sample_data.jsonl
     eval_split_ratio: 0.2
   ```
4. **`direct_dataset`** — Provide OpenAI/chat-format JSONL (`{"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}`):
   ```yaml
   data:
     mode: direct_dataset
     train_path: my_chat_train.jsonl
     eval_path: my_chat_eval.jsonl   # Optional; auto-split if omitted
   ```

---

## Zero-Code YAML vs. Custom Python `TaskSpec`

- **YAML Only (80% of tasks):** Set `system_prompt`, optional compact `student_system_prompt` (for context distillation), `validation.require_json`, `json_required_keys`, `forbidden_patterns`, `required_patterns`, and `semantic_judge`. No Python required.
- **Custom Python `TaskSpec` Plugin (advanced deterministic rules / reference DBs):**
  Subclass `TaskSpec` in a standalone file and point `task_plugin` to it (see [examples/receipt_extractor/custom_validator.py](examples/receipt_extractor/custom_validator.py)):
  ```python
  from rightsize_llm.task import TaskSample, TaskSpec, ValidationResult

  class MyTask(TaskSpec):
      def get_reference_context(self, sample: TaskSample) -> str:
          # Optional: inject grounding facts ONLY into the teacher prompt
          return ""

      def validate_deterministic(self, reply: str, sample: TaskSample) -> ValidationResult:
          base = super().validate_deterministic(reply, sample)
          # Add custom math, SQL execution, unit tests, or schema checks
          return base
  ```
  Reference it in `experiment.yaml`:
  ```yaml
  task_plugin: path/to/my_task.py:MyTask
  ```

---

## Single-GPU vs. Multi-Shard Parallel Teacher Generation

For large synthetic datasets (`goal_description` or `prompts_only`), you can split teacher generation across `N` GPUs and merge before training:

### Manual / Multi-Machine Sharding
```bash
# Run on GPU 0..3 in parallel:
rightsize gen-shard experiment.yaml --shard-id 0 --num-shards 4
rightsize gen-shard experiment.yaml --shard-id 1 --num-shards 4
rightsize gen-shard experiment.yaml --shard-id 2 --num-shards 4
rightsize gen-shard experiment.yaml --shard-id 3 --num-shards 4

# Merge, deduplicate, split frozen eval, and verify 0% leakage:
rightsize merge-shards experiment.yaml

# Run the adaptive sizing loop (automatically reuses merged sft_train.jsonl & eval_set.jsonl):
rightsize run experiment.yaml
```

### Slurm HPC Generator (Single-GPU or Multi-Shard)
```bash
# Single-GPU Slurm script:
rightsize slurm-gen experiment.yaml --gpu l40s:1 --time-limit 02:00:00

# 4-GPU parallel teacher shard array + automatic merge & sizing job:
rightsize slurm-gen experiment.yaml --shards 4 --gpu l40s:1 --time-limit 01:00:00
```

---

## Optional ONNX INT8 Complexity Router

The core model-sizing loop does **not** require a router (`router.enabled: false` by default).

If you want hybrid **local + cloud routing**, set:
```yaml
router:
  enabled: true
  encoder: distilbert-base-multilingual-cased
  max_length: 64
  max_probes: 600
  target_e2e_quality_pct: 98.0
```
After selecting the winning student, `rightsize` probes it, trains a binary encoder predicting `P(local_pass | prompt)`, calibrates probabilities via **temperature scaling** (minimizing NLL / ECE), sweeps the optimal routing threshold, and exports:
- `runs/<name>/router/onnx/router_int8.onnx`
- `runs/<name>/router/onnx/calibration.json` (temperature `T`, recommended threshold, ECE, Brier score, CPU P95 latency)
- Tokenizer files ready for `onnxruntime` production deployment.

---

## Understanding the Reports & Statistics

Every run produces verifiable metrics in `LEADERBOARD.md` and `REPORT.md`:
- **Bootstrap 95% Confidence Intervals:** Quantifies uncertainty on small/medium eval sets (2,000 resamples).
- **McNemar's Paired Test (`p`-value):** Tests whether Loop `k` genuinely improved over Loop `k-1` on the exact same frozen eval items, rather than flipping noisy samples.
- **Zero-Leakage Certificate:** Verifies `0` exact and `0` fuzzy Jaccard (`>= 0.80`) overlaps between train and frozen eval.
- **Per-Category & Failure Samples:** Exposes exact error counts and raw failing replies so you can inspect qualitative issues directly.

---

## Warnings, Limitations & When NOT to Use Small Students

Please keep these practical constraints in mind before deploying distilled edge models:

1. **Creative Humor, Nuanced Tone & Open-Ended Writing Ceiling (0.5B–3B):**
   - Small quantized models (`Q4_K_M`) excel at **structured extraction, tool calling, classification, formatting, and concise/supportive replies**, but hit a clear capacity ceiling on **creative comedy, sarcasm, or nuanced open-ended prose** (often collapsing into repetitive templates). For creative tasks, either bump `max_params_b` (7B–14B+) or route those categories to a cloud model.
2. **Audit Your Semantic Judge (Gate 2):**
   - Open-weight LLM judges (e.g., 27B–32B) are strong on factual/structural checks but can be **lenient on subtle tone or non-English naturalness**. Always spot-check 20–30 passing samples in `REPORT.md` / `router_labels.jsonl` before trusting Gate 2 blindly.
3. **Binary Search Assumption:**
   - `--strategy binary` assumes accuracy increases monotonically with parameter count. If your student list mixes different model families (e.g., Gemma, Llama, Qwen, Phi), stick with the default **`ascending`** strategy.
4. **Teacher Licensing & Distillation Terms:**
   - Check the license and Terms of Service of your chosen teacher model before using its synthetic outputs to train commercial student models (some proprietary APIs restrict distilling outputs into competing models).
5. **Data Privacy / PII:**
   - Never send unredacted PII, credentials, or confidential customer data to external cloud teacher APIs. Use a local Ollama/vLLM teacher or scrub PII beforehand.
6. **VRAM & Quantization Trade-offs:**
   - Aggressive quantizations (`Q3_K_M`, `Q2_K`) can severely degrade JSON schema adherence and arithmetic on models under 4B. **`Q4_K_M`** is the recommended default.

---

## Inspiration & References

The iterative **generator–inquisitor** refinement and constraint-driven model-sizing design in `rightsize-llm` is inspired by **Dr. Alexander Wong et al.'s Generative Synthesis** framework:

- Alexander Wong, Mohammad Javad Shafiee, Brendan Chwyl, and Francis Li, *"Fermi Nets: Generative Synthesis of Deep Neural Networks"* (2018), [arXiv:1809.05904](https://arxiv.org/abs/1809.05904).

---

## License

Licensed under the [Apache License 2.0](LICENSE).

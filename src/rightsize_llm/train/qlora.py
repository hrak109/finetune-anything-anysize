"""Unsloth / HuggingFace QLoRA SFT, DPO, and GGUF export primitives."""
from __future__ import annotations

import gc
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from rightsize_llm.config import TrainingConfig
from rightsize_llm.models.registry import ModelSpec


def _release_torch_vram(*objs: Any) -> None:
    """Explicitly release PyTorch/Unsloth CUDA allocations so Ollama can reclaim VRAM."""
    del objs
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _build_trl_config(cfg_cls: Any, kwargs: dict[str, Any]) -> Any:
    """Construct SFTConfig / DPOConfig safely across TRL & transformers versions."""
    params = inspect.signature(cfg_cls.__init__).parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    filtered = dict(kwargs)

    # transformers>=5 / trl>=0.15 removed warmup_ratio in favor of warmup_steps
    if "warmup_ratio" in filtered and "warmup_ratio" not in params and not accepts_var_kw:
        filtered.pop("warmup_ratio")
        if "warmup_steps" in params and "warmup_steps" not in filtered:
            filtered["warmup_steps"] = 10

    # Older TRL used max_seq_length instead of max_length
    if "max_length" in filtered and "max_length" not in params and "max_seq_length" in params:
        filtered["max_seq_length"] = filtered.pop("max_length")

    if not accepts_var_kw:
        filtered = {k: v for k, v in filtered.items() if k in params}
    return cfg_cls(**filtered)


def mask_to_final_response_only(
    input_ids: list[int],
    labels: list[int],
    response_token_ids: list[int],
) -> list[int]:
    """Mask all tokens before the last assistant response header to -100.

    Prevents multi-turn or poisoned prior assistant turns from contributing to SFT loss.
    """
    if not response_token_ids or len(input_ids) != len(labels):
        return list(labels)
    pat_len = len(response_token_ids)
    last_pos = -1
    for i in range(len(input_ids) - pat_len, -1, -1):
        if input_ids[i : i + pat_len] == response_token_ids:
            last_pos = i + pat_len
            break
    if last_pos < 0:
        return list(labels)
    out = list(labels)
    for i in range(last_pos):
        out[i] = -100
    return out


def load_trainable_model(model_spec: ModelSpec, train_cfg: TrainingConfig, adapter_dir: str | None = None):
    """Load a 4-bit QLoRA-ready model via Unsloth (handles both text-only and vision-capable models)."""
    if model_spec.family == "gemma4":
        os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
        os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

    if model_spec.use_vision_model:
        from unsloth import FastVisionModel as LoaderCls
    else:
        from unsloth import FastLanguageModel as LoaderCls

    target = adapter_dir or model_spec.hf_repo
    hf_token = os.environ.get(train_cfg.hf_token_env) or os.environ.get("HF_TOKEN") or None
    load_kwargs: dict[str, Any] = {
        "model_name": target,
        "load_in_4bit": train_cfg.load_in_4bit,
    }
    sig = inspect.signature(LoaderCls.from_pretrained)
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if accepts_var_kw or "max_seq_length" in sig.parameters:
        load_kwargs["max_seq_length"] = train_cfg.max_seq_length
    if model_spec.use_vision_model and (accepts_var_kw or "use_gradient_checkpointing" in sig.parameters):
        load_kwargs["use_gradient_checkpointing"] = "unsloth"
    if hf_token:
        load_kwargs["token"] = hf_token
    hf_home = os.environ.get("HF_HOME", "").strip()
    hf_hub_cache = os.environ.get("HF_HUB_CACHE", "").strip()
    if hf_hub_cache or hf_home:
        cache_dir = Path(hf_hub_cache) if hf_hub_cache else (Path(hf_home) / "hub")
        cache_dir.mkdir(parents=True, exist_ok=True)
        load_kwargs["cache_dir"] = str(cache_dir)
    model, tokenizer = LoaderCls.from_pretrained(**load_kwargs)
    return model, tokenizer, LoaderCls


def run_sft_training(
    model_spec: ModelSpec,
    train_cfg: TrainingConfig,
    sft_jsonl: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run response-only QLoRA SFT using Unsloth + TRL."""
    import unsloth  # noqa: F401  # Must be imported before trl/transformers for Unsloth patches
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth.chat_templates import train_on_responses_only

    t0 = time.perf_counter()
    model = tokenizer = trainer = None
    try:
        model, tokenizer, loader_cls = load_trainable_model(model_spec, train_cfg)
        txt_tok = getattr(tokenizer, "tokenizer", tokenizer)

        if model_spec.use_vision_model:
            peft_kwargs: dict[str, Any] = {
                "finetune_vision_layers": False,
                "finetune_language_layers": True,
                "finetune_attention_modules": True,
                "finetune_mlp_modules": True,
                "r": train_cfg.lora_r,
                "lora_alpha": train_cfg.lora_alpha,
                "lora_dropout": train_cfg.lora_dropout,
                "bias": "none",
                "use_gradient_checkpointing": "unsloth",
                "random_state": train_cfg.seed,
            }
        else:
            peft_kwargs = {
                "r": train_cfg.lora_r,
                "lora_alpha": train_cfg.lora_alpha,
                "lora_dropout": train_cfg.lora_dropout,
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                "bias": "none",
                "use_gradient_checkpointing": "unsloth",
                "random_state": train_cfg.seed,
            }
        model = loader_cls.get_peft_model(model, **peft_kwargs)

        ds = load_dataset("json", data_files=str(sft_jsonl), split="train")

        def _format_row(example: dict) -> dict:
            try:
                text = txt_tok.apply_chat_template(
                    example["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False
                )
            except TypeError:
                text = txt_tok.apply_chat_template(
                    example["messages"], tokenize=False, add_generation_prompt=False
                )
            return {"text": text}

        ds = ds.map(_format_row, remove_columns=ds.column_names)

        import torch

        use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        output_dir.mkdir(parents=True, exist_ok=True)
        tok_kw = "processing_class" if "processing_class" in inspect.signature(SFTTrainer.__init__).parameters else "tokenizer"
        trainer = SFTTrainer(
            model=model,
            train_dataset=ds,
            args=_build_trl_config(
                SFTConfig,
                {
                    "output_dir": str(output_dir),
                    "num_train_epochs": train_cfg.sft_epochs,
                    "per_device_train_batch_size": train_cfg.sft_batch_size,
                    "gradient_accumulation_steps": train_cfg.sft_grad_accum,
                    "learning_rate": train_cfg.sft_lr,
                    "lr_scheduler_type": "cosine",
                    "warmup_ratio": 0.05,
                    "bf16": use_bf16,
                    "fp16": not use_bf16,
                    "optim": "adamw_8bit",
                    "report_to": "none",
                    "logging_steps": 10,
                    "save_strategy": "epoch",
                    "seed": train_cfg.seed,
                    "dataset_text_field": "text",
                    "max_length": train_cfg.max_seq_length,
                },
            ),
            **{tok_kw: txt_tok},
        )
        trainer = train_on_responses_only(
            trainer,
            instruction_part=model_spec.instruction_part,
            response_part=model_spec.response_part,
        )
        if (
            train_cfg.train_final_turn_only
            and trainer.train_dataset is not None
            and "input_ids" in trainer.train_dataset.column_names
            and "labels" in trainer.train_dataset.column_names
        ):
            resp_ids = txt_tok.encode(model_spec.response_part, add_special_tokens=False)
            if resp_ids:
                trainer.train_dataset = trainer.train_dataset.map(
                    lambda ex: {
                        "labels": mask_to_final_response_only(ex["input_ids"], ex["labels"], resp_ids)
                    }
                )
        trainer.train()

        final_dir = output_dir / "final"
        model.save_pretrained(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        return {
            "adapter_dir": str(final_dir),
            "wall_sec": round(time.perf_counter() - t0, 2),
            "train_rows": len(ds),
        }
    finally:
        _release_torch_vram(trainer, model, tokenizer)


def run_dpo_training(
    model_spec: ModelSpec,
    train_cfg: TrainingConfig,
    dpo_jsonl: Path,
    sft_adapter_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Run DPO preference alignment anchored to the SFT LoRA adapter."""
    import unsloth  # noqa: F401  # Must be imported before trl/transformers for Unsloth patches
    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer
    from unsloth import PatchDPOTrainer

    PatchDPOTrainer()

    t0 = time.perf_counter()
    model = tokenizer = trainer = None
    try:
        model, tokenizer, _ = load_trainable_model(model_spec, train_cfg, adapter_dir=str(sft_adapter_dir))
        txt_tok = getattr(tokenizer, "tokenizer", tokenizer)
        ds = load_dataset("json", data_files=str(dpo_jsonl), split="train")
        eos = txt_tok.eos_token or ""

        def _format_dpo(example: dict) -> dict:
            p_raw = example["prompt"]
            if isinstance(p_raw, list):
                try:
                    p_str = txt_tok.apply_chat_template(
                        p_raw, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    p_str = txt_tok.apply_chat_template(p_raw, tokenize=False, add_generation_prompt=True)
            else:
                p_str = str(p_raw)
            c_raw = example["chosen"]
            r_raw = example["rejected"]
            c_str = c_raw[0]["content"] if isinstance(c_raw, list) and c_raw else str(c_raw)
            r_str = r_raw[0]["content"] if isinstance(r_raw, list) and r_raw else str(r_raw)
            return {"prompt": p_str, "chosen": c_str + eos, "rejected": r_str + eos}

        ds = ds.map(_format_dpo, remove_columns=ds.column_names)

        import torch

        use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        output_dir.mkdir(parents=True, exist_ok=True)
        tok_kw = "processing_class" if "processing_class" in inspect.signature(DPOTrainer.__init__).parameters else "tokenizer"
        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            train_dataset=ds,
            args=_build_trl_config(
                DPOConfig,
                {
                    "output_dir": str(output_dir),
                    "beta": train_cfg.dpo_beta,
                    "num_train_epochs": train_cfg.dpo_epochs,
                    "per_device_train_batch_size": train_cfg.dpo_batch_size,
                    "gradient_accumulation_steps": train_cfg.dpo_grad_accum,
                    "learning_rate": train_cfg.dpo_lr,
                    "lr_scheduler_type": "cosine",
                    "warmup_ratio": 0.1,
                    "bf16": use_bf16,
                    "fp16": not use_bf16,
                    "optim": "adamw_8bit",
                    "report_to": "none",
                    "logging_steps": 5,
                    "save_strategy": "epoch",
                    "seed": train_cfg.seed,
                    "max_length": train_cfg.max_seq_length,
                    "max_prompt_length": train_cfg.max_seq_length // 2,
                },
            ),
            **{tok_kw: txt_tok},
        )
        trainer.train()

        final_dir = output_dir / "final"
        model.save_pretrained(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        return {
            "adapter_dir": str(final_dir),
            "wall_sec": round(time.perf_counter() - t0, 2),
            "dpo_pairs": len(ds),
        }
    finally:
        _release_torch_vram(trainer, model, tokenizer)


def export_to_gguf(
    model_spec: ModelSpec,
    train_cfg: TrainingConfig,
    adapter_dir: Path,
    out_dir: Path,
    quants: list[str] | None = None,
) -> dict[str, Any]:
    """Merge LoRA adapter and export quantized GGUF + Ollama Modelfile(s)."""
    t0 = time.perf_counter()
    quant_list = [q.strip().lower() for q in (quants or train_cfg.quants) if q.strip()]
    primary_quant = quant_list[0] if quant_list else "q4_k_m"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = tokenizer = None
    exported: dict[str, str] = {}
    unsloth_modelfile_text: str | None = None
    try:
        model, tokenizer, _ = load_trainable_model(model_spec, train_cfg, adapter_dir=str(adapter_dir))
        txt_tok = getattr(tokenizer, "tokenizer", tokenizer)
        with tempfile.TemporaryDirectory(prefix="rightsize_gguf_", dir=str(out_dir.resolve())) as tmp_s:
            orig_cwd = os.getcwd()
            try:
                os.chdir(tmp_s)
                model.save_pretrained_gguf(
                    "export",
                    txt_tok,
                    quantization_method=quant_list if len(quant_list) > 1 else primary_quant,
                )
            finally:
                os.chdir(orig_cwd)
            # Recursively collect any .gguf files and Unsloth's Modelfile (which carries the chat TEMPLATE)
            for candidate_dir in (Path(tmp_s), out_dir.parent / f"{out_dir.name}_gguf"):
                if candidate_dir.exists() and candidate_dir.is_dir():
                    for gf in candidate_dir.rglob("*.gguf"):
                        dest = out_dir / gf.name
                        if not dest.exists():
                            shutil.move(str(gf), str(dest))
                    if unsloth_modelfile_text is None:
                        for mf_src in candidate_dir.rglob("Modelfile"):
                            if mf_src.is_file():
                                unsloth_modelfile_text = mf_src.read_text(encoding="utf-8", errors="replace")
                                break
    finally:
        _release_torch_vram(model, tokenizer)

    gguf_files = sorted(out_dir.glob("*.gguf"))
    if not gguf_files:
        raise RuntimeError(f"GGUF export produced no .gguf files in {out_dir}")
    for q in quant_list:
        match = [f for f in gguf_files if q in f.name.lower()]
        chosen = match[0] if match else (gguf_files[0] if gguf_files else None)
        if chosen:
            exported[q] = str(chosen)
            if unsloth_modelfile_text:
                # Preserve Unsloth's model-specific TEMPLATE & stop tokens, pointing FROM at the rescued GGUF
                mf_lines = []
                replaced_from = False
                for line in unsloth_modelfile_text.splitlines():
                    if line.strip().upper().startswith("FROM "):
                        mf_lines.append(f"FROM ./{chosen.name}")
                        replaced_from = True
                    else:
                        mf_lines.append(line)
                if not replaced_from:
                    mf_lines.insert(0, f"FROM ./{chosen.name}")
                if not any("num_ctx" in ln.lower() for ln in mf_lines):
                    mf_lines.append("PARAMETER num_ctx 8192")
                mf = "\n".join(mf_lines) + "\n"
            else:
                mf = f"FROM ./{chosen.name}\nPARAMETER temperature 0.7\nPARAMETER num_ctx 8192\n"
            (out_dir / f"Modelfile.{q}").write_text(mf, encoding="utf-8")
            if q == primary_quant:
                (out_dir / "Modelfile").write_text(mf, encoding="utf-8")

    if exported and "f16" not in quant_list and "bf16" not in quant_list:
        for f in list(out_dir.glob("*.gguf")):
            if "f16" in f.name.lower() or "bf16" in f.name.lower():
                try:
                    f.unlink()
                except OSError:
                    pass

    weights_gb = 0.0
    if primary_quant in exported:
        weights_gb = round(Path(exported[primary_quant]).stat().st_size / (1024**3), 3)

    return {
        "gguf_dir": str(out_dir),
        "exported": exported,
        "primary_quant": primary_quant,
        "weights_gb": weights_gb,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def run_in_subprocess(action: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Execute SFT, DPO, or GGUF export in an isolated child process so the OS reclaims 100% of host RAM & VRAM on exit."""
    with tempfile.TemporaryDirectory(prefix=f"rightsize_{action}_") as tmp_dir:
        req_path = Path(tmp_dir) / "request.json"
        res_path = Path(tmp_dir) / "result.json"
        req_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, "-m", "rightsize_llm.train.qlora", action, str(req_path), str(res_path)],
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Training worker '{action}' exited with code {proc.returncode}")
        if not res_path.exists():
            raise RuntimeError(f"Training worker '{action}' finished without writing result JSON")
        return json.loads(res_path.read_text(encoding="utf-8"))


def _cli_worker_main() -> None:
    action, req_file, res_file = sys.argv[1], sys.argv[2], sys.argv[3]
    payload = json.loads(Path(req_file).read_text(encoding="utf-8"))
    spec = ModelSpec(**payload["model_spec"])
    train_cfg = TrainingConfig(**payload["train_cfg"])
    if action == "sft":
        res = run_sft_training(spec, train_cfg, Path(payload["train_jsonl"]), Path(payload["out_dir"]))
    elif action == "dpo":
        res = run_dpo_training(
            spec, train_cfg, Path(payload["dpo_jsonl"]), Path(payload["base_adapter"]), Path(payload["out_dir"])
        )
    elif action == "export":
        res = export_to_gguf(
            spec,
            train_cfg,
            Path(payload["adapter_dir"]),
            Path(payload["out_dir"]),
            quants=payload.get("quants"),
        )
    else:
        raise ValueError(f"Unknown worker action: {action}")
    Path(res_file).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    _cli_worker_main()

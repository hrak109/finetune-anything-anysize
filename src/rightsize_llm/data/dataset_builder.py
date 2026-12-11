"""Four-mode dataset ingestion, synthetic teacher distillation, and leakage-free train/eval splitting."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Callable

from rightsize_llm.config import ExperimentConfig, expand_path
from rightsize_llm.data.dataset_validator import (
    ANSWER_FIELD_ALIASES,
    PROMPT_FIELD_ALIASES,
    generate_domain_knowledge_batch,
    generate_few_shot_batch,
    load_domain_knowledge,
    parse_messy_file_with_teacher,
)
from rightsize_llm.eval.leakage import LeakageGuard, LeakageReport
from rightsize_llm.task import TaskSample, TaskSpec, extract_json_payload


@dataclass
class DatasetBundle:
    train_path: Path
    eval_path: Path
    train_count: int
    eval_count: int
    leakage: LeakageReport
    dataset_sha256: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _load_records(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    suf = path.suffix.lower()
    if suf == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if suf == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, list):
            return obj
        raise ValueError(f"Expected JSON array in {path}")
    if suf == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    if suf == ".txt":
        return [{"prompt": line.strip()} for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise ValueError(f"Unsupported dataset format '{suf}'. Use .jsonl, .json, .csv, or .txt.")


def _record_to_sample(rec: dict, cfg: ExperimentConfig) -> TaskSample:
    dcfg = cfg.data
    if "messages" in rec and isinstance(rec["messages"], list):
        msgs = rec["messages"]
        sys_msgs = [m for m in msgs if m.get("role") == "system" and str(m.get("content", "")).strip()]
        user_msgs = [m for m in msgs if m.get("role") == "user"]
        asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
        prompt = user_msgs[-1]["content"] if user_msgs else ""
        answer = asst_msgs[-1]["content"] if asst_msgs else None
        non_sys = [m for m in msgs if m.get("role") in {"user", "assistant"}]
        # History is everything before the final (user, assistant) pair
        cutoff = len(non_sys) - (2 if answer is not None else 1)
        history = non_sys[: max(0, cutoff)]
        meta = rec.get("meta") or rec.get("metadata") or {}
        return TaskSample(
            prompt=prompt,
            answer=answer,
            category=str(meta.get(dcfg.category_field, rec.get(dcfg.category_field, "general"))),
            history=history,
            metadata=meta,
            system_prompt=str(sys_msgs[0]["content"]).strip() if sys_msgs else None,
        )
    p_val = rec.get(dcfg.prompt_field)
    if p_val is None:
        for alias in PROMPT_FIELD_ALIASES:
            if rec.get(alias) is not None:
                p_val = rec.get(alias)
                break
    a_val = rec.get(dcfg.answer_field)
    if a_val is None:
        for alias in ANSWER_FIELD_ALIASES:
            if rec.get(alias) is not None:
                a_val = rec.get(alias)
                break
    sys_val = str(rec.get("system_prompt") or "").strip() or None
    return TaskSample(
        prompt=str(p_val or "").strip(),
        answer=str(a_val).strip() if a_val is not None else None,
        category=str(rec.get(dcfg.category_field, "general")),
        history=list(rec.get("history") or []),
        metadata={k: v for k, v in rec.items() if k not in {dcfg.prompt_field, dcfg.answer_field}},
        system_prompt=sys_val,
    )


def _sample_to_sft_row(sample: TaskSample, task: TaskSpec) -> dict:
    assert sample.answer is not None
    msgs = [*task.build_student_messages(sample), {"role": "assistant", "content": sample.answer}]
    return {
        "messages": msgs,
        "meta": {
            "category": sample.category,
            "prompt": sample.prompt,
            **sample.metadata,
        },
    }


def _sample_to_eval_row(sample: TaskSample, task: TaskSpec) -> dict:
    return {
        "prompt": sample.prompt,
        "answer": sample.answer,
        "category": sample.category,
        "history": sample.history,
        "student_messages": task.build_student_messages(sample),
        "metadata": sample.metadata,
    }


def preview_goal_examples(
    config: ExperimentConfig,
    task: TaskSpec,
    teacher_fn: Callable[[list[dict[str, str]]], str],
    count: int | None = None,
) -> list[TaskSample]:
    """Generate a small batch of synthetic (prompt, answer) examples for user preview & approval."""
    n = count or config.data.num_preview_examples
    sys_msg = (
        "You are an expert dataset designer. Given a developer's task description, generate diverse, "
        "realistic user prompts covering easy, typical, and edge-case inputs.\n"
        f'Return ONLY a JSON array of {n} objects: [{{"prompt": "...", "category": "..."}}].'
    )
    usr_msg = (
        f"TASK DESCRIPTION:\n{config.data.goal_description}\n\n"
        f"SYSTEM PROMPT:\n{config.system_prompt}\n\n"
        f"Generate {n} distinct, realistic user prompts."
    )
    raw = teacher_fn([{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}])
    parsed, err = extract_json_payload(raw)
    prompts: list[tuple[str, str]] = []
    if not err and isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict) and item.get("prompt"):
                prompts.append((str(item["prompt"]).strip(), str(item.get("category", "general"))))
    if not prompts:
        prompts = [(f"Example request #{i + 1} for: {config.data.goal_description}", "general") for i in range(n)]

    examples: list[TaskSample] = []
    for p_text, cat in prompts[:n]:
        sample = TaskSample(prompt=p_text, category=cat)
        ans = teacher_fn(task.build_teacher_messages(sample))
        sample.answer = ans.strip()
        examples.append(sample)
    return examples


def _distill_answers(
    samples: list[TaskSample],
    task: TaskSpec,
    teacher_fn: Callable[[list[dict[str, str]]], str],
    workers: int = 4,
    max_attempts: int = 3,
) -> list[TaskSample]:
    def _one(s: TaskSample) -> TaskSample | None:
        if s.answer:
            ver = task.validate_deterministic(s.answer, s)
            if ver.ok:
                return s
        msgs = task.build_teacher_messages(s)
        for _ in range(max_attempts):
            try:
                ans = teacher_fn(msgs).strip()
            except Exception:
                continue
            if task.validate_deterministic(ans, s).ok:
                return TaskSample(
                    prompt=s.prompt,
                    answer=ans,
                    category=s.category,
                    history=s.history,
                    metadata=s.metadata,
                )
        return None

    kept: list[TaskSample] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_one, s) for s in samples]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                kept.append(res)
    return kept


def build_or_load_dataset(
    config: ExperimentConfig,
    task: TaskSpec,
    teacher_fn: Callable[[list[dict[str, str]]], str] | None = None,
    work_dir: Path | None = None,
) -> DatasetBundle:
    """Build or load leakage-free train (`sft_train.jsonl`) and frozen eval (`eval_set.jsonl`)."""
    out_root = (work_dir or Path(config.output_dir)) / "data"
    out_root.mkdir(parents=True, exist_ok=True)
    train_path = out_root / "sft_train.jsonl"
    eval_path = out_root / "eval_set.jsonl"

    dcfg = config.data
    rng = random.Random(dcfg.seed)

    if train_path.exists() and eval_path.exists():
        tr_lines = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        ev_lines = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        guard = LeakageGuard([e["prompt"] for e in ev_lines])
        leak = guard.audit([t.get("meta", {}).get("prompt", "") for t in tr_lines])
        return DatasetBundle(
            train_path=train_path,
            eval_path=eval_path,
            train_count=len(tr_lines),
            eval_count=len(ev_lines),
            leakage=leak,
            dataset_sha256=_sha256_file(train_path),
        )

    raw_train: list[TaskSample] = []
    raw_eval: list[TaskSample] = []
    ref_chunks = (
        load_domain_knowledge(expand_path(dcfg.reference_knowledge_path)).chunks
        if dcfg.reference_knowledge_path
        else []
    )
    ref_note = dcfg.reference_knowledge_note

    if dcfg.mode == "goal_description":
        if teacher_fn is None:
            raise ValueError("Mode 'goal_description' requires an active teacher endpoint.")
        total_needed = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        batch_sz = 20
        max_rounds = max(5, (total_needed // batch_sz + 1) * 3)
        generated: list[TaskSample] = []
        seen_prompts: set[str] = set()
        for _ in range(max_rounds):
            if len(generated) >= total_needed:
                break
            n_req = min(batch_sz, total_needed - len(generated))
            batch = preview_goal_examples(config, task, teacher_fn, count=n_req)
            added = 0
            for ex in batch:
                if ex.prompt not in seen_prompts and ex.answer and task.validate_deterministic(ex.answer, ex).ok:
                    seen_prompts.add(ex.prompt)
                    generated.append(ex)
                    added += 1
            if added == 0:
                break
        rng.shuffle(generated)
        raw_eval = generated[: dcfg.num_synthetic_eval]
        raw_train = generated[dcfg.num_synthetic_eval :]

    elif dcfg.mode == "prompts_only":
        if not dcfg.train_path:
            raise ValueError("Mode 'prompts_only' requires data.train_path.")
        if teacher_fn is None:
            raise ValueError("Mode 'prompts_only' requires an active teacher endpoint.")
        all_samples = [_record_to_sample(r, config) for r in _load_records(expand_path(dcfg.train_path))]
        distilled = _distill_answers(all_samples, task, teacher_fn, workers=config.workers)
        if dcfg.eval_path:
            ev_raw = [_record_to_sample(r, config) for r in _load_records(expand_path(dcfg.eval_path))]
            raw_eval = _distill_answers(ev_raw, task, teacher_fn, workers=config.workers)
            raw_train = distilled
        else:
            rng.shuffle(distilled)
            n_eval = max(1, int(len(distilled) * dcfg.eval_split_ratio))
            raw_eval = distilled[:n_eval]
            raw_train = distilled[n_eval:]

    elif dcfg.mode == "teacher_parsed_file":
        if not dcfg.train_path:
            raise ValueError("Mode 'teacher_parsed_file' requires data.train_path.")
        if teacher_fn is None:
            raise ValueError("Mode 'teacher_parsed_file' requires an active teacher endpoint.")
        ref_chunks = (
            load_domain_knowledge(expand_path(dcfg.reference_knowledge_path)).chunks
            if dcfg.reference_knowledge_path
            else []
        )
        total_needed = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        raw_pairs = parse_messy_file_with_teacher(
            expand_path(dcfg.train_path),
            instructions=dcfg.goal_description,
            system_prompt=config.system_prompt,
            teacher_fn=teacher_fn,
            count=total_needed,
            reference_chunks=ref_chunks,
        )
        valid_samples = [
            TaskSample(prompt=item["prompt"], answer=item["response"], category=item.get("category", "parsed"))
            for item in raw_pairs
            if item.get("prompt") and item.get("response")
        ]
        rng.shuffle(valid_samples)
        n_eval = max(1, int(len(valid_samples) * dcfg.eval_split_ratio))
        raw_eval = valid_samples[:n_eval]
        raw_train = valid_samples[n_eval:]

    elif dcfg.mode == "domain_knowledge":
        if not dcfg.context_path:
            raise ValueError("Mode 'domain_knowledge' requires data.context_path.")
        if teacher_fn is None:
            raise ValueError("Mode 'domain_knowledge' requires an active teacher endpoint.")
        doc_rep = load_domain_knowledge(expand_path(dcfg.context_path))
        if not doc_rep.ok:
            raise ValueError("; ".join(doc_rep.errors))
        total_needed = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        generated: list[TaskSample] = []
        seen_prompts: set[str] = set()
        batch_sz = 15
        max_rounds = max(5, (total_needed // batch_sz + 1) * 3)
        chunks = list(doc_rep.chunks)
        for rnd in range(max_rounds):
            if len(generated) >= total_needed:
                break
            rng.shuffle(chunks)
            n_req = min(batch_sz, total_needed - len(generated))
            raw_pairs = generate_domain_knowledge_batch(
                chunks[: max(3, n_req)],
                instructions=dcfg.goal_description,
                system_prompt=config.system_prompt,
                teacher_fn=teacher_fn,
                count=n_req,
                reference_chunks=ref_chunks,
                reference_note=ref_note,
            )
            added = 0
            for item in raw_pairs:
                ex = TaskSample(prompt=item["prompt"], answer=item["response"], category=item.get("category", "general"))
                if ex.prompt not in seen_prompts and ex.answer and task.validate_deterministic(ex.answer, ex).ok:
                    seen_prompts.add(ex.prompt)
                    generated.append(ex)
                    added += 1
            if added == 0 and rnd >= 2:
                break
        rng.shuffle(generated)
        n_eval = min(dcfg.num_synthetic_eval, max(1, int(len(generated) * dcfg.eval_split_ratio)))
        raw_eval = generated[:n_eval]
        raw_train = generated[n_eval:]

    elif dcfg.mode == "few_shot_examples":
        if teacher_fn is None:
            raise ValueError("Mode 'few_shot_examples' requires an active teacher endpoint.")
        seeds = list(dcfg.few_shot_pairs)
        if not seeds and dcfg.train_path:
            loaded = [_record_to_sample(r, config) for r in _load_records(expand_path(dcfg.train_path))]
            seeds = [{"prompt": s.prompt, "response": s.answer or ""} for s in loaded if s.prompt and s.answer]
        if not seeds:
            raise ValueError("Mode 'few_shot_examples' requires data.few_shot_pairs or data.train_path.")
        total_needed = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        generated = [TaskSample(prompt=s["prompt"], answer=s["response"], category="seed") for s in seeds]
        seen_prompts = {s.prompt for s in generated}
        batch_sz = 15
        max_rounds = max(5, (total_needed // batch_sz + 1) * 3)
        for rnd in range(max_rounds):
            if len(generated) >= total_needed:
                break
            n_req = min(batch_sz, total_needed - len(generated))
            raw_pairs = generate_few_shot_batch(
                seeds,
                instructions=dcfg.goal_description,
                system_prompt=config.system_prompt,
                teacher_fn=teacher_fn,
                count=n_req,
                reference_chunks=ref_chunks,
                reference_note=ref_note,
            )
            added = 0
            for item in raw_pairs:
                ex = TaskSample(prompt=item["prompt"], answer=item["response"], category=item.get("category", "general"))
                if ex.prompt not in seen_prompts and ex.answer and task.validate_deterministic(ex.answer, ex).ok:
                    seen_prompts.add(ex.prompt)
                    generated.append(ex)
                    added += 1
            if added == 0 and rnd >= 2:
                break
        rng.shuffle(generated)
        n_eval = min(dcfg.num_synthetic_eval, max(1, int(len(generated) * dcfg.eval_split_ratio)))
        raw_eval = generated[:n_eval]
        raw_train = generated[n_eval:]

    elif dcfg.mode in {"prompt_answer_pairs", "direct_dataset"}:
        if not dcfg.train_path:
            raise ValueError(f"Mode '{dcfg.mode}' requires data.train_path.")
        all_samples = [_record_to_sample(r, config) for r in _load_records(expand_path(dcfg.train_path))]
        valid_samples = [
            s for s in all_samples if s.prompt and s.answer and task.validate_deterministic(s.answer, s).ok
        ]
        if dcfg.augment_with_teacher and teacher_fn is not None:
            target_total = max(len(valid_samples), dcfg.num_synthetic_train + dcfg.num_synthetic_eval)
            seeds = [{"prompt": s.prompt, "response": s.answer or ""} for s in valid_samples[:8]]
            seen_prompts = {s.prompt for s in valid_samples}
            batch_sz = 15
            max_rounds = max(5, ((target_total - len(valid_samples)) // batch_sz + 1) * 3)
            for rnd in range(max_rounds):
                if len(valid_samples) >= target_total:
                    break
                n_req = min(batch_sz, target_total - len(valid_samples))
                raw_pairs = generate_few_shot_batch(
                    seeds,
                    instructions=dcfg.goal_description,
                    system_prompt=config.system_prompt,
                    teacher_fn=teacher_fn,
                    count=n_req,
                    reference_chunks=ref_chunks,
                    reference_note=ref_note,
                )
                added = 0
                for item in raw_pairs:
                    ex = TaskSample(prompt=item["prompt"], answer=item["response"], category=item.get("category", "augmented"))
                    if ex.prompt not in seen_prompts and ex.answer and task.validate_deterministic(ex.answer, ex).ok:
                        seen_prompts.add(ex.prompt)
                        valid_samples.append(ex)
                        added += 1
                if added == 0 and rnd >= 2:
                    break
        if dcfg.eval_path:
            ev_all = [_record_to_sample(r, config) for r in _load_records(expand_path(dcfg.eval_path))]
            raw_eval = [s for s in ev_all if s.prompt]
            raw_train = valid_samples
        else:
            rng.shuffle(valid_samples)
            if len(valid_samples) >= 2:
                n_eval = min(len(valid_samples) - 1, max(1, int(len(valid_samples) * dcfg.eval_split_ratio)))
                raw_eval = valid_samples[:n_eval]
                raw_train = valid_samples[n_eval:]
            else:
                raw_eval = list(valid_samples)
                raw_train = list(valid_samples)
    else:
        raise ValueError(f"Unknown data mode: {dcfg.mode}")

    # Enforce strict zero-leakage between train and frozen eval
    guard = LeakageGuard([s.prompt for s in raw_eval])
    clean_train = [s for s in raw_train if not guard.is_overlap(s.prompt)[0]]
    if not clean_train:
        raise ValueError(
            "0 valid training examples remained after filtering & leakage check. "
            "Verify your dataset format and Gate-1 validation settings (e.g. require_json)."
        )
    leak_report = guard.audit([s.prompt for s in clean_train])

    with train_path.open("w", encoding="utf-8") as f:
        for s in clean_train:
            f.write(json.dumps(_sample_to_sft_row(s, task), ensure_ascii=False) + "\n")

    with eval_path.open("w", encoding="utf-8") as f:
        for s in raw_eval:
            f.write(json.dumps(_sample_to_eval_row(s, task), ensure_ascii=False) + "\n")

    return DatasetBundle(
        train_path=train_path,
        eval_path=eval_path,
        train_count=len(clean_train),
        eval_count=len(raw_eval),
        leakage=leak_report,
        dataset_sha256=_sha256_file(train_path),
    )


def generate_dataset_shard(
    config: ExperimentConfig,
    task: TaskSpec,
    teacher_fn: Callable[[list[dict[str, str]]], str],
    shard_id: int,
    num_shards: int,
    work_dir: Path | None = None,
) -> Path:
    """Distill one shard (`shard_id` of `num_shards`) for parallel multi-GPU teacher generation."""
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"shard_id ({shard_id}) must satisfy 0 <= shard_id < num_shards ({num_shards}).")

    shards_dir = (work_dir or Path(config.output_dir)) / "data" / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shards_dir / f"shard_{shard_id}_of_{num_shards}.jsonl"

    dcfg = config.data
    samples: list[TaskSample] = []
    if dcfg.mode == "prompts_only":
        if not dcfg.train_path:
            raise ValueError("Mode 'prompts_only' requires data.train_path.")
        all_samples = [_record_to_sample(r, config) for r in _load_records(expand_path(dcfg.train_path))]
        slice_samples = [s for idx, s in enumerate(all_samples) if idx % num_shards == shard_id]
        samples = _distill_answers(slice_samples, task, teacher_fn, workers=config.workers)
    elif dcfg.mode == "goal_description":
        total = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        target_for_shard = (total + num_shards - 1) // num_shards
        batch_sz = 20
        max_rounds = max(5, (target_for_shard // batch_sz + 1) * 3)
        seen: set[str] = set()
        for _ in range(max_rounds):
            if len(samples) >= target_for_shard:
                break
            n_req = min(batch_sz, target_for_shard - len(samples))
            batch = preview_goal_examples(config, task, teacher_fn, count=n_req)
            added = 0
            for ex in batch:
                if ex.prompt not in seen and ex.answer and task.validate_deterministic(ex.answer, ex).ok:
                    seen.add(ex.prompt)
                    samples.append(ex)
                    added += 1
            if added == 0:
                break
    elif dcfg.mode == "domain_knowledge":
        if not dcfg.context_path:
            raise ValueError("Mode 'domain_knowledge' requires data.context_path.")
        doc_rep = load_domain_knowledge(expand_path(dcfg.context_path))
        if not doc_rep.ok:
            raise ValueError("; ".join(doc_rep.errors))
        shard_chunks = [c for idx, c in enumerate(doc_rep.chunks) if idx % num_shards == shard_id] or doc_rep.chunks
        ref_chunks = (
            load_domain_knowledge(expand_path(dcfg.reference_knowledge_path)).chunks
            if dcfg.reference_knowledge_path
            else []
        )
        total = dcfg.num_synthetic_train + dcfg.num_synthetic_eval
        target_for_shard = (total + num_shards - 1) // num_shards
        raw_pairs = generate_domain_knowledge_batch(
            shard_chunks,
            instructions=dcfg.goal_description,
            system_prompt=config.system_prompt,
            teacher_fn=teacher_fn,
            count=target_for_shard,
            reference_chunks=ref_chunks,
            reference_note=dcfg.reference_knowledge_note,
        )
        samples = [
            TaskSample(prompt=item["prompt"], answer=item["response"], category=item.get("category", "general"))
            for item in raw_pairs
            if item.get("prompt") and item.get("response") and task.validate_deterministic(item["response"], TaskSample(prompt=item["prompt"], answer=item["response"])).ok
        ]
    else:
        raise ValueError(
            f"Sharded teacher generation applies to 'goal_description', 'prompts_only', or 'domain_knowledge' (got '{dcfg.mode}')."
        )

    with shard_path.open("w", encoding="utf-8") as f:
        for s in samples:
            f.write(
                json.dumps(
                    {
                        "prompt": s.prompt,
                        "answer": s.answer,
                        "category": s.category,
                        "history": s.history,
                        "metadata": s.metadata,
                        "system_prompt": s.system_prompt,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return shard_path


def merge_dataset_shards(
    config: ExperimentConfig,
    task: TaskSpec,
    work_dir: Path | None = None,
) -> DatasetBundle:
    """Merge all generated shards, deduplicate, split frozen eval, and run leakage audit."""
    data_dir = (work_dir or Path(config.output_dir)) / "data"
    shards_dir = data_dir / "shards"
    shard_files = sorted(shards_dir.glob("shard_*.jsonl"))
    if not shard_files:
        raise FileNotFoundError(f"No shard files found in {shards_dir}")

    seen_prompts: set[str] = set()
    all_samples: list[TaskSample] = []
    for sf in shard_files:
        for line in sf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            p_txt = str(rec.get("prompt", "")).strip()
            ans = rec.get("answer")
            if not p_txt or not ans or p_txt in seen_prompts:
                continue
            seen_prompts.add(p_txt)
            all_samples.append(
                TaskSample(
                    prompt=p_txt,
                    answer=str(ans),
                    category=str(rec.get("category", "general")),
                    history=list(rec.get("history") or []),
                    metadata=dict(rec.get("metadata") or {}),
                    system_prompt=rec.get("system_prompt"),
                )
            )

    rng = random.Random(config.data.seed)
    rng.shuffle(all_samples)
    if config.data.mode == "goal_description":
        n_eval = min(config.data.num_synthetic_eval, max(1, len(all_samples) // 5))
    else:
        n_eval = max(1, int(len(all_samples) * config.data.eval_split_ratio))

    raw_eval = all_samples[:n_eval]
    raw_train = all_samples[n_eval:]

    guard = LeakageGuard([s.prompt for s in raw_eval])
    clean_train = [s for s in raw_train if not guard.is_overlap(s.prompt)[0]]
    leak_report = guard.audit([s.prompt for s in clean_train])

    train_path = data_dir / "sft_train.jsonl"
    eval_path = data_dir / "eval_set.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for s in clean_train:
            f.write(json.dumps(_sample_to_sft_row(s, task), ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as f:
        for s in raw_eval:
            f.write(json.dumps(_sample_to_eval_row(s, task), ensure_ascii=False) + "\n")

    return DatasetBundle(
        train_path=train_path,
        eval_path=eval_path,
        train_count=len(clean_train),
        eval_count=len(raw_eval),
        leakage=leak_report,
        dataset_sha256=_sha256_file(train_path),
    )

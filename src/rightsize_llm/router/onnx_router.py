"""Optional lightweight ONNX INT8 complexity router with temperature scaling calibration.

Predicts P(local_student_passes | prompt) in <10ms on CPU so developers who want hybrid
local+cloud routing can offload easy prompts locally and escalate hard prompts automatically.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np


@dataclass
class RouterMetrics:
    temperature: float
    ece_before: float
    ece_after: float
    brier_after: float
    recommended_threshold: float
    estimated_local_offload_pct: float
    estimated_e2e_quality_pct: float
    onnx_path: str
    router_p95_ms: float


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            acc = float(np.mean(labels[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return round(float(ece), 4)


def calibrate_temperature(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float, float, float]:
    """Grid-search temperature T > 0 minimizing binary cross-entropy NLL."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    raw_probs = _sigmoid(logits)
    ece_before = compute_ece(raw_probs, labels)

    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.25, 5.0, 96):
        p = np.clip(_sigmoid(logits / t), 1e-7, 1.0 - 1e-7)
        nll = -float(np.mean(labels * np.log(p) + (1.0 - labels) * np.log(1.0 - p)))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    cal_probs = _sigmoid(logits / best_t)
    ece_after = compute_ece(cal_probs, labels)
    brier_after = round(float(np.mean((cal_probs - labels) ** 2)), 4)
    return round(best_t, 4), ece_before, ece_after, brier_after


def sweep_routing_threshold(
    probs: np.ndarray,
    labels: np.ndarray,
    target_e2e_quality_pct: float = 98.0,
) -> tuple[float, float, float]:
    """Find lowest threshold maximizing local offload while meeting target E2E quality (assuming Cloud=100%)."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    n = len(labels)
    if n == 0:
        return 0.5, 0.0, 100.0

    best_tau, best_offload, best_e2e = 0.99, 0.0, 100.0
    for tau in np.linspace(0.05, 0.99, 95):
        local_mask = probs >= tau
        local_correct = float(np.sum(labels[local_mask]))
        cloud_count = float(np.sum(~local_mask))
        e2e_pct = 100.0 * (local_correct + cloud_count) / n
        offload_pct = 100.0 * float(np.sum(local_mask)) / n
        if e2e_pct >= target_e2e_quality_pct and offload_pct >= best_offload:
            best_tau = round(float(tau), 3)
            best_offload = round(offload_pct, 2)
            best_e2e = round(e2e_pct, 2)
    return best_tau, best_offload, best_e2e


def format_router_input(category: str, prompt: str) -> str:
    return f"[cat:{category}] {prompt.strip()}"


def train_and_export_router(
    labels_jsonl: Path,
    out_dir: Path,
    encoder_name: str = "distilbert-base-multilingual-cased",
    max_length: int = 64,
    target_e2e_quality_pct: float = 98.0,
    epochs: int = 3,
    seed: int = 42,
) -> RouterMetrics:
    """Train a binary encoder router, calibrate temperature, and export INT8 ONNX weights."""
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rows = [json.loads(line) for line in labels_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [r.get("router_input") or format_router_input(r.get("category", "general"), r["prompt"]) for r in rows]
    ys = np.array([int(r["label"]) for r in rows], dtype=np.int64)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(texts))
    split = max(1, int(0.8 * len(texts)))
    tr_idx, va_idx = idx[:split], idx[split:] if split < len(idx) else idx[:split]

    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    model = AutoModelForSequenceClassification.from_pretrained(encoder_name, num_labels=1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    class _DS(Dataset):
        def __init__(self, indices):
            self.indices = indices

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):
            k = self.indices[i]
            return texts[k], float(ys[k])

    def _collate(batch):
        b_texts = [b[0] for b in batch]
        b_y = torch.tensor([b[1] for b in batch], dtype=torch.float32)
        enc = tokenizer(b_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        return enc, b_y

    tr_loader = DataLoader(_DS(tr_idx), batch_size=32, shuffle=True, collate_fn=_collate)
    va_loader = DataLoader(_DS(va_idx), batch_size=64, shuffle=False, collate_fn=_collate)

    optim = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(epochs):
        for enc, b_y in tr_loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            b_y = b_y.to(device)
            optim.zero_grad()
            logits = model(**enc).logits.reshape(-1)
            loss = loss_fn(logits, b_y)
            loss.backward()
            optim.step()

    model.eval()
    va_logits_list, va_labels_list = [], []
    with torch.no_grad():
        for enc, b_y in va_loader:
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits.reshape(-1).cpu().numpy()
            va_logits_list.append(logits)
            va_labels_list.append(b_y.numpy())

    va_logits = np.concatenate(va_logits_list)
    va_labels = np.concatenate(va_labels_list)
    temp, ece_before, ece_after, brier_after = calibrate_temperature(va_logits, va_labels)
    cal_probs = _sigmoid(va_logits / temp)
    tau, offload_pct, e2e_pct = sweep_routing_threshold(cal_probs, va_labels, target_e2e_quality_pct)

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(out_dir))
    fp32_path = out_dir / "router_fp32.onnx"
    int8_path = out_dir / "router_int8.onnx"

    model.to("cpu").eval()
    dummy = tokenizer(["sample prompt"], padding="max_length", truncation=True, max_length=max_length, return_tensors="pt")
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
        opset_version=14,
    )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    try:
        fp32_path.unlink()
    except OSError:
        pass

    # Benchmark CPU P95 latency
    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    lat_ms = []
    feed = {"input_ids": dummy["input_ids"].numpy(), "attention_mask": dummy["attention_mask"].numpy()}
    for _ in range(30):
        t0 = time.perf_counter()
        sess.run(None, feed)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    p95_ms = round(float(np.percentile(lat_ms, 95)), 2)

    meta = {
        "encoder": encoder_name,
        "max_length": max_length,
        "temperature": temp,
        "recommended_threshold": tau,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "brier_after": brier_after,
        "estimated_local_offload_pct": offload_pct,
        "estimated_e2e_quality_pct": e2e_pct,
        "router_p95_ms": p95_ms,
    }
    (out_dir / "calibration.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    return RouterMetrics(
        temperature=temp,
        ece_before=ece_before,
        ece_after=ece_after,
        brier_after=brier_after,
        recommended_threshold=tau,
        estimated_local_offload_pct=offload_pct,
        estimated_e2e_quality_pct=e2e_pct,
        onnx_path=str(int8_path),
        router_p95_ms=p95_ms,
    )

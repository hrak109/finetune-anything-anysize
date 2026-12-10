"""Exact and fuzzy n-gram / Jaccard contamination guard between training and held-out eval sets."""
from __future__ import annotations

from dataclasses import dataclass
import re

_WORD_RE = re.compile(r"[a-z0-9가-힣]+", re.IGNORECASE)


def normalize_text(text: str) -> str:
    return " ".join(_WORD_RE.findall((text or "").lower()))


def _token_set(text: str) -> set[str]:
    return set(_WORD_RE.findall((text or "").lower()))


@dataclass
class LeakageReport:
    train_count: int
    eval_count: int
    exact_overlaps: int
    fuzzy_overlaps: int
    overlap_pct: float
    passed: bool


class LeakageGuard:
    """Prevents train/DPO/probing data from contaminating the frozen held-out eval set."""

    def __init__(self, eval_prompts: list[str], jaccard_threshold: float = 0.80):
        self.jaccard_threshold = jaccard_threshold
        self._eval_norms: set[str] = {normalize_text(p) for p in eval_prompts if p.strip()}
        self._eval_tokens: list[set[str]] = [_token_set(p) for p in eval_prompts if p.strip()]

    def is_overlap(self, candidate: str) -> tuple[bool, str]:
        norm = normalize_text(candidate)
        if not norm:
            return False, ""
        if norm in self._eval_norms:
            return True, "exact"
        cand_toks = _token_set(candidate)
        if len(cand_toks) < 3:
            return False, ""
        for ev_toks in self._eval_tokens:
            if not ev_toks:
                continue
            inter = len(cand_toks & ev_toks)
            union = len(cand_toks | ev_toks)
            if union > 0 and (inter / union) >= self.jaccard_threshold:
                return True, "fuzzy"
        return False, ""

    def audit(self, train_prompts: list[str]) -> LeakageReport:
        exact = 0
        fuzzy = 0
        for p in train_prompts:
            hit, kind = self.is_overlap(p)
            if hit:
                if kind == "exact":
                    exact += 1
                else:
                    fuzzy += 1
        total_ov = exact + fuzzy
        pct = round(100.0 * total_ov / max(len(train_prompts), 1), 3)
        return LeakageReport(
            train_count=len(train_prompts),
            eval_count=len(self._eval_norms),
            exact_overlaps=exact,
            fuzzy_overlaps=fuzzy,
            overlap_pct=pct,
            passed=(total_ov == 0),
        )

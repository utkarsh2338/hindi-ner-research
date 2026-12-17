"""Sentence-level bootstrap confidence intervals for entity-level F1.

The unit of resampling is the test *sentence* (entities within a sentence are
not independent). For each of ``n_boot`` resamples we draw len(test) sentences
with replacement, re-aggregate TP/FP/FN and recompute micro P/R/F1 and per-type
F1. The 95% CI is the 2.5th-97.5th percentile (percentile bootstrap).

``paired_bootstrap`` uses the SAME resampled indices for two systems, giving a
CI for the F1 difference and the fraction of resamples in which system B does
not beat system A (a one-sided bootstrap p-value approximation).
"""
from __future__ import annotations

import random
from collections import Counter
from typing import Dict, List, Sequence

from .scorer import TYPES, prf


def _f1s(counts: Sequence[Dict[str, Counter]], idx: Sequence[int]) -> Dict[str, float]:
    tp, fp, fn = Counter(), Counter(), Counter()
    for i in idx:
        tp.update(counts[i]["tp"]); fp.update(counts[i]["fp"]); fn.update(counts[i]["fn"])
    out = {t: prf(tp[t], fp[t], fn[t])["f1"] for t in TYPES}
    m = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    out.update({"micro_f1": m["f1"], "micro_precision": m["precision"], "micro_recall": m["recall"]})
    return out


def _pct(xs: List[float], q: float) -> float:
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def bootstrap_ci(counts: Sequence[Dict[str, Counter]], n_boot: int = 1000, seed: int = 12345,
                 alpha: float = 0.05) -> Dict[str, Dict[str, float]]:
    rng = random.Random(seed)
    n = len(counts)
    point = _f1s(counts, range(n))
    samples = {k: [] for k in point}
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        for k, v in _f1s(counts, idx).items():
            samples[k].append(v)
    return {k: {"point": point[k], "lo": _pct(v, alpha / 2), "hi": _pct(v, 1 - alpha / 2)}
            for k, v in samples.items()} | {"_meta": {"n_boot": n_boot, "seed": seed, "unit": "sentence"}}


def paired_bootstrap(counts_a, counts_b, n_boot: int = 1000, seed: int = 12345,
                     alpha: float = 0.05, metric: str = "micro_f1") -> Dict[str, float]:
    if len(counts_a) != len(counts_b):
        raise ValueError("systems must be scored on the same sentences")
    rng = random.Random(seed)
    n = len(counts_a)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(_f1s(counts_b, idx)[metric] - _f1s(counts_a, idx)[metric])
    point = _f1s(counts_b, range(n))[metric] - _f1s(counts_a, range(n))[metric]
    return {"metric": metric, "delta_point": point, "delta_lo": _pct(diffs, alpha / 2),
            "delta_hi": _pct(diffs, 1 - alpha / 2),
            "p_b_not_better": sum(d <= 0 for d in diffs) / n_boot, "n_boot": n_boot, "seed": seed}

"""Entity-level exact-match scorer.

Matching rule: a predicted entity is a true positive iff an unmatched gold
entity in the same sentence has the *identical* text string and the identical
type. Comparison is on the exact string (no normalisation, no partial credit).

Duplicates: each sentence's gold and predicted entities are treated as
multisets. If gold has ("भारत", LOC) twice and the model predicts it once,
that is 1 TP + 1 FN; predicting it three times is 2 TP + 1 FP. Predictions are
NOT de-duplicated, so repeating an entity cannot inflate precision.

Invalid outputs: the caller passes the parsed entity list. Under the strict
policy (default in json_parser), an invalid output yields [] so all of its gold
entities count as false negatives. Nothing is silently dropped: the number of
sentences scored must equal the number of gold sentences.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

TYPES = ("PER", "ORG", "LOC")
Entity = Tuple[str, str]  # (text, type)


def _as_tuples(ents: Iterable) -> List[Entity]:
    out = []
    for e in ents:
        if isinstance(e, dict):
            out.append((e["text"], e["type"]))
        else:
            out.append((e[0], e[1]))
    return out


def sentence_counts(gold: Iterable, pred: Iterable) -> Dict[str, Counter]:
    """Per-type TP/FP/FN for one sentence."""
    g, p = Counter(_as_tuples(gold)), Counter(_as_tuples(pred))
    tp, fp, fn = Counter(), Counter(), Counter()
    for (text, typ), n in (g | p).items():
        m = min(g[(text, typ)], p[(text, typ)])
        tp[typ] += m
        fp[typ] += p[(text, typ)] - m
        fn[typ] += g[(text, typ)] - m
    return {"tp": tp, "fp": fp, "fn": fn}


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "fp": fp, "fn": fn,
            "support": tp + fn}


def aggregate(per_sentence: Sequence[Dict[str, Counter]]) -> Dict[str, Dict[str, float]]:
    tot = {k: Counter() for k in ("tp", "fp", "fn")}
    for c in per_sentence:
        for k in tot:
            tot[k].update(c[k])
    res = {t: prf(tot["tp"][t], tot["fp"][t], tot["fn"][t]) for t in TYPES}
    res["overall_micro"] = prf(sum(tot["tp"].values()), sum(tot["fp"].values()),
                               sum(tot["fn"].values()))
    res["overall_macro"] = {k: sum(res[t][k] for t in TYPES) / len(TYPES)
                            for k in ("precision", "recall", "f1")}
    return res


def score(gold_sents: Sequence[Iterable], pred_sents: Sequence[Iterable]) -> Dict[str, Dict[str, float]]:
    if len(gold_sents) != len(pred_sents):
        raise ValueError(f"{len(gold_sents)} gold vs {len(pred_sents)} predicted sentences")
    return aggregate([sentence_counts(g, p) for g, p in zip(gold_sents, pred_sents)])

"""Duplicate and cross-split leakage detection.

Two keys are computed per sentence:

* exact key: ``" ".join(tokens)`` (the surface sentence, byte-identical)
* normalised key: Unicode NFC, zero-width characters (ZWJ/ZWNJ/ZWSP/BOM)
  removed, nukta folded (क़ -> क etc.), all punctuation and symbols removed,
  Latin lower-cased, whitespace collapsed. Danda (।) and digits: danda is
  punctuation and removed; digits are kept because "5 लोग" vs "6 लोग" are
  different sentences.

The normalised key catches near-duplicates that differ only in spacing,
punctuation or Unicode encoding, which is the common failure of exact match on
web-scraped Hindi.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, List, Sequence

log = logging.getLogger(__name__)

_ZW = dict.fromkeys(map(ord, "​‌‍﻿­"), None)
_NUKTA_FOLD = {"क़": "क", "ख़": "ख", "ग़": "ग", "ज़": "ज",
               "ड़": "ड", "ढ़": "ढ", "फ़": "फ", "य़": "य"}
_WS = re.compile(r"\s+")


def exact_key(tokens: Sequence[str]) -> str:
    return " ".join(tokens)


def normalise_text(text: str) -> str:
    t = unicodedata.normalize("NFC", text).translate(_ZW)
    t = "".join(_NUKTA_FOLD.get(c, c) for c in t).replace("़", "")  # combining nukta
    t = "".join(" " if unicodedata.category(c)[0] in "PSZ" else c for c in t)
    return _WS.sub(" ", t).strip().lower()


def norm_key(tokens: Sequence[str]) -> str:
    return normalise_text(" ".join(tokens))


def within_split_duplicates(rows: List[Dict], keyfn) -> Dict[str, int]:
    keys = Counter(keyfn(r["tokens"]) for r in rows)
    dup_groups = {k: c for k, c in keys.items() if c > 1}
    return {"rows": len(rows), "unique": len(keys),
            "duplicate_groups": len(dup_groups),
            "rows_in_duplicate_groups": sum(dup_groups.values()),
            "redundant_rows": sum(c - 1 for c in dup_groups.values())}


def conflicting_label_groups(rows: List[Dict], keyfn) -> int:
    """Duplicate sentences (by key) that carry different tag sequences."""
    tags_by_key = defaultdict(set)
    for r in rows:
        tags_by_key[keyfn(r["tokens"])].add(tuple(r["tags"]))
    return sum(1 for v in tags_by_key.values() if len(v) > 1)


def cross_split_overlap(a: List[Dict], b: List[Dict], keyfn) -> Dict[str, int]:
    kb = {keyfn(r["tokens"]) for r in b}
    hits = [r for r in a if keyfn(r["tokens"]) in kb]
    return {"rows_in_first_split": len(hits), "unique_keys": len({keyfn(r["tokens"]) for r in hits})}


def overlapping_ids(a: List[Dict], b: List[Dict]) -> List[str]:
    """IDs of rows in ``a`` whose exact OR normalised key appears in ``b``."""
    ek = {exact_key(r["tokens"]) for r in b}
    nk = {norm_key(r["tokens"]) for r in b}
    return [r["id"] for r in a if exact_key(r["tokens"]) in ek or norm_key(r["tokens"]) in nk]


def full_report(splits: Dict[str, List[Dict]]) -> Dict:
    rep = {"method": {"exact": "' '.join(tokens) byte-identical",
                      "normalised": "NFC, zero-width removed, nukta folded, punctuation/symbols "
                                    "removed, Latin lowercased, whitespace collapsed"},
           "within_split": {}, "cross_split": {}}
    for name, rows in splits.items():
        rows = [r for r in rows if r["tokens"]]  # empty test rows are reported separately
        rep["within_split"][name] = {
            "exact": within_split_duplicates(rows, exact_key),
            "normalised": within_split_duplicates(rows, norm_key),
            "conflicting_label_groups_exact": conflicting_label_groups(rows, exact_key),
        }
    pairs = [("validation", "test"), ("train", "test"), ("train", "validation")]
    for a, b in pairs:
        A = [r for r in splits[a] if r["tokens"]]
        B = [r for r in splits[b] if r["tokens"]]
        rep["cross_split"][f"{a}__{b}"] = {
            "exact": cross_split_overlap(A, B, exact_key),
            "normalised": cross_split_overlap(A, B, norm_key),
            "test_side_rows_affected": (cross_split_overlap(B, A, norm_key) if b == "test" else None),
        }
        log.info("%s vs %s: %s", a, b, rep["cross_split"][f"{a}__{b}"])
    return rep

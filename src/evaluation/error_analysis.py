"""Categorise entity-level mistakes of a system on the test split.

Each gold or predicted entity that is not an exact (text, type) match becomes
one error row. Categories are assigned by fixed rules, in this order:

  json_error            the output was not strictly valid JSON (all its gold entities are missed)
  type_confusion        same text, different type
  boundary              same type, texts overlap in the sentence but differ (one contains the other
                        or they share tokens)
  boundary_and_type     overlapping text, different type
  spelling_or_hallucination  predicted text does not occur in the sentence at all
  missed                gold entity with no overlapping prediction
  false_positive        prediction with no overlapping gold entity

``multiword`` and ``gold_tokens`` columns allow slicing multi-word errors; the
CSV has an empty ``manual_note`` column for the human review (ambiguous names,
transliteration, annotation errors in gold).
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence

from ..utils.json_parser import parse_output


def _toks(s: str) -> set:
    return set(s.split())


def _overlap(a: str, b: str) -> bool:
    return a in b or b in a or bool(_toks(a) & _toks(b))


def categorise(test_rows: Sequence[Dict], gens: Sequence[Dict]) -> List[Dict]:
    errors = []
    for r, g in zip(test_rows, gens):
        p = parse_output(g["raw"])
        gold = Counter((e["text"], e["type"]) for e in r["entities"])
        pred = Counter((e["text"], e["type"]) for e in p.entities)
        common = gold & pred
        g_left = list((gold - common).elements())
        p_left = list((pred - common).elements())
        base = {"id": r["id"], "sentence": r["sentence"], "raw_output": g["raw"][:300]}
        if not p.strict_valid:
            for t, ty in g_left:
                errors.append({**base, "category": "json_error", "gold": f"{t}|{ty}", "pred": "",
                               "multiword": " " in t, "json_errors": ";".join(p.errors)})
            continue
        used_p = set()
        for gi, (gt, gty) in enumerate(g_left):
            match = None
            for pi, (pt, pty) in enumerate(p_left):
                if pi in used_p:
                    continue
                if pt == gt and pty != gty:
                    match, cat = pi, "type_confusion"; break
            if match is None:
                for pi, (pt, pty) in enumerate(p_left):
                    if pi not in used_p and _overlap(pt, gt):
                        match, cat = pi, ("boundary" if pty == gty else "boundary_and_type"); break
            if match is None:
                errors.append({**base, "category": "missed", "gold": f"{gt}|{gty}", "pred": "",
                               "multiword": " " in gt, "json_errors": ""})
            else:
                used_p.add(match)
                pt, pty = p_left[match]
                errors.append({**base, "category": cat, "gold": f"{gt}|{gty}", "pred": f"{pt}|{pty}",
                               "multiword": " " in gt or " " in pt, "json_errors": ""})
        for pi, (pt, pty) in enumerate(p_left):
            if pi in used_p:
                continue
            cat = "spelling_or_hallucination" if pt not in r["sentence"] else "false_positive"
            errors.append({**base, "category": cat, "gold": "", "pred": f"{pt}|{pty}",
                           "multiword": " " in pt, "json_errors": ""})
    return errors


def summarise(errors: List[Dict]) -> Dict:
    c = Counter(e["category"] for e in errors)
    mw = Counter(e["category"] for e in errors if e["multiword"])
    return {"total_error_rows": len(errors), "by_category": dict(c), "multiword_by_category": dict(mw),
            "multiword_total": sum(mw.values())}


def write_csv(errors: List[Dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "category", "gold", "pred", "multiword", "json_errors", "sentence", "raw_output", "manual_note"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for e in errors:
            w.writerow({**{k: e.get(k, "") for k in cols}, "manual_note": ""})

"""Evaluate raw generations against gold: entity metrics, JSON validity, cost."""
from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..data.bio_to_json import entities_to_json
from ..utils.json_parser import parse_output
from .bootstrap import bootstrap_ci
from .scorer import aggregate, sentence_counts


def evaluate_generations(test_rows: Sequence[Dict], gens: Sequence[Dict], tok=None,
                         n_boot: int = 1000, seed: int = 12345) -> Dict:
    if len(test_rows) != len(gens):
        raise ValueError(f"{len(test_rows)} test rows vs {len(gens)} generations")
    parsed = [parse_output(g["raw"]) for g in gens]
    gold = [r["entities"] for r in test_rows]
    strict_counts = [sentence_counts(g, p.entities) for g, p in zip(gold, parsed)]
    lenient_counts = [sentence_counts(g, p.salvaged) for g, p in zip(gold, parsed)]

    err = Counter(e for p in parsed for e in p.errors)
    n = len(parsed)
    n_invalid = sum(not p.strict_valid for p in parsed)
    halluc = sum(1 for p, r in zip(parsed, test_rows) for e in p.entities if e["text"] not in r["sentence"])
    n_pred = sum(len(p.entities) for p in parsed)
    validity = {
        "n_outputs": n, "n_strict_valid": n - n_invalid, "n_invalid": n_invalid,
        "invalid_rate": round(n_invalid / n, 4) if n else 0.0,
        "error_code_counts": dict(err),
        "valid_outputs_with_empty_entities": sum(1 for p in parsed if p.strict_valid and not p.entities),
        "gold_rows_with_empty_entities": sum(1 for g in gold if not g),
        "predicted_entities_not_substring_of_sentence": halluc,
        "predicted_entities_total": n_pred,
    }
    secs = [g.get("seconds", 0.0) for g in gens]
    cost = {"total_generation_seconds": round(sum(secs), 2),
            "avg_seconds_per_sentence": round(sum(secs) / n, 4) if n else 0.0,
            "avg_prompt_tokens": round(statistics.mean(g.get("n_prompt_tokens", 0) for g in gens), 2),
            "avg_generated_tokens": round(statistics.mean(g.get("n_gen_tokens", 0) for g in gens), 2)}
    if tok is not None:
        st = [len(tok(r["sentence"], add_special_tokens=False)["input_ids"]) for r in test_rows]
        cost["avg_tokenizer_tokens_per_test_sentence_all_rows"] = round(statistics.mean(st), 2)
        ne = [s for s, r in zip(st, test_rows) if r["sentence"]]
        cost["avg_tokenizer_tokens_per_nonempty_test_sentence"] = round(statistics.mean(ne), 2)
    return {
        "strict": aggregate(strict_counts),
        "lenient_salvaged": aggregate(lenient_counts),
        "json_validity": validity,
        "inference_cost": cost,
        "bootstrap_strict": bootstrap_ci(strict_counts, n_boot=n_boot, seed=seed),
    }


def write_predictions(test_rows, gens, out_path: Path, raw_path: Optional[Path] = None):
    """predictions.jsonl: one compact JSON per test row, original order.

    Invalid model outputs are written as {"entities":[]} (exactly what the scorer used
    under the strict policy); the raw text and error codes go to ``raw_path``.
    """
    assert len(test_rows) == len(gens)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for g in gens:
            f.write(entities_to_json(parse_output(g["raw"]).entities) + "\n")
    if raw_path:
        with open(raw_path, "w", encoding="utf-8") as f:
            for r, g in zip(test_rows, gens):
                p = parse_output(g["raw"])
                f.write(json.dumps({"id": r["id"], "sentence": r["sentence"], "gold": r["entities"],
                                    "raw": g["raw"], "strict_valid": p.strict_valid,
                                    "errors": p.errors, "pred": p.entities}, ensure_ascii=False) + "\n")


def validate_predictions_file(path: Path, n_expected: int) -> Dict:
    """Programmatic check of predictions.jsonl against the submission requirements."""
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    problems = []
    if len(lines) != n_expected:
        problems.append(f"expected {n_expected} lines, found {len(lines)}")
    for i, line in enumerate(lines):
        p = parse_output(line)
        if not p.strict_valid or line != line.strip() or "```" in line:
            problems.append(f"line {i + 1}: {p.errors or 'whitespace/fence'}")
    return {"path": str(path), "lines": len(lines), "expected": n_expected, "ok": not problems,
            "problems": problems[:20]}

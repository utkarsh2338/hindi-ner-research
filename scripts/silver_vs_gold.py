#!/usr/bin/env python
"""Post-hoc diagnostic: machine (silver) labels vs manual (gold) labels on identical sentences.

359 validation sentences also occur in the test split. Scoring the validation
(machine-projected) annotation against the test (manual) annotation of the
same sentence measures the label noise directly. Run AFTER the cleaning rules
were frozen (git commit 84d084e); its result was not used to change any rule,
threshold or hyper-parameter.

Writes results/silver_vs_gold.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.bio_to_json import bio_to_entities, repair_bio  # noqa: E402
from src.data.clean_dataset import trim_spans  # noqa: E402
from src.data.leakage_check import norm_key  # noqa: E402
from src.data.load_dataset import read_split  # noqa: E402
from src.evaluation.scorer import score  # noqa: E402


def main():
    val, test = read_split("validation"), read_split("test")
    tmap = {norm_key(r["tokens"]): r for r in test if r["tokens"]}
    pairs = [(v, tmap[norm_key(v["tokens"])]) for v in val if norm_key(v["tokens"]) in tmap]
    gold = [bio_to_entities(t["tokens"], t["tags"]) for _, t in pairs]
    silver_raw = [bio_to_entities(v["tokens"], v["tags"]) for v, _ in pairs]
    silver_trim = [bio_to_entities(v["tokens"], trim_spans(v["tokens"], repair_bio(v["tags"]))) for v, _ in pairs]
    same_tokens = sum(v["tokens"] == t["tokens"] for v, t in pairs)
    out = {"n_pairs": len(pairs), "pairs_with_identical_tokens": same_tokens,
           "silver_raw_vs_gold": score(gold, silver_raw),
           "silver_after_R3_R4_vs_gold": score(gold, silver_trim),
           "note": "diagnostic only; computed after rules were frozen; not used for any decision"}
    (ROOT / "results" / "silver_vs_gold.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    for k in ["silver_raw_vs_gold", "silver_after_R3_R4_vs_gold"]:
        print(k, {t: round(out[k][t]["f1"], 4) for t in ["PER", "ORG", "LOC", "overall_micro"]},
              "P", round(out[k]["overall_micro"]["precision"], 4), "R", round(out[k]["overall_micro"]["recall"], 4))
    print("pairs", len(pairs), "identical tokens", same_tokens)


if __name__ == "__main__":
    main()

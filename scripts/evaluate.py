#!/usr/bin/env python
"""Part 4: evaluate fine-tuned run(s) on the untouched test split.

For each run: load the checkpoint chosen on validation (checkpoint_selection.json),
generate on all 867 test rows, score, bootstrap, and write predictions. Then build
the comparison files (baseline vs fine-tuned, ablation, seeds).

    python scripts/evaluate.py --config configs/training.yaml --runs clean20k_seed42 unfiltered20k_seed42 clean20k_seed1234 \
        --main clean20k_seed42 --ablation unfiltered20k_seed42 --baseline results/baseline/few_shot
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.bootstrap import paired_bootstrap  # noqa: E402
from src.evaluation.error_analysis import categorise, summarise, write_csv  # noqa: E402
from src.evaluation.evaluate import (evaluate_generations, validate_predictions_file,  # noqa: E402
                                     write_predictions)
from src.evaluation.scorer import sentence_counts  # noqa: E402
from src.models.inference import device_info, generate_file, load_model  # noqa: E402
from src.utils.json_parser import parse_output  # noqa: E402


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def counts_for(test, gens):
    return [sentence_counts(r["entities"], parse_output(g["raw"]).entities) for r, g in zip(test, gens)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/training.yaml")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--main", required=True)
    ap.add_argument("--ablation")
    ap.add_argument("--baseline", default="results/baseline/few_shot")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = yaml.safe_load(open(ROOT / args.config))
    test = read_jsonl(ROOT / "data/processed/test.jsonl")
    res = ROOT / "results"
    out_root = ROOT / cfg["output_root"]
    all_gens, all_metrics = {}, {}
    for name in args.runs:
        run_dir = out_root / name
        sel = json.loads((run_dir / "checkpoint_selection.json").read_text())
        ck = run_dir / sel["best"]["checkpoint"]
        model, tok = load_model(cfg["model"], adapter=str(ck))
        gens = generate_file(model, tok, test, res / "runs" / name / "test_generations.jsonl",
                             batch_size=args.batch_size, max_new_tokens=cfg["max_new_tokens"])
        m = evaluate_generations(test, gens, tok=tok)
        meta = json.loads((run_dir / "training_meta.json").read_text())
        m["run"] = {"name": name, "selected_checkpoint": sel["best"], "device": device_info(),
                    "train_meta": {k: meta[k] for k in ("seed", "train_file", "n_train_features",
                                                        "total_optimizer_steps", "effective_batch_size",
                                                        "train_wall_seconds_this_session", "device", "params")}}
        (res / "runs" / name / "test_metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=2))
        all_gens[name], all_metrics[name] = gens, m
        del model
    # main run => official files
    main_m, main_g = all_metrics[args.main], all_gens[args.main]
    (res / "finetuned_metrics.json").write_text(json.dumps(main_m, ensure_ascii=False, indent=2))
    write_predictions(test, main_g, res / "predictions.jsonl", res / "predictions_with_raw.jsonl")
    check = validate_predictions_file(res / "predictions.jsonl", len(test))
    (res / "predictions_validation.json").write_text(json.dumps(check, indent=2))
    errs = categorise(test, main_g)
    write_csv(errs, res / "error_analysis.csv")
    (res / "error_analysis_summary.json").write_text(json.dumps(summarise(errs), indent=2))
    # baseline vs fine-tuned, paired bootstrap on the same resampled sentences
    base_g = read_jsonl(ROOT / f"{args.baseline}_generations.jsonl")
    base_g = sorted(base_g, key=lambda g: g["idx"])
    ci = {"baseline_vs_finetuned": paired_bootstrap(counts_for(test, base_g), counts_for(test, main_g)),
          "finetuned_bootstrap": main_m["bootstrap_strict"],
          "baseline_file": args.baseline}
    if args.ablation:
        ab_m = all_metrics[args.ablation]
        ab = {"cleaned": {"run": args.main, "strict": main_m["strict"], "json_validity": main_m["json_validity"]},
              "unfiltered": {"run": args.ablation, "strict": ab_m["strict"], "json_validity": ab_m["json_validity"]},
              "paired_bootstrap_unfiltered_to_cleaned": paired_bootstrap(
                  counts_for(test, all_gens[args.ablation]), counts_for(test, main_g))}
        (res / "ablation_results.json").write_text(json.dumps(ab, ensure_ascii=False, indent=2))
    seeds = {n: all_metrics[n]["strict"]["overall_micro"]["f1"] for n in args.runs}
    ci["per_run_test_micro_f1"] = seeds
    (res / "confidence_intervals.json").write_text(json.dumps(ci, ensure_ascii=False, indent=2))
    logging.info("predictions check: %s", check["ok"])


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Part 1: zero-/few-shot baseline of the pretrained model on the untouched test split.

    python scripts/run_baseline.py --config configs/baseline.yaml [--runs few_shot] [--limit N]
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.evaluate import evaluate_generations  # noqa: E402
from src.models.inference import device_info, generate_file, load_model  # noqa: E402
from src.utils.prompts import select_shots  # noqa: E402
from src.utils.reproducibility import set_seed  # noqa: E402


def read_jsonl(p):
    return [json.loads(l) for l in open(ROOT / p, encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--output-dir", help="override output_dir (e.g. results/baseline_gpu)")
    ap.add_argument("--batch-size", type=int)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cfg = yaml.safe_load(open(ROOT / args.config))
    set_seed(cfg["shot_seed"])
    test = read_jsonl(cfg["test_file"])
    if args.limit:
        test = test[: args.limit]
    pool = read_jsonl(cfg["shot_pool"])
    model, tok = load_model(cfg["model"])
    out_dir = ROOT / (args.output_dir or cfg["output_dir"])
    if args.batch_size:
        cfg["batch_size"] = args.batch_size
    for run in cfg["runs"]:
        if args.runs and run["name"] not in args.runs:
            continue
        shots = select_shots(pool, k=run["shots"], seed=cfg["shot_seed"]) if run["shots"] else None
        t0 = time.time()
        gens = generate_file(model, tok, test, out_dir / f"{run['name']}_generations.jsonl", shots=shots,
                             batch_size=cfg["batch_size"], max_new_tokens=cfg["max_new_tokens"])
        wall = time.time() - t0
        metrics = evaluate_generations(test, gens, tok=tok)
        metrics["run"] = {"name": run["name"], "model": cfg["model"], "shots": shots,
                          "device": device_info(), "wall_seconds_this_session": round(wall, 1),
                          "config": cfg}
        (out_dir / f"{run['name']}_metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        logging.info("%s micro-F1 = %.4f", run["name"], metrics["strict"]["overall_micro"]["f1"])


if __name__ == "__main__":
    main()

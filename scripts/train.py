#!/usr/bin/env python
"""Part 3: LoRA fine-tuning + validation-only checkpoint selection.

    python scripts/train.py --config configs/training.yaml --run clean20k_seed42
    python scripts/train.py --config configs/training.yaml --run clean20k_seed42 --select-only
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Must be set before torch initialises CUDA: lets the allocator grow segments instead of
# fragmenting, which matters for the variable-length batches used here.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.finetune import select_checkpoint, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/training.yaml")
    ap.add_argument("--run", required=True)
    ap.add_argument("--select-only", action="store_true")
    ap.add_argument("--limit-train", type=int, help="debug: use only the first N training rows")
    ap.add_argument("--force", action="store_true", help="re-run even if this run is already finished")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("src").setLevel(logging.INFO)  # our progress logs; silence hub/kernel chatter
    cfg = yaml.safe_load(open(ROOT / args.config))
    run = next(r for r in cfg["runs"] if r["name"] == args.run)
    out_root = ROOT / cfg["output_root"]
    done = out_root / run["name"] / "checkpoint_selection.json"
    if done.exists() and not args.force and not args.select_only:
        print(f"{run['name']} already finished (found {done}); skipping. Use --force to re-run.")
        print(json.dumps(json.loads(done.read_text())["best"], indent=2))
        return
    train_file = str(ROOT / run["train_file"])
    if args.limit_train:
        tmp = out_root / f"{args.run}_debug_train.jsonl"
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text("".join(open(train_file, encoding="utf-8").readlines()[: args.limit_train]), encoding="utf-8")
        train_file = str(tmp)
    if not args.select_only:
        train(cfg, run["name"], train_file, run["seed"], out_root)
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # free the training copy before loading the model for selection
    sel = select_checkpoint(cfg, out_root / run["name"], str(ROOT / cfg["val_select_file"]))
    print(json.dumps(sel["best"], indent=2))


if __name__ == "__main__":
    main()

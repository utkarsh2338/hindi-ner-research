#!/usr/bin/env python
"""Part 2 pipeline: inspect, analyse noise, check leakage, clean, convert, subset.

Usage:
    python scripts/prepare_data.py --sizes 5000 10000 20000 --seed 42

Outputs (all reproducible from the raw HF files):
    results/dataset_stats.json, results/leakage_report.json,
    results/label_noise_report.json, results/cleaning_log.json
    data/processed/*.jsonl, reports/figures/*.png
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.analyze_dataset import noise_report, split_stats  # noqa: E402
from src.data.bio_to_json import bio_to_entities, entities_to_json  # noqa: E402
from src.data.clean_dataset import clean_train, clean_validation  # noqa: E402
from src.data.leakage_check import exact_key, full_report, norm_key  # noqa: E402
from src.data.load_dataset import load_all  # noqa: E402

log = logging.getLogger("prepare_data")


def to_record(r):
    toks, tags = r["tokens"] or [], r["tags"] or []
    if len(toks) != len(tags):  # only possible in the untouched test split
        raise ValueError(f"{r['id']}: length mismatch")
    ents = bio_to_entities(toks, tags)
    return {"id": r["id"], "tokens": toks, "tags": list(tags), "sentence": " ".join(toks),
            "entities": ents, "target": entities_to_json(ents)}


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log.info("wrote %d rows -> %s", len(rows), path)


def dump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("wrote %s", path)


def figures(stats, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    names = ["train", "validation", "test", "train_clean"]
    colors = {"PER": "#3B6FB6", "ORG": "#D08C2E", "LOC": "#4C9A6A"}
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.25
    for i, t in enumerate(["PER", "ORG", "LOC"]):
        vals = [stats[n]["entity_type_share"].get(t, 0) * 100 for n in names]
        ax.bar([x + (i - 1) * w for x in range(len(names))], vals, w, label=t, color=colors[t])
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("Share of entities (%)")
    ax.set_title("Entity type distribution by split")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout(); fig.savefig(out_dir / "entity_type_share.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    for t in ["PER", "ORG", "LOC"]:
        d = stats["train"]["entity_length_tokens_by_type"][t]
        keys = ["1", "2", "3", "4", "5", "6+"]
        tot = sum(d.values())
        ax.plot(keys, [d.get(k, 0) / tot * 100 for k in keys], marker="o", label=t, color=colors[t])
    ax.set_xlabel("Entity length (tokens)"); ax.set_ylabel("% of entities of that type")
    ax.set_title("Entity length, raw train")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out_dir / "entity_length_train.png", dpi=150); plt.close(fig)


def sentence_length_figure(splits, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for name, color in [("train", "#3B6FB6"), ("validation", "#D08C2E"), ("test", "#4C9A6A")]:
        lens = [len(r["tokens"]) for r in splits[name] if r["tokens"]]
        ax.hist(lens, bins=range(0, 102, 2), density=True, histtype="step", lw=1.6, label=name, color=color)
    ax.set_xlabel("Sentence length (tokens)"); ax.set_ylabel("Density")
    ax.set_title("Sentence length distribution")
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(out_dir / "sentence_length.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[5000, 10000, 20000])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-select", type=int, default=500)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "processed")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    t0 = time.time()
    res = ROOT / "results"

    splits = load_all()
    stats = {k: split_stats(v) for k, v in splits.items()}

    dump(res / "leakage_report.json", full_report(splits))
    dump(res / "label_noise_report.json", noise_report(splits["train"]))

    train_c, rl = clean_train(splits["train"], splits["test"], splits["validation"])
    val_c, vl = clean_validation(splits["validation"], splits["test"])
    dump(res / "cleaning_log.json", {"train": rl.rules, "validation": vl.rules})
    stats["train_clean"] = split_stats(train_c)
    stats["validation_clean"] = split_stats(val_c)
    dump(res / "dataset_stats.json", stats)
    figures(stats, ROOT / "reports" / "figures")
    sentence_length_figure(splits, ROOT / "reports" / "figures")

    # unfiltered pool for the ablation: raw train minus leakage only (evaluation integrity,
    # not a cleaning decision), so both arms are equally free of test sentences
    held = [r for r in splits["test"] + splits["validation"] if r["tokens"]]
    ek, nk = {exact_key(r["tokens"]) for r in held}, {norm_key(r["tokens"]) for r in held}
    raw_pool = [r for r in splits["train"]
                if exact_key(r["tokens"]) not in ek and norm_key(r["tokens"]) not in nk]

    rng = random.Random(args.seed)
    clean_order = list(range(len(train_c))); rng.shuffle(clean_order)
    rng = random.Random(args.seed)
    raw_order = list(range(len(raw_pool))); rng.shuffle(raw_order)
    subsets = {}
    for n in sorted(args.sizes):  # nested: 5k is a prefix of 10k is a prefix of 20k
        c = [to_record(train_c[i]) for i in clean_order[:n]]
        u = [to_record(raw_pool[i]) for i in raw_order[:n]]
        write_jsonl(args.out / f"train_clean_{n}.jsonl", c)
        write_jsonl(args.out / f"train_unfiltered_{n}.jsonl", u)
        subsets[n] = {"clean": split_stats(c), "unfiltered": split_stats(u)}

    write_jsonl(args.out / "train_clean_full.jsonl", [to_record(r) for r in train_c])
    val_records = [to_record(r) for r in val_c]
    write_jsonl(args.out / "validation_clean.jsonl", val_records)
    rng = random.Random(args.seed)
    write_jsonl(args.out / f"validation_select_{args.val_select}.jsonl",
                rng.sample(val_records, args.val_select))
    # test: untouched, original order, every row kept (including empty rows)
    write_jsonl(args.out / "test.jsonl", [to_record(r) for r in splits["test"]])

    dump(res / "subset_stats.json", {str(k): v for k, v in subsets.items()})
    log.info("done in %.1f s", time.time() - t0)


if __name__ == "__main__":
    main()

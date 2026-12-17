#!/usr/bin/env python
"""Collect training/validation loss and validation F1 per checkpoint for every run.

    python scripts/plot_training.py --runs clean20k_seed42 unfiltered20k_seed42 clean20k_seed1234
Writes results/training_history.json and reports/figures/training_curves.png.
"""
import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/training.yaml")
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config))
    eff = cfg["per_device_batch_size"] * cfg["gradient_accumulation_steps"]
    hist = {}
    for run in args.runs:
        d = ROOT / cfg["output_root"] / run
        meta = json.loads((d / "training_meta.json").read_text())
        logs = meta["log_history"]
        sel = json.loads((d / "checkpoint_selection.json").read_text()) if (d / "checkpoint_selection.json").exists() else None
        hist[run] = {
            "train_loss": [(h["step"], h["loss"]) for h in logs if "loss" in h],
            "val_loss": [(h["step"], h["eval_loss"]) for h in logs if "eval_loss" in h],
            "val_f1": [(c["step"], c["val_micro_f1"]) for c in sel["checkpoints"]] if sel else [],
            "selected": sel["best"] if sel else None, "effective_batch": eff,
            "device": meta.get("device"), "train_wall_seconds": meta.get("train_wall_seconds_this_session"),
            "gpu_peak_memory_gb": meta.get("gpu_peak_memory_gb"), "seed": meta.get("seed"),
        }
    out = ROOT / "results" / "training_history.json"
    out.write_text(json.dumps(hist, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for run, h in hist.items():
        ex = lambda pts: [s * eff for s, _ in pts]  # noqa: E731 examples seen
        axes[0].plot(ex(h["train_loss"]), [v for _, v in h["train_loss"]], lw=1, label=run)
        axes[1].plot(ex(h["val_loss"]), [v for _, v in h["val_loss"]], marker="o", label=run)
        if h["val_f1"]:
            axes[2].plot(ex(h["val_f1"]), [100 * v for _, v in h["val_f1"]], marker="o", label=run)
    for ax, t in zip(axes, ["Training loss", "Validation loss (1,000 rows)", "Validation micro-F1 % (500 rows)"]):
        ax.set_title(t); ax.set_xlabel("Training examples seen"); ax.spines[["top", "right"]].set_visible(False)
    axes[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    (ROOT / "reports" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "reports" / "figures" / "training_curves.png", dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()

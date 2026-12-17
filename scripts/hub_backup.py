#!/usr/bin/env python
"""Back up / restore training outputs to a PRIVATE Hugging Face repo.

Kaggle and Colab sessions are wiped when they end (Kaggle: 12 h limit). After each
run the notebook pushes outputs/<run> and results/ here; at the start of a new
session it pulls them back so finished runs are skipped and unfinished ones resume
from their last checkpoint.

    python scripts/hub_backup.py push --user shukla14 --run clean20k_seed42
    python scripts/hub_backup.py pull --user shukla14
Requires HF_TOKEN with write access.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_NAME = "hindi-ner-checkpoints"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "pull"])
    ap.add_argument("--user", required=True)
    ap.add_argument("--run", help="run name to push (outputs/<run>); results/ is always pushed")
    args = ap.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN not set: backup skipped")
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi(token=token)
    repo = f"{args.user}/{REPO_NAME}"
    if args.action == "push":
        api.create_repo(repo, private=True, exist_ok=True)
        if args.run and (ROOT / "outputs" / args.run).exists():
            api.upload_folder(repo_id=repo, folder_path=str(ROOT / "outputs" / args.run),
                              path_in_repo=f"outputs/{args.run}", commit_message=f"backup {args.run}")
        if (ROOT / "results").exists():
            api.upload_folder(repo_id=repo, folder_path=str(ROOT / "results"), path_in_repo="results",
                              commit_message="backup results")
        print(f"backed up to https://huggingface.co/{repo} (private)")
    else:
        if not api.repo_exists(repo):
            print("no backup yet; starting fresh")
            return
        snapshot_download(repo, local_dir=str(ROOT), token=token)
        print("restored outputs/ and results/ from", repo)


if __name__ == "__main__":
    main()

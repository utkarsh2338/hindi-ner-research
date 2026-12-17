"""Load ai4bharat/naamapadam (hi) from the raw files on the Hugging Face Hub.

Why not ``datasets.load_dataset("ai4bharat/naamapadam", "hi")``? The repo ships
a loading *script* (naamapadam.py); ``datasets`` >= 4.0 no longer executes
dataset scripts. We therefore download the same zip the script uses
(data/hi_IndicNER_v1.0.zip) and parse the JSONL files exactly as the script
does (keys ``words`` and ``ner``).

Each record is returned as {"id": "<split>-<line>", "tokens": [...], "tags": [...]}.
"""
from __future__ import annotations

import json
import logging
import os
import zipfile
from pathlib import Path
from typing import Dict, List

log = logging.getLogger(__name__)

REPO_ID = "ai4bharat/naamapadam"
ZIP_FILE = "data/hi_IndicNER_v1.0.zip"
SPLIT_FILES = {"train": "hi_train.json", "validation": "hi_val.json", "test": "hi_test.json"}
DEFAULT_DIR = Path(os.environ.get("NER_DATA_DIR", Path(__file__).resolve().parents[2] / "data" / "raw"))


def download_raw(data_dir: Path = DEFAULT_DIR, revision: str = "main") -> Path:
    """Download and extract the Hindi zip once; return the extraction dir."""
    data_dir = Path(data_dir)
    out = data_dir / "hi"
    if all((out / f).exists() for f in SPLIT_FILES.values()):
        return out
    from huggingface_hub import hf_hub_download  # lazy import

    data_dir.mkdir(parents=True, exist_ok=True)
    zpath = hf_hub_download(REPO_ID, ZIP_FILE, repo_type="dataset", revision=revision,
                            local_dir=str(data_dir))
    log.info("extracting %s", zpath)
    with zipfile.ZipFile(zpath) as zf:
        for member in zf.namelist():  # guard against path traversal
            if member.startswith("/") or ".." in Path(member).parts:
                raise RuntimeError(f"unsafe path in zip: {member}")
        zf.extractall(data_dir)
    return out


def read_split(split: str, data_dir: Path = DEFAULT_DIR) -> List[Dict]:
    path = download_raw(data_dir) / SPLIT_FILES[split]
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                log.warning("%s line %d: invalid JSON", split, i)
                continue
            rows.append({"id": f"{split}-{i}", "tokens": d.get("words"), "tags": d.get("ner")})
    if bad:
        log.warning("%s: %d unparsable lines", split, bad)
    log.info("%s: %d rows from %s", split, len(rows), path)
    return rows


def load_all(data_dir: Path = DEFAULT_DIR) -> Dict[str, List[Dict]]:
    return {s: read_split(s, data_dir) for s in SPLIT_FILES}

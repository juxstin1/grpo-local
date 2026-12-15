"""Fetch pinned public SWE-Gym inputs only; no execution or model calls."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import uuid

import requests

HERE = Path(__file__).resolve().parent
DATA_REV = "bb94ed9e39bbeb96a7fcbfb533b80f25a7fd59cb"
EVAL_REV = "242429c188fcfd06aad13fce9a54d450470bf0ac"
DATASET = "SWE-Gym/SWE-Gym"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(url, dest):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".partial-" + uuid.uuid4().hex)
    with requests.get(url, stream=True, timeout=(15, 90)) as response:
        response.raise_for_status()
        with partial.open("xb") as out:
            for chunk in response.iter_content(1024 * 1024):
                out.write(chunk)
    partial.rename(dest)


def main():
    output = HERE / "source" / "provenance.json"
    if output.exists():
        manifest = json.loads(output.read_text(encoding="utf-8"))
        for rel, item in manifest["files"].items():
            if sha(HERE / rel) != item["sha256"]:
                raise ValueError(f"Source hash mismatch: {rel}")
        print("Existing pinned source snapshot verified")
        return
    sources = {
        "source/train.parquet": f"https://huggingface.co/datasets/{DATASET}/resolve/{DATA_REV}/data/train-00000-of-00001.parquet",
        "source/DATASET_CARD.md": f"https://huggingface.co/datasets/{DATASET}/raw/{DATA_REV}/README.md",
        "vendor/LICENSE": f"https://raw.githubusercontent.com/SWE-Gym/SWE-Bench-Fork/{EVAL_REV}/LICENSE",
    }
    for name in ("constants", "grading", "log_parsers", "test_spec", "dockerfiles", "utils"):
        sources[f"vendor/swebench/harness/{name}.py"] = (
            f"https://raw.githubusercontent.com/SWE-Gym/SWE-Bench-Fork/{EVAL_REV}/swebench/harness/{name}.py")
    manifest = dict(dataset=DATASET, dataset_revision=DATA_REV, evaluator_repository="SWE-Gym/SWE-Bench-Fork",
                    evaluator_revision=EVAL_REV, files={})
    for rel, url in sources.items():
        dest = HERE / rel
        fetch(url, dest)
        manifest["files"][rel] = dict(url=url, sha256=sha(dest), bytes=dest.stat().st_size)
        print(f"Fetched {rel}: {dest.stat().st_size} bytes", flush=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

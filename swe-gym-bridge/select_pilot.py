"""Create a pinned, repository-disjoint integration pilot, not a benchmark score."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

import pyarrow.parquet as pq
import requests

from fetch_source import DATA_REV, EVAL_REV, HERE, sha

REPOS = {"facebookresearch/hydra": "train_candidate",
         "pydantic/pydantic": "development", "iterative/dvc": "evaluation_candidate"}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def registry_image(session, name):
    repo = "xingyaoww/sweb.eval.x86_64." + name.replace("__", "_s_").lower()
    url = f"https://hub.docker.com/v2/repositories/{repo}/tags/latest"
    response = session.get(url, timeout=30)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    info = response.json()
    image = next((i for i in info["images"] if i.get("architecture") == "amd64" and i.get("os") == "linux"), None)
    if not image:
        return None
    token = session.get("https://auth.docker.io/token",
                        params={"service": "registry.docker.io", "scope": f"repository:{repo}:pull"}, timeout=30)
    token.raise_for_status()
    response = session.get(f"https://registry-1.docker.io/v2/{repo}/manifests/{image['digest']}",
                           headers={"Authorization": "Bearer " + token.json()["token"],
                                    "Accept": "application/vnd.docker.distribution.manifest.v2+json,application/vnd.oci.image.manifest.v1+json"}, timeout=30)
    response.raise_for_status()
    actual = "sha256:" + hashlib.sha256(response.content).hexdigest()
    if actual != image["digest"]:
        raise ValueError(f"Registry manifest checksum mismatch: {repo}")
    return dict(repository=repo, digest=image["digest"], reference=f"{repo}@{image['digest']}",
                compressed_bytes=info["full_size"], layers=response.json()["layers"], tag_metadata_url=url)


def main():
    target = HERE / "pilot.json"
    if target.exists():
        raise FileExistsError("Pilot manifest is immutable; choose a new version rather than overwriting it")
    source = json.loads((HERE / "source/provenance.json").read_text(encoding="utf-8"))
    if sha(HERE / "source/train.parquet") != source["files"]["source/train.parquet"]["sha256"]:
        raise ValueError("Dataset snapshot changed")
    rows = pq.read_table(HERE / "source/train.parquet").to_pylist()
    candidates = [r for r in rows if r["repo"] in REPOS and r["PASS_TO_PASS"]
                  and 1 <= len(r["FAIL_TO_PASS"]) <= 12
                  and 2 <= len(re.findall(r"^diff --git ", r["patch"], re.M)) <= 5
                  and len(r["patch"]) < 16000 and 0 < len(r["problem_statement"]) < 10000]
    session = requests.Session()
    items, judge_rows, rejections = [], [], []
    for repo, split in REPOS.items():
        available = [r for r in candidates if r["repo"] == repo]
        versions = Counter(r["version"] for r in available)
        # Prefer a shared environment version to reduce image duplication.
        versions = sorted(versions, key=lambda v: (-versions[v], v))
        selected = []
        for version in versions:
            options = sorted((r for r in available if r["version"] == version),
                             key=lambda r: hashlib.sha256(r["instance_id"].encode()).hexdigest())
            for row in options:
                image = registry_image(session, row["instance_id"])
                if image is None:
                    rejections.append(dict(instance_id=row["instance_id"], reason="no-public-linux-amd64-image"))
                    continue
                selected.append(row)
                item = {k: row[k] for k in ("instance_id", "repo", "version", "base_commit", "created_at")}
                item.update(split=split, source_row_sha256=hashlib.sha256(canonical(row)).hexdigest(),
                            prompt_sha256=hashlib.sha256(row["problem_statement"].encode()).hexdigest(),
                            f2p_count=len(row["FAIL_TO_PASS"]), p2p_count=len(row["PASS_TO_PASS"]),
                            changed_file_count=len(re.findall(r"^diff --git ", row["patch"], re.M)),
                            image=image)
                items.append(item)
                judge_rows.append(row)
                print(f"Selected {row['instance_id']} ({split}), image compressed {image['compressed_bytes']/1024**3:.2f} GiB", flush=True)
                if len(selected) == 4:
                    break
            if len(selected) == 4:
                break
        if len(selected) != 4:
            raise ValueError(f"Only {len(selected)} eligible tasks with public images for {repo}")
    layers = {layer["digest"]: layer["size"] for i in items for layer in i["image"]["layers"]}
    manifest = dict(schema_version=1, scope="integration_pilot_not_an_official_benchmark",
                    training_release=False, evaluation_sealed=False,
                    dataset="SWE-Gym/SWE-Gym", dataset_revision=DATA_REV,
                    evaluator_revision=EVAL_REV, dataset_license="MIT", evaluator_license="MIT",
                    split_policy="Whole repository; all pilot tasks are integration-only until separately released. No benchmark test items.",
                    selection_policy=dict(max_fail_to_pass=12, min_pass_to_pass=1, changed_files=[2, 5],
                                          max_patch_chars_exclusive=16000, max_prompt_chars_exclusive=10000,
                                          order="Repository version by eligible count, then SHA256(instance_id)",
                                          model_outcomes_used=False),
                    unique_compressed_layer_bytes=sum(layers.values()), items=items,
                    rejected=rejections)
    judge = HERE / "judge"
    judge.mkdir(exist_ok=True)
    private = judge / "instances.json"
    private.write_text(json.dumps(judge_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest["judge_rows_sha256"] = sha(private)
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Pinned {len(items)} tasks; {len(layers)} unique compressed layers, {sum(layers.values())/1024**3:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()

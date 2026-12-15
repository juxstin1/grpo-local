# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Opt-in open-orders curriculum; frozen v1 tasks and graders remain unchanged."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import csv
from decimal import Decimal
import io
import json
from pathlib import Path
import random

import training_pool_v1 as pool
from reward_contract import InvalidReward

ROOT = pool.ROOT
SCHEMA = "public-contract-curriculum-v1"
ORDER_ROOT = pool.TEMPLATES[2]
MIX = (1, 2, 1, 2, 3)


def rung_for(spec):
    return spec.get("rung", 3) if spec["root_id"] == ORDER_ROOT else None


def make_instance(rung, index):
    if (
        type(rung) is not int
        or rung not in (1, 2)
        or type(index) is not int
        or not 0 <= index < 32
    ):
        raise InvalidReward("unknown curriculum rung or index")
    spec = pool.make_instance(ORDER_ROOT, index)
    old_tag = str(spec["seed"])
    seed = (202000 + rung * 100000) + index
    tag = str(seed)
    # Identifiers change together; all instructions and contract kinds stay fixed.
    spec = json.loads(json.dumps(spec).replace(old_tag, tag))
    spec.update(
        seed=seed,
        name="train-" + tag,
        instance_id=SCHEMA + "/" + tag,
        rung=rung,
        initial_dirs=["reports"],
    )
    source = next(p for p in spec["files"] if p.endswith(".csv"))
    rows = list(csv.DictReader(io.StringIO(spec["files"][source])))
    latest = {}
    for row in rows:
        if row["order_id"] not in latest or int(row["revision"]) > int(
            latest[row["order_id"]]["revision"]
        ):
            latest[row["order_id"]] = row
    cancelled = sorted(latest)[1] if rung == 2 else None
    for row in rows:
        # Distinct numeric substance avoids identifier-only duplicates of v1/eval.
        row["quantity"] = str(int(row["quantity"]) + rung * 23)
        row["unit_usd"] = (
            f"{Decimal(row['unit_usd']) + Decimal(rung * 107 + index * 3):.2f}"
        )
        row["status"] = (
            "cancelled"
            if row is latest[row["order_id"]] and row["order_id"] == cancelled
            else "open"
        )
    random.Random(seed).shuffle(rows)
    columns = ["order_id", "revision", "status", "quantity", "unit_usd"]
    spec["files"][source] = pool.table(columns, [[r[c] for c in columns] for r in rows])
    selected = []
    total = Decimal(0)
    for order, row in sorted(latest.items()):
        if row["status"] == "open":
            amount = int(row["quantity"]) * Decimal(row["unit_usd"])
            selected.append({"order_id": order, "total_usd": f"{amount:.2f}"})
            total += amount
    output = next(iter(spec["contract"]["outputs"].values()))
    output["expected"] = {"orders": selected, "total_usd": f"{total:.2f}"}
    return spec


def generate():
    return pool.generate() + [make_instance(r, i) for r in (1, 2) for i in range(32)]


def audit(tasks):
    original = pool.generate()
    evaluation = pool.read_json(ROOT / "suite-v2/tasks.json")["tasks"]
    pool.audit(original, evaluation)
    if tasks != generate():
        raise InvalidReward(
            "curriculum differs from deterministic tasks, including frozen v1 records"
        )
    for field in ("seed", "instance_id", "name"):
        values = [s[field] for s in tasks]
        if len(set(values)) != len(values) or set(values) & {
            s[field] for s in evaluation if field in s
        }:
            raise InvalidReward("curriculum identity overlap: " + field)
    for signature in (pool.exact_signature, pool.semantic_signature):
        values = [signature(s) for s in tasks]
        if len(set(values)) != len(values) or set(values) & {
            signature(s) for s in evaluation
        }:
            raise InvalidReward("curriculum exact or normalized overlap")
    for spec in tasks:
        pool.R.validate_spec(spec)
    return dict(
        instances=len(tasks),
        frozen_instances=len(original),
        exact_overlap=0,
        semantic_overlap=0,
        open_orders_rungs={"1": 32, "2": 32, "3": 32},
    )


def bindings():
    names = (
        "training_curriculum.py",
        "training_runtime.py",
        "grpo_q4.py",
        "reward_profile.py",
        "reward_contract_v4.py",
        "reward_contract_v5.py",
        "graded_reward_v4.py",
        "graded_reward_v5.py",
        "final_line_v4.py",
        "final_line_v5.py",
        "reply_cleanup_v1.py",
        "work_contract.py",
    )
    return {
        **pool.bindings(),
        **{"ops/" + n: pool.digest((ROOT / "ops" / n).read_bytes()) for n in names},
    }


def build(output):
    output = Path(output)
    tasks = generate()
    overlap = audit(tasks)
    output.mkdir(parents=True, exist_ok=False)
    raw = pool.canonical({"schema": SCHEMA, "tasks": tasks}) + b"\n"
    (output / "tasks.json").write_bytes(raw)
    manifest = dict(
        schema=SCHEMA,
        pool_file="tasks.json",
        pool_sha256=pool.digest(raw),
        evaluation_sha256=pool.digest((ROOT / "suite-v2/tasks.json").read_bytes()),
        bindings=bindings(),
        overlap=overlap,
        order_cycle=list(MIX),
        model_run_authorized=False,
    )
    (output / "registry.json").write_bytes(pool.canonical(manifest) + b"\n")
    return manifest


def load_registry(path):
    path = Path(path).absolute()
    for p in (path, *path.parents, path.parent / "tasks.json"):
        if p.is_symlink() or p.is_junction():
            raise InvalidReward("curriculum links prohibited")
    manifest = pool.read_json(path)
    raw = (path.parent / "tasks.json").read_bytes()
    if (
        manifest.get("schema") != SCHEMA
        or manifest.get("pool_file") != "tasks.json"
        or manifest.get("order_cycle") != list(MIX)
        or manifest.get("pool_sha256") != pool.digest(raw)
        or manifest.get("evaluation_sha256")
        != pool.digest((ROOT / "suite-v2/tasks.json").read_bytes())
        or manifest.get("bindings") != bindings()
    ):
        raise InvalidReward("curriculum registry or source binding mismatch")
    document = pool.R.strict_json(raw.decode("utf-8"))
    if document.get("schema") != SCHEMA or audit(document["tasks"]) != manifest.get(
        "overlap"
    ):
        raise InvalidReward("curriculum audit mismatch")
    return copy.deepcopy(document["tasks"])


class Schedule:
    def __init__(self, tasks):
        self.buckets = {}
        for spec in tasks:
            self.buckets.setdefault((spec["root_id"], rung_for(spec)), []).append(spec)
        self.counts = Counter()
        self.index = 0

    def next(self):
        root = pool.TEMPLATES[self.index % len(pool.TEMPLATES)]
        cycle = self.index // len(pool.TEMPLATES)
        key = (root, MIX[cycle % len(MIX)] if root == ORDER_ROOT else None)
        bucket = self.buckets[key]
        spec = copy.deepcopy(bucket[self.counts[key] % len(bucket)])
        self.counts[key] += 1
        self.index += 1
        return "contract_v1", spec


def initialize(spec, root):
    """Called only after exact admitted-member validation, before tool execution."""
    if spec.get("initial_dirs"):
        if spec.get("initial_dirs") != ["reports"] or rung_for(spec) not in (1, 2):
            raise InvalidReward("unexpected initial directories")
        destination = Path(root) / "reports"
        if destination.is_symlink() or destination.is_junction():
            raise InvalidReward("initial directory must not be a link")
        destination.mkdir(exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(build(parser.parse_args().output)["overlap"]))

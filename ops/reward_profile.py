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

"""Offline reward diagnostics from declared groups and explicit attempt identities.

Reports confer no reward, replay eligibility, or permission to execute models.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys
from threading import Lock

from reward_contract import strict_json
from training_curriculum import rung_for

SCHEMA = "grpo-attempt-ledger-v1"
LOCK = Lock()


def append(path, record):
    if path is not None:
        line = json.dumps({"schema": SCHEMA, **record}, allow_nan=False)
        with LOCK, Path(path).open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def declare(path, *, step, group_id, spec, policy, expected_attempts):
    append(
        path,
        dict(
            kind="group",
            step=step,
            group_id=group_id,
            task_id=spec["instance_id"],
            root_id=spec["root_id"],
            rung=rung_for(spec),
            policy=policy,
            expected_attempts=expected_attempts,
        ),
    )


def run_attempt(call, *, path, step, group_id, attempt_id, validate=None):
    if path is None:
        return call()
    result = None
    invalid_reason = None
    try:
        result = call()
        if validate is not None:
            from dynamic_sampling import InvalidEpisode

            try:
                validate(result)
            except InvalidEpisode as exc:
                invalid_reason = str(exc)
        return result
    finally:
        error = sys.exc_info()[0]
        valid = result is not None and invalid_reason is None and error is None
        # Backend/parse/log-prob exceptions propagate. They never become zero rewards.
        append(
            path,
            dict(
                kind="attempt",
                step=step,
                group_id=group_id,
                attempt_id=attempt_id,
                status="valid" if valid else "invalid",
                reward=result["reward"] if valid else None,
                failure_reason=result.get("reason")
                if valid
                else (invalid_reason or (error.__name__ if error else "no-result")),
                generated_tokens=sum(len(s["gen_ids"]) for s in result.get("seqs", []))
                if valid
                else None,
            ),
        )


def profile(records, *, allow_partial=False):
    groups, attempts = {}, {}
    for record in records:
        if record.get("schema") != SCHEMA:
            raise ValueError("unsupported ledger schema")
        step, group = record.get("step"), record.get("group_id")
        if type(step) is not int or step < 0 or not isinstance(group, str) or not group:
            raise ValueError("invalid group identity")
        key = (step, group)
        if record.get("kind") == "group":
            expected = record.get("expected_attempts")
            if type(expected) is not int or expected < 1:
                raise ValueError("invalid expected attempt count")
            if any(
                not isinstance(record.get(k), str) or not record[k]
                for k in ("task_id", "root_id", "policy")
            ):
                raise ValueError("missing group task/policy identity")
            if record.get("rung") is not None and (
                type(record["rung"]) is not int or record["rung"] not in (1, 2, 3)
            ):
                raise ValueError("invalid rung")
            if key in groups:
                prior = groups[key]
                if (
                    any(
                        prior[k] != record[k]
                        for k in ("task_id", "root_id", "policy", "rung")
                    )
                    or expected < prior["expected_attempts"]
                ):
                    raise ValueError("conflicting group declaration")
            groups[key] = record
        elif record.get("kind") == "attempt":
            identity = record.get("attempt_id")
            if not isinstance(identity, str) or not identity or identity in attempts:
                raise ValueError("missing or duplicate attempt identity")
            reward, status = record.get("reward"), record.get("status")
            if status == "valid":
                if (
                    type(reward) not in (int, float)
                    or not math.isfinite(reward)
                    or reward not in (0, 0.9, 1)
                ):
                    raise ValueError("invalid scored reward")
                tokens = record.get("generated_tokens")
                if type(tokens) is not int or tokens < 0:
                    raise ValueError("invalid generated token count")
            elif (
                status != "invalid"
                or reward is not None
                or not record.get("failure_reason")
                or record.get("generated_tokens") is not None
            ):
                raise ValueError(
                    "invalid attempt cannot carry a reward or invented token count"
                )
            attempts[identity] = record
        else:
            raise ValueError("unsupported ledger record")
    if not groups:
        raise ValueError("no declared groups")
    grouped = defaultdict(list)
    for record in attempts.values():
        key = (record["step"], record["group_id"])
        if key not in groups:
            raise ValueError("attempt references undeclared group")
        grouped[key].append(record)
    output = []
    buckets = {}
    for key, group in sorted(groups.items()):
        rows = grouped[key]
        missing = group["expected_attempts"] - len(rows)
        if missing < 0 or (missing and not allow_partial):
            raise ValueError("extra or missing attempts in " + group["group_id"])
        valid = [r for r in rows if r["status"] == "valid"]
        rewards = [r["reward"] for r in valid]
        invalid = len(rows) - len(valid)
        if missing or invalid:
            classification = "incomplete"
        elif len(rewards) < 2:
            classification = "insufficient"
        elif len(set(rewards)) > 1:
            classification = "mixed"
        else:
            classification = {
                0: "flat-failure",
                0.9: "flat-partial",
                1: "flat-success",
            }[rewards[0]]
        row = dict(
            step=key[0],
            group_id=key[1],
            task_id=group["task_id"],
            root_id=group["root_id"],
            rung=group["rung"],
            policy=group["policy"],
            expected=group["expected_attempts"],
            valid=len(valid),
            invalid=invalid,
            missing=missing,
            classification=classification,
            reward_mean=sum(rewards) / len(rewards) if rewards else None,
            generated_tokens=sum(r["generated_tokens"] for r in valid),
            reasons=dict(
                Counter(str(r["failure_reason"]) for r in rows if r["failure_reason"])
            ),
        )
        output.append(row)
        bucket_key = (group["root_id"], group["rung"], group["policy"])
        bucket = buckets.setdefault(
            bucket_key,
            dict(
                root_id=bucket_key[0],
                rung=bucket_key[1],
                policy=bucket_key[2],
                groups=0,
                valid=0,
                invalid=0,
                missing=0,
                generated_tokens=0,
                reward_sum=0.0,
                classifications=Counter(),
            ),
        )
        bucket["groups"] += 1
        for field in ("valid", "invalid", "missing", "generated_tokens"):
            bucket[field] += row[field]
        bucket["reward_sum"] += sum(rewards)
        bucket["classifications"][classification] += 1
    for bucket in buckets.values():
        total = bucket.pop("reward_sum")
        bucket["reward_mean"] = total / bucket["valid"] if bucket["valid"] else None
    return dict(
        schema="grpo-reward-profile-v1",
        diagnostic_only=True,
        groups=output,
        by_root_rung=list(buckets.values()),
        total_groups=len(output),
        valid_attempts=sum(g["valid"] for g in output),
        invalid_attempts=sum(g["invalid"] for g in output),
        missing_attempts=sum(g["missing"] for g in output),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    records = [
        strict_json(line)
        for line in args.attempts.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    result = profile(records, allow_partial=args.allow_partial)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()

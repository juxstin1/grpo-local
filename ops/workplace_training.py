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

"""Explicit workplace-pool admission and native-token trainer episode adapter."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import training_runtime
from reward_contract import InvalidReward, strict_json
from workplace_env import Task, WorkplaceEnv, make_email_calendar_task, tool_schemas

ROOT = Path(__file__).resolve().parents[1]
FAMILY = "workplace_v1"
POLICY = "workplace-state-delivery-v1"
SCHEMA = "public-workplace-pool-v1"
SYSTEM = (
    "Operate only on the simulated workplace tools advertised for this episode. "
    "Follow the user's request, inspect the email, preserve unrelated state, and check tool results. "
    "Times are UTC. Do not claim real email delivery: all effects are simulated. "
    "When the requested changes have succeeded, finish with exactly DONE. "
    "If unable to complete, state the blocker; never claim success."
)
FINAL_SYSTEM = (
    SYSTEM
    + "\nTools are unavailable in this final reply. Do not request another tool call."
)
BOUND_FILES = (
    "workplace_env.py",
    "workplace_training.py",
    "grpo_q4.py",
    "training_runtime.py",
    "training_curriculum.py",
    "reward_profile.py",
    "dynamic_sampling.py",
    "bounded_sampling.py",
    "actor_training.py",
    "portable_objectives.py",
    "portable_advantages.py",
    "reward_contract.py",
    "final_line_v3.py",
    "reply_cleanup_v1.py",
    "q4_bf16_gap2.py",
    "run_policy.py",
)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def bindings() -> dict[str, str]:
    return {
        "ops/" + name: digest((ROOT / "ops" / name).read_bytes())
        for name in BOUND_FILES
    }


def chat_tools() -> list[dict]:
    return [
        {"type": "function", "function": {k: v for k, v in tool.items() if k != "type"}}
        for tool in tool_schemas()
    ]


def prompt_metadata() -> dict:
    return {
        "profile": POLICY,
        "system_sha256": digest(SYSTEM.encode()),
        "final_system_sha256": digest(FINAL_SYSTEM.encode()),
        "tools_sha256": digest(canonical(chat_tools())),
    }


def task_spec(seed: int) -> dict:
    task = make_email_calendar_task(seed, split="train")
    return {
        "seed": seed,
        "name": task.id,
        "instance_id": task.id,
        "root_id": "email-calendar-v1",
        "role": "training-pool",
        "task": task.to_record(),
    }


def _seeds(value: object, label: str) -> list[int]:
    if (
        not isinstance(value, list)
        or not 1 <= len(value) <= 4096
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in value)
        or len(set(value)) != len(value)
    ):
        raise InvalidReward(label + " requires 1..4096 distinct unsigned 32-bit seeds")
    return value


def build_registry(
    path: Path, *, train_seeds: list[int], excluded_seeds: list[int]
) -> dict:
    """Write a fresh explicit public pool; never overwrite or authorize model use."""
    training, excluded = (
        _seeds(train_seeds, "train_seeds"),
        _seeds(excluded_seeds, "excluded_seeds"),
    )
    if set(training) & set(excluded):
        raise InvalidReward("training/excluded seed overlap")
    record = {
        "schema": SCHEMA,
        "role": "training-pool",
        "policy": POLICY,
        "train_seeds": training,
        "excluded_seeds": excluded,
        "bindings": bindings(),
        "tasks_sha256": digest(canonical([task_spec(seed) for seed in training])),
        "scope": "Public generated email-calendar template; excluded seeds are explicit, not a private benchmark.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(record, indent=2) + "\n")
    return record


class AdmittedStream:
    """Registered, immutable-by-digest task membership for one public task family."""

    def __init__(self, registry_path: Path | None) -> None:
        if registry_path is None:
            raise InvalidReward("explicit workplace registry required")
        path = Path(registry_path).absolute()
        for component in (path, *path.parents):
            if component.is_symlink() or component.is_junction():
                raise InvalidReward("registry links prohibited")
        raw = path.read_bytes()
        record = strict_json(raw.decode("utf-8"))
        if not isinstance(record, dict) or set(record) != {
            "schema",
            "role",
            "policy",
            "train_seeds",
            "excluded_seeds",
            "bindings",
            "tasks_sha256",
            "scope",
        }:
            raise InvalidReward("invalid workplace registry fields")
        if (
            record["schema"] != SCHEMA
            or record["role"] != "training-pool"
            or record["policy"] != POLICY
            or record["bindings"] != bindings()
        ):
            raise InvalidReward(
                "workplace registry identity or source binding mismatch"
            )
        seeds = _seeds(record["train_seeds"], "train_seeds")
        excluded = _seeds(record["excluded_seeds"], "excluded_seeds")
        if set(seeds) & set(excluded):
            raise InvalidReward("training/excluded seed overlap")
        self._tasks = [task_spec(seed) for seed in seeds]
        if digest(canonical(self._tasks)) != record["tasks_sha256"]:
            raise InvalidReward("workplace generated task digest mismatch")
        self._identities = {
            task["instance_id"]: digest(canonical(task)) for task in self._tasks
        }
        self._index = 0
        self.metadata = {
            "policy": POLICY,
            "instances": len(seeds),
            "registry": str(path),
            "registry_sha256": digest(raw),
            "excluded_seeds": excluded,
            "source_sha256": {
                str(ROOT / name): value for name, value in bindings().items()
            },
            "sampling": training_runtime.sampling_metadata(),
            "thinking": False,
            "reward_values": [0, 1],
            "prompt": prompt_metadata(),
            "scope": record["scope"],
        }

    def validate_member(self, spec: dict) -> None:
        if self._identities.get(spec.get("instance_id")) != digest(canonical(spec)):
            raise InvalidReward(
                "task is not an unchanged member of the admitted workplace pool"
            )

    def next(self) -> tuple[str, dict]:
        result = copy.deepcopy(self._tasks[self._index % len(self._tasks)])
        self._index += 1
        return FAMILY, result


def admission(path: Path | None) -> tuple[AdmittedStream, dict]:
    stream = AdmittedStream(path)
    return stream, copy.deepcopy(stream.metadata)


def _messages(system: str, user: str, rounds: list[dict]) -> list[dict]:
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    for row in rounds:
        messages.append(
            {
                "role": "assistant",
                "content": row["prose"],
                "tool_calls": [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": call["arguments"],
                        },
                    }
                    for call in row["calls"]
                ],
            }
        )
        messages.extend(
            {"role": "tool", "tool_call_id": call["id"], "content": call["result"]}
            for call in row["calls"]
        )
    return messages


def episode(
    M,
    tok,
    spec: dict,
    tag: str,
    *,
    training_input: AdmittedStream,
    render,
    complete,
    parse_calls,
    ctx: int,
    n_predict: int,
    max_rounds: int,
    request_budget=None,
) -> dict:
    """Drive real trainer token callbacks through isolated simulated tool state.

    Backend exceptions propagate without a reward. Model output format failures
    are valid zero-reward attempts. No native.execute/Workspace/Runner is used.
    """
    if type(training_input) is not AdmittedStream:
        raise InvalidReward("workplace training requires admitted pool authority")
    training_input.validate_member(spec)
    if max_rounds < 2:
        raise InvalidReward("workplace episodes require at least two completion rounds")
    env = WorkplaceEnv(Task.from_record(spec["task"]))
    view = env.observation()
    user = view["prompt"] + "\nEmail index: " + json.dumps(view["emails"])
    rounds, seqs, replies = [], [], []
    stop, delivered = "cap", False
    tools, native = chat_tools(), M["native"]
    for index in range(max_rounds):
        last = index == max_rounds - 1
        system = FINAL_SYSTEM if last else SYSTEM
        ids = render(tok, _messages(system, user, rounds), None if last else tools)
        rendered = tok.decode(ids, skip_special_tokens=False)
        training_runtime.require_thinking_off(rendered)
        if len(ids) + 256 > ctx:
            stop = "ctx_full"
            break
        generated = (
            complete(ids, min(n_predict, ctx - len(ids)), request_budget=request_budget)
            if request_budget is not None
            else complete(ids, min(n_predict, ctx - len(ids)))
        )
        sequence = {
            "prompt_ids": ids,
            "gen_ids": generated["gen_ids"],
            "lp_q4": generated["lp_q4"],
            "tps": generated["tps"],
            "sampling_policy": generated.get("sampling_policy"),
        }
        training_runtime.validate_sampling_sequence(sequence)
        seqs.append(sequence)
        text = tok.decode(generated["gen_ids"], skip_special_tokens=False)
        parsed = training_runtime.split_reply_v5(rendered, text)
        replies.append(
            {
                "generated": text,
                "content": parsed.content,
                "valid_split": parsed.valid,
                "prompt_sha256": digest(rendered.encode()),
            }
        )
        if generated["stop_type"] != "eos" or not parsed.valid:
            stop = "truncated" if generated["stop_type"] != "eos" else "invalid_reply"
            break
        blocks = list(native._BLOCK_RE.finditer(parsed.content))
        malformed = parsed.content.count("<tool_call") != len(
            blocks
        ) or parsed.content.count("</tool_call>") != len(blocks)
        for block in blocks:
            params = [
                match.group(1) for match in native._PARAM_RE.finditer(block.group(1))
            ]
            malformed |= len(set(params)) != len(params)
        calls, prose = parse_calls(native, parsed.content, tools)
        if malformed or len(calls) != len(blocks):
            stop = "invalid_tool_call"
            break
        if calls:
            if last or len(calls) > env.observation()["steps_remaining"]:
                stop = "tool_cap"
                break
            try:
                decoded = [(call, strict_json(call["args"])) for call in calls]
            except ValueError:
                stop = "invalid_tool_call"
                break
            done = []
            for call_index, (call, arguments) in enumerate(decoded):
                result = env.step(call["name"], arguments)
                done.append(
                    {
                        "id": f"call_{index}_{call_index}",
                        "name": call["name"],
                        "arguments": arguments,
                        "result": json.dumps(asdict(result)),
                    }
                )
            rounds.append({"prose": prose, "calls": done})
            continue
        delivered = parsed.content.strip() == "DONE"
        stop = "answer" if parsed.content.strip() else "empty"
        break
    if not seqs:
        raise InvalidReward("workplace episode has no sampled sequences")
    verdict = env.verify()
    reward = int(verdict.passed and delivered)
    return {
        "family": FAMILY,
        "seed": spec["seed"],
        "name": spec["name"],
        "root_id": spec["root_id"],
        "instance_id": spec["instance_id"],
        "attempt_id": tag,
        "reward_policy": POLICY,
        "score_kind": "workplace-training",
        "reward": reward,
        "stop": stop,
        "reason": "verified-state-and-delivery"
        if reward
        else "state-or-delivery-failed",
        "rounds": len(seqs),
        "seqs": seqs,
        "reply_records": replies,
        "instruction": prompt_metadata(),
        "reward_components": {"state": int(verdict.passed), "delivery": int(delivered)},
        "workplace": {
            "verdict": asdict(verdict),
            "trace": env.trace(),
            "state": env.snapshot(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create an explicit workplace registry without models"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--excluded-seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    build_registry(
        args.output, train_seeds=args.train_seeds, excluded_seeds=args.excluded_seeds
    )


if __name__ == "__main__":
    main()

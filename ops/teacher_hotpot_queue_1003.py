"""Sequential hosted-teacher pilot on a frozen Hugging Face HotpotQA slice."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
WT = ROOT.parent / "grpo-local-wt-filetools"
GYM = WT / "sandbox-gym"
DATA = GYM / "data" / "teacher"
REPORT = ROOT / "runs" / "pilots" / "teacher-hotpot-queue-1003.json"
UPSTREAM_LOG = ROOT / "runs" / "ops" / "teacher-mdedit-queue-r2-1003.log"
V4 = "deepseek-ai/DeepSeek-V4-Flash"
DS = "deepseek-ai/DeepSeek-V4-Flash-0731"
SLUGS = {V4: "dsv4", DS: "dsv40731"}
CAP_USD = 2.0


def save(state: dict) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(state, indent=2), encoding="utf-8")


def stop(state: dict, reason: str) -> None:
    state["status"] = f"stopped: {reason}"
    save(state)
    raise SystemExit(state["status"])


def pilot(name: str, seeds: str, limit: int, models: tuple[str, ...]) -> dict:
    cmd = [sys.executable, str(ROOT / "ops" / "teacher_model_pilot.py"),
           "--name", name, "--family", "hotpotqa_external", "--seeds", seeds,
           "--limit", str(limit), "--budget", "16000", "--max-turns", "32",
           "--bionic-profile", "default", "--max-estimated-usd", "0.75"]
    for model in models:
        cmd.extend(("--only-model", model))
    if subprocess.run(cmd, cwd=ROOT, check=False).returncode:
        raise RuntimeError(f"{name} failed")
    path = ROOT / "runs" / "pilots" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def convert(state: dict, collections: list[str]) -> None:
    env = {**os.environ, "GYM_BUDGET": "32768"}
    for collection in collections:
        source = DATA / f"{collection}.jsonl"
        if not source.exists() or source.stat().st_size == 0:
            continue
        target = WT / "sft" / "data" / f"{collection}.jsonl"
        cmd = [sys.executable, str(WT / "sft" / "from_teacher.py"),
               str(source), "--out", str(target), "--min-turns-left", "0"]
        if subprocess.run(cmd, cwd=WT, env=env, check=False).returncode:
            stop(state, f"{collection} conversion failed")
        state["selected_sft_files"].append(str(target))
        save(state)
    if state["selected_sft_files"]:
        cmd = [sys.executable, str(WT / "sft" / "train_sft.py"), "--data",
               *state["selected_sft_files"], "--name", "hotpot-1003", "--dry-run"]
        if subprocess.run(cmd, cwd=WT, env=env, check=False).returncode:
            stop(state, "Qwen SFT dry run failed")


def main() -> None:
    if REPORT.exists():
        raise SystemExit(f"{REPORT} exists; refusing overwrite")
    state = {"status": "waiting for teacher-mdedit-queue-r2-1003",
             "cap_usd": CAP_USD, "estimated_usd": 0.0,
             "selected_model": None, "selected_sft_files": []}
    save(state)
    deadline = time.monotonic() + 24 * 3600
    while True:
        tail = (UPSTREAM_LOG.read_text(encoding="utf-8", errors="replace")[-512:]
                if UPSTREAM_LOG.exists() else "")
        if "[ops] exit " in tail:
            break
        if time.monotonic() >= deadline:
            stop(state, "Markdown queue still running after 24 hours")
        time.sleep(30)
    try:
        state["status"] = "smoke"
        save(state)
        smoke = pilot("pilot-hotpot-smoke-1003", "12100", 1, (DS,))
        state["smoke"] = smoke["rows"]
        state["estimated_usd"] = smoke["total_estimated_usd"]
        save(state)
        if len(smoke["rows"]) != 1 or smoke["rows"][0]["kept"] != 1 or smoke["rows"][0]["errors"]:
            stop(state, "source-backed smoke did not produce a graded win")

        state["status"] = "matched screen"
        save(state)
        screen = pilot("pilot-hotpot-screen-1003", "12101-12105", 5, (V4, DS))
        rows = screen["rows"]
        state["screen"] = rows
        state["estimated_usd"] = round(state["estimated_usd"] + screen["total_estimated_usd"], 6)
        save(state)
        if len(rows) != 2 or any(row["errors"] or row["task_count"] != 5 for row in rows):
            stop(state, "matched screen incomplete or errored")
        eligible = [row for row in rows if row["kept"] >= 3]
        if not eligible:
            convert(state, [smoke["rows"][0]["collection"]])
            state["status"] = "complete: no model met 3/5 screen threshold"
            save(state)
            return
        best = sorted(eligible, key=lambda row: (-row["kept"],
                      row["estimated_usd"] / row["kept"], row["model"]))[0]
        model = best["model"]
        state["selected_model"] = model
        projected = 20 * best["estimated_usd"] / 5
        if state["estimated_usd"] + projected > CAP_USD:
            stop(state, "selected expansion exceeds estimated cost guard")

        name = f"hotpot-farm-1003-{SLUGS[model]}"
        cmd = [sys.executable, "collect_teacher.py", "--name", name,
               "--family", "hotpotqa_external", "--seeds", "12106-12125",
               "--all-train-tasks", "--model", model, "--attempts", "1",
               "--keep-per-task", "1", "--workers", "1", "--budget", "16000",
               "--max-turns", "32", "--bionic-profile", "default", "--compact",
               "--note-style", "facts", "--runner", "docker"]
        state["status"] = "expanding"
        save(state)
        if subprocess.run(cmd + ["--plan-only"], cwd=GYM, check=False).returncode:
            stop(state, "expansion preflight failed")
        if subprocess.run(cmd, cwd=GYM, check=False).returncode:
            stop(state, "expansion collector failed")
        stats = json.loads((DATA / f"{name}.stats.json").read_text(encoding="utf-8"))
        tasks = stats["per_task"]
        state["expansion_kept"] = sum(row["kept"] for row in tasks.values())
        state["expansion_errors"] = sum(row["errors"] for row in tasks.values())
        cards = {row["model_name"]: row for row in requests.get(
            "https://api.deepinfra.com/models/list", timeout=20).json()}
        price = cards[model]["pricing"]
        state["estimated_usd"] = round(state["estimated_usd"] + (
            1 - (price.get("discount") or 0)) *
            (stats["usage"]["prompt_tokens"] * price["cents_per_input_token"] +
             stats["usage"]["completion_tokens"] * price["cents_per_output_token"]) / 100, 6)
        save(state)
        if len(tasks) != 20 or state["expansion_errors"]:
            stop(state, "expansion incomplete or errored")
        collections = [best["collection"], name]
        if model == DS:
            collections.insert(0, smoke["rows"][0]["collection"])
        convert(state, collections)
    except RuntimeError as error:
        stop(state, str(error))
    state["status"] = "complete"
    save(state)
    print(f"[hotpot] complete: {model}, {state['expansion_kept']}/20 expansion wins", flush=True)


if __name__ == "__main__":
    main()

"""Collect a bounded SFT pilot on pinned public Markdown editing fixtures."""

from __future__ import annotations

import argparse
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
REPORT = ROOT / "runs" / "pilots" / "teacher-mdedit-queue-1003.json"
UPSTREAM_LOG = ROOT / "runs" / "ops" / "teacher-more-queue-r2-1003.log"
UPSTREAM_REPORT = ROOT / "runs" / "pilots" / "teacher-more-queue-r2-1003.json"
DS = "deepseek-ai/DeepSeek-V4-Flash-0731"
V4 = "deepseek-ai/DeepSeek-V4-Flash"
GLM = "zai-org/GLM-5.3-Flash"
SLUGS = {DS: "dsv40731", V4: "dsv4", GLM: "glm53"}
CAP_USD = 0.75


def save(state: dict) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(state, indent=2), encoding="utf-8")


def stop(state: dict, reason: str) -> None:
    state["status"] = f"stopped: {reason}"
    save(state)
    raise SystemExit(state["status"])


def pilot(name: str, seeds: str, limit: int, models: tuple[str, ...]) -> dict:
    args = [sys.executable, str(ROOT / "ops" / "teacher_model_pilot.py"),
            "--name", name, "--family", "md_edit_external", "--seeds", seeds,
            "--limit", str(limit), "--budget", "16000", "--max-turns", "48",
            "--bionic-profile", "default", "--max-estimated-usd", "0.5"]
    for model in models:
        args.extend(("--only-model", model))
    if subprocess.run(args, cwd=ROOT, check=False).returncode:
        raise RuntimeError(f"{name} failed")
    return json.loads((ROOT / "runs" / "pilots" / f"{name}.json").read_text(encoding="utf-8"))


def count(path: Path) -> int:
    with path.open(encoding="utf-8") as stream:
        return sum(bool(line.strip()) for line in stream)


def main() -> None:
    global REPORT, UPSTREAM_LOG, UPSTREAM_REPORT
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-after-r3", action="store_true")
    args = parser.parse_args()
    if args.resume_after_r3:
        REPORT = ROOT / "runs" / "pilots" / "teacher-mdedit-queue-r2-1003.json"
        UPSTREAM_LOG = ROOT / "runs" / "ops" / "teacher-more-queue-r3-1003.log"
        UPSTREAM_REPORT = ROOT / "runs" / "pilots" / "teacher-more-queue-r3-1003.json"
    if REPORT.exists():
        raise SystemExit(f"{REPORT} exists; refusing overwrite")
    upstream_name = "teacher-more-queue-r3-1003" if args.resume_after_r3 else "teacher-more-queue-r2-1003"
    state = {"status": f"waiting for {upstream_name}",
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
            stop(state, "artifact queue still running after 24 hours")
        time.sleep(30)
    upstream = json.loads(UPSTREAM_REPORT.read_text(encoding="utf-8"))
    if upstream["status"] != "complete":
        stop(state, f"artifact queue ended {upstream['status']}")

    try:
        state["status"] = "smoke"
        save(state)
        if args.resume_after_r3:
            smoke = json.loads((ROOT / "runs" / "pilots" /
                                "pilot-mdedit-smoke-r2-1003.json").read_text(encoding="utf-8"))
        else:
            smoke = pilot("pilot-mdedit-smoke-1003", "12000", 1, (DS,))
        state["smoke"] = smoke["rows"]
        state["estimated_usd"] = smoke["total_estimated_usd"]
        save(state)
        if len(smoke["rows"]) != 1 or smoke["rows"][0]["kept"] != 1 or smoke["rows"][0]["errors"]:
            stop(state, "Markdown edit smoke did not save a graded document")

        state["status"] = "matched screen"
        save(state)
        screen_name = "pilot-mdedit-screen-r2-1003" if args.resume_after_r3 else "pilot-mdedit-screen-1003"
        screen = pilot(screen_name, "12001-12003", 3,
                       (V4, DS))
        rows = screen["rows"]
        state["screen"] = rows
        state["estimated_usd"] = round(state["estimated_usd"] + screen["total_estimated_usd"], 6)
        save(state)
        if len(rows) != 2 or any(row["errors"] or row["task_count"] != 3 for row in rows):
            stop(state, "Markdown edit screen incomplete or errored")
        eligible = [row for row in rows if row["kept"] >= 2]
        if not eligible:
            state["status"] = "complete: no model met 2/3 screen threshold"
            save(state)
            return
        best = sorted(eligible, key=lambda row: (-row["kept"],
                      row["estimated_usd"] / row["kept"], row["model"]))[0]
        model = best["model"]
        state["selected_model"] = model
        if state["estimated_usd"] + 5 * best["estimated_usd"] * 5 / 3 > CAP_USD:
            stop(state, "selected expansion exceeds estimated cost guard")

        prefix = "mdedit-farm-r2-1003" if args.resume_after_r3 else "mdedit-farm-1003"
        name = f"{prefix}-{SLUGS[model]}"
        cmd = [sys.executable, "collect_teacher.py", "--name", name,
               "--family", "md_edit_external", "--seeds", "12004-12008",
               "--all-train-tasks", "--model", model, "--attempts", "1",
               "--keep-per-task", "1", "--workers", "1", "--budget", "16000",
               "--max-turns", "48", "--bionic-profile", "default", "--compact",
               "--note-style", "facts", "--runner", "docker"]
        state["status"] = "expanding"
        save(state)
        if subprocess.run(cmd + ["--plan-only"], cwd=GYM, check=False).returncode:
            stop(state, "Markdown edit expansion preflight failed")
        if subprocess.run(cmd, cwd=GYM, check=False).returncode:
            stop(state, "Markdown edit expansion collector failed")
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
        if len(tasks) != 5 or state["expansion_errors"]:
            stop(state, "Markdown edit expansion incomplete or errored")

        env = {**os.environ, "GYM_BUDGET": "32768"}
        collections = [best["collection"], name]
        if model == DS:
            collections.insert(0, smoke["rows"][0]["collection"])
        for collection in collections:
            source = DATA / f"{collection}.jsonl"
            if not source.exists() or count(source) == 0:
                continue
            target = WT / "sft" / "data" / f"{collection}.jsonl"
            convert = [sys.executable, str(WT / "sft" / "from_teacher.py"),
                       str(source), "--out", str(target), "--min-turns-left", "0"]
            if subprocess.run(convert, cwd=WT, env=env, check=False).returncode:
                stop(state, f"{collection} SFT conversion failed")
            state["selected_sft_files"].append(str(target))
            save(state)
        dry = [sys.executable, str(WT / "sft" / "train_sft.py"), "--data",
               *state["selected_sft_files"], "--name", "mdedit-1003", "--dry-run"]
        if subprocess.run(dry, cwd=WT, env=env, check=False).returncode:
            stop(state, "Markdown edit Qwen SFT dry run failed")
    except RuntimeError as error:
        stop(state, str(error))
    state["status"] = "complete"
    save(state)
    print(f"[mdedit] complete: {model}, {state['expansion_kept']}/5 expansion wins", flush=True)


if __name__ == "__main__":
    main()

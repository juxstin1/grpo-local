"""Screen artifact-task teachers after web_q, then collect bounded winner traces."""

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
REPORT = ROOT / "runs" / "pilots" / "teacher-more-queue-1003.json"
WEB_LOG = ROOT / "runs" / "ops" / "teacher-webq-queue-1003.log"
WEB_REPORT = ROOT / "runs" / "pilots" / "teacher-webq-queue-1003.json"
WEB_EXPANSION_LOG = ROOT / "runs" / "ops" / "webq-farm-r2-1003.log"
WEB_EXPANSION_STATS = (GYM / "data" / "teacher" /
                       "webq-farm-r2-1003-dsv40731.stats.json")
MDEDIT_SMOKE_LOG = ROOT / "runs" / "ops" / "pilot-mdedit-smoke-r2-1003.log"
MDEDIT_SMOKE_REPORT = ROOT / "runs" / "pilots" / "pilot-mdedit-smoke-r2-1003.json"
CATALOG = "https://api.deepinfra.com/models/list"
CAP_USD = 2.0
GLM = "zai-org/GLM-5.3-Flash"
V4 = "deepseek-ai/DeepSeek-V4-Flash"
DS = "deepseek-ai/DeepSeek-V4-Flash-0731"
V41 = "deepseek-ai/DeepSeek-V4.1-Flash"
SLUGS = {GLM: "glm53", V4: "dsv4", DS: "dsv40731", V41: "dsv41"}

FAMILIES = (
    # Screen includes every tier/kind; expansion uses fresh train seeds.
    {"family": "doc_make", "screen": "5030-5031", "screen_tasks": 6,
     "expand": "5032-5035", "expand_tasks": 12, "minimum": 3,
     "models": (V4, DS), "profile": "default", "turns": 48},
    {"family": "office_draft", "screen": "6084-6086", "screen_tasks": 3,
     "expand": "6087-6098", "expand_tasks": 12, "minimum": 2,
     "models": (V4, DS), "profile": "none", "turns": 32},
    {"family": "gather_produce", "screen": "7520-7521", "screen_tasks": 4,
     "expand": "7522-7525", "expand_tasks": 8, "minimum": 2,
     "models": (V4, DS), "profile": "default", "turns": 48},
    {"family": "svg_make", "screen": "7084-7086", "screen_tasks": 3,
     "expand": "7087-7098", "expand_tasks": 12, "minimum": 2,
     "models": (V4, DS), "profile": "none", "turns": 32},
)


def save(state: dict) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(state, indent=2), encoding="utf-8")


def stop(state: dict, reason: str) -> None:
    state["status"] = f"stopped: {reason}"
    save(state)
    raise SystemExit(state["status"])


def cost(usage: dict, card: dict) -> float:
    price = card["pricing"]
    discount = 1 - (price.get("discount") or 0)
    return discount * (
        usage["prompt_tokens"] * price["cents_per_input_token"]
        + usage["completion_tokens"] * price["cents_per_output_token"]
    ) / 100


def count(path: Path) -> int:
    with path.open(encoding="utf-8") as stream:
        return sum(bool(line.strip()) for line in stream)


def main() -> None:
    global REPORT
    parser = argparse.ArgumentParser()
    parser.add_argument("--after-web-expansion", action="store_true")
    parser.add_argument("--after-mdedit-smoke", action="store_true")
    args = parser.parse_args()
    if args.after_web_expansion and args.after_mdedit_smoke:
        parser.error("choose only one upstream job")
    if args.after_mdedit_smoke:
        REPORT = ROOT / "runs" / "pilots" / "teacher-more-queue-r3-1003.json"
    elif args.after_web_expansion:
        REPORT = ROOT / "runs" / "pilots" / "teacher-more-queue-r2-1003.json"
    if REPORT.exists():
        raise SystemExit(f"{REPORT} exists; refusing overwrite")
    upstream = ("pilot-mdedit-smoke-r2-1003" if args.after_mdedit_smoke else
                "webq-farm-r2-1003" if args.after_web_expansion else
                "teacher-webq-queue-1003")
    upstream_log = (MDEDIT_SMOKE_LOG if args.after_mdedit_smoke else
                    WEB_EXPANSION_LOG if args.after_web_expansion else WEB_LOG)
    state = {"status": f"waiting for {upstream}", "upstream": upstream,
             "cap_usd": CAP_USD, "estimated_usd": 0.0,
             "families": {}, "selected_sft_files": []}
    save(state)
    deadline = time.monotonic() + 24 * 3600
    while True:
        tail = upstream_log.read_text(encoding="utf-8", errors="replace")[-512:] if upstream_log.exists() else ""
        if "[ops] exit " in tail:
            break
        if time.monotonic() >= deadline:
            stop(state, f"{upstream} still running after 24 hours")
        time.sleep(30)
    if args.after_mdedit_smoke:
        if "[ops] exit 0" not in tail or not MDEDIT_SMOKE_REPORT.exists():
            stop(state, "Markdown edit smoke failed or has no report")
        smoke = json.loads(MDEDIT_SMOKE_REPORT.read_text(encoding="utf-8"))
        if len(smoke["rows"]) != 1 or smoke["rows"][0]["kept"] != 1 or smoke["rows"][0]["errors"]:
            stop(state, "Markdown edit smoke did not save a graded document")
    elif args.after_web_expansion:
        if "[ops] exit 0" not in tail or not WEB_EXPANSION_STATS.exists():
            stop(state, "web_q expansion failed or has no stats")
        web = json.loads(WEB_EXPANSION_STATS.read_text(encoding="utf-8"))
        if (len(web["per_task"]) != 16 or
                any(row["errors"] for row in web["per_task"].values())):
            stop(state, "web_q expansion incomplete or errored")
    else:
        web = json.loads(WEB_REPORT.read_text(encoding="utf-8"))
        if web["status"] != "complete" and "no web_q teacher kept" not in web["status"]:
            stop(state, f"web_q queue ended {web['status']}")

    cards = {row["model_name"]: row for row in requests.get(CATALOG, timeout=20).json()}
    for spec in FAMILIES:
        if state["estimated_usd"] >= CAP_USD:
            stop(state, f"${CAP_USD:.2f} estimated cost guard reached")
        family = spec["family"]
        entry = {"status": "screening", "screen_seeds": spec["screen"],
                 "expansion_seeds": spec["expand"], "models": list(spec["models"]),
                 "minimum_screen_kept": spec["minimum"]}
        state["families"][family] = entry
        state["status"] = f"screening {family}"
        save(state)
        tag = "pilot-more-r3-1003" if args.after_mdedit_smoke else "pilot-more-1003"
        name = f"{tag}-{family}"
        pilot_report = ROOT / "runs" / "pilots" / f"{name}.json"
        if pilot_report.exists():
            stop(state, f"{name} report exists")
        cmd = [sys.executable, str(ROOT / "ops" / "teacher_model_pilot.py"),
               "--name", name, "--family", family, "--seeds", spec["screen"],
               "--limit", str(spec["screen_tasks"]), "--budget", "16000",
               "--max-turns", str(spec["turns"]), "--bionic-profile", spec["profile"],
               "--max-estimated-usd", str(min(0.5, CAP_USD - state["estimated_usd"]))]
        for model in spec["models"]:
            cmd.extend(("--only-model", model))
        if subprocess.run(cmd, cwd=ROOT, check=False).returncode:
            stop(state, f"{family} matched pilot failed")
        pilot = json.loads(pilot_report.read_text(encoding="utf-8"))
        rows = pilot["rows"]
        entry["screen_rows"] = rows
        state["estimated_usd"] = round(state["estimated_usd"] + pilot["total_estimated_usd"], 6)
        save(state)
        if (len(rows) != len(spec["models"]) or any(row["errors"] or
                row["task_count"] != spec["screen_tasks"] for row in rows)):
            stop(state, f"{family} comparison incomplete or errored")
        eligible = [row for row in rows if row["kept"] >= spec["minimum"]]
        if not eligible:
            entry["status"] = "no teacher met screen threshold"
            save(state)
            continue
        best = sorted(eligible, key=lambda row: (-row["kept"],
                      row["estimated_usd"] / row["kept"], row["model"]))[0]
        model = best["model"]
        entry["selected_model"] = model
        entry["screen_kept"] = best["kept"]
        expansion_cost_guard = 5 * best["estimated_usd"] * (
            spec["expand_tasks"] / spec["screen_tasks"])
        if state["estimated_usd"] + expansion_cost_guard > CAP_USD:
            stop(state, f"{family} expansion exceeds ${CAP_USD:.2f} estimated guard")

        expand_tag = "more-r3-1003" if args.after_mdedit_smoke else "more-1003"
        expand_name = f"{expand_tag}-{family}-{SLUGS[model]}"
        stats_path = DATA / f"{expand_name}.stats.json"
        if stats_path.exists():
            stop(state, f"{expand_name} output exists")
        expand = [sys.executable, "collect_teacher.py", "--name", expand_name,
                  "--family", family, "--seeds", spec["expand"],
                  "--all-train-tasks", "--model", model, "--attempts", "1",
                  "--keep-per-task", "1", "--workers", "1", "--budget", "16000",
                  "--max-turns", str(spec["turns"]), "--bionic-profile", spec["profile"],
                  "--compact", "--note-style", "facts", "--runner", "docker"]
        entry["status"] = "expanding"
        save(state)
        if subprocess.run(expand + ["--plan-only"], cwd=GYM, check=False).returncode:
            stop(state, f"{family} expansion preflight failed")
        if subprocess.run(expand, cwd=GYM, check=False).returncode:
            stop(state, f"{family} expansion collector failed")
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        tasks = stats["per_task"]
        entry["expansion_tasks"] = len(tasks)
        entry["expansion_kept"] = sum(row["kept"] for row in tasks.values())
        entry["expansion_errors"] = sum(row["errors"] for row in tasks.values())
        spent = cost(stats["usage"], cards[model])
        entry["expansion_estimated_usd"] = round(spent, 6)
        state["estimated_usd"] = round(state["estimated_usd"] + spent, 6)
        save(state)
        if len(tasks) != spec["expand_tasks"] or entry["expansion_errors"]:
            stop(state, f"{family} expansion incomplete or errored")

        env = {**os.environ, "GYM_BUDGET": "32768"}
        for collection in (best["collection"], expand_name):
            source = DATA / f"{collection}.jsonl"
            if not source.exists() or count(source) == 0:
                continue
            out = WT / "sft" / "data" / f"{collection}.jsonl"
            convert = [sys.executable, str(WT / "sft" / "from_teacher.py"),
                       str(source), "--out", str(out), "--min-turns-left", "0"]
            if subprocess.run(convert, cwd=WT, env=env, check=False).returncode:
                stop(state, f"{collection} SFT conversion failed")
            state["selected_sft_files"].append(str(out))
            save(state)
        entry["status"] = "complete"
        save(state)

    if state["selected_sft_files"]:
        env = {**os.environ, "GYM_BUDGET": "32768"}
        dry = [sys.executable, str(WT / "sft" / "train_sft.py"), "--data",
               *state["selected_sft_files"], "--name", "more-1003", "--dry-run"]
        if subprocess.run(dry, cwd=WT, env=env, check=False).returncode:
            stop(state, "Qwen SFT dry run failed")
    state["status"] = "complete"
    save(state)
    print(f"[more] complete: {state['estimated_usd']:.4f} USD estimated, "
          f"{len(state['selected_sft_files'])} selected SFT files", flush=True)


if __name__ == "__main__":
    main()

"""Big DeepSeek-V4-Flash-0731 trace farm: waves of fresh seeds, round-robin over families.

Run detached via ops.ps1. Live knobs (re-read before every wave):
  ops/farm_workers.txt   worker count (int)
  ops/farm_stop.txt      if it exists, stop after the current wave
Kept = graded pass + format ok (collect_teacher gates). Cost cap is an estimate from usage.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
GYM = ROOT.parent / "grpo-local-wt-filetools" / "sandbox-gym"
DATA = GYM / "data" / "teacher"
REPORT = ROOT / "runs" / "pilots" / "farm-big-1007.json"
WORKERS = ROOT / "ops" / "farm_workers.txt"
STOP = ROOT / "ops" / "farm_stop.txt"
HINT = (ROOT / "ops" / "hint_facts_goal_r2_1007.txt").read_text(encoding="utf-8").strip()
MODEL = "deepseek-ai/DeepSeek-V4-Flash-0731"
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
CAP_USD = float(sys.argv[2]) if len(sys.argv) > 2 else 60.0
BLOCK = 20  # seeds per wave

# (family, tag, hinted, max_turns, seed_base)
FAMILIES = (
    ("doc_digest", "digest", True, 72, 30000),
    ("gather_produce", "gather", True, 48, 31000),
    ("repo_q", "repoq", False, 24, 32000),
    ("file_work", "filework", False, 32, 33000),
    ("doc_make", "docmake", False, 40, 34000),
    ("svg_make", "svg", False, 32, 35000),
    ("office_draft", "office", False, 48, 36000),
    ("edit", "edit", False, 32, 37000),
)


def workers() -> int:
    try:
        return max(1, int(WORKERS.read_text().strip()))
    except Exception:  # noqa: BLE001
        return 4


def save(state: dict) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(state, indent=2), encoding="utf-8")


def main() -> None:
    card = {r["model_name"]: r for r in requests.get(
        "https://api.deepinfra.com/models/list", timeout=30).json()}[MODEL]
    price = card["pricing"]
    state = {"target": TARGET, "cap_usd": CAP_USD, "kept": 0, "usd": 0.0,
             "waves": [], "status": "running", "started": time.strftime("%F %T")}
    wave = 0
    streak_empty = 0
    while state["kept"] < TARGET and state["usd"] < CAP_USD and not STOP.exists():
        for family, tag, hinted, turns, base in FAMILIES:
            if state["kept"] >= TARGET or state["usd"] >= CAP_USD or STOP.exists():
                break
            lo = base + wave * BLOCK
            hi = lo + BLOCK - 1
            name = f"big-1007-{tag}-{lo}"
            if any((DATA / f"{name}{s}").exists() for s in (".jsonl", ".stats.json")):
                continue
            cmd = [sys.executable, "collect_teacher.py", "--name", name, "--family", family,
                   "--seeds", f"{lo}-{hi}", "--all-train-tasks", "--model", MODEL,
                   "--attempts", "1", "--keep-per-task", "1", "--workers", str(workers()),
                   "--budget", "16000", "--max-turns", str(turns), "--bionic-profile", "default",
                   "--compact", "--note-style", "facts", "--runner", "docker"]
            if hinted:
                cmd += ["--hint", HINT]
            if subprocess.run(cmd + ["--plan-only"], cwd=GYM, check=False,
                              stdout=subprocess.DEVNULL).returncode:
                print(f"[big] {name}: preflight refused, skipping", flush=True)
                continue
            print(f"[big] {name} workers={workers()} kept so far {state['kept']} "
                  f"${state['usd']:.2f}", flush=True)
            rc = subprocess.run(cmd, cwd=GYM, check=False).returncode
            stats_path = DATA / f"{name}.stats.json"
            if not stats_path.exists():
                print(f"[big] {name}: no stats (exit {rc}); continuing", flush=True)
                continue
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            kept = sum(x["kept"] for x in stats["per_task"].values())
            u = stats["usage"]
            usd = (u["prompt_tokens"] * price["cents_per_input_token"]
                   + u["completion_tokens"] * price["cents_per_output_token"]) / 100
            state["kept"] += kept
            state["usd"] += usd
            state["waves"].append({"name": name, "kept": kept, "tasks": len(stats["per_task"]),
                                   "usd": round(usd, 4), "exit": rc})
            save(state)
        wave += 1
        if wave > 400:
            break
    state["status"] = ("done: target" if state["kept"] >= TARGET else
                       "stopped: cap" if state["usd"] >= CAP_USD else "stopped: stop file/limit")
    save(state)
    print("[big]", state["status"], state["kept"], f"${state['usd']:.2f}", flush=True)


if __name__ == "__main__":
    main()

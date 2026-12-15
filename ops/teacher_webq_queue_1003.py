"""After the main farm, compare eight teachers on sourced web questions."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WT = ROOT.parent / "grpo-local-wt-filetools"
GYM = WT / "sandbox-gym"
DATA = GYM / "data" / "teacher"
LOG = ROOT / "runs" / "ops" / "teacher-farm-1003.log"
FARM = ROOT / "runs" / "pilots" / "teacher-farm-1003.json"
PILOT = ROOT / "runs" / "pilots" / "pilot-webq-1003.json"
REPORT = ROOT / "runs" / "pilots" / "teacher-webq-queue-1003.json"
SLUGS = {"XiaomiMiMo/MiMo-V2.6-Flash": "mimo26",
         "MiniMaxAI/MiniMax-M3": "minimaxm3",
         "nvidia/NVIDIA-Nemotron-3.5-Lightning": "nemotron35",
         "openai/gpt-oss-120b": "gptoss120b",
         "zai-org/GLM-5.3-Flash": "glm53",
         "deepseek-ai/DeepSeek-V4-Flash": "dsv4",
         "deepseek-ai/DeepSeek-V4-Flash-0731": "dsv40731",
         "deepseek-ai/DeepSeek-V4.1-Flash": "dsv41"}


def save(state: dict) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(state, indent=2), encoding="utf-8")


def count(path: Path) -> int:
    with path.open(encoding="utf-8") as stream:
        return sum(bool(line.strip()) for line in stream)


def main() -> None:
    if REPORT.exists() or PILOT.exists():
        raise SystemExit("web_q queue/pilot report exists; refusing overwrite")
    state = {"status": "waiting for teacher-farm-1003", "family": "web_q",
             "screen_seeds": "11000-11003", "expansion_seeds": "11004-11019",
             "screen_models": list(SLUGS), "selected_model": None,
             "selected_sft_files": []}
    save(state)
    deadline = time.monotonic() + 24 * 3600
    while True:
        tail = LOG.read_text(encoding="utf-8", errors="replace")[-512:] if LOG.exists() else ""
        if "[ops] exit " in tail:
            break
        if time.monotonic() >= deadline:
            state["status"] = "stopped: main farm still running after 24 hours"
            save(state)
            raise SystemExit(state["status"])
        time.sleep(30)
    farm = json.loads(FARM.read_text(encoding="utf-8"))
    if farm["status"] != "complete":
        state["status"] = f"stopped: main farm {farm['status']}"
        save(state)
        raise SystemExit(state["status"])

    state["status"] = "screening"
    save(state)
    pilot_cmd = [sys.executable, str(ROOT / "ops" / "teacher_model_pilot.py"),
                 "--name", "pilot-webq-1003", "--family", "web_q",
                 "--seeds", "11000-11003", "--limit", "4", "--budget", "8000",
                 "--max-turns", "20", "--bionic-profile", "default",
                 "--max-estimated-usd", "0.75"]
    if subprocess.run(pilot_cmd, cwd=ROOT, check=False).returncode:
        state["status"] = "stopped: matched web_q pilot failed"
        save(state)
        raise SystemExit(state["status"])
    pilot = json.loads(PILOT.read_text(encoding="utf-8"))
    rows = pilot["rows"]
    if len(rows) != len(SLUGS) or any(row["errors"] for row in rows):
        state["status"] = "stopped: incomplete or errored web_q comparison"
        save(state)
        raise SystemExit(state["status"])
    eligible = [r for r in rows if r["kept"]]
    if not eligible:
        state["status"] = "stopped: no web_q teacher kept a sourced win"
        save(state)
        raise SystemExit(state["status"])
    best = sorted(eligible, key=lambda r: (-r["kept"],
                  r["estimated_usd"] / r["kept"], r["model"]))[0]
    model = best["model"]
    state["selected_model"] = model
    state["screen_kept"] = best["kept"]
    state["status"] = "expanding"
    save(state)

    name = f"webq-farm-1003-{SLUGS[model]}"
    cmd = [sys.executable, "collect_teacher.py", "--name", name,
           "--family", "web_q", "--seeds", "11004-11019",
           "--all-train-tasks", "--model", model, "--attempts", "1",
           "--keep-per-task", "1", "--workers", "1", "--budget", "8000",
           "--max-turns", "20", "--bionic-profile", "default", "--compact",
           "--note-style", "facts", "--runner", "docker"]
    if subprocess.run(cmd + ["--plan-only"], cwd=GYM, check=False).returncode:
        state["status"] = "stopped: web_q expansion preflight failed"
        save(state)
        raise SystemExit(state["status"])
    if subprocess.run(cmd, cwd=GYM, check=False).returncode:
        state["status"] = "stopped: web_q expansion collector failed"
        save(state)
        raise SystemExit(state["status"])
    stats = json.loads((DATA / f"{name}.stats.json").read_text(encoding="utf-8"))
    state["expansion_kept"] = sum(x["kept"] for x in stats["per_task"].values())
    state["expansion_errors"] = sum(x["errors"] for x in stats["per_task"].values())
    save(state)

    env = {**os.environ, "GYM_BUDGET": "32768"}
    for collection in (best["collection"], name):
        source = DATA / f"{collection}.jsonl"
        if not source.exists() or count(source) == 0:
            continue
        out = WT / "sft" / "data" / f"{collection}.jsonl"
        convert = [sys.executable, str(WT / "sft" / "from_teacher.py"),
                   str(source), "--out", str(out), "--min-turns-left", "0"]
        if subprocess.run(convert, cwd=WT, env=env, check=False).returncode:
            state["status"] = f"stopped: {collection} conversion failed"
            save(state)
            raise SystemExit(state["status"])
        state["selected_sft_files"].append(str(out))
        save(state)
    if state["selected_sft_files"]:
        dry = [sys.executable, str(WT / "sft" / "train_sft.py"), "--data",
               *state["selected_sft_files"], "--name", "webq-farm-1003",
               "--dry-run"]
        if subprocess.run(dry, cwd=WT, env=env, check=False).returncode:
            state["status"] = "stopped: web_q SFT dry run failed"
            save(state)
            raise SystemExit(state["status"])
    state["status"] = ("complete" if state["expansion_errors"] == 0 else
                       "partial: web_q expansion had execution errors")
    save(state)
    print(f"[webq] {state['status']}: {model}, "
          f"{state['screen_kept']}/4 screen, {state['expansion_kept']}/16 expansion", flush=True)


if __name__ == "__main__":
    main()

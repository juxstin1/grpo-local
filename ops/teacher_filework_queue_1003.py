"""Queue a bounded five-workflow model screen behind the active teacher chain."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOTS = ROOT / "runs" / "pilots"
UPSTREAM = PILOTS / "teacher-followup-1003.json"
STATE = PILOTS / "teacher-filework-queue-1003.json"
REPORT = PILOTS / "pilot-filework-1003.json"


def save(state: dict) -> None:
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def main() -> None:
    if STATE.exists() or REPORT.exists():
        raise SystemExit("file_work queue/report exists; refusing duplicate run")
    state = {"status": "waiting", "wait_for": str(UPSTREAM),
             "family": "file_work", "seed": 8301, "models": 8, "tasks_per_model": 5,
             "estimated_usd_guard": 0.75}
    save(state)
    deadline = time.monotonic() + 6 * 3600
    while True:
        prior = json.loads(UPSTREAM.read_text(encoding="utf-8"))
        status = prior.get("status", "")
        if status == "complete":
            break
        if status.startswith(("stopped:", "blocked:")):
            state["status"] = f"blocked: upstream {status}"
            save(state)
            raise SystemExit(state["status"])
        if time.monotonic() > deadline:
            state["status"] = "blocked: upstream timeout"
            save(state)
            raise SystemExit(state["status"])
        time.sleep(20)
    # The upstream writes complete only after its last collector has exited.
    state["status"] = "running"
    save(state)
    cmd = [sys.executable, str(ROOT / "ops" / "teacher_model_pilot.py"),
           "--name", "pilot-filework-1003", "--family", "file_work",
           "--seed", "8301", "--limit", "5", "--budget", "8000",
           "--max-turns", "24", "--bionic-profile", "default",
           "--max-estimated-usd", "0.75"]
    print("[filework] five matched saved-file/clarification tasks for eight models", flush=True)
    result = subprocess.run(cmd, cwd=ROOT, check=False)
    if result.returncode:
        state["status"] = f"stopped: pilot exit {result.returncode}"
        save(state)
        raise SystemExit(result.returncode)
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    if len(report.get("rows", [])) != 8 or any(row["errors"] for row in report["rows"]):
        state["status"] = "stopped: incomplete or errored report"
        save(state)
        raise SystemExit(state["status"])
    state["status"] = "complete"
    state["estimated_usd"] = report["total_estimated_usd"]
    state["kept"] = {row["model"]: row["kept"] for row in report["rows"]}
    save(state)
    print(f"[filework] complete, estimated_usd={state['estimated_usd']}", flush=True)


if __name__ == "__main__":
    main()

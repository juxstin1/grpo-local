"""Continue bounded teacher comparisons after the active repo pilot exits.

Runs one collector at a time to avoid the overlapping DeepInfra 429 responses
seen on 2026-10-03. Stops on any transport/execution error or cost guard.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOTS = ROOT / "runs" / "pilots"
OPS = ROOT / "runs" / "ops"
SCRIPT = ROOT / "ops" / "teacher_model_pilot.py"
STATE = PILOTS / "teacher-followup-1003.json"
PREREQUISITE = "pilot-repoq-expand-r2-1003"
MAX_ESTIMATED_USD = 4.0

# Every seed was checked against the gym's sealed holdouts from its own cwd.
STEPS = (
    ("pilot-edit-expand-r2-1003", "edit", "9210,9216,9300", 9, 16000, 32,
     "legacy", ("zai-org/GLM-5.3-Flash", "deepseek-ai/DeepSeek-V4-Flash-0731"), 1.0),
    ("pilot-digest-expand-r2-1003", "doc_digest", "6121-6124", 12, 16000, 72,
     "legacy", ("zai-org/GLM-5.3-Flash", "deepseek-ai/DeepSeek-V4-Flash-0731"), 1.5),
    ("pilot-office-expand-1003", "office_draft", "6084-6093", 10, 16000, 48,
     "none", ("deepseek-ai/DeepSeek-V4-Flash",), 0.5),
    ("pilot-web-1003", "web_injection", "8183", 1, 16000, 32,
     "none", (), 0.5),
    ("pilot-svg-1003", "svg_make", "7084", 1, 16000, 48,
     "none", (), 0.5),
    ("pilot-chat-1003", "chat_context", "8083", 1, 16000, 32,
     "none", (), 0.5),
)


def save(state: dict) -> None:
    PILOTS.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def finished_ops(name: str) -> int | None:
    path = OPS / f"{name}.log"
    if not path.exists():
        return None
    tail = path.read_text(encoding="utf-8", errors="replace")[-256:]
    match = re.search(r"\[ops\] exit (-?\d+)", tail)
    return int(match.group(1)) if match else None


def read_report(name: str, expected_rows: int) -> dict:
    report = PILOTS / f"{name}.json"
    if not report.exists():
        raise RuntimeError(f"{name}: missing report")
    data = json.loads(report.read_text(encoding="utf-8"))
    if len(data.get("rows", [])) != expected_rows:
        raise RuntimeError(f"{name}: incomplete report")
    if any(row.get("errors") for row in data["rows"]):
        raise RuntimeError(f"{name}: transport or execution errors")
    return data


def main() -> None:
    if STATE.exists():
        raise SystemExit(f"{STATE} exists; refusing duplicate coordinator")
    state = {"prerequisite": PREREQUISITE, "status": "waiting",
             "steps": [], "estimated_usd": 0.0}
    save(state)
    deadline = time.monotonic() + 4 * 3600
    print(f"[followup] waiting for {PREREQUISITE}", flush=True)
    while (exit_code := finished_ops(PREREQUISITE)) is None:
        if time.monotonic() > deadline:
            state["status"] = "blocked: prerequisite timeout"
            save(state)
            raise SystemExit(state["status"])
        time.sleep(20)
    if exit_code != 0:
        state["status"] = f"blocked: prerequisite exit {exit_code}"
        save(state)
        raise SystemExit(state["status"])
    try:
        prior = read_report(PREREQUISITE, 4)
        state["estimated_usd"] = prior["total_estimated_usd"]
        state["status"] = "running"
        save(state)
        for name, family, seeds, limit, budget, turns, profile, models, cap in STEPS:
            if state["estimated_usd"] >= MAX_ESTIMATED_USD:
                raise RuntimeError("global estimated-cost guard reached")
            cmd = [sys.executable, str(SCRIPT), "--name", name,
                   "--family", family, "--seeds", seeds, "--limit", str(limit),
                   "--budget", str(budget), "--max-turns", str(turns),
                   "--bionic-profile", profile,
                   "--max-estimated-usd", str(cap)]
            for model in models:
                cmd += ["--only-model", model]
            print(f"[followup] {name}: {family} {seeds} {limit} tasks", flush=True)
            result = subprocess.run(cmd, cwd=ROOT, check=False)
            if result.returncode:
                raise RuntimeError(f"{name}: collector exit {result.returncode}")
            report = read_report(name, len(models) if models else 8)
            state["steps"].append({"name": name, "family": family,
                                   "kept": sum(r["kept"] for r in report["rows"]),
                                   "estimated_usd": report["total_estimated_usd"]})
            state["estimated_usd"] = round(
                state["estimated_usd"] + report["total_estimated_usd"], 6)
            save(state)
        state["status"] = "complete"
        save(state)
        print(f"[followup] complete; estimated_usd={state['estimated_usd']}", flush=True)
    except Exception as error:
        state["status"] = f"stopped: {error}"
        save(state)
        raise


if __name__ == "__main__":
    main()

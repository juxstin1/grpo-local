"""Convert the selected farm traces and validate the SFT pool after farm exit."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WT = ROOT.parent / "grpo-local-wt-filetools"
FARM = ROOT / "runs" / "pilots" / "teacher-farm-1003.json"
SFT = ROOT / "runs" / "pilots" / "teacher-farm-1003-sft.json"
FINAL = ROOT / "runs" / "pilots" / "teacher-farm-1003-final.json"
LOG = ROOT / "runs" / "ops" / "teacher-farm-1003.log"


def main() -> None:
    if FINAL.exists():
        raise SystemExit(f"{FINAL} exists; refusing overwrite")
    deadline = time.monotonic() + 24 * 3600
    while True:
        tail = LOG.read_text(encoding="utf-8", errors="replace")[-512:] if LOG.exists() else ""
        if "[ops] exit " in tail:
            break
        if time.monotonic() >= deadline:
            FINAL.write_text(json.dumps({"status": "farm still running after 24 hours"}, indent=2),
                             encoding="utf-8")
            raise SystemExit("farm did not exit within 24 hours")
        time.sleep(30)
    farm = json.loads(FARM.read_text(encoding="utf-8"))
    convert = subprocess.run([sys.executable, str(ROOT / "ops" /
                              "teacher_farm_convert_1003.py")], cwd=ROOT,
                             check=False)
    if convert.returncode:
        FINAL.write_text(json.dumps({"status": "conversion failed",
                                     "farm_status": farm["status"]}, indent=2),
                         encoding="utf-8")
        raise SystemExit(convert.returncode)
    selected = json.loads(SFT.read_text(encoding="utf-8"))
    result = {"status": "converted", "farm_status": farm["status"],
              "attempted_tasks": sum(r["tasks"] for r in farm["stages"]),
              "kept_wins": sum(r["kept"] for r in farm["stages"]),
              "estimated_usd": farm["estimated_usd"], "choices": farm["choices"],
              "selected_episodes": selected["episodes"],
              "selected_sft_segments": selected["sft_segments"],
              "selected_files": [r["sft"] for r in selected["files"]]}
    if selected["files"]:
        env = {**os.environ, "GYM_BUDGET": "32768"}
        cmd = [sys.executable, str(WT / "sft" / "train_sft.py"), "--data",
               *result["selected_files"], "--name", "teacher-farm-1003",
               "--dry-run"]
        dry = subprocess.run(cmd, cwd=WT, env=env, check=False,
                             capture_output=True, text=True)
        print(dry.stdout, end="", flush=True)
        if dry.stderr:
            print(dry.stderr, file=sys.stderr, flush=True)
        result["dry_run_exit"] = dry.returncode
        result["dry_run_summary"] = next((line for line in reversed(
            dry.stdout.splitlines()) if line.startswith("[sft]")), "")
        result["status"] = "dry_run_passed" if dry.returncode == 0 else "dry_run_failed"
    FINAL.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[finalize] {result['status']}: {result['selected_episodes']} "
          f"selected episodes, {result['selected_sft_segments']} segments", flush=True)
    if result["status"] == "dry_run_failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

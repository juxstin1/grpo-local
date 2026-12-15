"""Mission 2 sequence: each step runs only if the previous one exited 0 (eval_q4 stop rules apply).
  python -u ops/run_mission2.py            # 0.8b smoke -> 0.8b core -> 4b smoke -> 4b core
  python -u ops/run_mission2.py 4b         # only the listed sizes, same order
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [
    ["--size", "0.8b", "--np", "2", "--suite", "core", "--limit", "1"],
    ["--size", "0.8b", "--np", "2", "--suite", "core"],
    ["--size", "4b", "--np", "2", "--suite", "core", "--limit", "1"],
    ["--size", "4b", "--np", "2", "--suite", "core"],
]
sizes = sys.argv[1:]
for args in (s for s in STEPS if not sizes or s[1] in sizes):
    print(f"[mission2] eval_q4 {' '.join(args)}", flush=True)
    rc = subprocess.run([sys.executable, "-u", str(HERE / "eval_q4.py"), *args]).returncode
    if rc:
        print(f"[mission2] stopped: exit {rc} at {' '.join(args)}", flush=True)
        sys.exit(rc)
print("[mission2] all steps done", flush=True)

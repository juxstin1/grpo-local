"""Blank-reply probe: 0.8B SFT Q4 on fresh (non-holdout, non-train-seed) file_work items, transcripts saved.
Same h3 harness as the 10-15 eval minus --sealed. Diagnosis only, not a score."""
import json, subprocess, sys
from pathlib import Path

OPS = Path(r"C:\Users\juxxs\vllm\grpo-local\ops")
sys.path.insert(0, str(OPS))
import eval_q4 as q  # noqa: E402

GYM = q.GYM
sys.path.insert(0, str(GYM))
import file_work  # noqa: E402

SCRATCH = Path(__file__).resolve().parent.parent / "runs" / "probes"   # generated item sets
SCRATCH.mkdir(parents=True, exist_ok=True)
items = [s for seed in (6101, 6102, 6103) for s in file_work.specs(seed)]
for it in items:
    it.pop("files", None)
    it.setdefault("checks", [])
setf = SCRATCH / "probe_file_work_6101-6103.json"
setf.write_text(json.dumps({"family": "file_work", "schema": "gym_v1", "items": items}, indent=1), encoding="utf-8")

gguf = q.gguf_path("0.8b", "sft")
q.check_sha(gguf)
proc = q.start_server(gguf, 2, q.LOGS / "q4-server-0.8b-sft-blankprobe.log")
try:
    cmd = [sys.executable, "eval.py", "--set", str(setf), "--attempts", "1", "--slug", "probe-blank-0.8b-sft-1021" + ("-nothink" if "--no-thinking" in sys.argv else ""),
           "--base", q.BASE, "--served-model", "q4-sft", "--model", q.MODELS["0.8b"], "--runner", "docker",
           "--workers", "2", "--tool-dialect", "bionic", "--bionic-profile", "default", "--budget", "16000",
           "--compact", "--note-style", "facts", "--max-turns", "32", "--transcripts",
           "--expect-prompts", str(q.TRAIN)] + (["--no-thinking"] if "--no-thinking" in sys.argv else [])
    print(" ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=GYM)
    print("eval rc", rc, flush=True)
finally:
    q.stop_server(proc)

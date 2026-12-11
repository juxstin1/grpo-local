"""0.8B SFT Q4, thinking off, h3 harness, transcripts on, on fresh items (not holdout seeds, not SFT train seeds).
Diagnosis only, not a score. Usage: fresh_probe.py <slug> <family>:<seed,seed,...> [...]"""
import json, subprocess, sys
from pathlib import Path

OPS = Path(r"C:\Users\juxxs\vllm\grpo-local\ops")
sys.path.insert(0, str(OPS))
import eval_q4 as q  # noqa: E402

sys.path.insert(0, str(q.GYM))
import office_draft, repo_gen  # noqa: E402

GEN = {"edit": lambda s: repo_gen.make_specs(s, "edit"), "office_draft": office_draft.specs}
TURNS = {"edit": 32, "office_draft": 48}
SCRATCH = Path(__file__).resolve().parent.parent / "runs" / "probes"   # generated item sets
SCRATCH.mkdir(parents=True, exist_ok=True)
slug = sys.argv[1]
gguf = q.gguf_path("0.8b", "sft")
q.check_sha(gguf)
proc = q.start_server(gguf, 2, q.LOGS / f"q4-server-{slug}.log")
try:
    for arg in sys.argv[2:]:
        fam, seeds = arg.split(":")
        items = [dict(s) for seed in seeds.split(",") for s in GEN[fam](int(seed))]
        for it in items:
            it.pop("files", None)
            it.setdefault("checks", [])
        setf = SCRATCH / f"{slug}-{fam}.json"
        setf.write_text(json.dumps({"family": fam, "schema": "gym_v1", "items": items}, indent=1), encoding="utf-8")
        cmd = [sys.executable, "eval.py", "--set", str(setf), "--attempts", "1", "--slug", f"{slug}-{fam}",
               "--base", q.BASE, "--served-model", "q4-sft", "--model", q.MODELS["0.8b"], "--runner", "docker",
               "--workers", "2", "--tool-dialect", "bionic", "--bionic-profile", "default", "--budget", "16000",
               "--compact", "--note-style", "facts", "--max-turns", str(TURNS[fam]), "--transcripts",
               "--expect-prompts", str(q.TRAIN), "--no-thinking"]
        print(" ".join(cmd), flush=True)
        print("eval rc", subprocess.call(cmd, cwd=q.GYM), flush=True)
finally:
    q.stop_server(proc)

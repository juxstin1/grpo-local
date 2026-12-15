"""Mission 5 step 3: the full run (2026-10-02). Base Qwen3.5-4B, Bionic dialect, 32k.

doc_digest t1 (cap 46, with the projects-first hint) x {off, skeleton, facts}; mhqa_t
h3/h5/h7 (caps 10/12/16) with compaction OFF, then compaction conditions only for a tier
whose peak context reached the 75% trigger in the off run. 5 sealed items x 2 attempts,
4 attempts in parallel per set. One notebook log line per finished set.
Code = worktree grpo-local-wt-filetools (branch feat/bionic-file-tools).
"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

WT = Path(r"C:\Users\juxxs\vllm\grpo-local-wt-filetools\sandbox-gym")
PY = r"C:\Users\juxxs\vllm\grpo-local\.venv\Scripts\python.exe"
LOG = Path(r"C:\Users\juxxs\vllm\grpo-local\notebook\Log\2026-10-02.md")
OUT = Path(r"C:\Users\juxxs\vllm\grpo-local\runs\fullrun-1002")
HINT = "First find the names of all the projects, then look up each one's figure."
TRIGGER = int(0.75 * 32768)
COMMON = ["--budget", "32768", "--sealed", "--attempts", "2", "--workers", "4", "--runner", "docker",
          "--tool-dialect", "bionic", "--model", "Qwen/Qwen3.5-4B"]
COND = {"off": [], "skeleton": ["--compact", "--note-style", "skeleton"],
        "facts": ["--compact", "--note-style", "facts"]}


def run_set(task: str, setfile: str, cap: int, cond: str, extra: list[str]) -> dict:
    slug = f"full-{task}-{cond}"
    cmd = [PY, "-u", "eval.py", "--set", f"data/holdout/{setfile}", "--max-turns", str(cap),
           "--slug", slug, *COMMON, *COND[cond], *extra]
    t0 = time.time()
    with open(OUT / f"{slug}.log", "w", encoding="utf-8") as f:
        rc = subprocess.run(cmd, cwd=WT, stdout=f, stderr=subprocess.STDOUT).returncode
    res = WT / "data" / "results" / slug
    summ = next(iter(sorted(res.glob("*.summary.json"))), None)
    s = json.loads(summ.read_text(encoding="utf-8")) if summ else {}
    raws = [json.loads(l) for p in sorted((res / "raw").glob("*.jsonl"))
            for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if (res / "raw").exists() else []
    att = [r for r in raws if r.get("passed") is not None]
    resets = [r["compact"]["resets"] for r in att if r.get("compact")]
    nf = [r["note_facts"] for r in att if r.get("note_facts")]
    peak = max((r.get("max_ctx_tokens") or 0) for r in att) if att else 0
    endpoint = COMMON[COMMON.index("--base") + 1] if "--base" in COMMON else "http://127.0.0.1:8000 (home vllm-r3-32k)"
    crashed = rc != 0 or not att
    row = {"task": task, "cond": cond, "rc": rc, "crashed": crashed, "endpoint": endpoint, "minutes": round((time.time() - t0) / 60, 1),
           "passes": sum(bool(r["passed"]) for r in att), "attempts": len(att),
           "reasons": s.get("fail_reasons", {}), "resets_avg": round(statistics.mean(resets), 2) if resets else None,
           "facts_avg": round(statistics.mean(x["correct"] for x in nf), 2) if nf else None,
           "decoys_avg": round(statistics.mean(x["decoys"] for x in nf), 2) if nf else None,
           "n_keys": nf[0]["n_keys"] if nf else None, "peak_ctx": peak, "slug": slug}
    with open(OUT / "rows.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    with open(LOG, "a", encoding="utf-8") as f:
        if crashed:
            f.write(f"- {time.strftime('%H:%M')} [claude] FINDING CRASH fullrun {task} {cond}: rc {rc}, "
                    f"{row['attempts']} attempts recorded -- NOT a result; see runs/fullrun-1002/{slug}.log [VERIFIED]\n")
        else:
            f.write(f"- {time.strftime('%H:%M')} [claude] RESULT fullrun {task} {cond} @ {endpoint}: {row['passes']}/{row['attempts']} pass, "
                f"reasons {row['reasons']}, resets avg {row['resets_avg']}, facts {row['facts_avg']}/{row['n_keys']} "
                f"decoys {row['decoys_avg']}, peak ctx {peak}, {row['minutes']} min, rc {rc} — "
                f"runs/fullrun-1002/{slug}.log [VERIFIED]\n")
    print(json.dumps(row), flush=True)
    return row


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for cond in ("off", "skeleton", "facts"):
        run_set("dd-t1", "smoke_docdigest_t1_9601-9605.json", 46, cond, ["--hint", HINT])
    tiers = (("mhqa-h3", "smoke_mhqa_t_h3_9201-9205.json", 10),
             ("mhqa-h5", "smoke_mhqa_t_h5_9211-9215.json", 12),
             ("mhqa-h7", "smoke_mhqa_t_h7_9221-9225.json", 16))
    for task, setfile, cap in tiers:
        row = run_set(task, setfile, cap, "off", [])
        if row["peak_ctx"] >= TRIGGER:
            for cond in ("skeleton", "facts"):
                run_set(task, setfile, cap, cond, [])
        else:
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(f"- {time.strftime('%H:%M')} [claude] DECISION fullrun {task}: peak ctx {row['peak_ctx']} < trigger "
                        f"{TRIGGER} in compaction-off run -> compaction conditions skipped (would repeat 'off') [VERIFIED]\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())

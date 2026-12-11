"""Mission 2 gate 0: is the gym -> llama-server path sound? (GPU, ~15 min; run only with the user's go)

  python ops/q4_gate0.py --dry-run          # show what it would do
  python ops/q4_gate0.py                    # 0.8b-base by default

Checks, with the exact server and eval commands ops/eval_q4.py uses:
 1. template parity: llama-server /apply-template == the HF tokenizer render (thinking on,
    generation prompt) for real training conversations;
 2. reasoning split: a thinking-on chat returns reasoning_content, and content has no <think>;
 3. one episode each of repo_q, file_work, doc_digest via eval.py --limit 1: graded, zero request
    errors, tool calls parsed (tool_uses > 0); doc_digest must hit >= 1 compaction reset.
Prints GO / NO-GO and writes runs/pilots/q4-gate0.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_q4 as E  # noqa: E402

TRAIN = HERE.parent.parent / "runpod-sft-1007" / "dataset" / "train.jsonl"
PROBE_SETS = ["smoke_repoq_t1_9301-9305", "smoke_file_work_9951-9955", "smoke_docdigest_t1_9601-9605"]
OUT = HERE.parent / "runs" / "pilots" / "q4-gate0.json"


def template_parity(size: str, n: int = 3) -> dict:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(E.MODELS[size])
    rows = [json.loads(l) for l in TRAIN.read_text(encoding="utf-8").splitlines()[:n]]
    out = []
    for r in rows:
        msgs = [{"role": m["role"], "content": m["content"]} for m in r["messages"]]
        want = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        got = requests.post(f"{E.BASE}/apply-template", timeout=60, json={
            "messages": msgs, "chat_template_kwargs": {"enable_thinking": True}}).json().get("prompt", "")
        i = next((k for k in range(min(len(want), len(got))) if want[k] != got[k]), None)
        if i is None and len(want) != len(got):
            i = min(len(want), len(got))
        out.append({"id": r["id"], "match": i is None, "len_hf": len(want), "len_server": len(got),
                    **({} if i is None else {"first_diff": i, "hf": want[max(0, i - 40):i + 40],
                                             "server": got[max(0, i - 40):i + 40]})})
    return {"ok": all(x["match"] for x in out), "rows": out}


def reasoning_split() -> dict:
    d = requests.post(f"{E.BASE}/v1/chat/completions", timeout=300, json={
        "model": "q4", "max_tokens": 1024, "temperature": 0.7, "top_p": 0.95,
        "chat_template_kwargs": {"enable_thinking": True},
        "messages": [{"role": "user", "content": "What is 17*23? Reply with just the number."}]}).json()
    msg = d["choices"][0]["message"]
    content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or ""
    return {"ok": bool(reasoning.strip()) and "<think>" not in content and bool(content.strip()),
            "reasoning_chars": len(reasoning), "content": content[:80]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="0.8b", choices=E.ARMS)
    ap.add_argument("--arm", default="base")
    ap.add_argument("--np", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    gguf = E.gguf_path(a.size, a.arm)
    sha = E.check_sha(gguf)
    ev = argparse.Namespace(attempts=1, limit=1, workers=1, np=a.np)
    cmds = [E.eval_cmd(a.size, a.arm, s, ev) for s in PROBE_SETS]
    if a.dry_run:
        print("server:", " ".join(E.server_cmd(gguf, a.np)))
        print("1. /apply-template vs HF tokenizer on", TRAIN.name, "rows 0-2")
        print("2. thinking-on chat -> reasoning_content split")
        for slug, cmd in cmds:
            print(f"3. (cwd {E.GYM}) {' '.join(cmd)}")
        return

    report = {"gguf": gguf.name, "sha256": sha, "started": time.strftime("%F %T")}
    proc = E.start_server(gguf, a.np, E.LOGS / f"q4-server-{a.size}-{a.arm}.log")
    try:
        report["template_parity"] = template_parity(a.size)
        report["reasoning_split"] = reasoning_split()
        report["episodes"] = {}
        import subprocess
        for (slug, cmd), s in zip(cmds, PROBE_SETS):
            rc = subprocess.run(cmd, cwd=E.GYM, timeout=90 * 60).returncode
            r = E.set_result(slug)
            tools = 0
            for f in (E.GYM / "data" / "results" / slug / "raw").glob("*.jsonl"):
                tools += sum(json.loads(l).get("tool_uses", 0) for l in f.read_text(encoding="utf-8").splitlines() if l.strip())
            ok = rc == 0 and r["graded"] == 1 and r["errors"] == 0 and tools > 0
            if "docdigest" in s:
                ok = ok and r["resets"] >= 1
            report["episodes"][s] = {**r, "rc": rc, "tool_uses": tools, "ok": ok}
    finally:
        E.stop_server(proc)
    checks = [report["template_parity"]["ok"], report["reasoning_split"]["ok"],
              *[e["ok"] for e in report["episodes"].values()]]
    report["verdict"] = "GO" if all(checks) else "NO-GO"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(report["verdict"])


if __name__ == "__main__":
    main()

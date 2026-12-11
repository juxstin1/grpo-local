"""Compaction-only eval: does the handoff note keep the facts the writer has seen?

Isolates the NOTE from the rest of the episode. A run never resumes and never
grades an answer: it scores the note itself against ground truth.

State = one doc_digest train seed (tier 1) + a scripted read trace: consecutive
read_file_lines calls through the REAL Bionic file tool (bionic_file_tools.py),
filled up to the compaction trigger (notes.COMPACT_TRIGGER x budget, minus the task).
Two kinds per seed:
  fresh  window 1 from line 1, no previous note
  carry  window 2 (continues where window 1 stopped) + previous note = the GOLD
         facts of window 1 -- tests the "carry every finding forward" step that
         produced 'Done: None' in the 2026-10-02 smokes
The prompt is the tree's own notes.handoff_prompt (same wording, sections, caps).

Score per note (doc_digest's own matchers: key_found / has_atom):
  seen       keys stated in this window          -> recall = found / seen
  carry      keys in the previous note            -> carry recall
  decoys     decoy values anywhere in the note   (the summary grader fails on these)
  over_cap   finish 'length' or note > NOTE_CAP tokens (fail, never truncated)
A request error is MISSING, never a zero.

Writers are OpenAI-compatible endpoints (--writer, repeatable):
  name=<label>,base=<url>,model=<id>[,key=<ENV>][,think=on|off][,max=<tokens>]
  local 4B : name=q4b,base=http://127.0.0.1:8000/v1,model=Qwen/Qwen3.5-4B,think=on
  DeepInfra: name=dsv4,base=https://api.deepinfra.com/v1/openai,
             model=deepseek-ai/DeepSeek-V4-Flash-0731,key=DEEPINFRA_API_KEY

  ..\\.venv\\Scripts\\python.exe note_eval.py --seeds 5100-5109 --style facts ^
      --writer name=dsv4,base=...,model=...,key=DEEPINFRA_API_KEY --samples 2 --tag pilot
  ..\\.venv\\Scripts\\python.exe note_eval.py --report out/notes-pilot.jsonl

Imports notes.py / doc_digest.py / bionic_file_tools.py from --tree (default the
wt-filetools worktree, which holds facts style, cumulative notes, NOTE_CAP 800).
Nothing there is modified.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

HERE = Path(__file__).resolve().parent
DEFAULT_TREE = HERE.parent.parent / "grpo-local-wt-filetools"
DOC = "docs/report.md"
READER_SEES = "the task, the plan, the workspace files and the tools"   # sandbox-gym/compact.py:76
CHARS_PER_TOKEN = 4.4       # doc_digest's measured filler ratio (Qwen3.5 tokenizer)

MORE = re.compile(r"\n\[\d+ more lines; call read_file_lines again with startLine=\d+\]$")

notes: Any = None            # bound by load_tree() from --tree
dd: Any = None
bft: Any = None
_TOK = None


def load_tree(tree: Path) -> None:
    global notes, dd, bft
    sys.path[:0] = [str(tree), str(tree / "sandbox-gym")]
    import bionic_file_tools as _bft
    import doc_digest as _dd
    import notes as _notes
    notes, dd, bft = _notes, _dd, _bft


def ntok(text: str) -> int:
    """Qwen3.5 token count (local HF cache); chars / 4.4 if no tokenizer."""
    global _TOK
    if _TOK is None:
        try:
            from transformers import AutoTokenizer
            _TOK = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", local_files_only=True)
        except Exception:
            _TOK = False
    if _TOK is False:
        return round(len(text) / CHARS_PER_TOKEN)
    return len(_TOK(text, add_special_tokens=False)["input_ids"])


# --- states -------------------------------------------------------------------------

def _call_text(start: int, end: int) -> str:
    args = {"path": DOC, "startLine": start, "endLine": end}
    return f'<tool_call>{json.dumps({"name": "read_file_lines", "arguments": args})}</tool_call>'


def read_window(root: Path, first: int, token_room: int) -> tuple[str, str, int]:
    """Consecutive reads from `first` until the trace would pass `token_room`.
    -> (trace in compact.trace_text format, the doc text read, next unread line)."""
    out, read, line, turn, used = [], [], first, 0, 0
    total = len(bft.rust_lines((root / DOC).read_text(encoding="utf-8")))
    while line <= total:
        end = line + bft.READ_WINDOW_LINES - 1
        obs = bft.read_file_lines(root, {"path": DOC, "startLine": line, "endLine": end})
        step = f"[turn {turn + 1}] {_call_text(line, end)}\n[result]\n{obs}"
        n = ntok(step) + 1                      # +1: the joining newline
        if used + n > token_room and out:
            break
        out.append(step)
        used += n
        body = MORE.sub("", obs)
        read.append(body)
        line += len(body.split("\n"))
        turn += 1
    return "\n".join(out), "\n".join(read), line


def build_states(seeds: list[int], budget: int, style: str) -> list[dict]:
    states = []
    for seed in seeds:
        if seed in dd.RESERVED:
            sys.exit(f"seed {seed} is a sealed doc_digest holdout -- never eval notes on it")
        spec = dd._spec(seed, 1, budget)
        gt, task = spec["gt"], spec["prompt"]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel, body in spec["files"].items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding="utf-8")
            prev_note, first = None, 1
            for kind in ("fresh", "carry"):
                # room = trigger minus the note prompt's fixed parts (task, prev note, frame)
                frame = notes.handoff_prompt(task, "", READER_SEES, prev_note=prev_note,
                                             style=style)
                room = notes.compact_trigger_tokens(budget) - ntok(frame)
                trace, read, nxt = read_window(root, first, room)
                seen = [i for i, k in enumerate(gt["keys"]) if dd.key_found(read, k, gt["heads"])]
                carried = ([] if prev_note is None else
                           [i for i, k in enumerate(gt["keys"])
                            if dd.key_found(prev_note, k, gt["heads"])])
                decoys_seen = [i for i, d in enumerate(gt["decoys"])
                               if all(dd.has_atom(read, a) for a in d["atoms"])]
                states.append({
                    "id": f"dd-t1-{seed}-{kind}", "seed": seed, "kind": kind, "budget": budget,
                    "lines": [first, nxt - 1], "trace_tokens": ntok(trace),
                    "seen": seen, "carry": carried, "decoys_seen": decoys_seen,
                    "prompt": notes.handoff_prompt(task, trace, READER_SEES,
                                                   prev_note=prev_note, style=style),
                    "gt": gt})
                # window 2 starts where window 1 stopped; its previous note = gold window-1 facts
                prev_note = "Facts:\n" + "\n".join(
                    f"- {gt['keys'][i]['project']}: {gt['keys'][i]['text']}" for i in seen
                ) if seen else "Facts:\n(none yet)"
                first = nxt
    return states


# --- writers ------------------------------------------------------------------------

def parse_writer(spec: str) -> dict:
    w = dict(kv.split("=", 1) for kv in spec.split(","))
    for need in ("name", "base", "model"):
        if need not in w:
            sys.exit(f"--writer needs {need}=: {spec}")
    w.setdefault("think", "on")
    return w


def write_note(w: dict, prompt: str, seed: int) -> dict:
    """One note call. -> {note, finish, think_chars, usage} or {error}."""
    local = w["base"].startswith("http://127.") or "localhost" in w["base"]
    think = w["think"] == "on"
    body = {"model": w["model"], "messages": [{"role": "user", "content": prompt}],
            "temperature": notes.NOTE_TEMPERATURE, "seed": seed}
    if local:
        # the gym's call: thinking capped at NOTE_THINK_CAP, note at NOTE_CAP, one budget
        body["max_tokens"] = int(w.get("max", notes.NOTE_CALL_MAX if think else notes.NOTE_CAP))
        body["chat_template_kwargs"] = {"enable_thinking": think}
    else:
        body["max_tokens"] = int(w.get("max", 8000))     # hosted teachers reason freely
    headers = {}
    if w.get("key"):
        headers["Authorization"] = f"Bearer {os.environ.get(w['key'], '')}"
    t0 = time.time()
    try:
        r = requests.post(w["base"].rstrip("/") + "/chat/completions", json=body,
                          headers=headers, timeout=600)
        r.raise_for_status()
        j = r.json()
    except Exception as e:
        return {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    ch = j["choices"][0]
    msg = ch["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    if "</think>" in content:                       # no reasoning parser on the server
        reasoning, content = content.split("</think>", 1)
    return {"note": content.strip(), "finish": ch.get("finish_reason"),
            "think_chars": len(reasoning), "usage": j.get("usage"),
            "secs": round(time.time() - t0, 1)}


# --- scoring ------------------------------------------------------------------------

def score(state: dict, res: dict) -> dict:
    gt, note = state["gt"], res["note"]
    found = [i for i, k in enumerate(gt["keys"]) if dd.key_found(note, k, gt["heads"])]
    decoys = [i for i, d in enumerate(gt["decoys"])
              if all(dd.has_atom(note, a) for a in d["atoms"])]
    toks = ntok(note)
    seen, carry = state["seen"], state["carry"]
    return {
        "note_tokens": toks,
        "over_cap": notes.over_cap(res["finish"], toks),
        "found": found,
        "recall_seen": len(set(found) & set(seen)) / len(seen) if seen else None,
        "recall_carry": len(set(found) & set(carry)) / len(carry) if carry else None,
        "unseen_found": sorted(set(found) - set(seen) - set(carry)),   # should be empty
        "decoys": decoys,
        "perfect": (set(seen) | set(carry)) <= set(found) and not decoys,
    }


# --- run / report -------------------------------------------------------------------

def seed_range(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def run(a) -> Path:
    load_tree(Path(a.tree))
    style = a.style
    out = HERE / "out" / f"notes-{a.tag}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "error" not in r:
                done.add((r["writer"], r["state"], r["sample"]))
    states = build_states(seed_range(a.seeds), a.budget, style)
    for s in states:
        print(f"state {s['id']}: lines {s['lines']}, trace {s['trace_tokens']} tok, "
              f"seen {len(s['seen'])}, carry {len(s['carry'])}, decoys seen {len(s['decoys_seen'])}")
    writers = [parse_writer(w) for w in a.writer]
    jobs = [(w, s, k) for w in writers for s in states for k in range(a.samples)
            if (w["name"], s["id"], k) not in done]
    print(f"{len(jobs)} note calls ({len(done)} already done) -> {out}")
    if a.dry:
        return out
    with ThreadPoolExecutor(a.workers) as ex, out.open("a", encoding="utf-8") as fh:
        futs = {ex.submit(write_note, w, s["prompt"], 1000 * s["seed"] + k): (w, s, k)
                for w, s, k in jobs}
        for f in as_completed(futs):
            w, s, k = futs[f]
            res = f.result()
            row = {"writer": w["name"], "model": w["model"], "think": w["think"],
                   "style": style, "tree": str(a.tree), "note_cap": notes.NOTE_CAP,
                   "state": s["id"], "kind": s["kind"], "sample": k,
                   "seen": s["seen"], "carry": s["carry"], "lines": s["lines"],
                   "trace_tokens": s["trace_tokens"]}
            if "error" in res:
                row["error"] = res["error"]
                print(f"  {w['name']} {s['id']}#{k}: ERROR {res['error'][:120]}")
            else:
                row.update(res, **score(s, res))
                print(f"  {w['name']} {s['id']}#{k}: recall {row['recall_seen']} "
                      f"carry {row['recall_carry']} decoys {len(row['decoys'])} "
                      f"over_cap {row['over_cap']} ({row['note_tokens']} tok)")
            fh.write(json.dumps(row) + "\n")
            fh.flush()
    return out


def report(path: Path) -> None:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault((r["writer"], r["style"], r["kind"]), []).append(r)

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return f"{statistics.mean(xs):.2f}" if xs else "-"

    print(f"{'writer':<12}{'style':<10}{'kind':<7}{'n':>4}{'miss':>5}{'recall':>8}"
          f"{'carry':>7}{'perfect':>8}{'decoy%':>8}{'overcap%':>9}{'tok':>6}")
    for (w, st, kind), rs in sorted(groups.items()):
        ok = [r for r in rs if "error" not in r]
        miss = len(rs) - len(ok)
        if not ok:
            print(f"{w:<12}{st:<10}{kind:<7}{0:>4}{miss:>5}")
            continue
        pct = lambda f: f"{100 * sum(1 for r in ok if f(r)) / len(ok):.0f}"
        # over-cap notes fail: recall counts as 0 for them, never as the text they held
        rec = [0.0 if r["over_cap"] else r["recall_seen"] for r in ok]
        car = [0.0 if r["over_cap"] else r["recall_carry"] for r in ok]
        print(f"{w:<12}{st:<10}{kind:<7}{len(ok):>4}{miss:>5}{mean(rec):>8}{mean(car):>7}"
              f"{pct(lambda r: r['perfect'] and not r['over_cap']):>8}"
              f"{pct(lambda r: r['decoys']):>8}{pct(lambda r: r['over_cap']):>9}"
              f"{statistics.median(r['note_tokens'] for r in ok):>6.0f}")
    odd = [r for r in rows if r.get("unseen_found")]
    if odd:
        print(f"\nWARNING {len(odd)} notes state keys the writer never saw -- check the matcher")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tree", default=str(DEFAULT_TREE))
    ap.add_argument("--seeds", default="5100-5104")
    ap.add_argument("--budget", type=int, default=32768)
    ap.add_argument("--style", default="facts", choices=["facts", "skeleton"])
    ap.add_argument("--writer", action="append", default=[])
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--dry", action="store_true", help="build + print states, no calls")
    ap.add_argument("--report", help="summarize an out/notes-*.jsonl and exit")
    a = ap.parse_args()
    if a.report:
        report(Path(a.report))
        return
    out = run(a)
    if not a.dry and out.exists():
        print()
        report(out)


if __name__ == "__main__":
    main()

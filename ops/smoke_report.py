"""doc_digest smoke transcript -> the user's REPORT BLOCK (2026-10-02).

Rebuilds what each read/search actually returned from the generated document (the
transcript keeps only the first 3000 chars of a result), then checks which target
facts she saw, which made it into a note, and which decoys did.

  .venv\\Scripts\\python.exe ops\\smoke_report.py <transcript.json> <set.json> [--sandbox <sandbox-gym dir>]
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path


def num_re(x: float) -> re.Pattern:
    s = f"{x:g}"
    return re.compile(r"(?<![\d.])" + re.escape(s) + r"(?![\d])")


def atom_hit(text: str, atom) -> bool:
    kind, val = atom
    if kind == "num":
        return bool(num_re(float(val)).search(text))
    return val.lower() in text.lower()


def fact_in(text: str, fact: dict) -> bool:
    return all(atom_hit(text, a) for a in fact["atoms"])


def main(tpath: Path, setpath: Path, sandbox: Path) -> str:
    sys.path.insert(0, str(sandbox))
    import repo_gen  # noqa: E402
    d = json.loads(tpath.read_text(encoding="utf-8"))
    item = next(i for i in json.loads(setpath.read_text(encoding="utf-8"))["items"]
                if i["name"] == d["name"])
    gt = item["ground_truth"]
    gt = json.loads(gt) if isinstance(gt, str) else gt
    spec = repo_gen.find_spec(item["seed"], item["family"], item["name"])
    doc_lines = spec["files"]["docs/report.md"].splitlines()

    def window(a: dict) -> str:
        s = int(a.get("startLine") or 1)
        e = int(a.get("endLine") or s + 199)
        e = min(e, s + 199, len(doc_lines))
        return "\n".join(doc_lines[s - 1:e])

    def search(a: dict) -> str:
        q = str(a.get("query") or a.get("pattern") or "")
        try:
            rx = re.compile(q, re.I)
            return "\n".join(ln for ln in doc_lines if rx.search(ln))
        except re.error:
            return "\n".join(ln for ln in doc_lines if q.lower() in ln.lower())

    reset_turns = sorted({r["turn"] for r in d.get("resets", []) if r.get("outcome") == "ok"})
    reads, wins, searches, seen = 0, [], [], {k["project"]: [] for k in gt["keys"]}
    for i, t in enumerate(d["turns"], start=1):
        a = t.get("action")
        if not a:
            continue
        name, args = a["name"], a.get("arguments") or {}
        if name in ("read_file_lines", "read_file_chars", "read_file"):
            reads += 1
            if name == "read_file_lines":
                s = int(args.get("startLine") or 1)
                e = int(args.get("endLine") or s + 199)
                wins.append(min(e, s + 199) - s + 1)
            text = window(args) if name == "read_file_lines" else (t.get("obs") or "")
        elif name in ("search_file_line", "search"):
            searches.append((i, str(args.get("query") or args.get("pattern") or "")))
            text = search(args)
        else:
            text = t.get("obs") or ""
        for k in gt["keys"]:
            if k["head"].lower() in text.lower() and fact_in(text, k):
                seen[k["project"]].append(i)

    repeated = False
    for rt in reset_turns:
        before = {q for (i, q) in searches if i <= rt}
        if any(q in before for (i, q) in searches if i > rt):
            repeated = True
    notes = [(r["n"], r.get("turn"), r.get("note_text") or "")
             for r in d.get("resets", []) if r.get("outcome") == "ok"]
    all_notes = "\n".join(n for *_, n in notes)
    correct = [k["project"] for k in gt["keys"] if fact_in(all_notes, k)]
    decoys = [x["text"] for x in gt["decoys"] if fact_in(all_notes, x)]
    lost = {p: ts for p, ts in seen.items() if ts and p not in correct}

    L = [f"- Run: {d['name']} ({tpath.parent.parent.name}) | {'PASS' if d.get('passed') else 'FAIL'} | "
         f"{d.get('fail_reason')} | {len(d['turns'])}/{d.get('max_turns')}",
         "- Resets: " + (f"{len(notes)} — " + ", ".join(
             f"{r.get('tokens_before')}→{r.get('context_tokens')}" for r in d.get("resets", [])
             if r.get("outcome") == "ok") if notes else "0"),
         f"- Reading: {reads} read calls, typical window {int(statistics.median(wins)) if wins else '-'} lines, "
         f"{len(searches)} search calls, repeated searches after a reset: {'yes' if repeated else 'no'}",
         "- Notes:"]
    for n, turn, text in notes:
        L += [f"  - Note {n} (before turn {turn + 1}):", "```text", text.strip(), "```"]
    if not notes:
        L.append("  - (no resets, no notes)")
    L += [f"- Facts in notes: {len(correct)}/{len(gt['keys'])} correct target facts "
          f"({', '.join(correct) or 'none'}); {len(decoys)} decoy/wrong ({', '.join(decoys) or 'none'})",
          "- Found but not written: " + ("; ".join(f"{p} seen at turns {ts}" for p, ts in lost.items())
                                         if lost else "none")]
    return "\n".join(L)


if __name__ == "__main__":
    args = sys.argv[1:]
    sb = Path(r"C:\Users\juxxs\vllm\grpo-local-wt-filetools\sandbox-gym")
    if "--sandbox" in args:
        sb = Path(args[args.index("--sandbox") + 1])
    print(main(Path(args[0]), Path(args[1]), sb))

"""Transcript JSON (sandbox-gym eval.py --transcripts) -> readable markdown trace.

One table row per turn: turn, context tokens, tool call (short), result size, result gist,
her reasoning in one sentence. Every compaction reset is marked in place with the note she
wrote, in full. The raw transcript is copied next to the .md.

  .venv\\Scripts\\python.exe ops\\trace_md.py <transcript.json> [<out_dir>]
"""
from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path


def one_line(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def reasoning_sentence(r: str) -> str:
    """Her reasoning in one sentence: the last complete sentence (usually the decision
    she acted on), else the tail."""
    r = re.sub(r"\s+", " ", r or "").strip()
    if not r:
        return "(no reasoning)"
    sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", r) if len(x.strip()) > 12]
    return one_line(sents[-1] if sents else r, 170)


def call_short(t: dict) -> str:
    a = t.get("action")
    if not a:
        c = one_line(t.get("content", ""), 80)
        return f"*(no tool)* {c}" if c else "*(no tool, empty)*"
    args = a.get("arguments") or {}
    parts = []
    for k, v in args.items():
        v = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
        parts.append(f"{k}={one_line(v, 40)}")
    return f"`{a['name']}`(" + ", ".join(parts) + ")"


def gist(t: dict) -> str:
    obs = t.get("obs") or ""
    first = next((ln for ln in obs.splitlines() if ln.strip()), "")
    return one_line(first, 90) or "—"


def esc(s: str) -> str:
    return s.replace("|", "\\|")


def build(path: Path, out_dir: Path | None = None) -> Path:
    d = json.loads(path.read_text(encoding="utf-8"))
    out_dir = out_dir or path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / path.name
    if raw.resolve() != path.resolve():
        shutil.copy2(path, raw)
    resets = {}
    for r in d.get("resets", []):
        resets.setdefault(r.get("turn"), []).append(r)
    L = [f"# Trace: {d['name']}",
         "",
         f"- passed: **{d.get('passed')}** | stop: `{d.get('stop')}` | fail reason: "
         f"`{d.get('fail_reason')}` | turns: {len(d['turns'])}/{d.get('max_turns')} | "
         f"budget: {d.get('budget')} | tools: {d.get('tool_dialect')}",
         f"- resets: {sum(1 for r in d.get('resets', []) if r.get('outcome') == 'ok')} ok "
         f"/ {len(d.get('resets', []))} logged",
         f"- ground truth: {one_line(str(d.get('ground_truth')), 300)}",
         f"- raw transcript: [{raw.name}]({raw.name})",
         "",
         "| # | ctx tok | tool call | result | gist | reasoning (1 sentence) |",
         "|---|---|---|---|---|---|"]

    def flush_resets(turn_idx):
        for r in resets.get(turn_idx, []):
            L.append("")
            L.append(f"> **RESET {r.get('n')}** before turn {turn_idx + 1} — trigger "
                     f"`{r.get('trigger')}`, outcome `{r.get('outcome')}`, context "
                     f"{r.get('tokens_before')} → {r.get('context_tokens')} tok, note "
                     f"{r.get('note_tokens')} tok"
                     + (" (TRUNCATED)" if r.get("truncated") else "")
                     + (" (view trimmed)" if r.get("view_trimmed") else ""))
            L.append("")
            L.append("```text")
            L.append((r.get("note_text") or "(no note text recorded)").rstrip())
            L.append("```")
            if r.get("plan"):
                L.append(f"Plan pinned: {one_line(str(r.get('plan')), 300)}")
            L.append("")
            L.append("| # | ctx tok | tool call | result | gist | reasoning (1 sentence) |")
            L.append("|---|---|---|---|---|---|")

    for i, t in enumerate(d["turns"]):
        flush_resets(i)
        size = t.get("obs_chars", len(t.get("obs") or ""))
        trunc = " ✂" if t.get("truncated") else ""
        L.append(f"| {i + 1} | {t.get('prompt_tokens', '?')}{trunc} | {esc(call_short(t))} | "
                 f"{size} ch | {esc(gist(t))} | {esc(reasoning_sentence(t.get('reasoning', '')))} |")
    flush_resets(len(d["turns"]))
    last = d["turns"][-1] if d["turns"] else {}
    L += ["", "## Final reply", "", "```text", (last.get("content") or "").strip()[:3000], "```"]
    md = out_dir / (path.stem + ".trace.md")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    return md


if __name__ == "__main__":
    p = Path(sys.argv[1])
    print(build(p, Path(sys.argv[2]) if len(sys.argv) > 2 else None))

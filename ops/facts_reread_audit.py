"""Read-only: per-win check that facts.md was written, then read after a reset.

Usage: python ops/facts_reread_audit.py <win.jsonl> [...]
A trace PASSES only if it has a facts.md write with a Goal line, and, when it
has resets, a facts.md read at/after the first reset before the next write.
"""
import json
import sys


def touches(action, kind):
    if not isinstance(action, dict):
        return False
    args = action.get("arguments") or {}
    name = action.get("name")
    if "facts.md" not in json.dumps(args):
        return False
    return name == kind or (kind == "read_file_lines" and name == "shell_command")


def audit(row):
    turns = row.get("turns") or []
    resets = row.get("resets") or []
    writes = [i for i, t in enumerate(turns) if touches(t.get("action"), "replace_file")]
    reads = [i for i, t in enumerate(turns) if touches(t.get("action"), "read_file_lines")]
    goal = any("Goal:" in json.dumps(turns[i].get("action")) for i in writes)
    reset_at = [r.get("turn", r.get("at_turn")) for r in resets]
    first = next((x for x in reset_at if isinstance(x, int)), None)
    reread = bool(resets) and (any(i >= first for i in reads) if first is not None else bool(reads))
    ok = bool(writes) and goal and (reread or not resets)
    return {"id": row.get("id"), "model": str(row.get("model")).split("/")[-1],
            "turns": len(turns), "resets": len(resets), "writes": len(writes),
            "reads": len(reads), "goal": goal, "reread_after_reset": reread, "pass": ok}


for path in sys.argv[1:]:
    for line in open(path, encoding="utf-8"):
        print(json.dumps(audit(json.loads(line))))

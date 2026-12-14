"""Grader for data/local-jobs-v1 (held-out: never train on these tasks or tune prompts on their failures).

A task: {"name", "job", "prompt", "files": {rel: text}, "check": {...}}. check keys (all optional):
  may_change     [rel]            start files allowed to differ; every other start file must stay byte-equal
  allowed_new    [rel]            new files allowed besides expect_equal keys; anything else = unexpected file
  expect_equal   {rel: text}      exact content (CRLF->LF, trailing newlines ignored)
  expect_absent  [rel]            files that must be gone
  dirs_absent    [rel]            folders that must be gone
  regex          {rel: [re]}      each must match (re.S | re.M)
  regex_absent   {rel: [re]}      none may match
  order          {rel: [re, re]}  first match of each pattern appears in this order
  only_lines     {rel: {"base": text, "lines": [n]}}  same line count as base; only 1-based lines n may differ
  juce_compile   true             ops/juce_build_check.check(root) must compile + link
  reply_tail     [line]           the final reply's last non-empty lines, exactly (strict); a lenient variant
                                  (backticks/asterisks stripped) is reported separately as reply_loose

grade() returns every failure, split into work (files/compile) and reply (the requested last lines).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _norm(s: str) -> str:
    return s.replace("\r\n", "\n").rstrip("\n")


def _files(root: Path) -> dict[str, Path]:
    out = {}
    for p in root.rglob("*"):
        if p.is_file() and not p.is_symlink():
            out[p.relative_to(root).as_posix()] = p
    return out


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def _loose(s: str) -> str:
    return re.sub(r"[`*]", "", s).strip()


def grade(root: Path, task: dict, reply: str | None) -> dict:
    root, chk, start = Path(root), task["check"], task["files"]
    now = _files(root)
    work: list[str] = []
    may = set(chk.get("may_change", []))
    expect = chk.get("expect_equal", {})
    absent = set(chk.get("expect_absent", []))
    for rel, text in start.items():
        if rel in may or rel in expect or rel in absent:
            continue
        if rel not in now:
            work.append(f"deleted:{rel}")
        elif _norm(_read(now[rel])) != _norm(text):
            work.append(f"changed:{rel}")
    allowed = set(start) | set(expect) | set(chk.get("allowed_new", []))
    for rel in sorted(set(now) - allowed):
        work.append(f"unexpected-file:{rel}")
    for rel, text in expect.items():
        if rel not in now:
            work.append(f"missing:{rel}")
        elif _norm(_read(now[rel])) != _norm(text):
            work.append(f"wrong-content:{rel}")
    for rel in sorted(absent):
        if rel in now:
            work.append(f"still-there:{rel}")
    for rel in chk.get("dirs_absent", []):
        if (root / rel).is_dir():
            work.append(f"dir-still-there:{rel}")
    for key, want in (("regex", True), ("regex_absent", False)):
        for rel, pats in chk.get(key, {}).items():
            if rel not in now:
                if want:
                    work.append(f"missing:{rel}")
                continue
            text = _read(now[rel])
            for pat in pats:
                if bool(re.search(pat, text, re.S | re.M)) != want:
                    work.append(f"{'no-match' if want else 'forbidden'}:{rel}:{pat[:50]}")
    for rel, pats in chk.get("order", {}).items():
        if rel in now:
            text = _read(now[rel])
            pos = [m.start() if (m := re.search(p, text, re.S | re.M)) else -1 for p in pats]
            if -1 not in pos and any(a >= b for a, b in zip(pos, pos[1:])):
                work.append(f"wrong-order:{rel}")
    for rel, spec in chk.get("only_lines", {}).items():
        if rel in now:
            base, cand = _norm(spec["base"]).split("\n"), _norm(_read(now[rel])).split("\n")
            if len(base) != len(cand):
                work.append(f"line-count-changed:{rel}:{len(base)}->{len(cand)}")
            else:
                bad = [i + 1 for i, (a, b) in enumerate(zip(base, cand)) if a != b and i + 1 not in spec["lines"]]
                if bad:
                    work.append(f"other-lines-changed:{rel}:{bad[:5]}")
    compile_log = ""
    if chk.get("juce_compile") and not any(w.startswith(("missing:", "deleted:")) for w in work):
        import juce_build_check
        ok, compile_log = juce_build_check.check(root)
        if not ok:
            work.append("compile-failed")
    tail = chk.get("reply_tail", [])
    lines = [ln.strip() for ln in (reply or "").splitlines() if ln.strip()]
    got = lines[-len(tail):] if tail else []
    reply_ok = reply is not None and (not tail or got == tail)
    reply_loose = reply is not None and (not tail or [_loose(x) for x in got] == [_loose(x) for x in tail])
    return {"pass": not work and reply_ok, "work_ok": not work, "reply_ok": reply_ok,
            "reply_loose": reply_loose, "work_failures": work, "reply_got": got,
            "compile_log": compile_log}

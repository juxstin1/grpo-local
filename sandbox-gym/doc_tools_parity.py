"""Differential check: doc_tools.py (gym) vs Bionic's own code for office_document + make_pdf.

Bionic side = its TypeScript tool layer (builtinTools.ts, bundled and run in node by
doc_tools_parity.mjs) + its Rust console (office::run_with_program / pdf::make_in, run by
`cargo run --example doc_tools_parity`, which answers like web.rs ws_json) + the real OfficeCLI.
Gym side = agent.run_action -> doc_tools. Both run the same call sequence in the SAME root
directory (absolute paths appear in OfficeCLI output), one after the other, with OfficeCLI
residents closed and the root wiped in between. Any byte difference in a tool result, a tool
schema or a written PDF is a parity bug.

  $env:BIONIC_DIR = "C:\\Users\\juxxs\\bionic\\llama-studio-doc-tools"   # needs make_pdf
  ..\\.venv\\Scripts\\python.exe doc_tools_parity.py [--no-office] [--no-pdf]

Exit 0 = all equal. Needs node, cargo, and (for office) the vendored OfficeCLI 1.0.153.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agent  # noqa: E402
import doc_tools as D  # noqa: E402
from runner import Runner  # noqa: E402
from schema import Action  # noqa: E402
from workspace import Workspace  # noqa: E402

NODE = shutil.which("node") or "C:/Program Files/nodejs/node.exe"
BIONIC = Path(os.environ.get("BIONIC_DIR") or D.DEFAULT_BIONIC_DIR)


# --------------------------------------------------------------------------- cases

def pdf_cases(rng: random.Random) -> list[dict]:
    words = ("budget launch Project Marlow risk vendor team region total the of and "
             "caf\u00e9 na\u00efve \u2014 \u2019quoted\u2019 \u2192 (paren) back\\slash "
             "\U0001F600 tab\there **bold** `code` Supercalifragilisticexpialidociousword"
             "andmoreandmoreandmoreandmoreandmore 1,234 $7,000").split(" ")

    def line():
        kind = rng.random()
        text = " ".join(rng.choice(words) for _ in range(rng.randint(1, 30)))
        if kind < .15:
            return "#" * rng.randint(1, 7) + rng.choice([" ", "  ", "\t", ""]) + text
        if kind < .35:
            return rng.choice(["- ", "* ", "+ ", "1. ", "12) ", "  - ", "-"]) + text
        if kind < .45:
            n = rng.randint(1, 5)
            return "| " + " | ".join(rng.choice(words) for _ in range(n)) + " |"
        if kind < .5:
            return rng.choice(["|---|---|", "| :-- | --: |", "|-|", "| --- |"])
        if kind < .6:
            return ""
        return text

    out = []
    for i in range(200):
        md = rng.choice(["\n", "\r\n"]).join(line() for _ in range(rng.randint(1, 120)))
        out.append({"tool": "make_pdf", "args": {"path": f"out/p{i}.pdf", "markdown": md}})
    out.append({"tool": "make_pdf", "args": {"path": "big.pdf", "markdown": "word " * 3999}})
    out.append({"tool": "make_pdf", "args": {"path": "UP.PDF", "markdown": "# x"}})
    for args in ({"markdown": "# x"}, {"path": "a.pdf"}, {"path": 5, "markdown": "x"},
                 {"path": "a.pdf", "markdown": None}, {"path": "a.txt", "markdown": "x"},
                 {"path": "a.pdf", "markdown": " \n\t "}, {"path": "a.pdf", "markdown": "x" * 20001},
                 {"path": "../escape.pdf", "markdown": "x"}, {"path": "sub/../../e.pdf", "markdown": "x"},
                 {"path": "C:/Windows/Temp/parity-escape.pdf", "markdown": "x"}, {"path": "", "markdown": "x"}):
        out.append({"tool": "make_pdf", "args": args})
    return out


def office_cases() -> list[dict]:
    para = lambda t, style=None: {"command": "add", "parent": "/body", "type": "paragraph",  # noqa: E731
                                  "props": {"text": t, **({"style": style} if style else {})}}
    seq = [
        {"action": "create", "path": "r.docx", "format": "docx"},
        {"action": "create", "path": "r.docx", "format": "docx"},
        {"action": "apply", "path": "r.docx", "operations": [para("Summary", "Heading1"),
                                                              para("Budget is $5,000."),
                                                              para("Caf\u00e9 \u2014 na\u00efve")]},
        {"action": "view", "path": "r.docx", "view": "text"},
        {"action": "view", "path": "r.docx", "view": "outline"},
        {"action": "get", "path": "r.docx", "selector": "/body/p[1]"},
        {"action": "query", "path": "r.docx", "selector": "paragraph"},
        {"action": "validate", "path": "r.docx"},
        {"action": "apply", "path": "r.docx", "operations": [{"command": "set", "path": "/body/p[99]",
                                                              "props": {"text": "x"}}]},
        {"action": "apply", "path": "r.docx", "operations": [{"command": "frob"}]},
        {"action": "apply", "path": "r.docx", "operations": [{"command": "add", "zzz": 1, "aaa": 2}]},
        {"action": "apply", "path": "r.docx", "operations": [{"command": "add", "props": "x"}]},
        {"action": "apply", "path": "r.docx", "operations": [{"parent": "/body"}]},
        {"action": "apply", "path": "r.docx", "operations": ["x"]},
        {"action": "apply", "path": "r.docx", "operations": []},
        {"action": "apply", "path": "r.docx"},
        {"action": "view", "path": "r.docx"},
        {"action": "get", "path": "r.docx"},
        {"action": "query", "path": "r.docx", "selector": ""},
        {"action": "create", "path": "n.docx"},
        {"action": "create", "path": "n.docx", "format": "xlsx"},
        {"action": "view", "path": "r.docx", "view": "text", "format": "docx"},
        {"action": "view", "path": "../x.docx", "view": "text"},
        {"action": "view", "path": "/abs.docx", "view": "text"},
        {"action": "view", "path": "C:/abs.docx", "view": "text"},
        {"action": "view", "path": "./r.docx", "view": "text"},
        {"action": "view", "path": "a/../r.docx", "view": "text"},
        {"action": "view", "path": "r.txt", "view": "text"},
        {"action": "view", "path": ".docx", "view": "text"},
        {"action": "view", "path": "missing.docx", "view": "text"},
        {"action": "create", "path": "nodir/x.docx", "format": "docx"},
        {"action": "create", "path": "R2.DOCX", "format": "docx"},
        {"action": "create", "path": "  ", "format": "docx"},
        {"action": "create", "path": "r.docx", "format": "docx", "foo": 1},
        {"action": "create", "path": "q.docx", "format": "pdf"},
        {"action": "create", "path": "q.docx", "format": 5},
        {"action": "nope", "path": "r.docx"},
        {"action": "view", "path": "r.docx", "view": "text", "timeoutMs": "5"},
        {"action": "view", "path": "r.docx", "view": "text", "timeoutMs": -1},
        {"action": "view", "path": "r.docx", "view": "text", "timeoutMs": 5.5},
        {"action": "view", "path": "r.docx", "view": "text", "timeoutMs": 60000},
        {"action": "get", "path": "r.docx", "selector": 5},
        {"action": "apply", "path": "r.docx", "operations": "x"},
        {"action": "view", "path": "r.docx", "view": None},
        {"path": "r.docx"},
        {"action": "view", "path": 5},
        {"action": "", "path": "r.docx"},
        {"action": "create", "path": "t.xlsx", "format": "xlsx"},
        {"action": "apply", "path": "t.xlsx", "operations": [{"command": "set", "path": "/Sheet1/A1",
                                                              "props": {"value": "Region"}}]},
        {"action": "view", "path": "t.xlsx", "view": "text"},
        {"action": "create", "path": "s.pptx", "format": "pptx"},
        {"action": "view", "path": "s.pptx", "view": "stats"},
    ]
    return [{"tool": "office_document", "args": a} for a in seq]


# --------------------------------------------------------------------------- runners

def node(*args) -> None:
    env = dict(os.environ, BIONIC_DIR=str(BIONIC))
    subprocess.run([NODE, str(HERE / "doc_tools_parity.mjs"), *map(str, args)], check=True, env=env)


def cargo_example(tmp: Path, requests: list[dict]) -> list[dict]:
    (tmp / "rs_in.json").write_text(json.dumps(requests, ensure_ascii=False), encoding="utf-8")
    subprocess.run(["cargo", "run", "-q", "--manifest-path", str(BIONIC / "console" / "Cargo.toml"),
                    "--example", "doc_tools_parity", "--", str(tmp / "rs_in.json"), str(tmp / "rs_out.json")],
                   check=True)
    return json.loads((tmp / "rs_out.json").read_text(encoding="utf-8"))


def wipe(root: Path) -> None:
    if root.exists():
        for f in root.rglob("*"):
            if f.suffix.lower() in (".docx", ".xlsx", ".pptx", ".xlsm"):
                D.office_close(f)
        shutil.rmtree(root)
    root.mkdir(parents=True)


def files_digest(root: Path) -> dict[str, str]:
    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(root.rglob("*.pdf"))}


def bionic_side(tmp: Path, root: Path, cases: list[dict]) -> list[str]:
    wipe(root)
    (tmp / "cases.json").write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    node("collect", tmp / "cases.json", tmp / "collect.json")
    collected = json.loads((tmp / "collect.json").read_text(encoding="utf-8"))
    reqs = [{"route": c["url"], "root": str(root), "body": c["body"]} for c in collected if c["fetched"]]
    answers = iter(cargo_example(tmp, reqs) if reqs else [])
    responses = [next(answers) if c["fetched"] else None for c in collected]
    (tmp / "responses.json").write_text(json.dumps(responses, ensure_ascii=False), encoding="utf-8")
    node("finish", tmp / "cases.json", tmp / "responses.json", tmp / "final.json")
    return json.loads((tmp / "final.json").read_text(encoding="utf-8"))


def gym_side(root: Path, cases: list[dict]) -> list[str]:
    wipe(root)
    ws = Workspace(root, Runner("host"))
    return [agent.run_action(ws, Action(name=c["tool"], arguments=c["args"]), [c["tool"]]) for c in cases]


SIZE_RE = re.compile(r'"sizeBytes": \d+')


def compare(label: str, cases, bionic: list[str], gym: list[str]) -> int:
    """Byte equality, except artifact.sizeBytes: OfficeCLI writes run-dependent bytes into the
    package (same file differs by a few bytes from one OfficeCLI run to the next, Bionic vs
    Bionic too), so that one number is masked and counted separately."""
    bad = size_only = 0
    for c, b, g in zip(cases, bionic, gym):
        if b != g and SIZE_RE.sub("#", b) == SIZE_RE.sub("#", g):
            size_only += 1
            continue
        if b != g:
            bad += 1
            if bad <= 6:
                i = next((k for k in range(min(len(b), len(g))) if b[k] != g[k]), min(len(b), len(g)))
                lo = max(0, i - 80)
                print(f"MISMATCH {label} {json.dumps(c['args'], ensure_ascii=True)[:120]} @char {i}"
                      f"\n  bionic {b[lo:i + 120]!a}\n  gym    {g[lo:i + 120]!a}")
    print(f"{label}: {len(cases)} cases, {bad} mismatches"
          + (f" ({size_only} differ only in OfficeCLI's artifact sizeBytes)" if size_only else ""))
    return bad


def main() -> int:
    do_office = "--no-office" not in sys.argv and D.office_available()
    if do_office:   # one binary for both sides (the worktree has no vendor/ dir)
        os.environ["OFFICECLI_PATH"] = D.officecli_candidate()
    do_pdf = "--no-pdf" not in sys.argv
    tmp = Path(tempfile.mkdtemp(prefix="docparity-"))
    root = tmp / "root"
    bad = 0

    node("specs", tmp / "specs.json")
    bionic_specs = {s["function"]["name"]: s for s in json.loads((tmp / "specs.json").read_text(encoding="utf-8"))}
    sys_text = "x\n" + "\n".join(f"  {n}(" for n in ("office_document", "make_pdf"))
    gym_specs = {s["function"]["name"]: s for s in agent._openai_tools([{"role": "system", "content": sys_text}])}
    for name in ("office_document", "make_pdf"):
        same = json.dumps(bionic_specs.get(name), sort_keys=False) == json.dumps(gym_specs.get(name), sort_keys=False)
        print(f"schema {name}: {'equal' if same else 'DIFFERENT'}")
        if not same:
            bad += 1
            print("  bionic", json.dumps(bionic_specs.get(name))[:600], "\n  gym   ", json.dumps(gym_specs.get(name))[:600])

    if do_pdf:
        cases = pdf_cases(random.Random(11))
        b = bionic_side(tmp, root, cases)
        b_files = files_digest(root)
        g = gym_side(root, cases)
        g_files = files_digest(root)
        bad += compare("make_pdf results", cases, b, g)
        diff = sorted(k for k in set(b_files) | set(g_files) if b_files.get(k) != g_files.get(k))
        print(f"make_pdf files: {len(b_files)} written, {len(diff)} differ" + (f" e.g. {diff[:3]}" if diff else ""))
        bad += len(diff)
    if do_office:
        cases = office_cases()
        b = bionic_side(tmp, root, cases)
        g = gym_side(root, cases)
        bad += compare("office_document results", cases, b, g)
    elif "--no-office" not in sys.argv:
        print("office_document: SKIPPED (no OfficeCLI; set OFFICECLI_PATH or BIONIC_DIR)")
    wipe(root)
    shutil.rmtree(tmp, ignore_errors=True)
    print("PARITY OK" if not bad else f"PARITY FAILED ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

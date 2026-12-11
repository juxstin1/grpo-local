"""Bounded, model-separated DeepInfra teacher collection on fresh train tasks.

Run detached with ops.ps1. Every stage preflights the holdout seal and writes
immutable raw wins, failures, and stats before this coordinator advances.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
GYM = ROOT.parent / "grpo-local-wt-filetools" / "sandbox-gym"
DATA = GYM / "data" / "teacher"
REPORT = ROOT / "runs" / "pilots" / "teacher-farm-1003.json"
CATALOG = "https://api.deepinfra.com/models/list"
CAP_USD = 5.0

DS = "deepseek-ai/DeepSeek-V4-Flash-0731"
GLM = "zai-org/GLM-5.3-Flash"
GPT = "openai/gpt-oss-120b"
V4 = "deepseek-ai/DeepSeek-V4-Flash"


def save(state: dict) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(state, indent=2), encoding="utf-8")


def stage(state: dict, cards: dict, label: str, family: str, seeds: str,
          model: str, *, names: list[str] | None = None, budget: int = 16000,
          turns: int = 32, profile: str = "default") -> dict:
    name = f"farm-1003-{label}"
    if state["estimated_usd"] >= CAP_USD:
        state["status"] = "stopped: estimated cost cap"
        save(state)
        raise SystemExit(state["status"])
    if any((DATA / f"{name}{suffix}").exists() for suffix in
           (".jsonl", ".fail.jsonl", ".stats.json")):
        state["status"] = f"stopped: {name} output exists"
        save(state)
        raise SystemExit(state["status"])
    card = cards.get(model)
    if not card or card.get("deprecated") or "tools" not in card.get("tags", []):
        raise SystemExit(f"{model}: no current tool-capable catalog card")
    names = names or []
    common = [sys.executable, "collect_teacher.py", "--name", name,
              "--family", family, "--seeds", seeds, "--all-train-tasks",
              "--model", model, "--attempts", "1", "--keep-per-task", "1",
              "--workers", "1", "--budget", str(budget), "--max-turns",
              str(turns), "--bionic-profile", profile, "--compact",
              "--note-style", "facts", "--runner", "docker"]
    for task_name in names:
        common += ["--task-name", task_name]
    if subprocess.run(common + ["--plan-only"], cwd=GYM, check=False).returncode:
        state["status"] = f"stopped: {name} preflight failed"
        save(state)
        raise SystemExit(state["status"])
    print(f"[farm] {name}: {model}, {family}, seeds {seeds}, "
          f"{len(names) or 'all'} tasks", flush=True)
    state["active"] = name
    save(state)
    result = subprocess.run(common, cwd=GYM, check=False)
    if result.returncode:
        state["status"] = f"stopped: {name} collector exit {result.returncode}"
        save(state)
        raise SystemExit(state["status"])
    stats = json.loads((DATA / f"{name}.stats.json").read_text(encoding="utf-8"))
    task_stats = stats["per_task"]
    usage = stats["usage"]
    price = card["pricing"]
    discount = 1 - (price.get("discount") or 0)
    cost = discount * (usage["prompt_tokens"] * price["cents_per_input_token"]
                       + usage["completion_tokens"] * price["cents_per_output_token"]) / 100
    row = {"name": name, "family": family, "model": model, "seeds": seeds,
           "tasks": len(task_stats), "kept": sum(x["kept"] for x in task_stats.values()),
           "passed": sum(x["passed"] for x in task_stats.values()),
           "errors": sum(x["errors"] for x in task_stats.values()),
           "format_rejected": sum(x["format_rejected"] for x in task_stats.values()),
           "estimated_usd": round(cost, 6), "usage": usage}
    state["stages"].append(row)
    state["estimated_usd"] = round(state["estimated_usd"] + cost, 6)
    state["active"] = None
    save(state)
    print(f"[farm] {name}: {row['kept']}/{row['tasks']} kept, "
          f"{row['errors']} errors, ${cost:.4f} estimated", flush=True)
    if row["errors"]:
        state["status"] = f"stopped: {name} request or execution errors"
        save(state)
        raise SystemExit(state["status"])
    return row


def choose(state: dict, label: str, rows: list[dict]) -> str | None:
    eligible = [r for r in rows if r["kept"] and not r["errors"]]
    if not eligible:
        state["choices"][label] = {"model": None, "reason": "no kept wins"}
        save(state)
        return None
    winner = sorted(eligible, key=lambda r: (-r["kept"],
                    r["estimated_usd"] / r["kept"], r["model"]))[0]
    state["choices"][label] = {"model": winner["model"],
                                "reason": "most kept on matched tasks, then lowest estimated cost per kept win",
                                "matched_tasks": winner["tasks"], "kept": winner["kept"]}
    save(state)
    print(f"[farm] selected {label}: {winner['model']} "
          f"({winner['kept']}/{winner['tasks']})", flush=True)
    return winner["model"]


def ranges(first: int, last: int, size: int):
    for lo in range(first, last + 1, size):
        yield lo, min(lo + size - 1, last)


def main() -> None:
    if REPORT.exists():
        raise SystemExit(f"{REPORT} exists; refusing to restart or overwrite")
    cards = {r["model_name"]: r for r in requests.get(CATALOG, timeout=20).json()}
    state = {"status": "running", "active": None, "estimated_usd": 0.0,
             "cap_usd": CAP_USD, "stages": [], "choices": {},
             "selection_rule": "most kept on matched tasks, then estimated cost per kept win"}
    save(state)

    # Established 10-task repo finalist: V4-Flash-0731 kept 10/10.
    for lo, hi in ranges(7461, 7510, 10):
        stage(state, cards, f"repo-{lo}-{hi}", "repo_q", f"{lo}-{hi}", DS,
              budget=16000, turns=24, profile="legacy")

    # Four mechanically checked artifact actions; clarification has its own bucket.
    for lo, hi in ranges(8313, 8352, 5):
        names = [f"filework-{kind}-{seed}" for seed in range(lo, hi + 1)
                 for kind in ("text", "markdown", "remove", "correct")]
        stage(state, cards, f"files-{lo}-{hi}", "file_work", f"{lo}-{hi}", DS,
              names=names, budget=8000, turns=24)

    ask_rows = []
    names = [f"filework-clarify_one-{seed}" for seed in range(8303, 8313)]
    for model, slug in ((GLM, "glm"), (GPT, "gptoss"), (DS, "ds")):
        ask_rows.append(stage(state, cards, f"ask-screen-{slug}", "file_work",
                              "8303-8312", model, names=names, budget=8000,
                              turns=12))
    ask_model = choose(state, "clarify_one", ask_rows)
    if ask_model:
        for lo, hi in ranges(8353, 8372, 10):
            names = [f"filework-clarify_one-{seed}" for seed in range(lo, hi + 1)]
            stage(state, cards, f"ask-{lo}-{hi}", "file_work", f"{lo}-{hi}",
                  ask_model, names=names, budget=8000, turns=12)

    deck_rows = []
    for model, slug in ((DS, "ds"), (GLM, "glm"), (V4, "v4")):
        deck_rows.append(stage(state, cards, f"deck-screen-{slug}", "pptx_make",
                               "8402-8406", model, budget=8000, turns=48))
    deck_model = choose(state, "pptx_make", deck_rows)
    if deck_model:
        for lo, hi in ranges(8407, 8426, 5):
            stage(state, cards, f"deck-{lo}-{hi}", "pptx_make", f"{lo}-{hi}",
                  deck_model, budget=8000, turns=48)

    digest_rows = []
    for model, slug in ((GLM, "glm"), (DS, "ds")):
        digest_rows.append(stage(state, cards, f"digest-screen-{slug}",
                                 "doc_digest", "6121-6124", model,
                                 budget=16000, turns=72, profile="legacy"))
    digest_model = choose(state, "doc_digest", digest_rows)
    if digest_model:
        for lo, hi in ranges(6125, 6134, 2):
            stage(state, cards, f"digest-{lo}-{hi}", "doc_digest", f"{lo}-{hi}",
                  digest_model, budget=16000, turns=72, profile="legacy")

    state["status"] = "complete"
    state["active"] = None
    save(state)
    print(f"[farm] complete: {sum(r['kept'] for r in state['stages'])} kept, "
          f"${state['estimated_usd']:.4f} estimated", flush=True)


if __name__ == "__main__":
    main()

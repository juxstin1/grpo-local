"""Run one matched, graded DeepInfra gym attempt per candidate model.

This is a bounded selection pilot. It never converts traces into the training
pool or chooses a winner from one attempt. Each model gets a separate file.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
GYM = ROOT.parent / "grpo-local-wt-filetools" / "sandbox-gym"
CATALOG_URL = "https://api.deepinfra.com/models/list"
MODELS = (
    ("XiaomiMiMo/MiMo-V2.6-Flash", "mimo26"),
    ("MiniMaxAI/MiniMax-M3", "minimaxm3"),
    ("nvidia/NVIDIA-Nemotron-3.5-Lightning", "nemotron35"),
    ("openai/gpt-oss-120b", "gptoss120b"),
    ("zai-org/GLM-5.3-Flash", "glm53"),
    ("deepseek-ai/DeepSeek-V4-Flash", "dsv4"),
    ("deepseek-ai/DeepSeek-V4-Flash-0731", "dsv40731"),
    ("deepseek-ai/DeepSeek-V4.1-Flash", "dsv41"),
)
# Opt-in only (about 20x Flash price): runs only when named with --only-model.
OPT_IN = (("deepseek-ai/DeepSeek-V4-Pro-0813", "dsv4pro0813"),)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--family", required=True)
    seeds = ap.add_mutually_exclusive_group(required=True)
    seeds.add_argument("--seed", type=int)
    seeds.add_argument("--seeds", help="inclusive range, e.g. 7456-7460")
    ap.add_argument("--limit", type=int, default=1,
                    help="number of generated tasks per model")
    ap.add_argument("--task-name", action="append", default=[],
                    help="exact generated task name, forwarded to preflight and collector")
    ap.add_argument("--budget", type=int, default=8000)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--bionic-profile", choices=("legacy", "default", "none"),
                    default="legacy")
    ap.add_argument("--skip-model", action="append", default=[])
    ap.add_argument("--only-model", action="append", default=[])
    ap.add_argument("--hint", default="", help="collection-only system-prompt line")
    ap.add_argument("--hint-file", help="read the collection-only hint from a UTF-8 file")
    ap.add_argument("--max-estimated-usd", type=float, default=1.5)
    a = ap.parse_args()
    if a.max_estimated_usd <= 0 or a.limit <= 0:
        ap.error("--max-estimated-usd and --limit must be positive")

    seed_arg = a.seeds or str(a.seed)

    out = ROOT / "runs" / "pilots" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing overwrite")
    catalog = {r["model_name"]: r for r in requests.get(CATALOG_URL, timeout=20).json()}
    report = {"name": a.name, "family": a.family, "seeds": seed_arg,
              "limit": a.limit,
              "budget": a.budget, "max_turns": a.max_turns,
              "bionic_profile": a.bionic_profile,
              "task_names": a.task_name, "rows": []}
    total_estimated_usd = 0.0

    # Verify the holdout seal and task selection before any paid episode.
    first_model = a.only_model[0] if a.only_model else MODELS[0][0]
    preflight = [sys.executable, "collect_teacher.py", "--name", a.name + "-plan",
                 "--family", a.family, "--seeds", seed_arg,
                 "--all-train-tasks", "--model", first_model,
                 "--limit", str(a.limit), "--attempts", "1",
                 "--plan-only"]
    for task_name in a.task_name:
        preflight += ["--task-name", task_name]
    if subprocess.run(preflight, cwd=GYM, check=False).returncode:
        raise SystemExit("pilot preflight failed before API work")

    for model, slug in MODELS + OPT_IN:
        if (model, slug) in OPT_IN and model not in a.only_model:
            continue
        if model in a.skip_model:
            continue
        if a.only_model and model not in a.only_model:
            continue
        card = catalog.get(model)
        if not card or card.get("deprecated") or "tools" not in card.get("tags", []):
            raise SystemExit(f"candidate unavailable for tools: {model}")
        if total_estimated_usd >= a.max_estimated_usd:
            print(f"[pilot] stopped at ${total_estimated_usd:.4f} estimated use", flush=True)
            break
        name = f"{a.name}-{slug}"
        data = GYM / "data" / "teacher"
        if any((data / f"{name}{suffix}").exists() for suffix in
               (".jsonl", ".fail.jsonl", ".stats.json")):
            raise SystemExit(f"{name}: output already exists; refusing overwrite")
        cmd = [sys.executable, "collect_teacher.py", "--name", name,
               "--family", a.family, "--seeds", seed_arg,
               "--all-train-tasks", "--model", model, "--limit", str(a.limit),
               "--attempts", "1", "--keep-per-task", "1", "--workers", "1",
               "--budget", str(a.budget), "--max-turns", str(a.max_turns),
               "--bionic-profile", a.bionic_profile, "--compact",
               "--note-style", "facts", "--runner", "docker"]
        hint = Path(a.hint_file).read_text(encoding="utf-8").strip() if a.hint_file else a.hint
        if hint:
            cmd += ["--hint", hint]
        for task_name in a.task_name:
            cmd += ["--task-name", task_name]
        print(f"[pilot] {model} -> {name}", flush=True)
        result = subprocess.run(cmd, cwd=GYM, check=False)
        if result.returncode:
            raise SystemExit(f"{name}: collector exit {result.returncode}")
        stats = json.loads((data / f"{name}.stats.json").read_text(encoding="utf-8"))
        tasks = stats["per_task"]
        usage = stats["usage"]
        pricing = card["pricing"]
        discount = 1 - (pricing.get("discount") or 0)
        estimated_usd = discount * (
            usage["prompt_tokens"] * pricing["cents_per_input_token"]
            + usage["completion_tokens"] * pricing["cents_per_output_token"]
        ) / 100
        total_estimated_usd += estimated_usd
        row = {"model": model, "collection": name,
               "task_count": len(tasks), "task_ids": list(tasks),
               "kept": sum(t["kept"] for t in tasks.values()),
               "passed": sum(t["passed"] for t in tasks.values()),
               "format_rejected": sum(t["format_rejected"] for t in tasks.values()),
               "errors": sum(t["errors"] for t in tasks.values()),
               "usage": usage, "estimated_usd": round(estimated_usd, 6)}
        report["rows"].append(row)
        report["total_estimated_usd"] = round(total_estimated_usd, 6)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[pilot] {model}: kept={row['kept']} passed={row['passed']} "
              f"format_rejected={row['format_rejected']} errors={row['errors']} "
              f"estimated_usd={estimated_usd:.4f}", flush=True)
        if row["errors"]:
            raise SystemExit(f"{name}: request or execution error; stopped pilot")


if __name__ == "__main__":
    main()

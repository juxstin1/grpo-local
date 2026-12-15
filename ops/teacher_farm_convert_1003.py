"""Incrementally render completed selected-model farm wins for Qwen SFT."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WT = ROOT.parent / "grpo-local-wt-filetools"
FARM = ROOT / "runs" / "pilots" / "teacher-farm-1003.json"
REPORT = ROOT / "runs" / "pilots" / "teacher-farm-1003-sft.json"
DATA = WT / "sandbox-gym" / "data" / "teacher"
OUT = WT / "sft" / "data"
DS = "deepseek-ai/DeepSeek-V4-Flash-0731"


def selected_model(row: dict, choices: dict) -> str | None:
    name = row["name"]
    if name.startswith(("farm-1003-repo-", "farm-1003-files-")):
        return DS
    for prefix, key in (("farm-1003-ask-", "clarify_one"),
                        ("farm-1003-deck-", "pptx_make"),
                        ("farm-1003-digest-", "doc_digest")):
        if name.startswith(prefix):
            return (choices.get(key) or {}).get("model")
    raise ValueError(f"unexpected farm stage {name}")


def count_rows(path: Path) -> int:
    with path.open(encoding="utf-8") as stream:
        return sum(bool(line.strip()) for line in stream)


def main() -> None:
    state = json.loads(FARM.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"farm_status": state["status"], "choices": state["choices"],
              "files": [], "episodes": 0, "sft_segments": 0}
    for row in state["stages"]:
        chosen = selected_model(row, state["choices"])
        if chosen is None or row["model"] != chosen or row["kept"] == 0:
            continue
        source = DATA / f"{row['name']}.jsonl"
        target = OUT / f"{row['name']}.jsonl"
        if not source.is_file():
            raise SystemExit(f"missing completed source {source}")
        if not target.exists():
            env = {**os.environ, "GYM_BUDGET": "32768"}
            cmd = [sys.executable, str(WT / "sft" / "from_teacher.py"),
                   str(source), "--out", str(target), "--min-turns-left", "0"]
            result = subprocess.run(cmd, cwd=WT, env=env, check=False)
            if result.returncode:
                raise SystemExit(f"conversion failed: {row['name']}")
        episodes, segments = count_rows(source), count_rows(target)
        if episodes != row["kept"] or segments < episodes:
            raise SystemExit(f"incomplete conversion: {row['name']}")
        report["files"].append({"source": str(source), "sft": str(target),
                                "bucket": ("file_work_artifact" if row["name"].startswith(
                                    "farm-1003-files-") else
                                    "file_work_clarify" if row["name"].startswith(
                                    "farm-1003-ask-") else row["family"]),
                                "model": row["model"], "episodes": episodes,
                                "segments": segments})
        report["episodes"] += episodes
        report["sft_segments"] += segments
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[sft] {report['episodes']} selected farm episodes, "
          f"{report['sft_segments']} Qwen segments across {len(report['files'])} files")


if __name__ == "__main__":
    main()

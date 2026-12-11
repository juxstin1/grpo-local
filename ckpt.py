"""Checkpoint bookkeeping for train.py, kept free of torch so it can be tested offline.

A checkpoint is a folder  <ckpt_dir>/<run>/step-<N>/  holding:
  adapter/     the LoRA (policy.save_pretrained)
  optim.pt     optimizer state (torch.save)
  rng.pt       torch CPU/CUDA RNG states (torch.save)
  meta.json    step, python RNG state, config snapshot  (written last: its presence marks the folder complete)
"""
from __future__ import annotations

import json
import random
from pathlib import Path


def due(step: int, every: int, total: int) -> bool:
    """Save on every `every`-th step and always on the last one."""
    return step == total or (every > 0 and step % every == 0)


def step_dir(ckpt_dir: str, run: str, step: int) -> Path:
    return Path(ckpt_dir) / run / f"step-{step}"


def write_meta(folder: Path, step: int, config: dict) -> Path:
    state = random.getstate()
    meta = {"step": step, "python_rng": [state[0], list(state[1]), state[2]], "config": config}
    path = Path(folder) / "meta.json"
    path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return path


def read_meta(folder: Path) -> dict:
    path = Path(folder) / "meta.json"
    if not path.exists():
        raise SystemExit(f"{folder} is not a complete checkpoint (no meta.json)")
    meta = json.loads(path.read_text(encoding="utf-8"))
    for name in ("adapter", "optim.pt"):
        if not (Path(folder) / name).exists():
            raise SystemExit(f"{folder} is missing {name}")
    return meta


def restore_python_rng(meta: dict) -> None:
    version, internal, gauss = meta["python_rng"]
    random.setstate((version, tuple(internal), gauss))

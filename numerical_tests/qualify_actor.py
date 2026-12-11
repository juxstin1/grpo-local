"""CPU-only actor adapter acceptance; separate from torch-forbidden qualification."""

import argparse
import builtins
import hashlib
import json
import sys
import unittest
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ops"))
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

FORBIDDEN = {"transformers", "peft", "llama_cpp", "openai", "anthropic", "ray"}


def hashes():
    paths = [
        ROOT / "ops" / name
        for name in (
            "actor_training.py",
            "portable_objectives.py",
            "portable_advantages.py",
            "grpo_q4.py",
            "training_runtime.py",
            "dynamic_sampling.py",
        )
    ]
    paths += list((ROOT / "numerical_tests").glob("*.py"))
    paths += [ROOT / "numerical_tests/legacy_train_step.txt"]
    return {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(name.split(".")[0] in FORBIDDEN for name in sys.modules):
        raise RuntimeError("fresh process required")
    torch.set_default_device("cpu")
    before, attempted = hashes(), []
    original_import = builtins.__import__

    def blocked(name):
        def fail(*args, **kwargs):
            attempted.append(name)
            raise RuntimeError("CPU acceptance forbids " + name)

        return fail

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in FORBIDDEN:
            attempted.append("model-import:" + name)
            raise ImportError("model imports forbidden")
        return original_import(name, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch("builtins.__import__", guarded_import))
        stack.enter_context(patch("socket.socket.connect", blocked("network")))
        stack.enter_context(patch("socket.create_connection", blocked("network")))
        stack.enter_context(patch("subprocess.Popen", blocked("process")))
        stack.enter_context(patch.object(torch.cuda, "_lazy_init", blocked("gpu-init")))
        suite = unittest.defaultTestLoader.discover(
            str(ROOT / "numerical_tests"), pattern="test_*.py"
        )
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    unchanged = before == hashes()
    receipt = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        qualified=result.wasSuccessful()
        and not result.skipped
        and not attempted
        and unchanged
        and not torch.cuda.is_initialized(),
        tests_run=result.testsRun,
        failures=len(result.failures),
        errors=len(result.errors),
        skipped=len(result.skipped),
        blocked_external_attempts=attempted,
        gpu_initialized=torch.cuda.is_initialized(),
        source_unchanged=unchanged,
        source_sha256=before,
        torch_version=torch.__version__,
        python_version=sys.version,
        device="cpu",
        limitations=[
            "Invented logit tables only; no language model, GPU execution or learning quality tested.",
            "One update per batch; no checkpoint reuse, PPO epochs or old-actor persistence.",
        ],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: receipt[k]
                for k in (
                    "qualified",
                    "tests_run",
                    "failures",
                    "errors",
                    "blocked_external_attempts",
                    "gpu_initialized",
                )
            }
        )
    )
    return 0 if receipt["qualified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

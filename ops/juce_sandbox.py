"""Compiler shell for the JUCE jobs: shell_command runs in grpo-juce-sandbox instead of python:3.12-slim.

The image (ops/juce_sandbox/Dockerfile) has g++, CMake, Ninja, JUCE 9.0.2 and the TremoloPlugin
fixture pre-built at /work/TremoloPlugin/build. Per episode a fresh named volume is mounted there;
Docker fills it from the image on first use, so the build tree persists across the episode's shell
calls and `cmake --build build` only recompiles what changed. The host workspace gets an empty
TremoloPlugin/build folder (the mount point; the grader only looks at files). No gym or mirrored-tool
code changes: the runner below only passes the existing image/extra_mounts options.

  python ops/juce_sandbox.py build      # git-archive JUCE, docker build (needs network for apt)
  python ops/juce_sandbox.py selftest   # fixture builds, broken j2 fails with the expected errors
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
IMAGE = "grpo-juce-sandbox:1"
BUILD_AT = "/work/TremoloPlugin/build"
JUCE = Path("C:/Users/juxxs/JUCE")
FIXTURES = ROOT / "data" / "local-jobs-v1" / "fixtures"
WORK = ROOT / "runs" / "juce-sandbox"


def volume_name(tag: str) -> str:
    return "jobs-build-" + "".join(c if c.isalnum() or c in "-_" else "-" for c in tag)


def fresh_volume(name: str) -> None:
    subprocess.run(["docker", "volume", "rm", "-f", name], capture_output=True)
    subprocess.run(["docker", "volume", "create", name], capture_output=True, check=True)


def drop_volume(name: str) -> None:
    subprocess.run(["docker", "volume", "rm", "-f", name], capture_output=True)


def prepare(ws_root: Path, volume: str) -> None:
    """After the task files are written: mount point + empty volume. Sources are touched so they
    are newer than the image's objects and the first build really recompiles them."""
    plug = Path(ws_root) / "TremoloPlugin"
    for src in (plug / "Source").glob("*"):
        os.utime(src)
    (plug / "build").mkdir(parents=True, exist_ok=True)
    fresh_volume(volume)


def make_runner(Runner, volume: str):
    class JuceRunner(Runner):
        def shell(self, workdir, cwd, command, timeout_ms):
            return self._docker_proc(workdir, cwd, ["sh", "-c", command], timeout_ms,
                                     extra_mounts=[(volume, BUILD_AT)])
    return JuceRunner("docker", image=IMAGE)


def build() -> None:
    ctx = WORK / "ctx"
    if ctx.exists():
        shutil.rmtree(ctx)
    ctx.mkdir(parents=True)
    head = subprocess.run(["git", "-C", str(JUCE), "describe", "--tags"], capture_output=True,
                          text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(JUCE), "status", "--porcelain"], capture_output=True,
                           text=True, check=True).stdout.strip()
    assert head == "9.0.2" and not dirty, (head, dirty)
    subprocess.run(["git", "-C", str(JUCE), "archive", "--format=tar", "-o", str(ctx / "juce.tar"), "HEAD"],
                   check=True)
    shutil.copytree(FIXTURES / "TremoloPlugin", ctx / "TremoloPlugin")
    shutil.copy(HERE / "juce_sandbox" / "Dockerfile", ctx / "Dockerfile")
    subprocess.run(["docker", "build", "--progress", "plain", "-t", IMAGE, str(ctx)], check=True)
    print("[built]", IMAGE, flush=True)


def selftest() -> None:
    sys.path.insert(0, str(HERE))
    import q4_bf16_gap as G
    sys.path.insert(0, str(G.GYM))
    from runner import Runner
    import bionic_file_tools as B

    ws = WORK / "selftest"
    if ws.exists():
        shutil.rmtree(ws)
    shutil.copytree(FIXTURES / "TremoloPlugin", ws / "TremoloPlugin")
    vol = volume_name("selftest")
    prepare(ws, vol)
    r = make_runner(Runner, vol)
    run = lambda cmd, cwd, t: r.shell(ws, cwd, cmd, t)

    def call(command, cwd: str | None = "TremoloPlugin", timeout_ms=60000):
        t0 = time.time()
        args = {"command": command, "timeoutMs": timeout_ms} | ({"cwd": cwd} if cwd else {})
        out = B.shell_command(ws, args, run)
        return out, time.time() - t0

    res = {}
    try:
        out, s = call("cmake --build build 2>&1 | tail -4; echo EXIT=$?")
        res["first_build"] = {"secs": round(s, 1), "tail": out[-400:]}
        assert "Linking" in out and "error" not in out.lower(), out
        out, s = call("cmake --build build")
        res["no_op_build"] = {"secs": round(s, 1), "tail": out[-200:]}
        assert "no work to do" in out, out
        shutil.copy(FIXTURES / "j2-PluginProcessor.cpp", ws / "TremoloPlugin/Source/PluginProcessor.cpp")
        out, s = call("cmake --build build 2>&1 | grep -E 'error' | head -8")
        res["broken_build"] = {"secs": round(s, 1), "errors": out}
        assert "getParameterValue" in out and "tau" in out, out
        out, s = call("ls", cwd=None, timeout_ms=5000)
        res["plain_ls"] = {"secs": round(s, 1), "out": out.strip()}
        out, s = call("cmake --build build", timeout_ms=5000)
        res["default_5s_timeout"] = {"secs": round(s, 1), "out": out.strip()[:200]}
        leaked = [p for p in (ws / "TremoloPlugin" / "build").rglob("*")]
        res["host_build_dir_entries"] = len(leaked)
        assert not leaked, leaked[:5]
    finally:
        drop_volume(vol)
    print(json.dumps(res, indent=1), flush=True)
    print("[selftest OK]", flush=True)


if __name__ == "__main__":
    {"build": build, "selftest": selftest}[sys.argv[1]]()

"""Grader-side JUCE compile check for data/local-jobs-v1 (MSVC 2022 + JUCE checkout, Windows host).

Only the candidate's Source/*.h|*.hpp|*.cpp are copied into a grader-owned tree; the CMakeLists.txt
is always the grader's fixture copy, so nothing the model wrote is executed (compile + link only).

  python ops/juce_build_check.py setup                 # configure + first full build (slow, once)
  python ops/juce_build_check.py check <dir>           # <dir>/TremoloPlugin/Source -> build -> OK/FAIL
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "data" / "local-jobs-v1" / "fixtures" / "TremoloPlugin"
WORK = ROOT / "runs" / "juce-check"
SRC = WORK / "src" / "TremoloPlugin"
BUILD = WORK / "build"
VCVARS = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat")
TARGET = "TremoloPlugin_Standalone"
EXTS = {".h", ".hpp", ".cpp"}


def _run(cmd: str, timeout: int) -> tuple[int, str]:
    bat = WORK / "_step.bat"
    bat.write_text(f'@echo off\r\ncall "{VCVARS}" >nul\r\n{cmd}\r\n', encoding="ascii")
    p = subprocess.run(["cmd", "/d", "/c", str(bat)], capture_output=True, text=True, errors="replace",
                       timeout=timeout)
    return p.returncode, p.stdout + p.stderr


def _load_sources(source_dir: Path) -> None:
    dest = SRC / "Source"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for p in sorted(source_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in EXTS:
            shutil.copyfile(p, dest / p.name)                 # copyfile: fresh mtime, so ninja rebuilds


def setup() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    SRC.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FIXTURE / "CMakeLists.txt", SRC / "CMakeLists.txt")
    _load_sources(FIXTURE / "Source")
    code, out = _run(f'cmake -G Ninja -S "{SRC}" -B "{BUILD}" -DCMAKE_BUILD_TYPE=Debug', 1800)
    print(out[-3000:])
    if code:
        return code
    code, out = _run(f'cmake --build "{BUILD}" --target {TARGET}', 3600)
    print(out[-3000:])
    return code


def check(candidate_root: Path) -> tuple[bool, str]:
    """Compile + link the candidate's TremoloPlugin/Source. Returns (ok, error lines)."""
    src = Path(candidate_root) / "TremoloPlugin" / "Source"
    if not src.is_dir():
        return False, "no TremoloPlugin/Source folder"
    _load_sources(src)
    try:
        code, out = _run(f'cmake --build "{BUILD}" --target {TARGET}', 900)
    finally:
        _load_sources(FIXTURE / "Source")                     # leave the tree at the fixture
    errs = [ln.strip() for ln in out.splitlines() if " error " in ln or ": error" in ln or "fatal error" in ln]
    return code == 0, "\n".join(errs[:12]) if code else ""


if __name__ == "__main__":
    if sys.argv[1:2] == ["setup"]:
        sys.exit(setup())
    if sys.argv[1:2] == ["check"] and len(sys.argv) == 3:
        ok, why = check(Path(sys.argv[2]))
        print("OK" if ok else "FAIL\n" + why)
        sys.exit(0 if ok else 1)
    sys.exit(__doc__)

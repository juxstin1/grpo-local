"""Mission 5 step 3, SMALL version (user 2026-10-02 23:50): 1 attempt per sealed item.
Order: doc_digest facts-only (the question) -> mhqa_t h3/h5/h7 off -> doc_digest skeleton.
doc_digest compaction-off dropped: the doc is bigger than the window, fails by construction.
Same settings as fullrun_1002.py otherwise; slugs prefixed small-.
Optional env BASE_URL / SERVED for a remote endpoint (e.g. the pod via the 8001 tunnel).
"""
from __future__ import annotations

import os
import sys

import fullrun_1002 as F

F.COMMON[F.COMMON.index("--attempts") + 1] = "1"
F.COMMON[F.COMMON.index("--workers") + 1] = "5"
if os.environ.get("BASE_URL"):
    F.COMMON += ["--base", os.environ["BASE_URL"]]

_orig = F.run_set


def run_set(task, setfile, cap, cond, extra):
    return _orig("small-" + task, setfile, cap, cond, extra)


def main() -> None:
    F.OUT.mkdir(parents=True, exist_ok=True)
    run_set("dd-t1", "smoke_docdigest_t1_9601-9605.json", 46, "facts", ["--hint", F.HINT])
    for task, setfile, cap in (("mhqa-h3", "smoke_mhqa_t_h3_9201-9205.json", 10),
                               ("mhqa-h5", "smoke_mhqa_t_h5_9211-9215.json", 12),
                               ("mhqa-h7", "smoke_mhqa_t_h7_9221-9225.json", 16)):
        run_set(task, setfile, cap, "off", [])
    run_set("dd-t1", "smoke_docdigest_t1_9601-9605.json", 46, "skeleton", ["--hint", F.HINT])
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    sys.exit(main())

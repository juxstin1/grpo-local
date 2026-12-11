"""Gate-0 follow-up: what does a Q4 arm actually emit on a TRAIN-split task (never a holdout)?

Starts llama-server on one arm (eval_q4 flags), runs a 3-turn episode on repo_q / file_work train
seed 42000 with the eval settings, and prints each raw reply (content tail + reasoning tail) and
whether the gym parsed a tool call. GPU: only with the user's go.
  python ops/q4_probe_toolcall.py --size 0.8b --arm base
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_q4 as E  # noqa: E402

sys.path.insert(0, str(E.GYM))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="0.8b")
    ap.add_argument("--arm", default="base")
    ap.add_argument("--families", default="repo_q,file_work")
    ap.add_argument("--seed", type=int, default=42000)
    ap.add_argument("--turns", type=int, default=3)
    a = ap.parse_args()
    import os
    os.chdir(E.GYM)
    import agent
    import repo_gen
    import tools as T
    from config import Config
    from eval import make_task
    from runner import Runner
    from transformers import AutoTokenizer
    from workspace import Workspace

    raw_log = []
    real_chat = agent.chat_once

    def chat(*args, **kw):                      # log what the server returned, untouched
        ch = real_chat(*args, **kw)
        raw_log.append(ch)
        return ch
    agent.chat_once = chat

    proc = E.start_server(E.gguf_path(a.size, a.arm), 1, E.LOGS / f"q4-server-{a.size}-{a.arm}.log")
    try:
        for fam in a.families.split(","):
            spec = repo_gen.make_specs(a.seed, fam)[0]
            task = make_task(spec)
            cfg = Config()
            cfg.serve.base, cfg.serve.served_model = E.BASE, f"q4-{a.arm}"
            cfg.episode.family, cfg.episode.tool_dialect = fam, "bionic"
            cfg.episode.budget, cfg.episode.max_turns = 16000, a.turns
            cfg.episode.compact, cfg.episode.note_style = True, "facts"
            tok = AutoTokenizer.from_pretrained(E.MODELS[a.size])
            from encoding import render_chat
            ws = Workspace(cfg.episode.data_root / "workspaces" / f"probe-{fam}", Runner("docker"))
            ws.reset()
            repo_gen.write_files(repo_gen.find_spec(spec["seed"], fam, spec["name"])["files"], ws.root)
            raw_log.clear()
            ep = agent.run_episode(cfg, task, ws, prompt_len_fn=lambda m: len(render_chat(tok, m, True)),
                                   tokenizer=tok)
            print(f"\n===== {fam} {spec['name']}  stop={ep.stop} error={ep.error}")
            for i, ch in enumerate(raw_log):
                c, r = ch.get("content") or "", ch.get("reasoning") or ""
                print(f"--- reply {i}: finish={ch.get('finish_reason')} parsed={T.parse_action(c) is not None} "
                      f"err={ch.get('error')}\n  content[-400:]: {c[-400:]!r}\n  reasoning[-200:]: {r[-200:]!r}")
    finally:
        E.stop_server(proc)


if __name__ == "__main__":
    main()

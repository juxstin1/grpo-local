"""Why did q4_bf16_gap's attempts come back identical? Same prompt ids, vary one request knob at a time."""
from __future__ import annotations

import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q4_bf16_gap as G  # noqa: E402


def run(prompt_ids, label, **over):
    body = {"prompt": prompt_ids, "n_predict": 120, "cache_prompt": True,
            "samplers": ["temperature"], "temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0,
            "n_probs": 1, "post_sampling_probs": False, "return_tokens": True}
    seqs = []
    for s in range(4):
        b = {**body, "seed": 1000 + s, **over}
        j = requests.post(f"{G.URL}/completion", json=b, timeout=600).json()
        seqs.append(tuple(j["tokens"]))
    print(f"{label:40s} distinct={len(set(seqs))}/4  lens={[len(x) for x in seqs]}", flush=True)
    return seqs


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(G.BASE_MODEL)
    p = G.build_prompts(tok, 43000)[1]["prompt_ids"]          # doc_make
    proc = G.start_server(G.OUT / "llama-server-debug.log")
    try:
        run(p, "as measured")
        run(p, "cache_prompt=false", cache_prompt=False)
        run(p, "no n_probs", n_probs=0)
        run(p, "default sampler chain", samplers=None)
        run(p, "temperature 1.5", temperature=1.5)
        run(p, "seed -1 (random)", seed=-1)
    finally:
        proc.kill()


if __name__ == "__main__":
    main()

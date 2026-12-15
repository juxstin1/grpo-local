"""Long-context multi-hop probe: the synth_multihop world (evals/datasets/synth_multihop.py: same
relations, fact templates, decoys, chains and full-chain grader) scaled up until the fact list alone is
~100K tokens. Every fact is distinct and true in the world; nothing is labelled; each answer needs 2-4
facts that sit far apart in a shuffled list of ~8-10K, next to hundreds of entities of the same kind.

Only the world size changes: synth_multihop's 2-syllable names cap at 576, so names here are 3-4
syllables (same syllables). Questions, guess floor and grading are imported unchanged.
Thinking off, greedy, as Bionic's fleet needle and as SFT-1008 is served.
Usage: longctx_q4.py [--size 0.8b] [--target 100000] [--per-hop 3] arm...
"""
import argparse, json, random, subprocess, sys, time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "evals" / "datasets"))
import eval_q4 as q  # noqa: E402
import synth_multihop as sm  # noqa: E402
from graders import grade_mhqa  # noqa: E402

PORT = 8082   # never the eval port
BASE = f"http://127.0.0.1:{PORT}"
SEED = 21021   # not sm.SEED (the mhqa eval world)
HOPS = (2, 3, 4)


def build_world(seed, n_people, n_companies, n_cities):
    """sm.build_world with bigger name space and counts; relations/templates/decoys identical."""
    rng = random.Random(seed)
    used = set()
    people = [f"{sm._name(rng, used, 3)} {sm._name(rng, used, 4)}" for _ in range(n_people)]
    companies = [f"{sm._name(rng, used, 3)} {rng.choice(['Works', 'Labs', 'Foundry', 'Group', 'Holdings'])}"
                 for _ in range(n_companies)]
    cities = [sm._name(rng, used, 4) for _ in range(n_cities)]
    rivers = [f"the {sm._name(rng, used, 3)} River" for _ in range(n_cities)]
    w = {
        "employer": {p: rng.choice(companies) for p in people},
        "mentor": {p: rng.choice([x for x in people if x != p]) for p in people},
        "born": {p: rng.choice(cities) for p in people},
        "hq": {c: rng.choice(cities) for c in companies},
        "founder": {c: rng.choice(people) for c in companies},
        "river": dict(zip(cities, rng.sample(rivers, n_cities))),
    }
    tmpl = {
        "employer": ["{a} works for {b}.", "{a} is employed at {b}.", "{b} employs {a}."],
        "mentor":   ["{a} was mentored by {b}.", "{b} is the mentor of {a}."],
        "born":     ["{a} was born in {b}.", "{a}'s birthplace is {b}."],
        "hq":       ["{a} is headquartered in {b}.", "The head office of {a} is in {b}."],
        "founder":  ["{a} was founded by {b}.", "{b} founded {a}."],
        "river":    ["{b} flows through {a}.", "The city of {a} sits on {b}."],
    }
    facts = [rng.choice(tmpl[rel]).format(a=a, b=b) for rel, m in w.items() for a, b in m.items()]
    for p in rng.sample(people, n_people // 2):
        facts.append(f"{p} once visited {rng.choice(cities)} on business.")
        facts.append(f"{p} admires the work of {rng.choice(people)}.")
    rng.shuffle(facts)
    return w, people, facts


def world(scale):
    return build_world(SEED, int(1000 * scale), int(300 * scale), int(300 * scale))


def ntok(text):
    return len(requests.post(f"{BASE}/tokenize", json={"content": text}, timeout=300).json()["tokens"])


def ask(prompt, max_tokens):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0, "top_k": 1,
            "cache_prompt": False, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    r = requests.post(f"{BASE}/v1/chat/completions", json=body, timeout=900)
    r.raise_for_status()
    j = r.json()
    m = j["choices"][0]["message"]
    return (((m.get("content") or "") + "\n" + (m.get("reasoning_content") or "")).strip(), j["usage"]["prompt_tokens"],
            j["choices"][0].get("finish_reason"))


def depths(facts, chain):
    """Where each hop's fact sits (% into the list) - the first fact naming both ends of the hop."""
    out = []
    for a, b in zip(chain, chain[1:]):
        i = next((k for k, f in enumerate(facts) if a in f and b in f), None)
        out.append(None if i is None else round(100 * i / len(facts)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arms", nargs="*", default=["sft", "base"])
    ap.add_argument("--size", default="0.8b")
    ap.add_argument("--target", type=int, default=100_000, help="prompt tokens")
    ap.add_argument("--ctx", type=int, default=131_072)
    ap.add_argument("--per-hop", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=1024,
                    help="answer budget; 256 cut off a 4B that reasons in its reply (2026-10-21)")
    ap.add_argument("--scale", type=float, default=None,
                    help="fix the world size (from an earlier run's 'world scale') so arms see the same items")
    ap.add_argument("--out", default=str(ROOT / "runs" / "ops" / "longctx-mhqa.jsonl"))
    a = ap.parse_args()
    out, items = [], None
    for arm in a.arms:
        if q.requests_ok(f"{BASE}/health"):
            raise SystemExit(f"something already answers on :{PORT}")
        lora = []
        if "=" in arm:   # label=model.gguf[,lora.gguf], e.g. Bionic's shipped step60
            arm, spec = arm.split("=", 1)
            gguf, *rest = spec.split(",")
            lora = ["--lora", rest[0]] if rest else []
        else:
            gguf = q.gguf_path(a.size, arm)
            q.check_sha(gguf)
        cmd = [str(q.SERVER), "-m", str(gguf), *lora, "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
               "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--gpu-layers", "auto",
               "-np", "1", "-c", str(a.ctx)]
        log = open(q.LOGS / f"longctx-{a.size}-{arm}.server.log", "a", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            t0 = time.time()
            while not q.requests_ok(f"{BASE}/health"):
                if proc.poll() is not None or time.time() - t0 > 600:
                    raise SystemExit(f"server failed for {arm}")
                time.sleep(2)
            if items is None:   # one world + item list, sized once, shared by every arm
                scale = a.scale
                if scale is None:
                    _, _, f1 = world(1.0)
                    scale = a.target / ntok("Facts:\n" + "\n".join(f1)) * 0.98
                w, people, facts = world(scale)
                items = []
                for h in HOPS:
                    for qq in sm.make_questions(w, people, a.per_hop, SEED, [h]):
                        ans = qq["expected"]
                        rec = {"hops": h, "answer": {"answer": ans, "chain": qq["chain"],
                                                     "aliases": [ans[4:]] if ans.startswith("the ") else []},
                               "prompt": "Facts:\n" + "\n".join(facts) + f"\n\nQuestion: {qq['q']}",
                               "hop_depths": depths(facts, qq["chain"]), "floor": sm.guess_floor(w, h)}
                        items.append(rec)
                print(f"world scale {scale:.4f}: {len(people)} people, {len(facts)} facts", flush=True)
            for it in items:
                t = time.time()
                try:
                    got, pt, fin = ask(it["prompt"], a.max_tokens)
                except requests.RequestException as e:   # request errors are never results
                    out.append({"arm": arm, "hops": it["hops"], "error": str(e)[:200]})
                    print(json.dumps(out[-1]), flush=True)
                    continue
                ok, why = grade_mhqa(it, got)
                out.append({"arm": arm, "hops": it["hops"], "ok": ok, "why": why, "chain": it["answer"]["chain"],
                            "hop_depths": it["hop_depths"], "got": got[-200:], "prompt_tokens": pt, "finish": fin,
                            "secs": round(time.time() - t, 1)})
                print(json.dumps(out[-1], ensure_ascii=False), flush=True)
        finally:
            proc.terminate()
            proc.wait(30)
    with open(a.out, "a", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps({**r, "size": a.size, "seed": SEED, "ts": time.strftime("%F %T")}) + "\n")
    for arm in dict.fromkeys(r["arm"] for r in out):
        rows = [r for r in out if r["arm"] == arm and "ok" in r]
        errs = sum(1 for r in out if r["arm"] == arm and "error" in r)
        by = {h: f"{sum(r['ok'] for r in rows if r['hops'] == h)}/{sum(r['hops'] == h for r in rows)}" for h in HOPS}
        print("SUMMARY", arm, f"{sum(r['ok'] for r in rows)}/{len(rows)}", by, f"errors {errs}", flush=True)
    if items:
        print("guess floor (follow) per hop:", {it["hops"]: round(it["floor"]["follow"], 4) for it in items})


if __name__ == "__main__":
    main()

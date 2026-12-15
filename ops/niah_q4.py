"""3x 100K needle-in-a-haystack on the 0.8B Q4 arms (sft, then base). Needle prompt + check are
Bionic's fleet probe (console/tuning/fleet/probe.py: thinking off, greedy). Server = eval_q4's
llama-server flags with one 110K slot."""
import json, random, subprocess, sys, time

sys.path.insert(0, r"C:\Users\juxxs\vllm\grpo-local\ops")
sys.path.insert(0, r"C:\Users\juxxs\bionic\llama-studio-agentctx\console\tuning\fleet")
import eval_q4 as q  # noqa: E402
import probe  # noqa: E402

CTX = 131_072
PORT = 8082   # never the eval port
TARGET = 119_500   # probe estimate is 3.6 chars/tok; Qwen gives ~0.84x -> ~100K real
DEPTHS = (10, 50, 90)
probe.HOST, probe.PORT = "127.0.0.1", PORT   # probe.http_json reads module-level HOST/PORT
out = []
for arm in sys.argv[1:] or ["sft", "base"]:
    if q.requests_ok(f"http://127.0.0.1:{PORT}/health"):
        raise SystemExit(f"something already answers on :{PORT}")
    gguf = q.gguf_path("0.8b", arm)
    q.check_sha(gguf)
    cmd = [str(q.SERVER), "-m", str(gguf), "--host", "127.0.0.1", "--port", str(PORT), "--jinja",
           "--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--gpu-layers", "auto",
           "-np", "1", "-c", str(CTX)]
    log = open(q.LOGS / f"niah-0.8b-{arm}-1021.server.log", "a", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while not q.requests_ok(f"http://127.0.0.1:{PORT}/health"):
            if proc.poll() is not None or time.time() - t0 > 600:
                raise SystemExit(f"server failed for {arm}")
            time.sleep(2)
        rng = random.Random(1021)
        for d in DEPTHS:
            code = str(rng.randint(1000, 9999))
            t = time.time()
            r = probe.run_needle(TARGET, d, code)
            r.update(arm=arm, depth=d, code=code, secs=round(time.time() - t, 1))
            out.append(r)
            print(json.dumps(r), flush=True)
    finally:
        proc.terminate(); proc.wait(30)
print("SUMMARY", {a: f"{sum(r['ok'] for r in out if r['arm'] == a)}/{sum(r['arm'] == a for r in out)}"
                  for a in dict.fromkeys(r["arm"] for r in out)})

"""Actual base/SFT comparison through the existing native Bionic loop."""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import requests
import bridge
import runtime_workspace

PORTS = {"base": 8095, "sft": 8096}
PARAMS = dict(temperature=0.7, topK=40, topP=0.95, minP=0.05,
              repeatPenalty=1.1, maxTokens=1024, stop=[])
REPAIR_PREFIX = ("Fix the repository issue below in the current workspace. Inspect relevant files, "
                 "implement the fix, and run relevant tests. Your deliverable is the edited "
                 "repository, followed by a brief explanation. All file-tool paths and shell cwd "
                 "are relative to the repository root; use . for the root. Shell commands run "
                 "inside a Linux container at /testbed.\n\nRepository issue:\n")


def health(arm):
    base = f"http://127.0.0.1:{PORTS[arm]}"
    r = requests.get(base + "/health", timeout=5)
    r.raise_for_status()
    r = requests.get(base + "/v1/models", timeout=5)
    r.raise_for_status()
    if not any(m["id"] == f"swe-08-{arm}" for m in r.json()["data"]):
        raise bridge.InfrastructureError("Wrong served model identity")
    return base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--instance")
    p.add_argument("--smoke", type=Path)
    p.add_argument("--servers", type=Path, required=True)
    a = p.parse_args()
    root = a.output.resolve()
    if root.exists() or not root.is_relative_to(bridge.ROOT):
        raise ValueError("Output must be new and within repository")
    acceptance = json.loads((bridge.ROOT / "runs/swe-gym-pilot/acceptance.json").read_text(encoding="utf-8"))
    if acceptance["adapter_sha256"] != bridge.adapter_fingerprint():
        raise ValueError("Acceptance is stale")
    items = [i for i in acceptance["items"] if i["status"] == "GO"]
    if a.instance:
        items = [i for i in items if i["instance_id"] == a.instance]
        if len(items) != 1:
            raise ValueError("Smoke needs one accepted task")
    elif not a.smoke:
        raise ValueError("Batch requires a successful live smoke receipt")
    servers = {arm: json.loads((a.servers / f"{arm}.json").read_text(encoding="utf-8")) for arm in PORTS}
    for arm in PORTS:
        model = Path(servers[arm]["model"])
        if bridge.sha(model) != servers[arm]["model_sha256"]:
            raise ValueError("Served model file changed")
        health(arm)
    results = []
    if a.smoke:
        smoke = json.loads(a.smoke.read_text(encoding="utf-8"))
        if (not smoke["infrastructure_go"] or smoke["adapter_sha256"] != bridge.adapter_fingerprint()
                or smoke["driver_sha256"] != bridge.sha(Path(__file__)) or smoke["servers"] != servers):
            raise ValueError("Live smoke is invalid or stale")
        results.extend(smoke["results"])
        done = {r["instance_id"] for r in results}
        items = [i for i in items if i["instance_id"] not in done]
    root.mkdir(parents=True)
    sys.path.insert(0, str(bridge.DEFAULT_GYM))
    import native
    files = ("native.py", "workspace.py", "bionic_file_tools.py", "dialect.py", "schema.py", "bionic_prompt.py")
    harness_hashes = {name: bridge.sha(bridge.DEFAULT_GYM / name) for name in files}
    run = dict(adapter_sha256=bridge.adapter_fingerprint(), driver_sha256=bridge.sha(Path(__file__)),
               servers=servers, params=PARAMS, max_rounds=24, context=32768, thinking=False,
               attempts_per_task=1, harness_files=harness_hashes, training=False,
               repair_prefix=REPAIR_PREFIX,
               repair_prefix_sha256=hashlib.sha256(REPAIR_PREFIX.encode()).hexdigest(),
               acceptance_sha256=bridge.sha(bridge.ROOT / "runs/swe-gym-pilot/acceptance.json"))
    bridge.write_json(root / "manifest.json", run)
    halted = None
    for item in items:
        instance = item["instance_id"]
        for arm in PORTS:
            folder = root / instance / arm
            print(json.dumps(dict(event="start", instance_id=instance, arm=arm)), flush=True)
            start = time.monotonic()
            record = dict(instance_id=instance, arm=arm, resolved=None, classification="infrastructure_invalid")
            try:
                if any(bridge.sha(bridge.DEFAULT_GYM / name) != digest for name, digest in harness_hashes.items()):
                    raise bridge.InfrastructureError("Harness changed during evaluation")
                base = health(arm)
                workspace = runtime_workspace.prepare(instance, folder / "actor")
                cfg = SimpleNamespace(episode=SimpleNamespace(tool_dialect="bionic"), serve=SimpleNamespace(base=base))
                started = time.monotonic()
                bridge.require_validation(instance, item["receipt"])
                task, ws = bridge.harness_bindings(instance, workspace)
                task = dataclasses.replace(task, prompt=REPAIR_PREFIX + task.prompt)
                offered = [t for t in native.native_tools() if t["function"]["name"] in task.tools]
                ep = native.run_episode(cfg, task, ws, tools=offered,
                                        api_id=f"swe-08-{arm}", max_rounds=24, params=dict(PARAMS))
                episode_s = round(time.monotonic() - started, 2)
                bridge.write_json(folder / "episode.json", dataclasses.asdict(ep))
                if ep.error:
                    raise bridge.InfrastructureError(ep.error)
                candidate = bridge.workspace_patch(instance, workspace)
                (folder / "candidate.patch").write_text(candidate, encoding="utf-8", newline="")
                grade = bridge.grade_patch(instance, candidate, folder / "grade")
                record.update(resolved=grade["resolved"], classification=grade["classification"],
                              stop=ep.stop, rounds=len(ep.rounds), episode_s=episode_s,
                              generated_tokens=(sum(r["predicted"] for r in ep.rounds)
                                                if ep.rounds and all(r.get("predicted") is not None for r in ep.rounds)
                                                else None),
                              tool_calls=sum(len(r["calls"]) for r in ep.rounds), counters=ep.counters,
                              candidate_bytes=len(candidate.encode()), grade_receipt=str(folder / "grade/receipt.json"),
                              transcript=str(folder / "episode.json"), regression_failures=grade["report"]["PASS_TO_PASS"]["failure"])
                if not grade["valid"]:
                    halted = "Invalid grader attempt; inspect candidate and verifier before continuing"
            except (bridge.InfrastructureError, requests.RequestException, ValueError, OSError) as exc:
                record["error"] = str(exc)
                halted = str(exc)
            record["elapsed_s"] = round(time.monotonic() - start, 2)
            bridge.write_json(folder / "result.json", record)
            results.append(record)
            print(json.dumps(dict(event="result", **record)), flush=True)
            if halted:
                break
        if halted:
            break
    totals = {arm: dict(scored=sum(r["arm"] == arm and r["classification"] == "scored" for r in results),
                        solved=sum(r["arm"] == arm and r["resolved"] is True for r in results),
                        invalid=sum(r["arm"] == arm and r["classification"] != "scored" for r in results)) for arm in PORTS}
    summary = dict(**run, results=results, totals=totals, halted=halted,
                   infrastructure_go=not halted and all(r["classification"] == "scored" for r in results))
    bridge.write_json(root / "summary.json", summary)
    print(json.dumps(dict(event="summary", totals=totals, halted=halted)), flush=True)
    return 0 if summary["infrastructure_go"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

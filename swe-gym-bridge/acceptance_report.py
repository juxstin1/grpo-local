"""Collect current pilot receipts without turning missing/invalid tasks into scores."""
import argparse
import json
from pathlib import Path

import bridge


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--smoke", type=Path, required=True)
    p.add_argument("--wiring", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    manifest, _ = bridge.snapshot()
    summary = json.loads((args.batch / "summary.json").read_text(encoding="utf-8"))
    receipt_paths = {i["instance_id"]: Path(i["receipt"]) for i in summary["items"]}
    items = []
    for item in manifest["items"]:
        instance = item["instance_id"]
        path = receipt_paths.get(instance, args.batch / instance / "pair.json")
        record = dict(instance_id=instance, split=item["split"], status="NOT_RUN", receipt=str(path))
        if path.exists():
            pair = json.loads(path.read_text(encoding="utf-8"))
            record.update(status=pair["status"], receipt_sha256=bridge.sha(path))
            for phase in ("initial", "gold"):
                r = pair[phase]
                if r["adapter_sha256"] != bridge.adapter_fingerprint():
                    record["status"] = "STALE"
                record[phase] = {key: r[key] for key in
                                 ("valid", "resolved", "test_exit", "container_exit", "missing_tests",
                                  "upstream_agreement", "f2p_actual_failures", "f2p_actual_errors", "report")}
            if pair["status"] != "GO":
                if any(pair[k]["test_exit"] is None for k in ("initial", "gold")):
                    record["reason"] = "Setup or launch failed before a completed test process; inspect logs"
                elif pair["gold"]["upstream_report"]["resolved"] and pair["gold"]["test_exit"] != 0:
                    record["reason"] = "Declared tests pass but reference test process exits nonzero; inspect additional failures"
                else:
                    record["reason"] = "Pristine/reference control contract failed; inspect receipt and logs"
        items.append(record)
    wiring = json.loads(args.wiring.read_text(encoding="utf-8"))
    if wiring["adapter_sha256"] != bridge.adapter_fingerprint():
        raise ValueError("Wiring receipt is stale")
    accepted = sum(i["status"] == "GO" for i in items)
    result = dict(selected=12, accepted=accepted, items=items,
                  model_calls=0, training_release=False, evaluation_sealed=False,
                  adapter_sha256=bridge.adapter_fingerprint(), manifest_sha256=bridge.sha(bridge.HERE / "pilot.json"),
                  wiring=dict(status=wiring["status"], receipt=str(args.wiring), sha256=bridge.sha(args.wiring)))
    bridge.write_json(args.output, result)
    print(json.dumps(dict(selected=12, accepted=accepted, wiring=wiring["status"], model_calls=0)))


if __name__ == "__main__":
    main()

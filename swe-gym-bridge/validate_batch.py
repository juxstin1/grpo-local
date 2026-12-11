"""Serial CPU validation after one independently reviewed smoke; never deletes images."""
import argparse
import json
from pathlib import Path
import shutil

import bridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validated", type=Path, action="append", default=[])
    args = parser.parse_args()
    first = json.loads(args.smoke.read_text(encoding="utf-8"))["instance_id"]
    pair = bridge.require_validation(first, args.smoke)
    root = args.output.resolve()
    if root.exists() or not root.is_relative_to(bridge.ROOT):
        raise ValueError("Batch output must be a new directory in this repository")
    root.mkdir(parents=True)
    manifest, _ = bridge.snapshot()
    results = [dict(instance_id=first, status="GO", receipt=str(args.smoke.resolve()))]
    for path in args.validated:
        existing = json.loads(path.read_text(encoding="utf-8"))
        instance = existing["instance_id"]
        bridge.require_validation(instance, path)
        if any(r["instance_id"] == instance for r in results):
            raise ValueError("Duplicate validation receipt")
        results.append(dict(instance_id=instance, status="GO", receipt=str(path.resolve())))
    already = {r["instance_id"] for r in results}
    blocked = None
    for item in manifest["items"]:
        instance = item["instance_id"]
        if instance in already:
            continue
        print(json.dumps(dict(event="start", instance_id=instance,
                              free_gib=round(shutil.disk_usage(bridge.ROOT).free / 1024**3, 2))), flush=True)
        try:
            result = bridge.validate_pair(instance, root / instance, pull=True)
            results.append(dict(instance_id=instance, status=result["status"],
                                receipt=str(root / instance / "pair.json")))
            print(json.dumps(results[-1]), flush=True)
        except (bridge.InfrastructureError, ValueError, OSError) as exc:
            blocked = dict(instance_id=instance, classification="infrastructure_invalid", error=str(exc))
            print(json.dumps(blocked), flush=True)
            break
    summary = dict(items=results, blocked=blocked, total_selected=12,
                   passed=sum(r["status"] == "GO" for r in results),
                   adapter_sha256=bridge.adapter_fingerprint(), model_calls=0,
                   training_release=False, evaluation_sealed=False)
    bridge.write_json(root / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return 0 if summary["passed"] == 12 else 2


if __name__ == "__main__":
    raise SystemExit(main())

"""CPU-only integration commands. This CLI has no model-run command."""
import argparse
import json
from pathlib import Path
import sys

import bridge


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect")
    for command in ("validate", "prepare", "grade"):
        p = sub.add_parser(command)
        p.add_argument("--instance", required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--pull", action="store_true")
        if command == "grade":
            p.add_argument("--patch", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "inspect":
        manifest, _ = bridge.snapshot()
        accepted_path = bridge.ROOT / "runs/swe-gym-pilot/acceptance.json"
        statuses = {}
        if accepted_path.exists():
            accepted = json.loads(accepted_path.read_text(encoding="utf-8"))
            if (accepted["adapter_sha256"] == bridge.adapter_fingerprint()
                    and accepted["manifest_sha256"] == bridge.sha(bridge.HERE / "pilot.json")):
                statuses = {i["instance_id"]: i["status"] for i in accepted["items"]}
        for item in manifest["items"]:
            print(item["instance_id"], item["split"], f"F2P={item['f2p_count']} P2P={item['p2p_count']}",
                  statuses.get(item["instance_id"], "UNQUALIFIED"))
        print(f"Current accepted tasks: {sum(v == 'GO' for v in statuses.values())}/12")
        print("Snapshot and repository split checks passed; training_release=false")
        return 0
    if args.command == "prepare":
        import runtime_workspace
        print(runtime_workspace.prepare(args.instance, args.output, pull=args.pull))
        return 0
    if args.command == "validate":
        result = bridge.validate_pair(args.instance, args.output, pull=args.pull)
        print(json.dumps({"instance": args.instance, "status": result["status"],
                          "initial": result["initial"]["classification"], "gold": result["gold"]["classification"]}), flush=True)
        return 0 if result["status"] == "GO" else 1
    result = bridge.grade_patch(args.instance, args.patch.read_text(encoding="utf-8"), args.output, pull=args.pull)
    print(json.dumps({"classification": result["classification"], "resolved": result["resolved"]}))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except bridge.InfrastructureError as exc:
        print(json.dumps({"classification": "infrastructure_invalid", "error": str(exc)}), flush=True)
        raise SystemExit(2)

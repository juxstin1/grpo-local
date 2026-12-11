"""CPU-only evidence probe for immutable installed environments, not model scoring."""
import argparse
import json
from pathlib import Path
import shlex

import bridge
import profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    if root.exists() or not root.is_relative_to(bridge.ROOT):
        raise ValueError("Output must be a new repository directory")
    item, row = bridge.task_record(args.instance)
    image_id = bridge.ensure_image(item)
    up = bridge.upstream()
    specs = up["MAP_REPO_VERSION_TO_SPECS"][row["repo"]][row["version"]]
    original = up["make_eval_script_list"](row, specs, "testbed", "/testbed", row["base_commit"], row["test_patch"])
    commands = profiles.commands_for_profile(original, row, specs, profiles.PINNED)
    results = {}
    for stage, patch in (("initial", ""), ("gold", row["patch"])):
        folder = root / stage / args.instance
        folder.mkdir(parents=True)
        (folder / "candidate.patch").write_text(patch, encoding="utf-8", newline="")
        (folder / "upstream-eval.sh").write_text("#!/bin/bash\nset -xo pipefail\n" + "\n".join(original) + "\n", encoding="utf-8", newline="")
        script = ("#!/bin/bash\nexec 2>&1\nset -exo pipefail\ncd /testbed\n"
                  f'test "$(git rev-parse HEAD)" = {shlex.quote(row["base_commit"])}\n')
        if patch:
            script += profiles.apply_patch_command("/audit/candidate.patch") + "\n"
        script += "printf '%s\\n' " + shlex.quote(up["APPLY_PATCH_PASS"] + " (pred)") + "\n"
        if row["repo"] == "facebookresearch/hydra":
            script += 'export PYTEST_ADDOPTS="-p no:snail"\n'
        script += "\n".join(commands[:-2]) + "\nprintf '%s\\n' SWE_GYM_SETUP_FINISHED\nset +e\n"
        script += commands[-2] + '\ntest_exit=$?\nprintf "SWE_GYM_TEST_EXIT=%s\\n" "$test_exit"\nset -e\n'
        script += commands[-1] + '\ntest "$test_exit" -le 1\nprintf "%s\\n" SWE_GYM_VERIFIER_FINISHED\n'
        (folder / "probe.sh").write_text(script, encoding="utf-8", newline="")
        proc = bridge.docker(bridge.container_args(item["image"]["reference"], [(folder, "/audit", True)])
                             + ["/bin/bash", "/audit/probe.sh"], timeout=660)
        log = folder / "test_output.txt"
        log.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
        r = bridge.judge_log(row, log, candidate_patch=patch, exit_code=proc.returncode)
        r.update(image_id=image_id, image_reference=item["image"]["reference"],
                 profile=profiles.PINNED, profile_sha256=bridge.sha(Path(profiles.__file__)),
                 probe_sha256=bridge.sha(Path(__file__)), log_sha256=bridge.sha(log), script_sha256=bridge.sha(folder / "probe.sh"))
        bridge.write_json(root / stage / "receipt.json", r)
        results[stage] = r
    initial, gold = results["initial"], results["gold"]
    good = (initial["valid"] and initial["resolved"] is False and initial["f2p_actual_failures"]
            and not initial["report"]["PASS_TO_PASS"]["failure"] and gold["valid"] and gold["resolved"] is True)
    results.update(instance_id=args.instance, status="GO" if good else "NO-GO", model_calls=0,
                   training_release=False, profile_probe_only=True)
    bridge.write_json(root / "profile.json", results)
    print(json.dumps({k: results[k] for k in ("instance_id", "status", "model_calls")}), flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())

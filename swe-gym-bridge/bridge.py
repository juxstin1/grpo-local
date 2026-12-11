"""Pinned SWE-Gym grading and an adapter to the existing Bionic gym.

This module never starts a model server. Docker containers are CPU-only,
network-disabled, and disposable. Only actor workspaces reach tool containers;
reference patches and verifier scripts are mounted only for grading.
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
import profiles

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_GYM = ROOT.parent / "grpo-local-wt-filetools" / "sandbox-gym"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE / "vendor"))


class InfrastructureError(RuntimeError):
    """No model score may be issued for this attempt."""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def source_fingerprint():
    return hashlib.sha256(canonical({name: sha(HERE / name) for name in
                                     ("bridge.py", "profiles.py", "runtime_workspace.py")})).hexdigest()


LOADED_ADAPTER_FINGERPRINT = source_fingerprint()


def adapter_fingerprint():
    if source_fingerprint() != LOADED_ADAPTER_FINGERPRINT:
        raise InfrastructureError("Adapter sources changed during execution; restart with a new output directory")
    return LOADED_ADAPTER_FINGERPRINT


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def snapshot():
    provenance = json.loads((HERE / "source/provenance.json").read_text(encoding="utf-8"))
    for rel, record in provenance["files"].items():
        if sha(HERE / rel) != record["sha256"]:
            raise ValueError(f"Source drift: {rel}")
    manifest = json.loads((HERE / "pilot.json").read_text(encoding="utf-8"))
    if sha(HERE / "judge/instances.json") != manifest["judge_rows_sha256"]:
        raise ValueError("Judge rows changed")
    rows = json.loads((HERE / "judge/instances.json").read_text(encoding="utf-8"))
    by_id = {r["instance_id"]: r for r in rows}
    if len(rows) != 12 or len(by_id) != 12 or len(manifest["items"]) != 12:
        raise ValueError("Expected exactly twelve distinct pilot tasks")
    if {i["instance_id"] for i in manifest["items"]} != set(by_id):
        raise ValueError("Manifest task IDs do not match private rows")
    splits = {}
    for item in manifest["items"]:
        row = by_id[item["instance_id"]]
        if hashlib.sha256(canonical(row)).hexdigest() != item["source_row_sha256"]:
            raise ValueError(f"Source row changed: {item['instance_id']}")
        if any(item[k] != row[k] for k in ("repo", "version", "base_commit")):
            raise ValueError("Public and private task identities differ")
        splits.setdefault(item["repo"], set()).add(item["split"])
        if not row["FAIL_TO_PASS"] or not row["PASS_TO_PASS"]:
            raise ValueError("Both failure and regression checks are required")
    if len(splits) != 3 or any(len(s) != 1 for s in splits.values()):
        raise ValueError("Repositories cross pilot splits")
    return manifest, by_id


def task_record(instance_id):
    manifest, rows = snapshot()
    item = next((i for i in manifest["items"] if i["instance_id"] == instance_id), None)
    if item is None:
        raise ValueError(f"Not a pilot task: {instance_id}")
    return item, rows[instance_id]


def docker(args, *, timeout=60, binary=False, input=None):
    try:
        result = subprocess.run(["docker", *args], input=input, capture_output=True,
                                text=not binary, encoding=None if binary else "utf-8",
                                errors=None if binary else "replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InfrastructureError(f"Docker invocation failed: {type(exc).__name__}") from exc
    return result


def ensure_image(item, *, pull=False):
    ref = item["image"]["reference"]
    result = docker(["image", "inspect", ref], timeout=30)
    if result.returncode:
        if not pull:
            raise InfrastructureError(f"Pinned image is not available: {ref}")
        free = shutil.disk_usage(ROOT).free
        minimum = 3 * item["image"]["compressed_bytes"] + 2 * 1024**3
        if free < minimum:
            raise InfrastructureError(f"Storage preflight: {free/1024**3:.2f} GiB free; "
                                      f"{minimum/1024**3:.2f} GiB conservative allowance required for this pull")
        print(f"Pulling pinned CPU environment {item['instance_id']}", flush=True)
        result = docker(["pull", ref], timeout=1200)
        if result.returncode:
            raise InfrastructureError("Image pull failed: " + result.stderr[-800:])
        result = docker(["image", "inspect", ref], timeout=30)
    if result.returncode:
        raise InfrastructureError("Image inspection failed: " + result.stderr[-500:])
    info = json.loads(result.stdout)[0]
    if ref not in info.get("RepoDigests", []):
        raise InfrastructureError("Local image does not carry the required repository digest")
    return info["Id"]


def container_args(image, mounts=(), *, seconds=600, cwd="/testbed"):
    args = ["run", "--rm", "--network", "none", "--cpus", "2", "--memory", "4g",
            "--pids-limit", "256", "--label", "grpo-local.owner=swe-gym-pilot",
            "--workdir", cwd, "--entrypoint", "/usr/bin/timeout"]
    for source, target, readonly in mounts:
        source = Path(source).resolve()
        args += ["--mount", f"type=bind,source={source},target={target}" + (",readonly" if readonly else "")]
    args += [image, "--signal=TERM", "--kill-after=10s", str(seconds)]
    return args


def upstream():
    if os.name == "nt" and not sys.flags.utf8_mode:
        raise InfrastructureError("The unchanged upstream log reader requires Python -X utf8 on Windows")
    from swebench.harness.constants import MAP_REPO_VERSION_TO_SPECS, APPLY_PATCH_PASS
    from swebench.harness.grading import get_eval_tests_report, get_resolution_status, get_eval_report
    from swebench.harness.log_parsers import MAP_REPO_TO_PARSER
    from swebench.harness.test_spec import make_eval_script_list, TestSpec
    return locals()


def judge_log(row, log_path, *, candidate_patch, exit_code):
    """Use upstream parsers AND full report entry point, with independent validity checks."""
    up = upstream()
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    sm = up["MAP_REPO_TO_PARSER"][row["repo"].lower()](text)
    expected = set(row["FAIL_TO_PASS"]) | set(row["PASS_TO_PASS"])
    missing = sorted(expected - set(sm))
    spec = up["TestSpec"](row["instance_id"], row["repo"], row["version"], [], [], [], "x86_64",
                          row["FAIL_TO_PASS"], row["PASS_TO_PASS"])
    report = up["get_eval_tests_report"](sm, row)
    status = up["get_resolution_status"](report)
    official = up["get_eval_report"](spec, {"instance_id": row["instance_id"], "model_patch": candidate_patch},
                                      str(log_path), True)[row["instance_id"]]
    valid = (not missing and exit_code == 0 and "SWE_GYM_VERIFIER_FINISHED" in text
             and "SWE_GYM_SETUP_FINISHED" in text)
    test_exits = re.findall(r"^SWE_GYM_TEST_EXIT=(\d+)$", text, flags=re.MULTILINE)
    test_exit = int(test_exits[-1]) if test_exits else None
    if test_exit not in (0, 1) or (official["resolved"] and test_exit != 0):
        valid = False
    agreement = (bool(official["resolved"]) == (status == "RESOLVED_FULL")
                 and official.get("tests_status") == report)
    if not agreement:
        valid = False
    return dict(valid=valid, classification="scored" if valid else "infrastructure_invalid",
                resolved=bool(official["resolved"]) if valid else None, upstream_report=official,
                upstream_agreement=agreement, parsed_tests=len(sm), missing_tests=missing,
                f2p_actual_failures=[t for t in row["FAIL_TO_PASS"] if sm.get(t) == "FAILED"],
                f2p_actual_errors=[t for t in row["FAIL_TO_PASS"] if sm.get(t) == "ERROR"],
                report=report, container_exit=exit_code, test_exit=test_exit)


def grade_patch(instance_id, patch, out_dir, *, pull=False, timeout_s=600, execution_profile=profiles.PINNED):
    adapter_fingerprint()
    item, row = task_record(instance_id)
    image_id = ensure_image(item, pull=pull)
    root = Path(out_dir).resolve()
    if not root.is_relative_to(ROOT) or root.exists():
        raise ValueError("Grading output must be a new directory within this repository")
    # get_eval_report derives the repository name from the log's parent directory.
    folder = root / instance_id
    folder.mkdir(parents=True)
    (folder / "candidate.patch").write_text(patch, encoding="utf-8", newline="")
    up = upstream()
    specs = up["MAP_REPO_VERSION_TO_SPECS"][row["repo"].lower()][row["version"]]
    commands = up["make_eval_script_list"](row, specs, "testbed", "/testbed", row["base_commit"], row["test_patch"])
    eval_script = "#!/bin/bash\nset -xo pipefail\n" + "\n".join(commands) + "\n"
    (folder / "upstream-eval.sh").write_text(eval_script, encoding="utf-8", newline="")
    commands = profiles.commands_for_profile(commands, row, specs, execution_profile)
    # Preserve upstream commands; require setup/reset/test-patch success before tests.
    # The pinned image already has build tools. Disable pip build isolation to
    # avoid fetching a second setuptools into a temporary environment offline.
    guarded = ("#!/bin/bash\nset -exo pipefail\n"
               + ('export PYTEST_ADDOPTS="-p no:snail"\n' if row["repo"] == "facebookresearch/hydra" else "")
               +
               'pip() { if [ "$1" = install ]; then command pip "$@" --no-build-isolation; '
               'else command pip "$@"; fi; }\n'
               + "\n".join(commands[:-2])
               + "\nprintf '%s\\n' SWE_GYM_SETUP_FINISHED\nset +e\n"
               + commands[-2] + '\ntest_exit=$?\nprintf "SWE_GYM_TEST_EXIT=%s\\n" "$test_exit"\nset -e\n'
               + commands[-1] + "\n"
               + 'test "$test_exit" -le 1\n')
    (folder / "guarded-eval.sh").write_text(guarded, encoding="utf-8", newline="")
    patch_step = profiles.apply_patch_command("/audit/candidate.patch") if patch.strip() else ":"
    wrapper = ("#!/bin/bash\nexec 2>&1\nset -euo pipefail\ncd /testbed\n"
               f"test \"$(git rev-parse HEAD)\" = {shlex.quote(row['base_commit'])}\n"
               f"{patch_step}\n"
               f"printf '%s\\n' {shlex.quote(up['APPLY_PATCH_PASS'] + ' (pred)')}\n"
               "bash /audit/guarded-eval.sh\n"
               "printf '%s\\n' SWE_GYM_VERIFIER_FINISHED\n")
    (folder / "verify.sh").write_text(wrapper, encoding="utf-8", newline="")
    start = time.monotonic()
    result = docker(container_args(item["image"]["reference"], [(folder, "/audit", True)], seconds=timeout_s)
                    + ["/bin/bash", "/audit/verify.sh"], timeout=timeout_s + 60)
    log_path = folder / "test_output.txt"
    log_path.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    receipt = judge_log(row, log_path, candidate_patch=patch, exit_code=result.returncode)
    receipt.update(instance_id=instance_id, image_id=image_id, image_reference=item["image"]["reference"],
                   dataset_revision=json.loads((HERE / "pilot.json").read_text())["dataset_revision"],
                   manifest_sha256=sha(HERE / "pilot.json"), source_row_sha256=item["source_row_sha256"],
                   adapter_sha256=adapter_fingerprint(),
                   execution_profile=execution_profile,
                   candidate_sha256=hashlib.sha256(patch.encode()).hexdigest(),
                   upstream_script_sha256=sha(folder / "upstream-eval.sh"),
                   guarded_script_sha256=sha(folder / "guarded-eval.sh"),
                   log_sha256=sha(log_path), elapsed_s=round(time.monotonic() - start, 2))
    write_json(root / "receipt.json", receipt)
    return receipt


def validate_pair(instance_id, output, *, pull=False):
    item, row = task_record(instance_id)
    root = Path(output).resolve()
    if root.exists():
        raise FileExistsError(root)
    initial = grade_patch(instance_id, "", root / "initial", pull=pull)
    gold = grade_patch(instance_id, row["patch"], root / "gold")
    good = (initial["valid"] and initial["resolved"] is False and bool(initial["f2p_actual_failures"])
            and not initial["report"]["PASS_TO_PASS"]["failure"] and gold["valid"] and gold["resolved"] is True)
    result = dict(instance_id=instance_id, status="GO" if good else "NO-GO", initial=initial, gold=gold,
                  model_calls=0, training_release=False)
    write_json(root / "pair.json", result)
    return result


def extract_archive(data, workspace):
    workspace = Path(workspace).resolve()
    if workspace.exists():
        raise FileExistsError(workspace)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        members = archive.getmembers()
        if sum(m.size for m in members) > 512 * 1024**2:
            raise ValueError("Repository archive exceeds pilot limit")
        seen = set()
        for member in members:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts or "\\" in member.name or ":" in member.name:
                raise ValueError("Unsafe archive path")
            if not member.isfile() and not member.isdir():
                raise ValueError("Symlink/special-file repository requires a container-native file adapter")
            if path.as_posix().casefold() in seen:
                raise ValueError("Case-colliding repository cannot be mirrored on Windows")
            seen.add(path.as_posix().casefold())
        workspace.mkdir(parents=True)
        for member in members:
            target = workspace / member.name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as stream:
                    target.write_bytes(stream.read())


def prepare_workspace(instance_id, destination, *, pull=False):
    item, row = task_record(instance_id)
    ensure_image(item, pull=pull)
    destination = Path(destination).resolve()
    if not destination.is_relative_to(ROOT):
        raise ValueError("Pilot workspace must be within this repository")
    command = f"cd /testbed && test \"$(git rev-parse HEAD)\" = {shlex.quote(row['base_commit'])} && git archive HEAD"
    result = docker(container_args(item["image"]["reference"], seconds=60)
                    + ["/bin/bash", "-c", command], timeout=90, binary=True)
    if result.returncode:
        raise InfrastructureError("Could not export pristine repository: " + result.stderr.decode(errors="replace")[-500:])
    extract_archive(result.stdout, destination)
    # Initialize a new local history containing only the public base snapshot.
    command = ("git init -q && git config core.autocrlf false && git config core.filemode false && "
               "git add -f . && git -c user.name=Pilot -c user.email=pilot@example.invalid commit -qm baseline")
    result = docker(container_args(item["image"]["reference"], [(destination, "/testbed", False)], seconds=90)
                    + ["/bin/bash", "-c", command], timeout=120)
    if result.returncode:
        raise InfrastructureError("Could not initialize actor-only baseline: " + result.stderr[-500:])
    return destination


def workspace_patch(instance_id, workspace):
    item, _ = task_record(instance_id)
    # Intent-to-add exposes new files to the diff; no model-authored code runs here.
    result = docker(container_args(item["image"]["reference"], [(workspace, "/testbed", False)], seconds=60)
                    + ["/bin/bash", "-c", "git add -N . && git diff --binary HEAD"], timeout=90)
    if result.returncode:
        raise InfrastructureError("Patch export failed: " + result.stderr[-500:])
    return result.stdout


class TaskRunner:
    """Only execution transport changes; Bionic file-tool implementation is imported."""
    backend = "docker"

    def __init__(self, image_reference):
        self.image = image_reference

    def shell(self, workdir, cwd, command, timeout_ms):
        rel = Path(cwd).resolve().relative_to(Path(workdir).resolve()).as_posix()
        seconds = max(1, min(120, timeout_ms // 1000))
        args = container_args(self.image, [(workdir, "/testbed", False)], seconds=seconds,
                              cwd="/testbed" + ("/" + rel if rel != "." else ""))
        result = docker(args + ["/bin/bash", "-c",
                               "source /opt/miniconda3/bin/activate testbed && exec /bin/bash -c \"$1\"",
                               "shell", command], timeout=seconds + 30)
        if result.returncode in (125, 137):
            raise InfrastructureError("Tool container failed: " + result.stderr[-500:])
        if result.returncode == 124:
            return None
        return result.stdout.encode("utf-8"), result.stderr.encode("utf-8"), result.returncode


def harness_bindings(instance_id, workspace, gym=DEFAULT_GYM):
    """Return real gym Task/Workspace objects, with no gold data on the Task."""
    sys.path.insert(0, str(Path(gym).resolve()))
    from schema import Task
    from workspace import Workspace
    item, row = task_record(instance_id)
    public_meta = dict(instance_id=instance_id, seed=0, tool_dialect="bionic", split=item["split"])
    task = Task(name=instance_id, family="swe_gym_external", prompt=row["problem_statement"],
                tools=["list_dir", "read_file_lines", "read_file_chars", "search_file_line", "replace_file", "shell_command"],
                ground_truth="", reward=None, meta=public_meta)
    ws = Workspace(Path(workspace), TaskRunner(item["image"]["reference"]))
    ws.tool_dialect = "bionic"
    return task, ws


def require_validation(instance_id, validation):
    item, _ = task_record(instance_id)
    pair = json.loads(Path(validation).read_text(encoding="utf-8"))
    if pair.get("instance_id") != instance_id or pair.get("status") != "GO":
        raise ValueError("This task needs a successful pristine/reference validation pair")
    for stage, expected in (("initial", False), ("gold", True)):
        receipt = pair[stage]
        if (receipt.get("valid") is not True or receipt.get("resolved") is not expected
                or receipt.get("adapter_sha256") != adapter_fingerprint()
                or receipt.get("execution_profile") != profiles.PINNED
                or receipt.get("manifest_sha256") != sha(HERE / "pilot.json")
                or receipt.get("image_reference") != item["image"]["reference"]):
            raise ValueError("Validation receipt is invalid or stale")
    return pair


def run_harness_episode(cfg, instance_id, workspace, *, validation, gym=DEFAULT_GYM, loop="native", **kwargs):
    """Explicit caller entry point. No endpoint changes, defaults, or server launches.

    native kwargs are passed to native.run_episode, including api_id and
    max_rounds. agent kwargs include tokenizer/prompt_len_fn for compaction.
    Grade the resulting workspace separately so completion and correctness
    remain separate measurements.
    """
    if cfg.episode.tool_dialect != "bionic":
        raise ValueError("This adapter requires the existing Bionic tool dialect")
    require_validation(instance_id, validation)
    task, ws = harness_bindings(instance_id, workspace, gym)
    if loop == "native":
        import native
        offered = [t for t in native.native_tools() if t["function"]["name"] in task.tools]
        return native.run_episode(cfg, task, ws, tools=offered, **kwargs)
    if loop == "agent":
        import agent
        return agent.run_episode(cfg, task, ws, **kwargs)
    raise ValueError("loop must be native or agent")

"""Known-answer transport smoke. Scripted tool calls, never a model score."""
import argparse
import dataclasses
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from unidiff import PatchSet
import bridge
import runtime_workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    instance = "facebookresearch__hydra-1735"
    bridge.require_validation(instance, args.validation)
    item, row = bridge.task_record(instance)
    root = args.output.resolve()
    workspace = runtime_workspace.prepare(instance, root / "actor")
    if bridge.workspace_patch(instance, workspace).strip():
        raise ValueError("Exported workspace does not match pristine base")
    sys.path.insert(0, str(bridge.DEFAULT_GYM))
    import native

    edits = []
    for file in PatchSet(row["patch"]):
        path = file.path
        original = (workspace / path).read_text(encoding="utf-8")
        lines = original.splitlines(keepends=True)
        result, offset = [], 0
        for hunk in file:
            start = hunk.source_start - 1
            old = "".join(line.value for line in hunk if not line.is_added)
            new = "".join(line.value for line in hunk if not line.is_removed)
            if "".join(lines[start:start + hunk.source_length]) != old:
                raise ValueError("Reference hunk does not match exported source")
            result.extend(lines[offset:start])
            result.append(new)
            offset = start + hunk.source_length
        result.extend(lines[offset:])
        edits.append(dict(id=f"edit{len(edits)}", name="replace_file",
                          args=json.dumps(dict(path=path, edits=[dict(oldText=original, newText="".join(result))]))))

    def response(calls, text=""):
        return dict(calls=calls, text=text, reasoning="", predicted=0, finish="stop")

    read = dict(id="read", name="read_file_lines", args=json.dumps(dict(path="hydra/_internal/defaults_list.py", startLine=85, endLine=108)))
    shell = dict(id="shell", name="shell_command", args=json.dumps(dict(command="python -c 'import hydra; print(hydra.__file__)'", timeoutMs=30000)))
    cfg = SimpleNamespace(episode=SimpleNamespace(tool_dialect="bionic"),
                          serve=SimpleNamespace(base="http://127.0.0.1:8000"))
    with patch.object(native, "stream_chat", side_effect=[response([read]), response(edits), response([shell]), response([], "Known-answer transport complete.")]):
        ep = bridge.run_harness_episode(cfg, instance, workspace, validation=args.validation,
                                       api_id="scripted-no-model", max_rounds=5)
    bridge.write_json(root / "scripted-episode.json", dataclasses.asdict(ep))
    if ep.error or ep.stop != "answer":
        raise ValueError("Scripted episode failed")
    shell_result = ep.rounds[2]["calls"][0]["result"]
    if "/testbed/hydra/__init__.py" not in shell_result or "exit code" in shell_result:
        raise ValueError("Actor shell is not executing against the edited checkout: " + shell_result)
    exported = bridge.workspace_patch(instance, workspace)
    grade = bridge.grade_patch(instance, exported, root / "grade")
    result = dict(instance_id=instance, status="GO" if grade["resolved"] is True else "NO-GO",
                  model_calls=0, scripted_reference=True, training_release=False,
                  native_rounds=len(ep.rounds), edited_files=len(edits), shell_result=shell_result,
                  adapter_sha256=bridge.adapter_fingerprint(),
                  preparation_sha256=bridge.sha(Path(runtime_workspace.__file__)),
                  harness_files={name: bridge.sha(bridge.DEFAULT_GYM / name) for name in
                                 ("native.py", "workspace.py", "bionic_file_tools.py", "dialect.py", "schema.py")},
                  grade=grade)
    bridge.write_json(root / "integration.json", result)
    print(json.dumps({k: result[k] for k in ("status", "model_calls", "native_rounds", "edited_files")}), flush=True)
    return 0 if result["status"] == "GO" else 1


if __name__ == "__main__":
    raise SystemExit(main())

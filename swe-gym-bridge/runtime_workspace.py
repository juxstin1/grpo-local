"""Public-source preparation required after exporting tracked repository files."""
from pathlib import Path

import bridge


def prepare(instance_id, destination, *, pull=False):
    item, _ = bridge.task_record(instance_id)
    workspace = bridge.prepare_workspace(instance_id, destination, pull=pull)
    commands = []
    if item["repo"] == "facebookresearch/hydra":
        # The repository includes the pinned ANTLR jar. Generated Python parsers
        # are gitignored, so git archive intentionally does not contain them.
        commands = ["python setup.py antlr"]
    steps = []
    runner = bridge.TaskRunner(item["image"]["reference"])
    for command in commands:
        result = runner.shell(workspace, workspace, command, 120000)
        if result is None:
            raise bridge.InfrastructureError("Workspace bootstrap timed out")
        out, err, code = result
        steps.append(dict(command=command, stdout=out.decode("utf-8", "replace"),
                          stderr=err.decode("utf-8", "replace"), exit=code))
        if code:
            bridge.write_json(workspace.parent / (workspace.name + "-preparation-failed.json"), steps)
            raise bridge.InfrastructureError("Workspace bootstrap failed; see preparation log")
    if bridge.workspace_patch(instance_id, workspace).strip():
        raise bridge.InfrastructureError("Workspace preparation unexpectedly changed tracked source")
    bridge.write_json(workspace.parent / (workspace.name + "-preparation.json"),
                      dict(instance_id=instance_id, image_reference=item["image"]["reference"],
                           preparation_sha256=bridge.sha(Path(__file__)), steps=steps,
                           tracked_patch_empty=True))
    return workspace

"""Explicit offline execution profiles; upstream test commands stay unchanged."""
import shlex


PINNED = "pinned-image-v1"
LEGACY = "upstream-offline-guarded-v2"


def apply_patch_command(path):
    # Pinned run_evaluation.py lines 107-132 uses this exact fallback order.
    quoted = shlex.quote(path)
    return f"git apply --allow-empty -v {quoted} || patch --batch --fuzz=5 -p1 -i {quoted}"


def commands_for_profile(commands, row, specs, profile):
    if profile == LEGACY:
        return list(commands)
    if profile != PINNED:
        raise ValueError("Unknown execution profile")
    # The immutable image already contains the installed dependency environment.
    # Re-running pip/pdm resolution would change that environment or need network.
    install = specs.get("install")
    if not install or commands.count(install) != 1:
        raise ValueError("Expected exactly one upstream install stage")
    module = {"facebookresearch/hydra": "hydra", "pydantic/pydantic": "pydantic",
              "iterative/dvc": "dvc"}[row["repo"]]
    check = ("import importlib,importlib.metadata as m,json,pathlib; "
             f"mod=importlib.import_module({module!r}); "
             "path=pathlib.Path(mod.__file__).resolve(); "
             "assert pathlib.Path('/testbed') in path.parents, str(path); "
             "print('SWE_GYM_ENVIRONMENT='+json.dumps({'module_path':str(path),"
             "'packages':{d.metadata['Name']:d.version for d in m.distributions()}}))")
    checks = []
    if row["repo"] == "facebookresearch/hydra":
        checks.append("python setup.py antlr")
    checks.append("python -c " + shlex.quote(check))
    result = []
    for command in commands:
        result.extend(checks if command == install else [command])
    return result

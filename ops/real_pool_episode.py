"""One real-pool episode with a caller-supplied round transport. No server lifecycle.

Run python -B ops/real_pool_episode.py --smoke for scripted, file-only episodes.
The command never connects to a model or Docker. No results are admitted to training.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

if __package__:
    from . import real_pool as pool, work_contract
else:
    import real_pool as pool
    import work_contract


FILES = frozenset(("read_file_lines", "read_file_chars", "search_file_line", "list_dir", "replace_file"))
LAST = "\n\nThis is the last round. Tools are unavailable. Give the final answer now."


def _gym():
    """Use the same mirrored schemas, message format and local tools as jobs_eval."""
    root = Path(os.environ.get("GRPO_GYM_DIR", pool.ROOT.parent / "grpo-local-wt-filetools" / "sandbox-gym")).resolve()
    names = ("native", "bionic_file_tools", "runner", "edit_diagnostics")
    for name in names:
        path = root / (name + ".py")
        if not path.is_file():
            raise pool.InvalidGrade(f"Missing {path}. Set GRPO_GYM_DIR to the Bionic gym.")
        if name in sys.modules and Path(sys.modules[name].__file__).resolve() != path:
            raise pool.InvalidGrade(f"Conflicting gym import: {name}")
    sys.path.insert(0, str(root))
    try:
        native, files, runner, diagnostics = (importlib.import_module(name) for name in names)
    finally:
        sys.path.pop(0)
    if runner.NETWORK != "none" or diagnostics.ENABLED[0]:
        raise pool.InvalidGrade("Requires networkless shell and disabled host edit diagnostics")
    return native, files, runner.Runner


@contextmanager
def _volume(task):
    if not pool.needs_volume(task):
        yield None
        return
    # Docker allocates a new anonymous volume. Never reset a caller's named volume.
    code, out = pool._verify_docker(["volume", "create"], 60)
    vol = out.strip()
    if code or not re.fullmatch("[0-9a-f]{64}", vol):
        raise pool.InvalidGrade("Could not allocate an episode volume")
    try:
        yield vol
    finally:
        code, _ = pool._verify_docker(["volume", "rm", vol], 60)
        if code:
            raise pool.InvalidGrade(f"Could not release episode volume {vol}")


def _call(ws, runner, repo, files, allowed, name, args):
    if name not in allowed:
        return "Tool unavailable for this task."
    if name == "shell_command" and repo and not args.get("cwd"):
        args = {**args, "cwd": repo}

    def shell(cmd, cwd, timeout):
        if runner is None or runner.backend != "docker":
            raise pool.InvalidGrade("No Docker shell available")
        result = runner.shell(ws, cwd, cmd, timeout)
        if result is not None and (result[2] < 0 or result[2] in (125, 126, 127, 137, 143)):
            raise pool.InvalidGrade(f"Shell backend exited {result[2]}")
        return result

    return files.execute(ws, name, args, shell)


def _rounds(task, ws, runner, native, files, respond, api_id, limit, session, info):
    allowed = FILES | {"shell_command"} if runner else FILES
    tools = [t for t in native.native_tools() if t["function"]["name"] in allowed]
    if len(tools) != len(allowed) or {t["function"]["name"] for t in tools} != allowed:
        raise pool.InvalidGrade("Missing or duplicate local tool schema")
    system = work_contract.build_system(tools)
    final = work_contract.build_system([]) + LAST
    repo = task["check"]["real_compile"]["repo"] if pool.env_of(task) == "juce" else None
    info.update(policy=work_contract.prompt_metadata(tools=tools),
                final_system_sha256=hashlib.sha256(final.encode()).hexdigest())
    history = []

    def dispatch(name, args):
        return _call(ws, runner, repo, files, allowed, name, args)

    for i in range(limit):
        last = i == limit - 1
        messages = native.to_api_messages(final if last else system, task["prompt"], history)
        body = native.build_body(api_id, messages, native.DEFAULT_PARAMS, None if last else tools)
        delivered = [(m.get("tool_call_id"), m["content"]) for m in body["messages"] if m["role"] == "tool"]
        info["rounds"] = i + 1
        try:
            response = respond(body)
        except Exception as exc:
            raise pool.InvalidGrade(f"Round {i+1} request failed ({type(exc).__name__})") from exc
        if not isinstance(response, dict) or any(k in response for k in ("error", "runaway", "ctx_full")):
            raise pool.InvalidGrade(f"Round {i+1} request did not complete")
        text, calls, finish = response.get("text"), response.get("calls"), response.get("finish")
        if not isinstance(text, str) or not isinstance(calls, list) or finish not in ("stop", "tool_calls", "length"):
            raise pool.InvalidGrade(f"Round {i+1} returned an incomplete response")
        if session:
            for call_id, result in delivered:
                session.observe(result, round_index=i, call_id=call_id)
        if finish == "length" or (last and calls):
            info["stop"] = "truncated" if finish == "length" else "tool-on-final-round"
            return None
        if not calls:
            if finish == "tool_calls":
                raise pool.InvalidGrade("Missing tool calls")
            info["stop"] = "answer" if text.strip() else "empty"
            return text.strip() or None
        done = []
        for j, request in enumerate(calls):
            if not isinstance(request, dict) or not isinstance(request.get("name"), str):
                raise pool.InvalidGrade("Malformed tool call")
            name = request["name"]
            raw = request.get("args", "{}")
            if not isinstance(raw, str):
                raise pool.InvalidGrade("Expected native JSON argument text")
            try:
                args = json.loads(raw)
            except ValueError:
                args = None
            call_id = f"call_{i}_{j}"
            if not isinstance(args, dict):
                result = "Invalid tool arguments. Supply a JSON object."
            elif session:
                result = session.execute(name, args, dispatch, round_index=i, call_id=call_id)
            else:
                result = dispatch(name, args)
            done.append(dict(id=call_id, name=name, args=raw, result=result))
            info["calls"] += 1
        history.append(dict(text=text, calls=done))


def run_episode(name, respond, *, api_id="scripted", max_rounds=24, image_ids=None):
    """Run one training-pool task. The trusted callback receives only the request body.

    Supply local CPU image IDs keyed by image tag to enable Docker. Without IDs
    only file tools are exposed. Invalid attempts have no pass or reward field.
    """
    if not re.fullmatch("[a-z0-9-]+", name) or type(max_rounds) is not int or max_rounds < 1:
        raise ValueError("Invalid task name or round limit")
    path = pool.DATA / "tasks" / (name + ".json")
    raw = path.read_bytes()
    task = json.loads(raw)
    if task["name"] != name:
        raise ValueError("Task identity mismatch")
    pins = dict(image_ids or {})
    info = dict(task=name, task_sha256=hashlib.sha256(raw).hexdigest(), rounds=0, calls=0)
    token = pool.EPISODE_IMAGES.set(pins)
    try:
        native, files, Runner = _gym()
        if pins or pool.needs_volume(task) or task.get("db") or task.get("image") or task["job"] == "cleanup":
            required = {pool.shell_image(task)}
            if pool.env_of(task) == "juce":
                required.add(pool._image(pool.WORK_IMAGE))
                required.add(pool._image(pool.image_name(task["check"]["real_compile"]["repo"])))
            for image in sorted(required):
                code, out = pool._verify_docker(["image", "inspect", "--format", "{{.Id}}", image], 30)
                if code or out.strip() != image:
                    raise pool.InvalidGrade(f"Local image unavailable: {image}")
            info["images"] = sorted(required)
        pool.WORK.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="episode-", dir=pool.WORK) as tmp, _volume(task) as vol:
            ws = Path(tmp) / "workspace"
            pool.write_inputs(ws, task["files"], task.get("binary_files"))
            pool.prepare(ws, task, vol, allocated=True)
            runner = pool.make_runner(Runner, task, vol) if pins else None
            session = pool.ResearchSession(ws, task) if task["job"] == "research" else None
            reply = _rounds(task, ws, runner, native, files, respond, api_id, max_rounds, session, info)
            verdict = pool.grade(ws, task, reply, vol, research=session)
        return {**info, **verdict}
    except (OSError, ImportError, RuntimeError) as exc:
        return {**info, "stop": "invalid", "invalid": str(exc)}
    finally:
        pool.EPISODE_IMAGES.reset(token)


def smoke():
    """Use the actual file tools and rendered messages with scripted responses."""
    def answer(body):
        return {"text": "ANSWER: 12000", "calls": [], "finish": "stop"}

    def read_then_answer(body):
        if any(m["role"] == "tool" for m in body["messages"]):
            return answer(body)
        path = "delay-intervals/plugin/source/PluginProcessor.cpp"
        calls = [{"name": "read_file_lines", "args": json.dumps(
            {"path": path, "startLine": start, "endLine": end})} for start, end in [(1, 180), (521, 539)]]
        return {"text": "", "calls": calls, "finish": "tool_calls"}

    task = "delay-intervals-research-delay-samples"
    good = run_episode(task, read_then_answer, max_rounds=2)
    blind = run_episode(task, answer, max_rounds=2)

    def edit_then_answer(body):
        if any(m["role"] == "tool" for m in body["messages"]):
            return {"text": "CHANGED: 2", "calls": [], "finish": "stop"}
        args = {"path": "delay-intervals/README.md", "edits": [
            {"oldText": "up to 12 stereo", "newText": "up to 16 stereo"},
            {"oldText": "from 0 to 250 milliseconds", "newText": "from 20 to 250 milliseconds"}]}
        return {"text": "", "calls": [{"name": "replace_file", "args": json.dumps(args)}],
                "finish": "tool_calls"}

    edit = run_episode("delay-intervals-readme-numbers", edit_then_answer, max_rounds=2)
    print(json.dumps({"scripted_reads": good, "scripted_no_reads": blind, "scripted_edit": edit}, indent=2))
    return (good.get("pass") is True and blind.get("work_failures") == ["source-not-observed"]
            and edit.get("pass") is True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", required=True, action="store_true")
    parser.parse_args()
    sys.exit(0 if smoke() else 1)

"""Exercise the episode loop with scripted rounds and no external gym, process or model."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import Mock, patch

from ops import real_pool as pool, real_pool_episode as episode


RESEARCH = "delay-intervals-research-delay-samples"
SOURCE = "delay-intervals/plugin/source/PluginProcessor.cpp"
PINS = {tag: "sha256:" + digit * 64 for tag, digit in [
    (pool.WORK_IMAGE, "a"), (pool.JUCE_IMAGE, "b"), (pool.image_name("easymeter"), "c")]}


def call(name, **args):
    return {"name": name, "args": json.dumps(args)}


def turn(text="", *calls):
    return dict(text=text, finish="tool_calls" if calls else "stop", calls=list(calls))


class Native:
    DEFAULT_PARAMS = {}

    @staticmethod
    def native_tools():
        return [{"function": {"name": n}} for n in sorted(episode.FILES | {"shell_command", "web_search"})]

    @staticmethod
    def to_api_messages(system, user, history):
        out = [dict(role="system", content=system), dict(role="user", content=user)]
        for r in history:
            out += [dict(role="tool", tool_call_id=c["id"], content=c["result"]) for c in r["calls"]]
        return out

    @staticmethod
    def build_body(api_id, messages, params, tools):
        return dict(model=api_id, messages=messages, tools=tools)


class Files:
    @staticmethod
    def execute(ws, name, args, shell):
        if name == "shell_command":
            return shell(args["command"], ws / args.get("cwd", ""), 5000)[0].decode()
        path = ws / args["path"]
        if name == "read_file_lines":
            return path.read_text(encoding="utf-8")
        if name == "replace_file":
            text = path.read_bytes().decode()
            for e in args["edits"]:
                text = text.replace(e["oldText"], e["newText"])
            path.write_bytes(text.encode())
            return "edited"
        raise AssertionError(name)


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.object(pool, "WORK", Path(tmp.name)))
        self.docker = self.enterContext(patch.object(pool, "_docker", side_effect=AssertionError("no Docker")))
        self.shell = Mock(return_value=(b"ok", b"", 0))
        shell = self.shell

        class Runner:
            def __init__(self, backend, image):
                self.backend, self.image = backend, image

            def shell(self, ws, cwd, command, timeout):
                return shell(self.image, cwd.relative_to(ws), command, [])

            def _docker_proc(self, ws, cwd, argv, timeout, extra_mounts):
                return shell(self.image, cwd.relative_to(ws), argv, extra_mounts)

        self.enterContext(patch.object(episode, "_gym", return_value=(Native, Files, Runner)))
        self.read = turn("", call("read_file_lines", path=SOURCE))
        self.answer = turn("ANSWER: 12000")

    def run_script(self, *rounds, task=RESEARCH, **kwargs):
        callback = Mock(side_effect=rounds)
        self.response = callback
        return episode.run_episode(task, callback, max_rounds=len(rounds), **kwargs)

    def test_live_reads_final_round_and_fresh_session(self):
        good = self.run_script(self.read, self.answer)
        self.assertTrue(good["pass"], good)
        first, last = [c.args[0] for c in self.response.call_args_list]
        self.assertEqual({t["function"]["name"] for t in first["tools"]}, episode.FILES)
        self.assertEqual([m["role"] for m in first["messages"]], ["system", "user"])
        self.assertNotIn("ANSWER: 12000", str(first))
        self.assertIsNone(last["tools"])
        self.assertIn("Tools are unavailable", last["messages"][0]["content"])
        self.assertIn("maxDelayTime = 250", last["messages"][-1]["content"])
        self.assertEqual(good["policy"]["profile"], "work-contract-v1")
        self.assertEqual(self.run_script(self.answer)["work_failures"], ["source-not-observed"])
        self.assertEqual(list(pool.WORK.iterdir()), [])

    def test_returned_but_not_delivered_or_misattributed_read_is_insufficient(self):
        original = Native.build_body
        for change in ({"role": "assistant"}, {"tool_call_id": "wrong"}, {"content": "truncated"}):
            def render(*args):
                body = original(*args)
                for msg in body["messages"]:
                    if msg["role"] == "tool":
                        msg.update(change)
                return body
            with patch.object(Native, "build_body", side_effect=render):
                result = self.run_script(self.read, self.answer)
                self.assertEqual(result["work_failures"], ["source-not-observed"])

    def test_unadvertised_tools_and_last_round_calls_do_not_execute(self):
        for tool in ("web_search", "shell_command"):
            result = self.run_script(turn("", call(tool)), self.answer)
            self.assertEqual(result["work_failures"], ["source-not-observed"])
        result = self.run_script(self.read, turn("ANSWER: 12000", call("replace_file")))
        self.assertEqual((result["calls"], result["stop"], result["pass"]), (1, "tool-on-final-round", False))
        truncated = self.run_script(self.read, {**self.answer, "finish": "length"})
        self.assertFalse(truncated["pass"])
        self.assertFalse(truncated["reply_ok"])

    def test_transport_errors_never_grade_or_produce_a_reward(self):
        with patch.object(pool, "grade", side_effect=AssertionError("invalid attempt graded")):
            for bad in ({"error": "down"}, {"ctx_full": "over"}, {"runaway": True}, {}, TimeoutError()):
                result = self.run_script(self.read, bad)
                self.assertIn("invalid", result)
                self.assertNotIn("pass", result)
                self.assertNotIn("reward", result)
        self.assertIsNone(pool.EPISODE_IMAGES.get())

    def test_rejects_other_pools_and_unpinned_runtime_before_dispatch(self):
        with self.assertRaises(ValueError):
            self.run_script(self.answer, task="../other-pool")
        for task in ("easymeter-state-restore", "juce-research-installed", "chinook-sqlite-python-api",
                     "chinook-pg-customer-view", "easymeter-cleanup-gitignore"):
            result = self.run_script(self.answer, task=task, image_ids={pool.WORK_IMAGE: "latest"})
            self.assertIn("invalid", result)
            self.response.assert_not_called()
        self.docker.assert_not_called()

    def runtime(self, grade_sql=None, release=0):
        events = []
        ids = iter(["d" * 64, "e" * 64])

        def docker(args, timeout, stdin=None):
            if args[:2] == ["image", "inspect"]:
                self.assertIn(args[-1], PINS.values())
                return 0, args[-1]
            if args == ["volume", "create"]:
                vol = next(ids)
                events.append(("create", vol))
                return 0, vol
            if args[:2] == ["volume", "inspect"]:
                self.assertTrue(args[2].startswith("jr-base-"))
                return 0, ""
            if args[:2] == ["volume", "rm"]:
                events.append(("release", args[2]))
                return release, ""
            self.assertEqual(args[:2], ["run", "--pull=never"])
            self.assertEqual(args[args.index("--network")+1], "none")
            if "/from:ro" in str(args):
                events.append(("copy", next(a.split(":")[0] for a in args if a.endswith(":/to"))))
                return 0, ""
            if stdin is not None:
                events.append(("sql", args[args.index("-v")+1].split(":")[0]))
                return 0, grade_sql
            self.assertIn(PINS[pool.image_name("easymeter")], args)
            events.append(("build", None))
            return 0, "GRPO_BUILD_COMPLETE"

        self.docker.side_effect = docker
        return events

    def test_juce_cwd_pins_unique_volume_and_cleanup_even_on_request_failure(self):
        events = self.runtime()
        name = "easymeter-state-restore"
        task, controls = pool.load(pool.DATA / "tasks" / (name+".json"))
        edit = controls["refs"][0]["edits"][0]
        actions = turn("", call("shell_command", command="build"),
                       call("replace_file", path=edit["file"], edits=[dict(oldText=edit["old"], newText=edit["new"])]))
        result = self.run_script(actions, turn(task["check"]["reply_tail"][0]), task=name, image_ids=PINS)
        self.assertTrue(result["pass"], result)
        self.assertEqual(self.shell.call_args.args[0:2], (PINS[pool.JUCE_IMAGE], Path("easymeter")))
        self.assertEqual(self.shell.call_args.args[-1], [("d"*64, "/work/easymeter/build")])
        self.assertIn("invalid", self.run_script(TimeoutError(), task=name, image_ids=PINS))
        self.assertEqual(events, [("create", "d"*64), ("copy", "d"*64), ("build", None), ("release", "d"*64),
                                  ("create", "e"*64), ("copy", "e"*64), ("release", "e"*64)])

    def test_postgres_graded_before_volume_release_and_backend_failure_invalid(self):
        name = "chinook-pg-customer-view"
        task, _ = pool.load(pool.DATA / "tasks" / (name+".json"))
        check = task["check"]
        sql = "".join(f"{k}={v}\n" for k, v in check["db_tables"].items())
        sql += "".join("#--#\n"+e["out"]+"\n" for e in check["db_expect"])
        events = self.runtime(sql)
        shell = turn("", call("shell_command", command="report"))
        result = self.run_script(shell, turn(check["reply_tail"][0]), task=name, image_ids=PINS)
        self.assertTrue(result["pass"], result)
        self.assertEqual(events[-2:], [("sql", "d"*64), ("release", "d"*64)])
        self.assertEqual(self.shell.call_args.args[-1], [("d"*64, pool.PGDATA)])
        self.shell.return_value = (b"", b"Docker unavailable", 125)
        self.assertIn("invalid", self.run_script(shell, self.answer, task=name, image_ids=PINS))
        self.assertEqual(events[-1], ("release", "e"*64))
        self.assertEqual([e for e in events if e[0] == "sql"], [("sql", "d"*64)])

    def test_installed_source_requires_both_shell_reads_in_later_request(self):
        name = "juce-research-installed"
        task, ctl = pool.load(pool.DATA / "tasks" / (name+".json"))
        self.runtime()
        self.shell.side_effect = [(b"project(JUCE VERSION 9.0.2 LANGUAGES C CXX)", b"", 0),
                                  (b"class JUCE_API  AudioProcessor : private AAXClientExtensions", b"", 0)]
        probes = [call("shell_command", command=cmd) for cmd in ctl["probe"]]
        answer = turn("\n".join(task["check"]["reply_tail"]))
        result = self.run_script(turn("", *probes), answer, task=name, image_ids=PINS)
        self.assertTrue(result["pass"], result)
        self.assertEqual(self.shell.call_args.args[:2], (PINS[pool.JUCE_IMAGE], Path(".")))
        self.assertEqual(self.run_script(answer, task=name, image_ids=PINS)["work_failures"],
                         ["source-not-observed"])

    def test_sqlite_cache_is_copied_for_each_attempt_and_never_mounted_for_writes(self):
        name = "chinook-sqlite-duplicate-customers"
        task, _ = pool.load(pool.DATA / "tasks" / (name+".json"))
        seed = pool._sqlite_cache(task)
        seed.parent.mkdir()
        seed.write_bytes(b"seed")
        workspaces = []

        def inspect(ws, task, reply, vol, *, research):
            self.assertIsNone(vol)
            self.assertEqual((ws / "music.db").read_bytes(), b"seed")
            (ws / "music.db").write_bytes(b"change")
            workspaces.append(ws)
            return {"pass": True}

        self.runtime()
        with patch.object(pool, "grade", side_effect=inspect):
            for _ in range(2):
                self.assertTrue(self.run_script(self.answer, task=name, image_ids=PINS)["pass"])
        self.assertNotEqual(*workspaces)
        self.assertFalse(any(ws.exists() for ws in workspaces))
        self.assertEqual(seed.read_bytes(), b"seed")

    def test_cleanup_failure_and_incomplete_grader_are_invalid(self):
        for release, output in [(1, None), (0, "")]:
            events = self.runtime(output, release)
            result = self.run_script(TimeoutError() if release else self.answer,
                                     task="chinook-pg-customer-view", image_ids=PINS)
            self.assertIn("invalid", result)
            self.assertNotIn("pass", result)
            self.assertEqual(events[-1], ("release", "d"*64))

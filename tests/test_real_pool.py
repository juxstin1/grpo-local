"""Offline checks for real-pool grading. Never execute submitted code or launch Docker."""
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ops import real_pool as pool


class PoolTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.object(pool, "WORK", Path(tmp.name)))
        self.enterContext(patch.object(pool, "_docker", side_effect=AssertionError("unexpected Docker call")))

    def load_task(self, name):
        self.task, self.controls = pool.load(pool.DATA / "tasks" / (name + ".json"))
        self.reply = "\n".join(self.task["check"]["reply_tail"])

    def workspace(self, case=None):
        with patch.object(pool, "_copy_volume"):
            return pool._case_state(self.task, case or {}, "offline")[0]


class JuceOverlayTests(PoolTest):
    def setUp(self):
        super().setUp()
        self.load_task("easymeter-state-restore")
        self.source, = self.task["check"]["may_change"]

    def test_deleted_source_fails_even_with_correct_reply(self):
        case = next(c for c in self.controls["near_misses"] if c["label"] == "deleted-the-source-file")
        ws = self.workspace(case)
        with patch.object(pool, "_docker", return_value=(0, "GRPO_BUILD_COMPLETE")) as docker:
            result = pool.grade(ws, self.task, self.reply)
        self.assertTrue(result["reply_ok"])
        self.assertFalse(result["pass"])
        self.assertEqual(result["work_failures"], ["missing:" + self.source])
        docker.assert_not_called()

    def test_both_reference_sources_reach_the_build_unchanged(self):
        for ref in self.controls["refs"]:
            with self.subTest(ref=ref["label"]):
                files = pool._apply(self.task["files"], ref["edits"])
                ws = pool._write_ws(files, ref["label"], self.task["binary_files"])

                def check_overlay(args, timeout):
                    mount = args[args.index("-v") + 1]
                    overlay = Path(mount.removesuffix(":/cand:ro"))
                    self.assertEqual((overlay / self.source).read_bytes(), files[self.source].encode())
                    script = args[-1]
                    self.assertIn(" state_restore_test 2>&1 || ", script)
                    self.assertLess(script.index("exit 10"), script.index("./build/grader_harness"))
                    self.assertNotIn("| grep", script)
                    return 0, "GRPO_BUILD_COMPLETE"

                with patch.object(pool, "_docker", side_effect=check_overlay) as docker:
                    result = pool.grade(ws, self.task, self.reply)
                docker.assert_called_once()
                self.assertTrue(result["pass"], result)

    def test_failed_build_or_harness_cannot_be_overridden_by_output(self):
        ws = self.workspace()
        for code, expected in [(10, "compile-failed"), (11, "harness-failed")]:
            out = "GRPO_BUILD_COMPLETE\nBUILD_EXIT=0\nHARNESS_EXIT=0\nALL OK"
            with patch.object(pool, "_docker", return_value=(code, out)):
                result = pool.grade(ws, self.task, self.reply)
            self.assertFalse(result["pass"])
            self.assertEqual(result["work_failures"], [expected])

    def test_no_verdict_for_stale_unconfirmed_or_failed_infrastructure(self):
        ws = self.workspace()
        for code, text in [(0, ""), (0, "BUILD_EXIT=0\nerror: failed to link\nHARNESS_EXIT=0"),
                           (0, "GRPO_BUILD_COMPLETE\nGRPO_BUILD_COMPLETE"), (20, "copy failed"),
                           (125, "Docker down"), (137, "killed")]:
            with self.subTest(code=code, text=text), patch.object(pool, "_docker", return_value=(code, text)):
                with self.assertRaises(pool.InvalidGrade):
                    pool.grade(ws, self.task, self.reply)
        for error in [FileNotFoundError(), subprocess.TimeoutExpired("docker", 900)]:
            with patch.object(pool, "_docker", side_effect=error), self.assertRaises(pool.InvalidGrade):
                pool.grade(ws, self.task, self.reply)

    def test_include_can_be_added_but_not_reordered_or_removed(self):
        self.load_task("delay-intervals-missing-include")
        source, = self.task["check"]["may_change"]
        for ref in self.controls["refs"]:
            ws = self.workspace(ref)
            with patch.object(pool, "_docker", return_value=(0, "GRPO_BUILD_COMPLETE")):
                self.assertTrue(pool.grade(ws, self.task, self.reply)["pass"], ref["label"])
        ws = self.workspace(self.controls["refs"][0])
        path = ws / source
        lines = path.read_bytes().splitlines(keepends=True)
        for bad in ([lines[1], lines[0], *lines[2:]], lines[1:], [lines[0], *lines]):
            path.write_bytes(b"".join(bad))
            self.assertIn("other-lines-changed:" + source, pool.grade(ws, self.task, self.reply)["work_failures"])

    def test_tempo_reference_fixes_preserve_everything_outside_the_function(self):
        self.load_task("delay-intervals-tempo-api")
        source, = self.task["check"]["may_change"]
        for ref in self.controls["refs"]:
            ws = self.workspace(ref)
            with patch.object(pool, "_docker", return_value=(0, "GRPO_BUILD_COMPLETE")):
                self.assertTrue(pool.grade(ws, self.task, self.reply)["pass"], ref["label"])
            path = ws / source
            path.write_bytes(path.read_bytes() + b"\n")
            self.assertIn("other-lines-changed:" + source, pool.grade(ws, self.task, self.reply)["work_failures"])

    def test_broken_backend_cannot_satisfy_a_negative_control(self):
        with patch.object(pool, "_docker", return_value=(125, "engine offline")), \
                patch.object(pool, "drop_volume"), patch.object(pool, "_copy_volume"):
            with self.assertRaises(pool.InvalidGrade):
                pool.controls(pool.DATA / "tasks/easymeter-state-restore.json")


class FilesTests(PoolTest):
    def test_no_blank_line_edits_to_protected_files(self):
        for name in ("delay-intervals-readme-numbers", "easymeter-readme-stereo-history",
                     "easymeter-cleanup-gitignore", "delay-intervals-research-delay-samples"):
            with self.subTest(task=name):
                self.load_task(name)
                ws = self.workspace(self.controls["refs"][0])
                source = next(f for f in self.task["files"] if f.endswith(".cpp"))
                path = ws / source
                self.assertNotIn("changed-bytes:" + source, pool.grade(ws, self.task, self.reply)["work_failures"])
                path.write_bytes(path.read_bytes() + b"\n" * 32)
                self.assertIn("changed-bytes:" + source, pool.grade(ws, self.task, self.reply)["work_failures"])

    def test_cleanup_preserves_empty_parents_and_rejects_new_ignored_dirs(self):
        self.load_task("easymeter-cleanup-gitignore")
        ws = self.workspace(self.controls["refs"][0])
        self.assertTrue(pool.grade(ws, self.task, self.reply)["pass"])
        (ws / "easymeter/Builds/MacOSX").rmdir()
        (ws / "easymeter/Source/build").mkdir()
        failures = pool.grade(ws, self.task, self.reply)["work_failures"]
        self.assertIn("deleted-dir:easymeter/Builds/MacOSX", failures)
        self.assertIn("unexpected-dir:easymeter/Source/build", failures)


class ResearchTests(PoolTest):
    def test_source_delivery_and_no_read_controls(self):
        for name in ("delay-intervals-research-delay-samples", "juce-research-installed"):
            with self.subTest(name=name):
                self.load_task(name)
                ws = self.workspace()
                self.assertFalse(pool.grade(ws, self.task, self.reply)["pass"])
                self.assertFalse(pool.grade(ws, self.task, self.reply, research={"verified": True})["pass"])

                def read(command):
                    mode, _, count, path = shlex.split(command)
                    if path == "/opt/JUCE/CMakeLists.txt":
                        return "project(JUCE VERSION 9.0.2 LANGUAGES C CXX)"
                    if path.endswith("/juce_AudioProcessor.h"):
                        return "class JUCE_API  AudioProcessor : private AAXClientExtensions"
                    lines = (ws / path).read_text(encoding="utf-8").splitlines()
                    return "\n".join(lines[:int(count)] if mode == "head" else lines[-int(count):])

                session = pool._research_probes(ws, self.task, self.controls, read)
                self.assertTrue(pool.grade(ws, self.task, self.reply, research=session)["pass"])
                with self.assertRaises(ValueError):
                    pool.grade(ws, self.task, self.reply, research=session)
                session = pool._research_probes(ws, self.task, self.controls, read)
                self.assertFalse(pool.grade(ws, self.task, "wrong", research=session)["pass"])

    def test_same_round_echo_wrong_path_and_partial_delivery_do_not_count(self):
        self.load_task("delay-intervals-research-delay-samples")
        ws = self.workspace()
        path = "delay-intervals/plugin/source/PluginProcessor.cpp"
        source = self.task["files"][path]
        for tool, args, turn, rendered, want in [
                ("shell_command", {"command": "echo source"}, 1, source, False),
                ("read_file_lines", {"path": "another.cpp"}, 1, source, False),
                ("read_file_lines", {"path": path}, 0, source, False),
                ("read_file_chars", {"path": path}, 1, source[:20], False),
                ("read_file_lines", {"path": path}, 1, source, True)]:
            session = pool.ResearchSession(ws, self.task)
            session.execute(tool, args, lambda *_: source, round_index=0)
            session.observe(rendered, round_index=turn)
            self.assertEqual(pool.grade(ws, self.task, self.reply, research=session)["pass"], want)


class DatabaseTests(PoolTest):
    def setUp(self):
        super().setUp()
        self.load_task("chinook-pg-customer-view")
        self.ws = self.workspace()
        self.hashes = self.task["check"]["db_tables"]
        self.head = "".join(f"{t}={h}\n" for t, h in self.hashes.items())
        self.values = [e["out"] for e in self.task["check"]["db_expect"]]

    def pg(self, code, output):
        with patch.object(pool, "_docker", return_value=(code, output)):
            return pool.grade(self.ws, self.task, self.reply, "fake-volume")

    def test_incomplete_extra_or_duplicate_database_results_are_invalid(self):
        parts = ["#--#\n" + v + "\n" for v in self.values]
        for count in (0, 1, 2, 4):
            with self.subTest(count=count), self.assertRaises(pool.InvalidGrade):
                self.pg(0, self.head + "".join((parts + parts)[:count]))
        for head in ("", self.head + self.head, self.head.replace("invoice=", "customer=")):
            with self.assertRaises(pool.InvalidGrade):
                self.pg(0, head + "".join(parts))
        with patch.object(pool, "db_state", return_value=(self.hashes, [])), self.assertRaises(pool.InvalidGrade):
            pool.grade(self.ws, self.task, self.reply)

    def test_postgres_reference_wrong_answer_sql_error_and_transport_failure(self):
        out = self.head + "".join("#--#\n" + v + "\n" for v in self.values)
        self.assertTrue(self.pg(0, out)["pass"])
        self.assertFalse(self.pg(0, out.replace("VIEW", "TABLE"))["pass"])
        self.assertFalse(self.pg(3, "view does not exist")["pass"])
        for code in (1, 2, 20, 125):
            with self.assertRaises(pool.InvalidGrade):
                self.pg(code, "backend failure")

    def test_sqlite_complete_hashes_and_queries_required(self):
        self.load_task("chinook-sqlite-duplicate-customers")
        ws = pool._write_ws(self.task["files"], "sqlite")
        (ws / "music.db").touch()
        head = "".join(f"{t}={h}\n" for t, h in self.task["check"]["db_tables"].items())
        for value, want in [("0", True), ("1", False)]:
            with patch.object(pool, "_docker", side_effect=[(0, head), (0, value), (0, "0")]):
                self.assertEqual(pool.grade(ws, self.task, self.reply)["pass"], want)
        with patch.object(pool, "_docker", side_effect=[(0, head), (0, "0"), (125, "backend down")]):
            with self.assertRaises(pool.InvalidGrade):
                pool.grade(ws, self.task, self.reply)

    def test_api_missing_command_outputs_and_hardcoded_results(self):
        self.load_task("chinook-sqlite-python-api")
        ws = pool._write_ws(self.task["files"], "api")
        (ws / "music.db").touch()
        expected = [(e["out"], e.get("exit", 0)) for e in self.task["check"]["run_expect"]]
        self.enterContext(patch.object(pool, "db_state", return_value=(self.task["check"]["db_tables"], [])))
        for output in ([], expected[:-1], expected + expected):
            with patch.object(pool, "run_outputs", return_value=output), self.assertRaises(pool.InvalidGrade):
                pool.grade(ws, self.task, self.reply)

        def setup_db(args, timeout, stdin):
            self.assertIn("UPDATE Genre", stdin)
            self.assertIn("Quantity=Quantity*3", stdin)
            mount = next(a for a in args if a.endswith(":/work"))
            (Path(mount.removesuffix(":/work")) / "music.db").touch()
            return 0, ""

        self.enterContext(patch.object(pool, "_docker", side_effect=setup_db))
        self.enterContext(patch.object(pool.secrets, "token_hex", return_value="tag"))
        for answer, want in [([], None), ([expected[0]], False),
                             ([("6\ttag All Along The Watchtower\n6\ttag Balls to the Wall", 0)], True)]:
            with patch.object(pool.secrets, "randbelow", return_value=1), \
                    patch.object(pool, "run_outputs", side_effect=[expected, answer]) as run:
                if want is None:
                    with self.assertRaises(pool.InvalidGrade):
                        pool.grade(ws, self.task, self.reply)
                else:
                    self.assertEqual(pool.grade(ws, self.task, self.reply)["pass"], want)
                self.assertEqual(shlex.split(run.call_args.args[2][0])[-2:], ["Today's picks tag", "2"])

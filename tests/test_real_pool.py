"""Offline checks for the source files sent to the JUCE grader."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ops import real_pool as pool


class JuceOverlayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.object(pool, "WORK", Path(tmp.name)))
        self.task, self.controls = pool.load(pool.DATA / "tasks/easymeter-state-restore.json")
        self.reply = "\n".join(self.task["check"]["reply_tail"])
        self.source, = self.task["check"]["may_change"]

    def test_deleted_source_fails_even_with_correct_reply(self):
        case = next(c for c in self.controls["near_misses"] if c["label"] == "deleted-the-source-file")
        with patch.object(pool, "_copy_volume"):
            ws, _ = pool._case_state(self.task, case, case["label"])
        with patch.object(pool, "_docker", return_value=(0, "BUILD_EXIT=0\nHARNESS_EXIT=0")) as docker:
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
                    return 0, "BUILD_EXIT=0\nHARNESS_EXIT=0"

                with patch.object(pool, "_docker", side_effect=check_overlay) as docker:
                    result = pool.grade(ws, self.task, self.reply)
                docker.assert_called_once()
                self.assertTrue(result["pass"], result)

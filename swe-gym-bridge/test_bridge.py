"""Offline contract tests; no network, Docker jobs, or model requests."""
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import bridge
import profiles


class Contracts(unittest.TestCase):
    def test_pinned_environment_profile_preserves_test_patch_and_commands(self):
        manifest, rows = bridge.snapshot()
        up = bridge.upstream()
        for item in manifest["items"]:
            row = rows[item["instance_id"]]
            specs = up["MAP_REPO_VERSION_TO_SPECS"][row["repo"]][row["version"]]
            original = up["make_eval_script_list"](row, specs, "testbed", "/testbed", row["base_commit"], row["test_patch"])
            result = profiles.commands_for_profile(original, row, specs, profiles.PINNED)
            self.assertEqual(result[-4:], original[-4:])
            self.assertNotIn(specs["install"], result)
            self.assertIn(specs["install"], original)
            self.assertTrue(any("SWE_GYM_ENVIRONMENT" in command for command in result))

    def test_manifest_is_pinned_and_repository_disjoint(self):
        manifest, rows = bridge.snapshot()
        self.assertEqual(len(rows), 12)
        self.assertFalse(manifest["training_release"])
        self.assertFalse(manifest["evaluation_sealed"])
        groups = {}
        for item in manifest["items"]:
            groups.setdefault(item["repo"], []).append(item)
            self.assertIn("@sha256:", item["image"]["reference"])
        self.assertEqual(sorted(len(g) for g in groups.values()), [4, 4, 4])
        self.assertEqual(len({g[0]["split"] for g in groups.values()}), 3)

    def test_actor_task_excludes_reference_material(self):
        manifest, _ = bridge.snapshot()
        task, ws = bridge.harness_bindings(manifest["items"][0]["instance_id"], Path.cwd())
        self.assertEqual(task.ground_truth, "")
        self.assertNotIn("patch", task.meta)
        self.assertNotIn("test_patch", task.meta)
        self.assertNotIn("FAIL_TO_PASS", task.meta)
        self.assertNotIn("hints_text", task.meta)
        self.assertEqual(ws.tool_dialect, "bionic")

    def test_execution_has_no_network_gpu_or_judge_mount(self):
        args = bridge.container_args("image@sha256:test", [(Path.cwd(), "/testbed", False)])
        self.assertEqual(args[args.index("--network") + 1], "none")
        self.assertNotIn("--gpus", args)
        self.assertNotIn("--privileged", args)
        self.assertIn("--cpus", args)
        self.assertIn("--memory", args)
        self.assertFalse(any("/audit" in a for a in args))

    def test_docker_unavailable_is_not_zero_reward(self):
        with patch("bridge.subprocess.run", side_effect=FileNotFoundError()):
            with self.assertRaises(bridge.InfrastructureError):
                bridge.docker(["version"])

    def test_tool_daemon_error_is_not_model_observation(self):
        runner = bridge.TaskRunner("image@sha256:test")
        with patch("bridge.docker", return_value=SimpleNamespace(returncode=125, stdout="", stderr="daemon down")):
            with self.assertRaises(bridge.InfrastructureError):
                runner.shell(Path.cwd(), Path.cwd(), "echo hi", 1000)

    def test_shell_transport_matches_bionic_byte_contract(self):
        item = bridge.snapshot()[0]["items"][0]
        _, ws = bridge.harness_bindings(item["instance_id"], Path.cwd())
        with patch("bridge.docker", return_value=SimpleNamespace(returncode=0, stdout="hello\n", stderr="")):
            self.assertIn("hello", ws.bionic("shell_command", dict(command="echo hello")))

    def test_archive_paths_and_symlinks_fail_closed(self):
        for name, kind in (("../escape.txt", tarfile.REGTYPE), ("safe", tarfile.SYMTYPE),
                           ("C:/escape", tarfile.REGTYPE)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                out = io.BytesIO()
                with tarfile.open(fileobj=out, mode="w") as arc:
                    info = tarfile.TarInfo(name)
                    info.type = kind
                    if kind == tarfile.SYMTYPE:
                        info.linkname = "../outside"
                    arc.addfile(info)
                with self.assertRaises(ValueError):
                    bridge.extract_archive(out.getvalue(), Path(tmp) / "workspace")

    def test_archive_case_collisions_fail_closed(self):
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode="w") as arc:
            arc.addfile(tarfile.TarInfo("Readme"))
            arc.addfile(tarfile.TarInfo("README"))
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            bridge.extract_archive(out.getvalue(), Path(tmp) / "workspace")

    def test_official_and_bridge_grading_agree_and_missing_tests_are_invalid(self):
        row = dict(instance_id="facebookresearch__hydra-1735", repo="facebookresearch/hydra", version="1.1",
                   FAIL_TO_PASS=["tests/test_sample.py::test_fix"], PASS_TO_PASS=["tests/test_sample.py::test_keep"])
        marker = bridge.upstream()["APPLY_PATCH_PASS"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / row["instance_id"] / "test_output.txt"
            path.parent.mkdir()
            base = marker + " (pred)\nSWE_GYM_SETUP_FINISHED\n"
            for label, log, resolved, valid in (
                ("fixed", "PASSED tests/test_sample.py::test_fix\nPASSED tests/test_sample.py::test_keep\n", True, True),
                ("broken", "FAILED tests/test_sample.py::test_fix\nPASSED tests/test_sample.py::test_keep\n", False, True),
                ("regression", "PASSED tests/test_sample.py::test_fix\nFAILED tests/test_sample.py::test_keep\n", False, True),
                ("missing", "PASSED tests/test_sample.py::test_keep\n", None, False),
            ):
                with self.subTest(label=label):
                    test_exit = 0 if resolved else 1
                    path.write_text(base + log + f"SWE_GYM_TEST_EXIT={test_exit}\nSWE_GYM_VERIFIER_FINISHED\n", encoding="utf-8")
                    result = bridge.judge_log(row, path, candidate_patch="diff", exit_code=0)
                    self.assertEqual(result["resolved"], resolved)
                    self.assertEqual(result["valid"], valid)
                    self.assertTrue(result["upstream_agreement"])
            path.write_text(base + "PASSED tests/test_sample.py::test_fix\nPASSED tests/test_sample.py::test_keep\n", encoding="utf-8")
            self.assertFalse(bridge.judge_log(row, path, candidate_patch="diff", exit_code=124)["valid"])
            passing = base + "PASSED tests/test_sample.py::test_fix\nPASSED tests/test_sample.py::test_keep\n"
            for suffix in ("SWE_GYM_TEST_EXIT=1\nSWE_GYM_VERIFIER_FINISHED\n",
                           "SWE_GYM_TEST_EXIT=3\nSWE_GYM_VERIFIER_FINISHED\nINTERNALERROR> failed\n"):
                path.write_text(passing + suffix, encoding="utf-8")
                self.assertFalse(bridge.judge_log(row, path, candidate_patch="diff", exit_code=0)["valid"])
            path.write_text(passing + "SWE_GYM_TEST_EXIT=0\nSWE_GYM_VERIFIER_FINISHED\nTraceback (most recent call last):\n", encoding="utf-8")
            self.assertTrue(bridge.judge_log(row, path, candidate_patch="diff", exit_code=0)["valid"])
            path.write_text(passing.replace("SWE_GYM_SETUP_FINISHED\n", "") + "SWE_GYM_TEST_EXIT=0\nSWE_GYM_VERIFIER_FINISHED\n", encoding="utf-8")
            self.assertFalse(bridge.judge_log(row, path, candidate_patch="diff", exit_code=0)["valid"])

    def test_real_native_loop_and_bionic_file_tools_with_scripted_responses(self):
        sys.path.insert(0, str(bridge.DEFAULT_GYM))
        import native
        original_file = Path(native.__file__).resolve()
        self.assertEqual(original_file.parent, bridge.DEFAULT_GYM.resolve())
        item = bridge.snapshot()[0]["items"][0]
        cfg = SimpleNamespace(episode=SimpleNamespace(tool_dialect="bionic"),
                              serve=SimpleNamespace(base="http://127.0.0.1:8000"))

        def response(calls, text=""):
            return dict(calls=calls, text=text, reasoning="", predicted=10, finish="stop")

        calls = [dict(id="read", name="read_file_lines", args=json.dumps(dict(path="sample.txt", startLine=1, endLine=2)))]
        edits = [dict(id="edit", name="replace_file", args=json.dumps(dict(path="sample.txt", edits=[dict(oldText="before", newText="after")])))]
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "sample.txt").write_text("before\n", encoding="utf-8")
            with patch.object(bridge, "require_validation"), patch.object(native, "stream_chat", side_effect=[response(calls), response(edits), response([], "Finished.")]) as chat:
                ep = bridge.run_harness_episode(cfg, item["instance_id"], ws, validation="mock-only", api_id="scripted-control", max_rounds=4)
            self.assertEqual((ws / "sample.txt").read_text(), "after\n")
            self.assertEqual(ep.stop, "answer")
            self.assertEqual(len(ep.turns), 3)
            self.assertEqual(chat.call_count, 3)
            offered = chat.call_args_list[0].args[1]["tools"]
            self.assertNotIn("web_search", [t["function"]["name"] for t in offered])

    def test_old_validation_cannot_authorize_model_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "pair.json"
            receipt.write_text(json.dumps(dict(instance_id="facebookresearch__hydra-1735", status="GO",
                                              initial=dict(valid=True, resolved=False), gold=dict(valid=True, resolved=True))))
            with self.assertRaises(ValueError):
                bridge.require_validation("facebookresearch__hydra-1735", receipt)


if __name__ == "__main__":
    unittest.main(verbosity=2)

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ops"))
import reward_profile as P
import training_curriculum as C


def records(rewards):
    group = dict(
        schema=P.SCHEMA,
        kind="group",
        step=1,
        group_id="run-s1-g0",
        task_id="fixture",
        root_id=C.ORDER_ROOT,
        rung=1,
        policy="graded-v5",
        expected_attempts=len(rewards),
    )
    return [group] + [
        dict(
            schema=P.SCHEMA,
            kind="attempt",
            step=1,
            group_id=group["group_id"],
            attempt_id=f"run-s1-g0-a{i}",
            status="valid" if r is not None else "invalid",
            reward=r,
            generated_tokens=2 if r is not None else None,
            failure_reason="backend" if r is None else None,
        )
        for i, r in enumerate(rewards)
    ]


class RewardProfileTests(unittest.TestCase):
    def test_mixed_and_all_flat_categories(self):
        for rewards, expected in [
            ([0, 1], "mixed"),
            ([0, 0], "flat-failure"),
            ([1, 1], "flat-success"),
            ([0.9, 0.9], "flat-partial"),
            ([1], "insufficient"),
        ]:
            report = P.profile(records(rewards))
            self.assertEqual(report["groups"][0]["classification"], expected)
            self.assertEqual(
                report["by_root_rung"][0]["reward_mean"], sum(rewards) / len(rewards)
            )

    def test_invalid_not_zero_or_flat_failure(self):
        report = P.profile(records([None, 1]))
        self.assertEqual(report["invalid_attempts"], 1)
        self.assertEqual(report["groups"][0]["reward_mean"], 1)
        self.assertEqual(report["groups"][0]["classification"], "incomplete")
        self.assertIsNone(P.profile(records([None, None]))["groups"][0]["reward_mean"])

    def test_missing_rejected_unless_explicit_partial(self):
        rows = records([0, 1])[:-1]
        with self.assertRaisesRegex(ValueError, "missing"):
            P.profile(rows)
        report = P.profile(rows, allow_partial=True)
        self.assertEqual(report["missing_attempts"], 1)
        self.assertEqual(report["groups"][0]["classification"], "incomplete")

    def test_completely_missing_declared_group(self):
        report = P.profile(records([0, 1])[:1], allow_partial=True)
        self.assertEqual(report["missing_attempts"], 2)
        self.assertIsNone(report["groups"][0]["reward_mean"])

    def test_duplicate_extra_undeclared_and_conflicting_rejected(self):
        rows = records([0, 1])
        bad_extra = {**rows[-1], "attempt_id": "extra"}
        cases = [
            rows + [rows[-1]],
            rows + [bad_extra],
            rows[1:],
            rows + [{**rows[0], "rung": 2}],
        ]
        for case in cases:
            with self.assertRaises(ValueError):
                P.profile(case)

    def test_invalid_fields_rejected(self):
        for field, value in [
            ("reward", True),
            ("reward", float("nan")),
            ("generated_tokens", -1),
            ("status", "error"),
        ]:
            rows = records([0, 1])
            rows[-1][field] = value
            with self.assertRaises(ValueError):
                P.profile(rows)
        rows = records([None, 1])
        rows[1]["reward"] = 0
        with self.assertRaises(ValueError):
            P.profile(rows)

    def test_extension_and_step_identity(self):
        rows = records([0, 0, 1, 1])
        rows.insert(0, {**rows[0], "expected_attempts": 2})
        self.assertEqual(P.profile(rows)["valid_attempts"], 4)
        second = copy.deepcopy(rows)
        for row in second:
            row["step"] = 2
            row["group_id"] = row["group_id"].replace("s1", "s2")
            if "attempt_id" in row:
                row["attempt_id"] = row["attempt_id"].replace("s1", "s2")
        report = P.profile(rows + second)
        self.assertEqual(report["total_groups"], 2)
        self.assertEqual(report["by_root_rung"][0]["valid"], 8)

    def test_exception_logged_and_propagated(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "attempts.jsonl"
            P.declare(
                path,
                step=1,
                group_id="g",
                spec=C.make_instance(1, 0),
                policy="graded-v5",
                expected_attempts=1,
            )

            def fail():
                raise OSError("authored backend failure")

            with self.assertRaises(OSError):
                P.run_attempt(fail, path=path, step=1, group_id="g", attempt_id="a")
            report = P.profile(
                [json.loads(line) for line in path.read_text().splitlines()]
            )
            self.assertEqual(report["invalid_attempts"], 1)
            self.assertEqual(report["groups"][0]["reasons"], {"OSError": 1})

    def test_dynamic_trainer_real_ledger_and_token_identity(self):
        import test_dynamic_sampling as fixture

        Q = fixture.Q
        stream = Q.training_runtime.AdmittedStream(
            ROOT / "suite-training/curriculum-v1/registry.json"
        )
        episodes = [fixture.episode(0), fixture.episode(1)]
        with (
            tempfile.TemporaryDirectory() as name,
            patch.object(Q, "episode", side_effect=episodes),
        ):
            path = Path(name) / "attempts.jsonl"
            batch = Q.collect_dynamic_rollouts(
                {},
                None,
                stream,
                config=fixture.config(),
                run_name="test",
                step=1,
                attempt_path=path,
            )
            report = P.profile(
                [json.loads(line) for line in path.read_text().splitlines()]
            )
            self.assertEqual(report["groups"][0]["classification"], "mixed")
            self.assertIs(batch.training_groups()[0][0], episodes[0])

    def test_dynamic_ineligible_is_invalid_but_scored_record_retained(self):
        import test_dynamic_sampling as fixture

        Q = fixture.Q
        stream = Q.training_runtime.AdmittedStream(
            ROOT / "suite-training/v1/registry.json"
        )
        episodes = [fixture.episode(0, length=Q.MAX_TRAIN_TOKENS), fixture.episode(1)]
        with (
            tempfile.TemporaryDirectory() as name,
            patch.object(Q, "episode", side_effect=episodes),
        ):
            path = Path(name) / "attempts.jsonl"
            batch = Q.collect_dynamic_rollouts(
                {},
                None,
                stream,
                config=fixture.config(attempts=2),
                run_name="test",
                step=1,
                attempt_path=path,
            )
            report = P.profile(
                [json.loads(line) for line in path.read_text().splitlines()]
            )
            self.assertEqual(report["invalid_attempts"], 1)
            self.assertEqual(len(batch.episodes), 2)

    def test_dynamic_budget_partial_report(self):
        import test_dynamic_sampling as fixture

        Q = fixture.Q
        stream = Q.training_runtime.AdmittedStream(
            ROOT / "suite-training/v1/registry.json"
        )

        def episode(*args, **kwargs):
            kwargs["request_budget"].take(0)
            return fixture.episode(0)

        with (
            tempfile.TemporaryDirectory() as name,
            patch.object(Q, "episode", side_effect=episode),
        ):
            path = Path(name) / "attempts.jsonl"
            batch = Q.collect_dynamic_rollouts(
                {},
                None,
                stream,
                config=fixture.config(requests=1),
                run_name="test",
                step=1,
                attempt_path=path,
            )
            self.assertTrue(batch.request_exhausted)
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            with self.assertRaises(ValueError):
                P.profile(rows)
            self.assertEqual(P.profile(rows, allow_partial=True)["missing_attempts"], 1)


if __name__ == "__main__":
    unittest.main()

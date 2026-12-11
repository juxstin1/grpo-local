import itertools
import math
import unittest

from ops.bounded_sampling import (
    Attempt,
    SamplingConfig,
    StopReason,
    collect_groups,
)


class SamplingTests(unittest.TestCase):
    def collect(self, rows, *, target=1, size=4, budget=16):
        calls = []

        def generate(group_id, index):
            calls.append((group_id, index))
            reward = rows[group_id][index]
            return Attempt(
                sample_id=f"{group_id}:{index}",
                reward=reward,
                invalid_reason="backend-timeout" if reward is None else None,
            )

        result = collect_groups(
            rows,
            generate,
            config=SamplingConfig(
                target_groups=target, group_size=size, max_attempts=budget
            ),
        )
        self.assertEqual(result.attempts, len(calls))
        self.assertEqual(
            result.attempts, result.valid_attempts + len(result.invalid_attempts)
        )
        return result, calls

    def test_accumulates_mixed_groups_and_stops_at_target(self):
        result, calls = self.collect(
            {
                "flat": [1] * 4,
                "a": [0, 1, 0, 1],
                "b": [0, 0.9, 1, 1],
                "unused": [0, 1, 0, 1],
            },
            target=2,
        )
        self.assertEqual(result.reason, StopReason.COMPLETE)
        self.assertEqual([g.group_id for g in result.training_groups()], ["a", "b"])
        self.assertEqual(result.flat_groups, 1)
        self.assertEqual(len(calls), 12)

    def test_invalid_attempt_does_not_create_reward_variation(self):
        result, _ = self.collect({"bad": [1, None, 1, None]}, budget=4)
        self.assertEqual(result.reason, StopReason.BUDGET_EXHAUSTED)
        self.assertEqual(result.selected_groups, ())
        self.assertEqual(result.flat_groups, 1)
        self.assertEqual(len(result.invalid_attempts), 2)

    def test_invalid_attempts_excluded_from_surviving_group(self):
        result, _ = self.collect({"mixed": [0, None, 1, None]})
        (group,) = result.training_groups()
        self.assertEqual([a.sample_id for a in group.attempts], ["mixed:0", "mixed:2"])
        self.assertEqual([a.reward for a in group.attempts], [0, 1])

    def test_zero_and_one_valid_attempt_are_insufficient(self):
        result, _ = self.collect(
            {"none": [None] * 4, "one": [None, 1, None, None]}, budget=8
        )
        self.assertEqual(result.insufficient_groups, 2)
        self.assertEqual(result.flat_groups, 0)
        self.assertEqual(result.selected_groups, ())

    def test_endless_flat_source_stops_at_budget_without_extra_prompt(self):
        prompts = []
        calls = []

        def source():
            for index in itertools.count():
                prompts.append(str(index))
                yield str(index)

        def generate(group_id, index):
            calls.append((group_id, index))
            return Attempt(sample_id=f"{group_id}:{index}", reward=0)

        result = collect_groups(
            source(),
            generate,
            config=SamplingConfig(target_groups=2, group_size=4, max_attempts=10),
        )
        self.assertEqual(result.reason, StopReason.BUDGET_EXHAUSTED)
        self.assertEqual(result.attempts, 8)
        self.assertEqual(len(calls), 8)
        self.assertEqual(prompts, ["0", "1"])

    def test_too_small_budget_makes_no_calls(self):
        result, calls = self.collect({"a": [0, 1, 0, 1]}, budget=3)
        self.assertEqual(result.reason, StopReason.BUDGET_EXHAUSTED)
        self.assertEqual(calls, [])
        self.assertEqual(result.groups_seen, 0)

    def test_complete_at_exact_budget(self):
        result, _ = self.collect({"a": [0, 1, 0, 1]}, budget=4)
        self.assertEqual(result.reason, StopReason.COMPLETE)

    def test_partial_batch_cannot_be_used_for_training(self):
        result, _ = self.collect({"a": [0, 1, 0, 1]}, target=2, budget=4)
        self.assertEqual(len(result.selected_groups), 1)
        with self.assertRaisesRegex(RuntimeError, "budget_exhausted"):
            result.training_groups()

    def test_source_exhaustion_and_empty_source(self):
        for rows in ({}, {"a": [0, 1, 0, 1]}):
            with self.subTest(rows=rows):
                result, _ = self.collect(rows, target=2)
                self.assertEqual(result.reason, StopReason.SOURCE_EXHAUSTED)
                with self.assertRaisesRegex(RuntimeError, "source_exhausted"):
                    result.training_groups()

    def test_variation_is_exact_and_accepts_negative_rewards(self):
        for rewards in ([0, math.nextafter(0, 1)], [-2, -1]):
            with self.subTest(rewards=rewards):
                result, _ = self.collect({"a": rewards}, size=2, budget=2)
                self.assertEqual(result.reason, StopReason.COMPLETE)

    def test_invalid_configuration(self):
        for field in ("target_groups", "group_size", "max_attempts"):
            for value in (0, -1, True, 2.5, "4"):
                with self.subTest(field=field, value=value):
                    args = dict(target_groups=2, group_size=4, max_attempts=16)
                    args[field] = value
                    with self.assertRaises(ValueError):
                        SamplingConfig(**args)
        with self.assertRaises(ValueError):
            SamplingConfig(target_groups=1, group_size=1, max_attempts=4)

    def test_invalid_reward_records_fail_loudly(self):
        for reward in (None, float("nan"), float("inf"), -float("inf"), True, "1"):
            with self.subTest(reward=reward), self.assertRaises(ValueError):
                Attempt(sample_id="a", reward=reward)
        for reason in ("", " ", 5):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                Attempt(sample_id="a", invalid_reason=reason)
        with self.assertRaises(ValueError):
            Attempt(sample_id="a", reward=0, invalid_reason="timeout")
        with self.assertRaises(ValueError):
            Attempt(sample_id=" ", reward=0)

    def test_duplicate_groups_are_not_reused(self):
        with self.assertRaisesRegex(ValueError, "duplicate group"):
            collect_groups(
                ["a", "a"],
                lambda group, index: Attempt(sample_id=str(index), reward=1),
                config=SamplingConfig(target_groups=1, group_size=2, max_attempts=4),
            )

    def test_duplicate_samples_are_not_counted_twice(self):
        with self.assertRaisesRegex(ValueError, "duplicate sample"):
            collect_groups(
                ["a"],
                lambda group, index: Attempt(sample_id="same", reward=index),
                config=SamplingConfig(target_groups=1, group_size=2, max_attempts=2),
            )

    def test_unexpected_callback_exception_propagates_without_retry(self):
        calls = []

        def generate(group_id, index):
            calls.append(index)
            raise OSError("backend unavailable")

        with self.assertRaisesRegex(OSError, "backend unavailable"):
            collect_groups(
                ["a"],
                generate,
                config=SamplingConfig(target_groups=1, group_size=4, max_attempts=8),
            )
        self.assertEqual(calls, [0])

    def test_malformed_callback_and_group_fail_loudly(self):
        config = SamplingConfig(target_groups=1, group_size=2, max_attempts=2)
        with self.assertRaises(TypeError):
            collect_groups(["a"], lambda group, index: None, config=config)
        with self.assertRaises(ValueError):
            collect_groups([""], lambda group, index: None, config=config)


if __name__ == "__main__":
    unittest.main()

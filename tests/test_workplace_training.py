"""Actual trainer/episode dispatch with scripted tokens, never a model service."""

import builtins
import copy
import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_pipeline_contract as fixture

Q = fixture.Q
W = Q.workplace_training
ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "suite-training/workplace-v1/registry.json"


def xml(name, **arguments):
    return (
        "<tool_call><function="
        + name
        + ">"
        + "".join(
            f"<parameter={key}>{value if isinstance(value, str) else json.dumps(value)}</parameter>"
            for key, value in arguments.items()
        )
        + "</function></tool_call>"
    )


def solution(spec, *, recipient=None):
    # Derive actions from the task input, never from its expected-state answer.
    mail = spec["task"]["initial"]["inbox"][0]
    match = re.fullmatch(
        r"Create '(.+)' at (\S+) for (\d+) minutes, inviting only (\S+)\. "
        r"Send only me a confirmation with subject '(.+)' and exact body '(.+)'\.",
        mail["body"],
    )
    title, start, duration, attendee, subject, body = match.groups()
    return [
        xml("read_email", email_id=mail["id"]),
        xml(
            "create_event",
            title=title,
            start=start,
            duration_minutes=int(duration),
            attendees=[attendee],
        ),
        xml("send_email", to=[recipient or mail["sender"]], subject=subject, body=body),
        "DONE",
    ]


class WorkplaceTrainingTests(unittest.TestCase):
    def setUp(self):
        base = fixture.PipelineContractTests()
        base.setUp()
        self.addCleanup(base.doCleanups)
        self.M = base.M
        self.M["native"].execute = Mock(
            side_effect=AssertionError("real tool dispatch")
        )
        self.M["Runner"] = Mock(side_effect=AssertionError("runner creation"))
        self.M["Workspace"] = Mock(side_effect=AssertionError("workspace creation"))
        self.stream, self.metadata = W.admission(REGISTRY)
        self.family, self.spec = self.stream.next()

    def install_callbacks(self, stack, replies, *, stops=None, completion_error=None):
        requests, sequences = [], []
        token_text = {}
        tok = SimpleNamespace(
            decode=lambda ids, **kwargs: token_text[ids[0]],
            convert_tokens_to_ids=lambda _: Q.training_runtime.CLOSE_THINK_ID,
        )
        iterator = iter(enumerate(replies))

        def render(tokenizer, messages, tools):
            index = 10000 + len(requests)
            token_text[index] = "prompt" + Q.training_runtime.THINKING_OFF_PREFIX
            requests.append((copy.deepcopy(messages), copy.deepcopy(tools)))
            return [index]

        def complete(ids, limit, request_budget=None):
            if request_budget is not None:
                request_budget.take(0)
            if completion_error:
                raise completion_error
            index, text = next(iterator)
            token_text[index + 1] = text
            result = {
                "gen_ids": [index + 1],
                "lp_q4": [-0.25],
                "tps": 1,
                "stop_type": stops[index] if stops else "eos",
                "sampling_policy": Q.training_runtime.sampling_metadata(),
            }
            sequences.append(result)
            return result

        stack.enter_context(patch.object(Q, "render", side_effect=render))
        stack.enter_context(patch.object(Q, "complete", side_effect=complete))
        return tok, requests, sequences

    def run_episode(
        self,
        replies,
        *,
        stream=None,
        spec=None,
        stops=None,
        max_rounds=8,
        completion_error=None,
        budget=None,
    ):
        with ExitStack() as stack:
            stack.enter_context(patch.object(Q, "MAX_ROUNDS", max_rounds))
            tok, requests, sequences = self.install_callbacks(
                stack, replies, stops=stops, completion_error=completion_error
            )
            result = Q.episode(
                self.M,
                tok,
                self.family,
                spec or self.spec,
                "fixture-attempt",
                reward_policy=W.POLICY,
                training_input=stream or self.stream,
                request_budget=budget,
            )
        self.M["native"].execute.assert_not_called()
        self.M["Workspace"].assert_not_called()
        self.M["Runner"].assert_not_called()
        return result, requests, sequences

    def test_actual_dispatch_state_reward_and_token_identity(self):
        row, requests, completions = self.run_episode(solution(self.spec))
        self.assertEqual(
            (row["reward"], row["reward_policy"], row["rounds"]), (1, W.POLICY, 4)
        )
        self.assertEqual(row["workplace"]["state"], self.spec["task"]["expected"])
        self.assertEqual(row["reward_components"], {"state": 1, "delivery": 1})
        for sequence, completion in zip(row["seqs"], completions):
            self.assertIs(sequence["gen_ids"], completion["gen_ids"])
            self.assertIs(sequence["lp_q4"], completion["lp_q4"])
        # Read result is delivered in a later completion request, without expected state.
        tool_messages = [m for m in requests[1][0] if m["role"] == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn(
            self.spec["task"]["initial"]["inbox"][0]["body"],
            json.loads(tool_messages[0]["content"])["value"]["body"],
        )
        self.assertNotIn('"expected"', json.dumps(requests))
        self.assertEqual(
            {t["function"]["name"] for t in requests[0][1]},
            {"read_email", "list_calendar", "create_event", "send_email"},
        )

    def test_all_registered_seeds_positive_wrong_recipient_and_preservation(self):
        stream, metadata = W.admission(REGISTRY)
        for _ in range(metadata["instances"]):
            _, spec = stream.next()
            with self.subTest(seed=spec["seed"]):
                passed, _, _ = self.run_episode(solution(spec), spec=spec)
                failed, _, _ = self.run_episode(
                    solution(spec, recipient="wrong@example.test"), spec=spec
                )
                self.assertEqual((passed["reward"], failed["reward"]), (1, 0))
                self.assertEqual(
                    passed["workplace"]["state"]["inbox"],
                    spec["task"]["initial"]["inbox"],
                )
                self.assertEqual(
                    passed["workplace"]["state"]["calendar"][0],
                    spec["task"]["initial"]["calendar"][0],
                )

    def test_nonfinite_model_arguments_are_failure_without_partial_dispatch(self):
        replies = solution(self.spec)
        bad = replies[1].replace(
            "<parameter=duration_minutes>30</parameter>",
            "<parameter=duration_minutes>NaN</parameter>",
        )
        bad = re.sub(
            r"<parameter=duration_minutes>\d+</parameter>",
            "<parameter=duration_minutes>NaN</parameter>",
            bad,
        )
        row, _, _ = self.run_episode([replies[0] + bad])
        self.assertEqual((row["reward"], row["stop"]), (0, "invalid_tool_call"))
        self.assertEqual(row["workplace"]["trace"], [])

    def test_correct_claim_with_no_actions_is_zero(self):
        row, _, _ = self.run_episode(["DONE"])
        self.assertEqual(row["reward"], 0)
        self.assertEqual(row["reward_components"], {"state": 0, "delivery": 1})

    def test_wrong_recipient_and_duplicate_send_fail(self):
        for replies in (
            solution(self.spec, recipient="wrong@example.test"),
            solution(self.spec)[:-1] + [solution(self.spec)[2], "DONE"],
        ):
            with self.subTest(replies=replies):
                row, _, _ = self.run_episode(replies)
                self.assertEqual(row["reward"], 0)
                self.assertIn("sent", row["workplace"]["verdict"]["mismatched_tables"])

    def test_empty_wrong_or_truncated_final_fails_even_after_correct_state(self):
        for final, stop in (
            ("", "eos"),
            ("Not done", "eos"),
            ("DONE", "limit"),
            ("<think>unclosed", "eos"),
        ):
            row, _, _ = self.run_episode(
                solution(self.spec)[:-1] + [final], stops=["eos"] * 3 + [stop]
            )
            self.assertEqual(row["reward_components"], {"state": 1, "delivery": 0})
            self.assertEqual(row["reward"], 0)

    def test_truncated_tool_call_has_no_effect(self):
        replies = solution(self.spec)
        row, _, _ = self.run_episode([replies[1]], stops=["limit"])
        self.assertEqual(row["workplace"]["state"], self.spec["task"]["initial"])

    def test_final_round_has_no_tools_and_rejects_tool_attempt(self):
        row, requests, _ = self.run_episode(
            [solution(self.spec)[0], solution(self.spec)[1]], max_rounds=2
        )
        self.assertEqual(row["stop"], "tool_cap")
        self.assertIsNone(requests[-1][1])
        self.assertIn("Tools are unavailable", requests[-1][0][0]["content"])
        self.assertEqual(row["workplace"]["state"], self.spec["task"]["initial"])

    def test_unknown_tool_never_escapes_to_native_execute(self):
        row, _, _ = self.run_episode(
            [xml("shell_command", command="must-not-run"), "DONE"]
        )
        self.assertEqual(row["workplace"]["verdict"]["failed_actions"], 1)
        self.assertEqual(row["reward"], 0)

    def test_duplicate_parameters_and_broken_calls_fail_before_effects(self):
        for reply in (
            "<tool_call><broken></tool_call>",
            "<tool_call>",
            xml("read_email", email_id="mail-1").replace(
                "</function>", "<parameter=email_id>mail-1</parameter></function>"
            ),
        ):
            row, _, _ = self.run_episode([reply])
            self.assertEqual(row["stop"], "invalid_tool_call")
            self.assertEqual(row["workplace"]["trace"], [])

    def test_batched_actions_over_budget_are_not_partially_applied(self):
        row, _, _ = self.run_episode([xml("list_calendar") * 17])
        self.assertEqual(row["stop"], "tool_cap")
        self.assertEqual(row["workplace"]["trace"], [])

    def test_each_attempt_gets_fresh_state(self):
        first, _, _ = self.run_episode(solution(self.spec))
        second, _, _ = self.run_episode(["DONE"])
        third, _, _ = self.run_episode(solution(self.spec))
        self.assertEqual(
            [first["reward"], second["reward"], third["reward"]], [1, 0, 1]
        )
        self.assertEqual(second["workplace"]["state"], self.spec["task"]["initial"])

    def test_backend_and_simulator_failures_never_become_zero_reward(self):
        with self.assertRaisesRegex(OSError, "backend offline"):
            self.run_episode(["DONE"], completion_error=OSError("backend offline"))
        with patch.object(
            W.WorkplaceEnv, "step", side_effect=RuntimeError("broken simulator")
        ):
            with self.assertRaisesRegex(RuntimeError, "broken simulator"):
                self.run_episode(solution(self.spec))

    def test_member_mutation_and_missing_authority_fail_before_sampling(self):
        spec = copy.deepcopy(self.spec)
        spec["task"]["expected"]["sent"].clear()
        with self.assertRaises(Q.reward_contract.InvalidReward):
            self.run_episode(["DONE"], spec=spec)
        with self.assertRaises(Q.reward_contract.InvalidReward):
            self.run_episode(["DONE"], stream=object())
        with self.assertRaises(Q.reward_contract.InvalidReward):
            Q.episode(
                self.M, None, self.family, self.spec, "bad", training_input=self.stream
            )

    def test_registered_pool_binding_overlap_role_and_tampering(self):
        original = json.loads(REGISTRY.read_text())
        variants = []
        for key, value in (
            ("role", "eval"),
            ("policy", "graded-v5"),
            ("tasks_sha256", "0" * 64),
            ("bindings", {}),
            ("train_seeds", [True]),
            ("excluded_seeds", original["train_seeds"]),
        ):
            row = copy.deepcopy(original)
            row[key] = value
            variants.append(row)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "registry.json"
            for row in variants:
                path.write_text(json.dumps(row))
                with self.assertRaises(Q.reward_contract.InvalidReward):
                    W.admission(path)
        with self.assertRaises(Q.reward_contract.InvalidReward):
            W.admission(None)

    def test_pool_returns_detached_members_and_never_excluded_seeds(self):
        excluded = set(self.metadata["excluded_seeds"])
        observed = []
        for _ in range(self.metadata["instances"] * 2):
            _, spec = self.stream.next()
            self.stream.validate_member(spec)
            observed.append(spec["seed"])
            spec["task"]["prompt"] = "tampered external copy"
        self.assertFalse(set(observed) & excluded)

    def test_prep_check_is_model_off_and_binds_workplace_policy(self):
        with (
            patch.object(
                sys,
                "argv",
                [
                    "grpo_q4",
                    "--run",
                    "unused",
                    "--task-source",
                    "workplace",
                    "--training-registry",
                    str(REGISTRY),
                    "--prep-check",
                ],
            ),
            patch("sys.stdout", new_callable=io.StringIO) as output,
            patch.object(Q, "gym", side_effect=AssertionError("runtime entered")),
        ):
            Q.main()
        metadata = json.loads(output.getvalue())
        self.assertEqual(metadata["policy"], W.POLICY)
        self.assertEqual(metadata["reward_values"], [0, 1])
        self.assertIn(str(ROOT / "ops/workplace_env.py"), metadata["source_sha256"])

    def test_workplace_model_gate_and_wrong_source_registry(self):
        with patch.object(
            sys, "argv", ["grpo_q4", "--run", "unused", "--task-source", "workplace"]
        ):
            with self.assertRaisesRegex(SystemExit, "Model execution is disabled"):
                Q.main()
        with self.assertRaises(Q.reward_contract.InvalidReward):
            W.admission(ROOT / "suite-training/v1/registry.json")
        with self.assertRaises(Q.reward_contract.InvalidReward):
            Q.training_runtime.admission(REGISTRY)

    def test_dynamic_collection_forwards_budget_and_actual_mixed_rewards(self):
        from bounded_sampling import SamplingConfig

        config = Q.dynamic_sampling.DynamicConfig(
            sampling=SamplingConfig(target_groups=1, group_size=2, max_attempts=2),
            max_requests=6,
        )
        # Use a fresh stream so both attempts use the same first registered task.
        stream, _ = W.admission(REGISTRY)
        with ExitStack() as stack:
            tok, _, _ = self.install_callbacks(stack, solution(self.spec) + ["DONE"])
            batch = Q.collect_dynamic_rollouts(
                self.M, tok, stream, config=config, run_name="fixture", step=1
            )
        group = batch.training_groups()[0]
        self.assertEqual([row["reward"] for row in group], [1, 0])
        self.assertEqual(batch.budget.requests, 5)
        self.assertEqual(len({row["attempt_id"] for row in group}), 2)
        items, dead = Q.training_runtime.group_advantages([group])
        self.assertEqual(dead, 0)
        self.assertEqual([advantage for _, advantage in items], [0.5] * 4 + [-0.5])

    def test_dynamic_invalid_transport_cannot_create_reward_variation(self):
        from bounded_sampling import SamplingConfig

        config = Q.dynamic_sampling.DynamicConfig(
            sampling=SamplingConfig(target_groups=1, group_size=2, max_attempts=2),
            max_requests=6,
        )
        stream, _ = W.admission(REGISTRY)
        with ExitStack() as stack:
            tok, _, _ = self.install_callbacks(
                stack,
                ["DONE"],
                completion_error=Q.dynamic_sampling.InvalidEpisode("transport"),
            )
            batch = Q.collect_dynamic_rollouts(
                self.M, tok, stream, config=config, run_name="invalid", step=1
            )
        self.assertEqual(len(batch.rejected), 2)
        self.assertTrue(all(row.reward is None for row in batch.rejected))
        with patch.object(Q, "train_step") as train:
            with self.assertRaises(RuntimeError):
                Q.train_dynamic_batch(Mock(), Mock(), batch)
        train.assert_not_called()

    def test_actual_main_reaches_optimizer_input_with_both_collection_paths(self):
        for dynamic in (False, True):
            with (
                self.subTest(dynamic=dynamic),
                tempfile.TemporaryDirectory() as directory,
                ExitStack() as stack,
            ):
                model, optim = Mock(), Mock()
                model.parameters.return_value = [SimpleNamespace(requires_grad=True)]
                tok, _, _ = self.install_callbacks(
                    stack, solution(self.spec) + ["DONE"]
                )
                fake_torch = SimpleNamespace(
                    cuda=SimpleNamespace(empty_cache=Mock()),
                    optim=SimpleNamespace(AdamW=lambda *a, **kw: optim),
                )
                fake_transformers = SimpleNamespace(
                    AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: tok)
                )
                original_import = builtins.__import__

                def imports(name, *args, **kwargs):
                    if name == "torch":
                        return fake_torch
                    if name == "transformers":
                        return fake_transformers
                    return original_import(name, *args, **kwargs)

                argv = [
                    "grpo_q4",
                    "--run",
                    "fixture",
                    "--allow-model-run",
                    "--steps",
                    "1",
                    "--task-batch",
                    "1",
                    "--group",
                    "2",
                    "--task-source",
                    "workplace",
                    "--training-registry",
                    str(REGISTRY),
                ]
                if dynamic:
                    argv += [
                        "--dynamic-sampling",
                        "--sampling-max-attempts",
                        "2",
                        "--sampling-max-requests",
                        "6",
                    ]
                stack.enter_context(patch.object(sys, "argv", argv))
                stack.enter_context(patch.object(Q, "ROOT", Path(directory)))
                stack.enter_context(patch("builtins.__import__", side_effect=imports))
                stack.enter_context(patch.object(Q, "gym", return_value=self.M))
                stack.enter_context(
                    patch.object(Q.G, "load_policy", return_value=model)
                )
                stack.enter_context(
                    patch.object(Q, "start_server", return_value=(Mock(), 0))
                )
                stack.enter_context(patch.object(Q, "stop_server"))
                card = Mock()
                card.peak_since.return_value = 0
                stack.enter_context(patch.object(Q, "CardVram", return_value=card))
                captured = []

                def train(model, optimizer, groups):
                    selected = Q.actor_training.select_batch(
                        groups, max_train_tokens=100
                    )
                    captured.extend(episode.reward for episode in selected.episodes)
                    return {
                        "stepped": False,
                        "trained_tokens": 5,
                        "dead_groups": 0,
                        "groups": 1,
                    }

                stack.enter_context(patch.object(Q, "train_step", side_effect=train))
                stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
                Q.main()
                self.assertEqual(captured, [1, 0])
                saved = json.loads(
                    (Path(directory) / "runs/grpo-q4/fixture/config.json").read_text()
                )
                self.assertEqual(saved["reward_contract"], W.POLICY)
                self.assertEqual(saved["families"], W.FAMILY)
                self.assertEqual(saved["prompt"], W.prompt_metadata())


if __name__ == "__main__":
    unittest.main()

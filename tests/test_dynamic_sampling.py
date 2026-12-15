"""Bounded trainer integration with scripted episodes and HTTP responses only."""

import builtins
import copy
import io
import itertools
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ops"))

import dynamic_sampling as D  # noqa: E402
import test_pipeline_contract as fixture  # noqa: E402
from bounded_sampling import SamplingConfig  # noqa: E402

Q = fixture.Q
REGISTRY = ROOT / "suite-training/v1/registry.json"


def config(*, target=1, size=2, attempts=8, requests=16, retries=0):
    return D.DynamicConfig(
        sampling=SamplingConfig(
            target_groups=target, group_size=size, max_attempts=attempts
        ),
        max_requests=requests,
        max_retries=retries,
    )


def episode(reward, *, length=1):
    return dict(
        reward=reward,
        root_id="fixture",
        family="contract_v1",
        stop="answer",
        seqs=[
            dict(
                prompt_ids=[9],
                gen_ids=list(range(length)),
                lp_q4=[-0.25] * length,
                sampling_policy=Q.training_runtime.sampling_metadata(),
                tps=1,
            )
        ],
    )


def response(*, error=None, ids=(7,), prob_ids=None):
    data = (
        {"error": error}
        if error
        else dict(
            tokens=list(ids),
            completion_probabilities=[
                dict(id=i, logprob=-0.25)
                for i in (ids if prob_ids is None else prob_ids)
            ],
            stop_type="eos",
        )
    )
    return SimpleNamespace(json=lambda: data, raise_for_status=lambda: None)


class AdapterTests(unittest.TestCase):
    def batch(self, rows, *, cfg=None, max_tokens=10):
        generated = []
        tasks = iter(range(len(rows)))

        def run(task, tag, budget):
            budget.take(0)
            item = rows[task][int(tag.rsplit("-a", 1)[1])]
            if isinstance(item, Exception):
                raise item
            generated.append(item)
            return item

        result = D.collect_training_batch(
            lambda: next(tasks),
            run,
            config=cfg or config(),
            tag="test-s1",
            max_train_tokens=max_tokens,
        )
        return result, generated

    def test_original_record_tokens_and_logprobs_survive_refill(self):
        rows = [[episode(1), episode(1)], [episode(0), episode(0.9)]]
        before = copy.deepcopy(rows)
        batch, _ = self.batch(rows)
        (selected,) = batch.training_groups()
        self.assertIs(selected[0], rows[1][0])
        self.assertIs(selected[1]["seqs"][0], rows[1][1]["seqs"][0])
        self.assertIs(
            selected[1]["seqs"][0]["gen_ids"], rows[1][1]["seqs"][0]["gen_ids"]
        )
        self.assertIs(selected[1]["seqs"][0]["lp_q4"], rows[1][1]["seqs"][0]["lp_q4"])
        self.assertEqual(rows, before)
        self.assertEqual(batch.receipt()["episode_attempts"], 4)
        self.assertEqual(batch.receipt()["completion_requests"], 4)
        self.assertEqual(len(batch.episodes), 4)

    def test_invalid_attempts_count_but_never_create_variation(self):
        batch, _ = self.batch(
            [[episode(1), D.InvalidEpisode("timeout")]], cfg=config(attempts=2)
        )
        self.assertEqual(batch.selection.insufficient_groups, 1)
        self.assertEqual(batch.budget.requests, 2)
        self.assertEqual(batch.rejected[0].reward, None)
        with patch.object(Q, "train_step") as train, self.assertRaises(RuntimeError):
            Q.train_dynamic_batch(Mock(), Mock(), batch)
        train.assert_not_called()

    def test_length_filter_cannot_remove_reward_variation_after_selection(self):
        batch, _ = self.batch(
            [[episode(0), episode(1, length=20)], [episode(0), episode(1)]]
        )
        self.assertEqual(batch.selection.insufficient_groups, 1)
        self.assertEqual(len(batch.episodes), 4)
        self.assertEqual(
            batch.rejected[0].invalid_reason, "sequence exceeds max_train_tokens"
        )
        self.assertEqual(len(batch.training_groups()), 1)

    def test_no_sequences_and_zero_tokens_excluded(self):
        empty = episode(1)
        empty["seqs"] = []
        batch, _ = self.batch([[empty, episode(0, length=0)]], cfg=config(attempts=2))
        self.assertEqual(batch.selection.insufficient_groups, 1)
        self.assertEqual(len(batch.rejected), 2)

    def test_sampling_policy_mismatch_aborts_instead_of_becoming_zero(self):
        bad = episode(1)
        bad["seqs"][0]["sampling_policy"] = {}
        with self.assertRaises(Q.reward_contract.InvalidReward):
            self.batch([[bad, episode(0)]])

    def test_request_cap_exhaustion_mid_episode_prevents_update(self):
        calls = []

        def run(task, tag, budget):
            for _ in range(2):
                budget.take(0)
                calls.append(tag)
            return episode(task % 2)

        batch = D.collect_training_batch(
            iter(itertools.count()).__next__,
            run,
            config=config(requests=3),
            tag="test",
            max_train_tokens=10,
        )
        self.assertEqual(len(calls), 3)
        self.assertEqual(batch.episode_attempts, 2)
        self.assertEqual(batch.receipt()["status"], "request_budget_exhausted")
        with patch.object(Q, "train_step") as train, self.assertRaises(RuntimeError):
            Q.train_dynamic_batch(Mock(), Mock(), batch)
        train.assert_not_called()

    def test_exact_request_cap_can_complete(self):
        batch, _ = self.batch([[episode(0), episode(1)]], cfg=config(requests=2))
        self.assertEqual(batch.receipt()["status"], "complete")
        self.assertEqual(batch.budget.requests, 2)

    def test_no_extra_episode_after_request_cap(self):
        batch, _ = self.batch(
            [[episode(1), episode(1)], [episode(0), episode(1)]], cfg=config(requests=2)
        )
        self.assertEqual(batch.episode_attempts, 2)
        self.assertTrue(batch.request_exhausted)

    def test_unexpected_failure_is_not_swallowed(self):
        with self.assertRaisesRegex(ValueError, "programming bug"):
            self.batch([[ValueError("programming bug"), episode(1)]])

    def test_optimizer_receives_only_selected_groups(self):
        rows = [[episode(0), episode(0)], [episode(0), episode(1)]]
        batch, _ = self.batch(rows)
        model, optim = Mock(), Mock()
        with patch.object(Q, "train_step", return_value={"stepped": True}) as train:
            self.assertEqual(
                Q.train_dynamic_batch(model, optim, batch), {"stepped": True}
            )
        train.assert_called_once_with(model, optim, [rows[1]])


class TransportTests(unittest.TestCase):
    def test_parse_retry_is_charged_and_preserves_successful_tokens(self):
        budget = D.RequestBudget(config(retries=1))
        with (
            patch.object(Q, "NEED_LP", [True]),
            patch.object(
                Q.requests,
                "post",
                side_effect=[
                    response(error="Failed to parse input"),
                    response(ids=(7, 8)),
                ],
            ) as post,
        ):
            result = Q.complete([9], 2, request_budget=budget)
        self.assertEqual((budget.requests, budget.retries, post.call_count), (2, 1, 2))
        self.assertEqual(result["gen_ids"], [7, 8])
        self.assertEqual(result["lp_q4"], [-0.25, -0.25])

    def test_alignment_retry_is_charged(self):
        budget = D.RequestBudget(config(retries=1))
        with (
            patch.object(Q, "NEED_LP", [True]),
            patch.object(
                Q.requests,
                "post",
                side_effect=[response(ids=(7,), prob_ids=(8,)), response()],
            ) as post,
        ):
            Q.complete([9], 1, request_budget=budget)
        self.assertEqual((budget.requests, budget.retries, post.call_count), (2, 1, 2))

    def test_retry_cannot_exceed_global_request_limit(self):
        budget = D.RequestBudget(config(requests=1, retries=5))
        with (
            patch.object(Q, "NEED_LP", [True]),
            patch.object(
                Q.requests, "post", return_value=response(error="Failed to parse input")
            ) as post,
            self.assertRaises(D.RequestBudgetExhausted),
        ):
            Q.complete([9], 1, request_budget=budget)
        self.assertEqual((budget.requests, budget.retries, post.call_count), (1, 0, 1))

    def test_per_turn_retry_limit_invalidates_episode(self):
        budget = D.RequestBudget(config(retries=1))
        with (
            patch.object(Q, "NEED_LP", [True]),
            patch.object(
                Q.requests, "post", return_value=response(error="Failed to parse input")
            ) as post,
            self.assertRaises(D.InvalidEpisode),
        ):
            Q.complete([9], 1, request_budget=budget)
        self.assertEqual(post.call_count, 2)

    def test_network_error_consumes_request_without_reward(self):
        budget = D.RequestBudget(config())
        with (
            patch.object(Q, "NEED_LP", [True]),
            patch.object(Q.requests, "post", side_effect=Q.requests.Timeout()) as post,
            self.assertRaises(D.InvalidEpisode),
        ):
            Q.complete([9], 1, request_budget=budget)
        self.assertEqual(post.call_count, 1)
        self.assertEqual(budget.requests, 1)

    def test_default_transport_still_uses_existing_retry_path(self):
        with (
            patch.object(Q, "NEED_LP", [True]),
            patch.object(Q, "PARSE_RETRIES", [0]),
            patch.object(
                Q.requests,
                "post",
                side_effect=[response(error="Failed to parse input"), response()],
            ),
        ):
            self.assertEqual(Q.complete([9], 1)["gen_ids"], [7])
            self.assertEqual(Q.PARSE_RETRIES[0], 1)


class WiringTests(unittest.TestCase):
    def test_actual_episode_forwards_request_budget_to_transport(self):
        f = fixture.PipelineContractTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        budget = D.RequestBudget(config())
        tokenizer = SimpleNamespace(
            decode=lambda ids, **kwargs: "</think>ANSWER: docs/agenda.md"
        )
        with (
            patch.object(Q, "MAX_ROUNDS", 1),
            patch.object(Q, "NEED_LP", [True]),
            patch.object(Q, "render", return_value=[100]),
            patch.object(Q.requests, "post", return_value=response(ids=(7, 8))) as post,
        ):
            result = Q.episode(
                f.M,
                tokenizer,
                Q.contract_tasks.FAMILY,
                f.spec,
                "budget-transport",
                request_budget=budget,
            )
        self.assertEqual(budget.requests, 1)
        post.assert_called_once()
        self.assertEqual(result["seqs"][0]["gen_ids"], [7, 8])
        self.assertEqual(result["seqs"][0]["lp_q4"], [-0.25, -0.25])

    def test_nonadmitted_stream_is_rejected_before_episode(self):
        with (
            patch.object(Q, "episode") as run,
            self.assertRaises(Q.reward_contract.InvalidReward),
        ):
            Q.collect_dynamic_rollouts(
                {}, None, Mock(), config=config(), run_name="test", step=1
            )
        run.assert_not_called()

    def test_admitted_stream_and_unique_step_tags_forward_budget(self):
        stream, _ = Q.training_runtime.admission(REGISTRY)
        for step in (1, 2):
            with patch.object(
                Q, "episode", side_effect=[episode(0), episode(1)]
            ) as run:
                batch = Q.collect_dynamic_rollouts(
                    {}, None, stream, config=config(), run_name="run", step=step
                )
            self.assertEqual(batch.receipt()["status"], "complete")
            self.assertEqual(run.call_args_list[0].args[4], f"run-s{step}-g0-a0")
            self.assertIs(run.call_args.kwargs["training_input"], stream)
            self.assertIs(run.call_args.kwargs["request_budget"], batch.budget)

    def test_cli_opt_in_validation_and_offline_prep(self):
        args = [
            "grpo_q4",
            "--run",
            "unused",
            "--prep-check",
            "--training-registry",
            str(REGISTRY),
            "--dynamic-sampling",
            "--sampling-max-attempts",
            "16",
            "--sampling-max-requests",
            "128",
        ]
        with (
            patch.object(sys, "argv", args),
            patch("sys.stdout", new_callable=io.StringIO) as output,
            patch.object(Q, "gym", side_effect=AssertionError("runtime entered")),
        ):
            Q.main()
        metadata = json.loads(output.getvalue())
        self.assertEqual(metadata["dynamic_sampling"]["max_requests"], 128)
        self.assertIn(str(ROOT / "ops/dynamic_sampling.py"), metadata["source_sha256"])
        for extra in (["--parallel", "2"], ["--extend", "1"]):
            with patch.object(sys, "argv", args + extra), self.assertRaises(ValueError):
                Q.main()

    def test_no_model_permission_is_preserved(self):
        with (
            patch.object(
                sys,
                "argv",
                [
                    "grpo_q4",
                    "--run",
                    "unused",
                    "--dynamic-sampling",
                    "--sampling-max-attempts",
                    "16",
                    "--sampling-max-requests",
                    "128",
                ],
            ),
            patch.object(Q, "gym", side_effect=AssertionError("runtime entered")),
            self.assertRaisesRegex(SystemExit, "Model execution is disabled"),
        ):
            Q.main()

    def test_invalid_option_combinations_fail_loudly(self):
        opts = dict(
            enabled=True,
            target_groups=1,
            group_size=2,
            max_attempts=4,
            max_requests=8,
            max_retries=0,
            extend=0,
            parallel=1,
        )
        for change in (
            {"enabled": False},
            {"max_attempts": None},
            {"max_requests": None},
            {"max_requests": 0},
            {"max_retries": -1},
            {"parallel": 2},
            {"extend": 1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                D.config_from_options(**{**opts, **change})
        self.assertIsNone(
            D.config_from_options(
                **{**opts, "enabled": False, "max_attempts": None, "max_requests": None}
            )
        )

    def test_actual_main_dispatch_and_incomplete_batch_guard(self):
        for rewards in ([0, 1], [1, 1]):
            with (
                self.subTest(rewards=rewards),
                tempfile.TemporaryDirectory() as directory,
                ExitStack() as stack,
            ):
                model, optim = Mock(), Mock()
                model.parameters.return_value = [SimpleNamespace(requires_grad=True)]
                fake_torch = SimpleNamespace(
                    cuda=SimpleNamespace(empty_cache=Mock()),
                    optim=SimpleNamespace(AdamW=Mock(return_value=optim)),
                )
                tokenizer = SimpleNamespace(
                    convert_tokens_to_ids=lambda text: Q.training_runtime.CLOSE_THINK_ID
                )
                fake_transformers = SimpleNamespace(
                    AutoTokenizer=SimpleNamespace(
                        from_pretrained=lambda name: tokenizer
                    )
                )
                original_import = builtins.__import__

                def imports(name, *args, **kwargs):
                    if name == "torch":
                        return fake_torch
                    if name == "transformers":
                        return fake_transformers
                    return original_import(name, *args, **kwargs)

                stream, metadata = Q.training_runtime.admission(REGISTRY)
                stack.enter_context(
                    patch.object(
                        sys,
                        "argv",
                        [
                            "grpo_q4",
                            "--run",
                            "test",
                            "--allow-model-run",
                            "--training-registry",
                            str(REGISTRY),
                            "--steps",
                            "1",
                            "--task-batch",
                            "1",
                            "--group",
                            "2",
                            "--dynamic-sampling",
                            "--sampling-max-attempts",
                            "2",
                            "--sampling-max-requests",
                            "4",
                        ],
                    )
                )
                stack.enter_context(patch.object(Q, "ROOT", Path(directory)))
                stack.enter_context(
                    patch.object(
                        Q.training_runtime, "admission", return_value=(stream, metadata)
                    )
                )
                stack.enter_context(patch("builtins.__import__", side_effect=imports))
                native = SimpleNamespace(
                    native_tools=lambda: [], system_prompt="unused"
                )
                stack.enter_context(
                    patch.object(Q, "gym", return_value={"native": native})
                )
                stack.enter_context(
                    patch.object(Q.G, "load_policy", return_value=model)
                )
                stack.enter_context(
                    patch.object(Q, "start_server", return_value=(Mock(), 0))
                )
                stopped = stack.enter_context(patch.object(Q, "stop_server"))
                card = Mock()
                card.peak_since.return_value = 0
                stack.enter_context(patch.object(Q, "CardVram", return_value=card))
                records = [episode(r) for r in rewards]
                items = iter(records)

                def run(*args, **kwargs):
                    kwargs["request_budget"].take(0)
                    return next(items)

                stack.enter_context(patch.object(Q, "episode", side_effect=run))
                trained = stack.enter_context(
                    patch.object(
                        Q,
                        "train_step",
                        return_value={
                            "stepped": False,
                            "trained_tokens": 2,
                            "dead_groups": 0,
                            "groups": 1,
                        },
                    )
                )
                stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
                if rewards == [0, 1]:
                    Q.main()
                    trained.assert_called_once_with(model, optim, [records])
                else:
                    with self.assertRaisesRegex(RuntimeError, "budget_exhausted"):
                        Q.main()
                    trained.assert_not_called()
                    self.assertEqual(
                        model.to.call_args_list, [unittest.mock.call("cpu")]
                    )
                    self.assertEqual(optim.mock_calls, [])
                stopped.assert_called_once()
                card.stop.assert_called_once()
                receipt = json.loads(
                    (Path(directory) / "runs/grpo-q4/test/sampling.jsonl").read_text()
                )
                self.assertEqual(receipt["completion_requests"], 2)
                self.assertEqual(
                    len(
                        (Path(directory) / "runs/grpo-q4/test/sampled-episodes.jsonl")
                        .read_text()
                        .splitlines()
                    ),
                    2,
                )


if __name__ == "__main__":
    unittest.main()

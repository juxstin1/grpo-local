"""Actor configuration and routing, with the existing model-off tripwires."""

import argparse
import builtins
import copy
import io
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import test_pipeline_contract as fixture

Q = fixture.Q
A = Q.actor_training
ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "suite-training/v1/registry.json"


def options(objective="grpo", reduction="token"):
    return [
        "--actor-objective",
        objective,
        "--actor-reduction",
        reduction,
        "--actor-clip-lower",
        "0.2",
        "--actor-clip-upper",
        "0.3",
        "--actor-correction",
        "tis",
        "--actor-correction-cap",
        "2",
    ]


def parse(extra):
    parser = argparse.ArgumentParser()
    A.add_arguments(parser)
    return A.config_from_args(parser.parse_args(extra))


def episode(reward, length=2):
    return dict(
        reward=reward,
        family="contract_v1",
        root_id="fixture",
        stop="answer",
        reason="fixture",
        rounds=1,
        seqs=[
            dict(
                prompt_ids=[1],
                gen_ids=[2] * length,
                lp_q4=[-1.0] * length,
                sampling_policy=Q.training_runtime.sampling_metadata(),
                tps=1,
            )
        ],
    )


class ActorConfigTests(unittest.TestCase):
    def test_default_and_explicit_legacy_use_original_path(self):
        self.assertIsNone(parse([]))
        self.assertIsNone(parse(["--actor-objective", "legacy_q4"]))

    def test_explicit_settings_validate_without_torch(self):
        for name, reduction in [
            ("grpo", "token"),
            ("grpo", "sequence"),
            ("dapo", "token"),
            ("gspo", "sequence"),
            ("cispo", "token"),
        ]:
            config = parse(options(name, reduction))
            self.assertEqual(config.objective, name)
            self.assertEqual(config.clip_upper, 0.3)
        for extra in [
            options("gspo"),
            options("dapo", "sequence"),
            ["--actor-objective", "grpo"],
            ["--actor-clip-upper", ".2"],
            options() + ["--actor-correction-cap", "nan"],
            options() + ["--actor-correction", "none"],
            options() + ["--actor-clip-lower", "1"],
            options() + ["--actor-advantage-epsilon", "0"],
        ]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                parse(extra)

    def test_prep_check_records_configuration_and_source_bindings(self):
        for name in ("grpo", "dapo", "gspo", "cispo"):
            argv = [
                "grpo_q4",
                "--run",
                "unused",
                "--prep-check",
                "--training-registry",
                str(REGISTRY),
            ]
            argv += options(name, "sequence" if name == "gspo" else "token")
            with (
                patch.object(sys, "argv", argv),
                patch("sys.stdout", new_callable=io.StringIO) as output,
                patch.object(Q, "gym", side_effect=AssertionError("runtime entered")),
            ):
                Q.main()
            receipt = json.loads(output.getvalue())
            self.assertEqual(receipt["actor"]["objective"], name)
            self.assertEqual(receipt["actor"]["optimizer_updates_per_batch"], 1)
            for source in (
                "actor_training.py",
                "portable_objectives.py",
                "portable_advantages.py",
            ):
                self.assertIn(str(ROOT / "ops" / source), receipt["source_sha256"])

    def test_new_options_do_not_bypass_model_gate(self):
        with (
            patch.object(sys, "argv", ["grpo_q4", "--run", "unused"] + options()),
            patch.object(Q, "gym", side_effect=AssertionError("runtime entered")),
            self.assertRaisesRegex(SystemExit, "Model execution is disabled"),
        ):
            Q.main()

    def test_invalid_options_fail_before_admission(self):
        with (
            patch.object(
                sys,
                "argv",
                ["grpo_q4", "--run", "unused", "--prep-check"] + options("gspo"),
            ),
            patch.object(Q.training_runtime, "admission") as admit,
            self.assertRaises(ValueError),
        ):
            Q.main()
        admit.assert_not_called()

    def test_selection_keeps_ids_and_excludes_whole_long_episodes_before_stats(self):
        bad = episode(1)
        bad["seqs"].append(episode(1, length=20)["seqs"][0])
        groups = [[episode(0), bad], [episode(0), episode(0.9)]]
        before = copy.deepcopy(groups)
        result = A.select_batch(groups, max_train_tokens=5)
        self.assertEqual(result.dead_groups, 1)
        self.assertEqual(result.skipped_long, 2)
        self.assertEqual([e.reward for e in result.episodes], [0, 0.9])
        self.assertEqual(result.episodes[0].rounds[0].gen_ids, (2, 2))
        self.assertEqual(groups, before)

    def test_invalid_records_are_errors_not_rewards(self):
        for change in (
            {"gen_ids": []},
            {"prompt_ids": []},
            {"gen_ids": [True]},
            {"lp_q4": [float("nan"), -1]},
            {"sampling_policy": {}},
        ):
            row = episode(1)
            row["seqs"][0].update(change)
            with (
                self.subTest(change=change),
                self.assertRaises((ValueError, Q.reward_contract.InvalidReward)),
            ):
                A.select_batch([[episode(0), row]], max_train_tokens=5)

    def test_incomplete_dynamic_batch_never_reaches_actor(self):
        batch = Mock()
        batch.training_groups.side_effect = RuntimeError("incomplete")
        with (
            patch.object(A, "train_step") as update,
            self.assertRaisesRegex(RuntimeError, "incomplete"),
        ):
            Q.train_dynamic_batch(Mock(), Mock(), batch, actor_config=parse(options()))
        update.assert_not_called()

    def test_dispatch_uses_adapter_and_existing_guard(self):
        config = parse(options())
        with patch.object(A, "train_step", return_value={"stepped": False}) as update:
            model, optim = Mock(), Mock()
            self.assertEqual(
                Q.train_step(model, optim, [], actor_config=config), {"stepped": False}
            )
        update.assert_called_once_with(
            model,
            optim,
            [],
            config=config,
            max_train_tokens=Q.MAX_TRAIN_TOKENS,
            stop_outside=Q.STOP_OUTSIDE,
            ratio_statistics=Q.ratio_stats,
        )

    def test_actual_main_forwards_actor_to_both_collection_paths(self):
        for dynamic in (False, True):
            with (
                self.subTest(dynamic=dynamic),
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
                    convert_tokens_to_ids=lambda _: Q.training_runtime.CLOSE_THINK_ID
                )
                fake_transformers = SimpleNamespace(
                    AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: tokenizer)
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
                    "--training-registry",
                    str(REGISTRY),
                ] + options()
                if dynamic:
                    argv += [
                        "--dynamic-sampling",
                        "--sampling-max-attempts",
                        "2",
                        "--sampling-max-requests",
                        "4",
                    ]
                stream, admission = Q.training_runtime.admission(REGISTRY)
                stack.enter_context(patch.object(sys, "argv", argv))
                stack.enter_context(patch.object(Q, "ROOT", Path(directory)))
                stack.enter_context(
                    patch.object(
                        Q.training_runtime,
                        "admission",
                        return_value=(stream, admission),
                    )
                )
                stack.enter_context(patch("builtins.__import__", side_effect=imports))
                stack.enter_context(
                    patch.object(
                        Q,
                        "gym",
                        return_value={
                            "native": SimpleNamespace(
                                native_tools=lambda: [], system_prompt="unused"
                            )
                        },
                    )
                )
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
                rows = [episode(0), episode(1)]
                iterator = iter(rows)

                def run(*args, **kwargs):
                    if dynamic:
                        kwargs["request_budget"].take(0)
                    return next(iterator)

                stack.enter_context(patch.object(Q, "episode", side_effect=run))
                update = stack.enter_context(
                    patch.object(
                        A,
                        "train_step",
                        return_value=dict(
                            stepped=False, trained_tokens=4, dead_groups=0, groups=1
                        ),
                    )
                )
                stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
                Q.main()
                update.assert_called_once()
                self.assertEqual(update.call_args.args[2], [rows])
                self.assertEqual(update.call_args.kwargs["config"], parse(options()))
                saved = json.loads(
                    (Path(directory) / "runs/grpo-q4/fixture/config.json").read_text()
                )
                self.assertEqual(saved["actor"]["objective"], "grpo")

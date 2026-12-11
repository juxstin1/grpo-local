"""CPU tensor fixtures exercise the actual adapter; no language model loads."""

import ast
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ops"))
import actor_training as A  # noqa: E402
import grpo_q4 as Q  # noqa: E402
from portable_advantages import AdvantageSpec, group_advantages  # noqa: E402
from portable_objectives import LossSpec, policy_loss  # noqa: E402


def config(
    objective="grpo",
    reduction="token",
    correction="tis",
    baseline="mean",
    normalize=False,
):
    return A.ActorConfig(
        objective=objective,
        reduction=reduction,
        clip_lower=0.2,
        clip_upper=0.3,
        correction=correction,
        correction_cap=2.0 if correction == "tis" else None,
        baseline=baseline,
        normalize_advantages=normalize,
        advantage_epsilon=1e-6,
    )


class LogitFixture(torch.nn.Module):
    """Small invented logit table, used only to differentiate sampled tokens."""

    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(
            torch.arange(25, dtype=torch.float32).reshape(5, 5) / 40
        )
        self.dropout = torch.nn.Dropout(0.4)
        self.calls = []
        self.change_on_replay = False

    def forward(self, *, input_ids, logits_to_keep):
        self.calls.append(
            (torch.is_grad_enabled(), input_ids.detach().tolist(), logits_to_keep)
        )
        logits = self.dropout(self.table[input_ids[:, -logits_to_keep:]])
        if self.change_on_replay and torch.is_grad_enabled():
            logits = logits + torch.arange(5, dtype=logits.dtype)
        return SimpleNamespace(logits=logits)


class RecordingOptimizer:
    def __init__(self, actor):
        self.actor = actor
        self.steps = 0
        self.gradients = None

    def zero_grad(self, *, set_to_none):
        self.actor.table.grad = None

    def step(self):
        self.steps += 1
        self.gradients = self.actor.table.grad.clone()
        with torch.no_grad():
            self.actor.table -= 0.01 * self.gradients


def sequence(prompt, generated):
    return dict(
        prompt_ids=prompt,
        gen_ids=generated,
        lp_q4=[-1.6] * len(generated),
        sampling_policy=Q.training_runtime.sampling_metadata(),
    )


def groups():
    return [
        [
            dict(reward=0.0, seqs=[sequence([1, 3], [2, 4]), sequence([4, 0, 1], [1])]),
            dict(reward=0.9, seqs=[sequence([0], [3, 2])]),
            dict(reward=1.0, seqs=[sequence([3], [1]), sequence([1, 2, 0], [4, 3, 0])]),
        ],
        [dict(reward=1.0, seqs=[sequence([2], [1])])],
    ]


def reference(actor, rows, cfg):
    selected = A.select_batch(rows, max_train_tokens=20)
    values = [e.reward for e in selected.episodes]
    adv = group_advantages(
        torch.tensor(values, dtype=torch.float64),
        torch.tensor([e.group_id for e in selected.episodes]),
        torch.ones(len(values), dtype=torch.bool),
        spec=AdvantageSpec(
            baseline=cfg.baseline,
            normalize=cfg.normalize_advantages,
            epsilon=cfg.advantage_epsilon,
        ),
    )
    # Reference holds all round graphs together and differentiates the padded batch once.
    with A.deterministic_training(actor):
        current = [
            torch.cat([A.sampled_logprobs(actor, r, device="cpu")[0] for r in e.rounds])
            for e in selected.episodes
        ]
    width = max(len(lp) for lp in current)
    mask = torch.tensor([[i < len(lp) for i in range(width)] for lp in current])
    lp = torch.stack(
        [torch.nn.functional.pad(row, (0, width - len(row))) for row in current]
    )
    gen = torch.tensor(
        [
            [v for r in e.rounds for v in r.generation_logprobs]
            + [0.0] * (width - len(row))
            for e, row in zip(selected.episodes, current)
        ]
    )
    result = policy_loss(
        lp,
        previous_logprobs=lp.detach().clone(),
        generation_logprobs=gen if cfg.correction == "tis" else None,
        advantages=adv.float(),
        token_mask=mask,
        sample_mask=torch.ones(len(values), dtype=torch.bool),
        spec=LossSpec(
            objective=cfg.objective,
            reduction=cfg.reduction,
            clip_lower=cfg.clip_lower,
            clip_upper=cfg.clip_upper,
            correction=cfg.correction,
            correction_cap=cfg.correction_cap,
        ),
    )
    result.loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        actor.parameters(), 1.0, error_if_nonfinite=True
    )
    return float(result.loss.detach()), actor.table.grad.clone(), float(norm)


class ActorNumericalTests(unittest.TestCase):
    def update(self, actor, optimizer, rows, cfg, stop=Q.STOP_OUTSIDE):
        return A.train_step(
            actor,
            optimizer,
            rows,
            config=cfg,
            max_train_tokens=20,
            stop_outside=stop,
            ratio_statistics=Q.ratio_stats,
        )

    def test_streamed_loss_gradients_and_update_match_whole_episode_reference(self):
        for name, reduction in [
            ("grpo", "token"),
            ("grpo", "sequence"),
            ("dapo", "token"),
            ("gspo", "sequence"),
            ("cispo", "token"),
        ]:
            for correction in ("tis", "none"):
                with self.subTest(
                    objective=name, reduction=reduction, correction=correction
                ):
                    cfg, rows = config(name, reduction, correction), groups()
                    actor, other = LogitFixture(), LogitFixture()
                    loss, grads, norm = reference(other, rows, cfg)
                    initial = actor.table.detach().clone()
                    optim = RecordingOptimizer(actor)
                    result = self.update(actor, optim, rows, cfg)
                    self.assertTrue(result["stepped"])
                    self.assertEqual(optim.steps, 1)
                    self.assertAlmostEqual(result["loss"], loss, places=6)
                    self.assertAlmostEqual(result["grad_norm"], norm, places=6)
                    torch.testing.assert_close(
                        optim.gradients, grads, atol=2e-7, rtol=2e-6
                    )
                    torch.testing.assert_close(actor.table, initial - 0.01 * grads)
                    self.assertIsNone(actor.table.grad)

    def test_baselines_apply_once_per_episode_not_per_round(self):
        for baseline in ("mean", "leave_one_out"):
            for normalize in (False, True):
                cfg = config(baseline=baseline, normalize=normalize)
                expected_loss, grads, _ = reference(LogitFixture(), groups(), cfg)
                actor = LogitFixture()
                optim = RecordingOptimizer(actor)
                result = self.update(actor, optim, groups(), cfg)
                self.assertAlmostEqual(result["loss"], expected_loss, places=6)
                torch.testing.assert_close(optim.gradients, grads, atol=2e-7, rtol=2e-6)

    def test_all_snapshots_precede_gradients_exact_ids_are_used_and_inputs_unchanged(
        self,
    ):
        rows = groups()
        before = copy.deepcopy(rows)
        actor = LogitFixture()
        actor.eval()
        result = self.update(actor, RecordingOptimizer(actor), rows, config())
        self.assertEqual([grad for grad, _, _ in actor.calls], [False] * 5 + [True] * 5)
        self.assertEqual(actor.calls[0][1], [[1, 3, 2, 4]])
        self.assertEqual(actor.calls[0][2], 3)
        self.assertEqual(result["snapshot_tokens"], 9)
        self.assertEqual(result["trained_episodes"], 3)
        self.assertFalse(actor.training)
        self.assertFalse(actor.dropout.training)
        self.assertEqual(rows, before)

    def test_snapshot_drift_aborts_without_update_and_clears_gradients(self):
        actor = LogitFixture()
        actor.change_on_replay = True
        optim = RecordingOptimizer(actor)
        initial = actor.table.detach().clone()
        with self.assertRaisesRegex(ValueError, "snapshot replay changed"):
            self.update(actor, optim, groups(), config("gspo", "sequence"))
        self.assertEqual(optim.steps, 0)
        self.assertIsNone(actor.table.grad)
        torch.testing.assert_close(actor.table, initial)
        self.assertTrue(actor.dropout.training)

    def test_mismatch_guard_stops_before_backward_or_update(self):
        rows = groups()
        for group in rows:
            for episode in group:
                for seq in episode["seqs"]:
                    seq["lp_q4"] = [-10.0] * len(seq["gen_ids"])
        actor = LogitFixture()
        optim = RecordingOptimizer(actor)
        result = self.update(actor, optim, rows, config())
        self.assertFalse(result["stepped"])
        self.assertIn("guard", result)
        self.assertEqual(optim.steps, 0)
        self.assertTrue(all(not enabled for enabled, _, _ in actor.calls))
        self.assertIsNone(actor.table.grad)

    def test_late_replay_failure_clears_already_accumulated_gradients(self):
        actor = LogitFixture()
        optim = RecordingOptimizer(actor)
        original = A.sampled_logprobs
        replay_calls = 0
        saw_gradient = []

        def drifting(*args, **kwargs):
            nonlocal replay_calls
            lp, logp = original(*args, **kwargs)
            if torch.is_grad_enabled():
                replay_calls += 1
                if replay_calls == 2:
                    saw_gradient.append(actor.table.grad is not None)
                    lp = lp + 0.1
            return lp, logp

        initial = actor.table.detach().clone()
        with (
            patch.object(A, "sampled_logprobs", side_effect=drifting),
            self.assertRaisesRegex(ValueError, "snapshot replay changed"),
        ):
            self.update(actor, optim, groups(), config())
        self.assertEqual(saw_gradient, [True])
        self.assertEqual(optim.steps, 0)
        self.assertIsNone(actor.table.grad)
        torch.testing.assert_close(actor.table, initial)

    def test_empty_flat_or_long_only_selection_never_touches_model_or_optimizer(self):
        for rows in (
            [],
            [[dict(reward=1.0, seqs=[sequence([1], [2])])]],
            [
                [
                    dict(reward=0.0, seqs=[sequence([1] * 20, [2])]),
                    dict(reward=1.0, seqs=[sequence([1] * 20, [2])]),
                ]
            ],
        ):
            # Objects have no model or optimizer API: any access fails this test.
            result = self.update(object(), object(), rows, config())
            self.assertFalse(result["stepped"])
            self.assertEqual(result["trained_tokens"], 0)

    def test_nonfinite_forward_and_gradient_never_step(self):
        for bad_gradient in (False, True):
            actor = LogitFixture()
            if bad_gradient:
                actor.table.register_hook(lambda grad: grad * float("nan"))
            else:
                with torch.no_grad():
                    actor.table.fill_(float("nan"))
            optim = RecordingOptimizer(actor)
            with self.assertRaises((ValueError, RuntimeError)):
                self.update(actor, optim, groups(), config())
            self.assertEqual(optim.steps, 0)
            self.assertIsNone(actor.table.grad)

    def test_actual_trainer_dispatch_runs_portable_path(self):
        actor = LogitFixture()
        optim = RecordingOptimizer(actor)
        result = Q.train_step(
            actor, optim, groups(), actor_config=config("gspo", "sequence")
        )
        self.assertTrue(result["stepped"])
        self.assertEqual(result["actor"]["objective"], "gspo")

    def test_legacy_actual_trainer_matches_saved_pre_adapter_function(self):
        source = (ROOT / "numerical_tests/legacy_train_step.txt").read_text()
        tree = ast.parse(source)
        function = next(
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "train_step"
        )
        namespace = dict(
            training_runtime=Q.training_runtime,
            MAX_TRAIN_TOKENS=Q.MAX_TRAIN_TOKENS,
            CAP=Q.CAP,
            STOP_OUTSIDE=Q.STOP_OUTSIDE,
            ratio_stats=Q.ratio_stats,
        )
        exec(
            compile(
                ast.Module(body=[function], type_ignores=[]),
                "pre-adapter-reference",
                "exec",
            ),
            namespace,
        )
        tensor = torch.tensor

        def cpu_tensor(*args, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return tensor(*args, **kwargs)

        actors = [LogitFixture(), LogitFixture()]
        for actor in actors:
            actor.dropout.p = 0
        optims = [RecordingOptimizer(actor) for actor in actors]
        with (
            patch.object(torch, "tensor", side_effect=cpu_tensor),
            patch.object(torch.cuda, "reset_peak_memory_stats"),
            patch.object(torch.cuda, "max_memory_allocated", return_value=0),
            patch.object(torch.cuda, "empty_cache"),
        ):
            before = namespace["train_step"](actors[0], optims[0], groups())
            after = Q.train_step(actors[1], optims[1], groups())
        self.assertEqual(before, after)
        torch.testing.assert_close(
            optims[0].gradients, optims[1].gradients, rtol=0, atol=0
        )
        torch.testing.assert_close(actors[0].table, actors[1].table, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

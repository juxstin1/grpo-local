"""Opt-in actor update adapter; import and CLI preflight are stdlib-only."""

from __future__ import annotations

import argparse
import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Callable, Iterator

import training_runtime


@dataclass(frozen=True, kw_only=True)
class ActorConfig:
    objective: str
    reduction: str
    clip_lower: float
    clip_upper: float
    correction: str
    correction_cap: float | None
    baseline: str
    normalize_advantages: bool
    advantage_epsilon: float

    def __post_init__(self) -> None:
        if self.objective not in {"grpo", "dapo", "gspo", "cispo"}:
            raise ValueError("unknown portable actor objective")
        if self.reduction not in {"token", "sequence"}:
            raise ValueError("actor reduction must be token or sequence")
        if self.objective == "gspo" and self.reduction != "sequence":
            raise ValueError("GSPO requires sequence reduction")
        if self.objective in {"dapo", "cispo"} and self.reduction != "token":
            raise ValueError("DAPO/CISPO require token reduction")
        if any(
            type(v) not in (int, float) or not math.isfinite(v)
            for v in (self.clip_lower, self.clip_upper)
        ):
            raise ValueError("explicit finite actor clip offsets are required")
        if not 0 <= self.clip_lower < 1 or self.clip_upper < 0:
            raise ValueError(
                "require 0 <= actor-clip-lower < 1 and actor-clip-upper >= 0"
            )
        if self.correction not in {"none", "tis"}:
            raise ValueError("explicit actor correction must be none or tis")
        if self.correction == "tis":
            if (
                type(self.correction_cap) not in (int, float)
                or not math.isfinite(self.correction_cap)
                or self.correction_cap <= 0
            ):
                raise ValueError("TIS requires a positive finite actor-correction-cap")
        elif self.correction_cap is not None:
            raise ValueError("actor-correction-cap requires TIS")
        if self.baseline not in {"mean", "leave_one_out"}:
            raise ValueError("unknown actor advantage baseline")
        if type(self.normalize_advantages) is not bool:
            raise ValueError("normalize_advantages must be boolean")
        if (
            type(self.advantage_epsilon) not in (int, float)
            or not math.isfinite(self.advantage_epsilon)
            or self.advantage_epsilon <= 0
        ):
            raise ValueError("actor-advantage-epsilon must be positive and finite")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Centralized CLI defaults; modern loss settings must be explicit."""
    parser.add_argument(
        "--actor-objective",
        choices=("legacy_q4", "grpo", "dapo", "gspo", "cispo"),
        default="legacy_q4",
    )
    parser.add_argument("--actor-reduction", choices=("token", "sequence"))
    parser.add_argument("--actor-clip-lower", type=float)
    parser.add_argument("--actor-clip-upper", type=float)
    parser.add_argument("--actor-correction", choices=("none", "tis"))
    parser.add_argument("--actor-correction-cap", type=float)
    parser.add_argument(
        "--actor-baseline", choices=("mean", "leave_one_out"), default="mean"
    )
    parser.add_argument("--actor-normalize-advantages", action="store_true")
    parser.add_argument("--actor-advantage-epsilon", type=float, default=1e-6)


def config_from_args(args: argparse.Namespace) -> ActorConfig | None:
    """Reject unsupported combinations before imports, admission or services."""
    if args.actor_objective == "legacy_q4":
        if (
            any(
                value is not None
                for value in (
                    args.actor_reduction,
                    args.actor_clip_lower,
                    args.actor_clip_upper,
                    args.actor_correction,
                    args.actor_correction_cap,
                )
            )
            or args.actor_baseline != "mean"
            or args.actor_normalize_advantages
            or args.actor_advantage_epsilon != 1e-6
        ):
            raise ValueError(
                "legacy_q4 uses its unchanged settings; select a portable actor objective for overrides"
            )
        return None
    return ActorConfig(
        objective=args.actor_objective,
        reduction=args.actor_reduction,
        clip_lower=args.actor_clip_lower,
        clip_upper=args.actor_clip_upper,
        correction=args.actor_correction,
        correction_cap=args.actor_correction_cap,
        baseline=args.actor_baseline,
        normalize_advantages=args.actor_normalize_advantages,
        advantage_epsilon=args.actor_advantage_epsilon,
    )


def metadata(config: ActorConfig) -> dict:
    return dict(
        version="portable-actor-v1",
        **asdict(config),
        optimizer_updates_per_batch=1,
        sequence_unit="whole-episode-sampled-tokens",
        snapshot="frozen-pre-update-actor",
        replay_atol=1e-5,
        replay_rtol=1e-5,
    )


@dataclass(frozen=True)
class RoundTokens:
    prompt_ids: tuple[int, ...]
    gen_ids: tuple[int, ...]
    generation_logprobs: tuple[float, ...]


@dataclass(frozen=True)
class SelectedEpisode:
    group_id: int
    reward: float
    rounds: tuple[RoundTokens, ...]


@dataclass(frozen=True)
class SelectedBatch:
    episodes: tuple[SelectedEpisode, ...]
    groups: int
    dead_groups: int
    skipped_long: int


def select_batch(groups: list[list[dict]], *, max_train_tokens: int) -> SelectedBatch:
    """Admit whole episodes before computing reward statistics.

    Long episodes are omitted as a unit. Malformed records abort, never become
    zero rewards. Copy exact IDs and sampler probabilities without retokenizing.
    """
    if type(max_train_tokens) is not int or max_train_tokens < 2:
        raise ValueError("max_train_tokens must be an integer >= 2")
    selected, dead, skipped = [], 0, 0
    for group_id, group in enumerate(groups):
        training_runtime.summarize(group)
        admitted = []
        for episode in group:
            if not episode["seqs"]:
                raise ValueError("episode has no sampled rounds")
            rounds = []
            for sequence in episode["seqs"]:
                training_runtime.validate_sampling_sequence(sequence)
                for name in ("prompt_ids", "gen_ids"):
                    ids = sequence[name]
                    if (
                        not isinstance(ids, (tuple, list))
                        or not ids
                        or any(type(i) is not int or i < 0 for i in ids)
                    ):
                        raise ValueError("nonempty integer token IDs required: " + name)
                rounds.append(
                    RoundTokens(
                        tuple(sequence["prompt_ids"]),
                        tuple(sequence["gen_ids"]),
                        tuple(sequence["lp_q4"]),
                    )
                )
            if any(
                len(r.prompt_ids) + len(r.gen_ids) > max_train_tokens for r in rounds
            ):
                skipped += len(rounds)
                continue
            admitted.append(SelectedEpisode(group_id, episode["reward"], tuple(rounds)))
        if len({episode.reward for episode in admitted}) < 2:
            dead += 1
        else:
            selected.extend(admitted)
    return SelectedBatch(tuple(selected), len(groups), dead, skipped)


@contextmanager
def deterministic_training(model: Any) -> Iterator[None]:
    """Keep checkpointing active, disable registered dropout, restore modes."""
    # Torch is deliberately lazy: importing the adapter must remain model-off.
    import torch

    modes = [(module, module.training) for module in model.modules()]
    model.train()
    for module, _ in modes:
        if isinstance(
            module,
            (
                torch.nn.Dropout,
                torch.nn.Dropout1d,
                torch.nn.Dropout2d,
                torch.nn.Dropout3d,
                torch.nn.AlphaDropout,
                torch.nn.FeatureAlphaDropout,
            ),
        ):
            module.eval()
    try:
        yield
    finally:
        for module, mode in modes:
            module.training = mode


def sampled_logprobs(
    model: Any, tokens: RoundTokens, *, device: Any
) -> tuple[Any, Any]:
    """Teacher-force the original sampled IDs at their prediction positions."""
    import torch  # Lazy for stdlib-only preflight.

    ids = torch.tensor([tokens.prompt_ids + tokens.gen_ids], device=device)
    gen = torch.tensor(tokens.gen_ids, device=device)
    count = len(tokens.gen_ids)
    logits = model(input_ids=ids, logits_to_keep=count + 1).logits[0, :-1].float()
    if logits.ndim != 2 or logits.shape[0] != count:
        raise ValueError("actor returned misaligned prediction logits")
    logp = torch.log_softmax(logits, -1)
    lp = logp.gather(-1, gen[:, None])[:, 0]
    if not bool(torch.isfinite(lp).all()):
        raise ValueError("actor returned nonfinite sampled log probabilities")
    return lp, logp


def train_step(
    model: Any,
    optim: Any,
    groups: list[list[dict]],
    *,
    config: ActorConfig,
    max_train_tokens: int,
    stop_outside: float,
    ratio_statistics: Callable[[list[float]], dict],
) -> dict:
    """Take at most one update with frozen snapshots and streaming backward.

    Every trajectory loss is reconstructed using detached pre-update values
    for other rounds and differentiable values for the current round. Since
    no update occurs between forwards, summing those partial gradients equals
    whole-trajectory differentiation. Replay checks enforce this condition.
    """
    batch = select_batch(groups, max_train_tokens=max_train_tokens)
    n_seq = sum(len(e.rounds) for e in batch.episodes)
    n_tok = sum(len(r.gen_ids) for e in batch.episodes for r in e.rounds)
    out = dict(
        groups=batch.groups,
        dead_groups=batch.dead_groups,
        skipped_long=batch.skipped_long,
        trained_seqs=n_seq,
        trained_tokens=n_tok,
        trained_episodes=len(batch.episodes),
        actor=metadata(config),
        stepped=False,
    )
    if not batch.episodes:
        return out
    # Only the actual update path needs torch and the numerical core.
    import torch
    from portable_advantages import AdvantageSpec, group_advantages
    from portable_objectives import LossSpec, policy_loss

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("actor has no trainable parameters")
    device = params[0].device
    if any(p.device != device for p in params):
        raise ValueError("portable actor requires one parameter device")
    loss_spec = LossSpec(
        objective=config.objective,
        reduction=config.reduction,
        clip_lower=config.clip_lower,
        clip_upper=config.clip_upper,
        correction=config.correction,
        correction_cap=config.correction_cap,
    )
    advantage_spec = AdvantageSpec(
        baseline=config.baseline,
        normalize=config.normalize_advantages,
        epsilon=config.advantage_epsilon,
    )
    # Episode rewards vote once, regardless of the number of tool rounds.
    advantages = group_advantages(
        torch.tensor([e.reward for e in batch.episodes], dtype=torch.float64),
        torch.tensor([e.group_id for e in batch.episodes]),
        torch.ones(len(batch.episodes), dtype=torch.bool),
        spec=advantage_spec,
    ).tolist()
    optim.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    completed = False
    try:
        with deterministic_training(model):
            snapshots, diffs = [], []
            # Complete every frozen actor snapshot before ANY backward/update.
            with torch.no_grad():
                for episode in batch.episodes:
                    parts = []
                    for tokens in episode.rounds:
                        lp, logp = sampled_logprobs(model, tokens, device=device)
                        frozen = lp.detach().cpu().clone()
                        parts.append(frozen)
                        diffs.extend(
                            (frozen - torch.tensor(tokens.generation_logprobs)).tolist()
                        )
                        del lp, logp
                    snapshots.append(torch.cat(parts))
            out["snapshot_tokens"] = sum(len(s) for s in snapshots)
            out["ratio"] = ratio_statistics(diffs)
            out["ratio"]["frac_capped"] = (
                sum(d > math.log(config.correction_cap) for d in diffs) / n_tok
                if config.correction == "tis"
                else 0.0
            )
            out["ratio"]["cap_unit"] = "token-diagnostic"
            if out["ratio"]["frac_outside_0.5_2"] > stop_outside:
                out["guard"] = (
                    f"frac outside [0.5,2] {out['ratio']['frac_outside_0.5_2']:.3%} "
                    f"> {stop_outside:.0%}"
                )
                return out
            ent_sum, nll_sum, loss_sum = 0.0, 0.0, 0.0
            for episode, advantage, snapshot in zip(
                batch.episodes, advantages, snapshots, strict=True
            ):
                old = snapshot.to(device)
                generation = torch.tensor(
                    [v for r in episode.rounds for v in r.generation_logprobs],
                    device=device,
                )
                weight = (
                    len(old) / n_tok
                    if config.reduction == "token"
                    else 1 / len(batch.episodes)
                )
                offset = 0
                for tokens in episode.rounds:
                    lp, logp = sampled_logprobs(model, tokens, device=device)
                    end = offset + len(tokens.gen_ids)
                    if not torch.allclose(
                        lp.detach(), old[offset:end], atol=1e-5, rtol=1e-5
                    ):
                        raise ValueError(
                            "actor snapshot replay changed before optimizer update; stochastic forward unsupported"
                        )
                    with torch.no_grad():
                        for start in range(0, len(lp), 128):
                            chunk = logp[start : start + 128]
                            ent_sum += float(-(chunk.exp() * chunk).sum())
                            del chunk
                        nll_sum += float(-lp.sum())
                    # All sampled rounds share one GSPO ratio, never one per tool round.
                    current = torch.cat((old[:offset], lp, old[end:]))[None, :]
                    loss = (
                        policy_loss(
                            current,
                            previous_logprobs=old[None, :],
                            generation_logprobs=generation[None, :]
                            if config.correction == "tis"
                            else None,
                            advantages=torch.tensor([advantage], device=device),
                            token_mask=torch.ones_like(current, dtype=torch.bool),
                            sample_mask=torch.ones(1, dtype=torch.bool, device=device),
                            spec=loss_spec,
                        ).loss
                        * weight
                    )
                    loss.backward()
                    # Each evaluation reports the same trajectory scalar; count it once.
                    loss_sum += float(loss.detach()) / len(episode.rounds)
                    offset = end
                    del lp, logp, current, loss
            out.update(
                loss=loss_sum,
                entropy_per_token=ent_sum / n_tok,
                nll_per_token=nll_sum / n_tok,
            )
            out["grad_norm"] = float(
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            )
            optim.step()
            completed = True
    finally:
        optim.zero_grad(set_to_none=True)
    out["stepped"] = completed
    out["torch_peak_gb"] = (
        torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
    )
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out

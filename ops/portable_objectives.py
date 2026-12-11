# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Portable actor objectives: PyTorch only, no model or worker dependencies."""

from dataclasses import dataclass
from math import isfinite, log
from typing import Literal

import torch


@dataclass(frozen=True, kw_only=True)
class LossSpec:
    """Explicit in-process settings; this module does not load YAML configs.

    clip_lower/upper are offsets around one, not absolute ratio bounds.
    TIS caps the frozen actor-to-sampler correction; it is separate from
    policy clipping. GSPO uses a sequence-product correction as in NeMo.
    Legacy mode is restricted to its original one-update, token-mean formula.
    """

    objective: Literal["legacy_q4", "grpo", "dapo", "gspo", "cispo"]
    reduction: Literal["token", "sequence"]
    clip_lower: float
    clip_upper: float
    correction: Literal["none", "tis"]
    correction_cap: float | None

    def __post_init__(self) -> None:
        if self.objective not in {"legacy_q4", "grpo", "dapo", "gspo", "cispo"}:
            raise ValueError("unknown objective")
        if self.reduction not in {"token", "sequence"}:
            raise ValueError("unknown reduction")
        if any(
            type(v) not in (float, int) or not isfinite(v)
            for v in (self.clip_lower, self.clip_upper)
        ):
            raise ValueError("clip offsets must be finite numbers")
        if not 0 <= self.clip_lower < 1 or self.clip_upper < 0:
            raise ValueError("require 0 <= clip_lower < 1 and clip_upper >= 0")
        if self.correction not in {"none", "tis"}:
            raise ValueError("unknown sampler correction")
        if self.correction == "tis":
            if (
                type(self.correction_cap) not in (int, float)
                or not isfinite(self.correction_cap)
                or self.correction_cap <= 0
            ):
                raise ValueError("TIS requires a positive finite correction_cap")
        elif self.correction_cap is not None:
            raise ValueError("correction_cap requires TIS")
        if self.objective == "gspo" and self.reduction != "sequence":
            raise ValueError("GSPO requires sequence reduction")
        if (
            self.objective in {"legacy_q4", "dapo", "cispo"}
            and self.reduction != "token"
        ):
            raise ValueError("this objective requires token reduction")
        if self.objective == "legacy_q4" and (
            self.correction != "tis" or self.clip_lower or self.clip_upper
        ):
            raise ValueError("legacy_q4 requires TIS and zero unused clip offsets")


@dataclass(frozen=True)
class LossResult:
    """Scalar loss plus detached diagnostic tensors, zero outside the mask."""

    loss: torch.Tensor
    policy_ratios: torch.Tensor
    correction_weights: torch.Tensor
    active_tokens: int
    active_sequences: int


def _float_tensor(
    value: torch.Tensor, *, name: str, shape: torch.Size, device: torch.device
) -> torch.Tensor:
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != shape
        or value.device != device
    ):
        raise ValueError(f"{name} shape/device mismatch")
    if not value.is_floating_point():
        raise ValueError(f"{name} must be floating point")
    return value if value.dtype == torch.float64 else value.float()


def policy_loss(
    current_logprobs: torch.Tensor,
    *,
    previous_logprobs: torch.Tensor | None,
    generation_logprobs: torch.Tensor | None,
    advantages: torch.Tensor,
    token_mask: torch.Tensor,
    sample_mask: torch.Tensor,
    spec: LossSpec,
) -> LossResult:
    """Evaluate a masked actor objective without loading or updating a model.

    Args:
        current_logprobs: Differentiable [B,T] probabilities of sampled tokens,
            expressed as log probabilities. Prompt/tool/padding tokens are masked.
        previous_logprobs: Frozen pre-update BF16 actor log probabilities. Required
            for every modern objective; forbidden in legacy mode.
        generation_logprobs: Frozen sampler log probabilities, required with TIS.
        advantages: Frozen [B] sequence advantages or [B,T] token advantages.
        token_mask: Boolean [B,T] sampled-token eligibility mask.
        sample_mask: Boolean [B] episode-validity mask.
        spec: Explicit objective, reduction, and correction settings.

    Returns:
        Loss and detached diagnostics. Gradients flow only into current_logprobs.

    Raises:
        ValueError: Invalid shapes, config/input mismatch, no active tokens,
            nonfinite active inputs or overflowing active ratios.

    Inactive NaN/Inf values are replaced before arithmetic, not multiplied by
    zero afterward. A GSPO row must represent a whole completion/trajectory,
    not an individual round if the intended ratio is over a multi-turn episode.
    Legacy mode reproduces the Q4 trainer only for one update per rollout batch.
    """
    if not isinstance(current_logprobs, torch.Tensor) or current_logprobs.ndim != 2:
        raise ValueError("current_logprobs must have shape [B,T]")
    shape, device = current_logprobs.shape, current_logprobs.device
    if (
        token_mask.shape != shape
        or token_mask.dtype != torch.bool
        or token_mask.device != device
    ):
        raise ValueError("token_mask must be boolean [B,T] on the logprob device")
    if (
        sample_mask.shape != shape[:1]
        or sample_mask.dtype != torch.bool
        or sample_mask.device != device
    ):
        raise ValueError("sample_mask must be boolean [B] on the logprob device")
    active = token_mask & sample_mask[:, None]
    counts = active.sum(-1)
    active_sequences = int((counts > 0).sum())
    active_tokens = int(counts.sum())
    if not active_tokens:
        raise ValueError("no active sampled tokens")

    def clean(value: torch.Tensor, name: str, *, logprob: bool) -> torch.Tensor:
        value = _float_tensor(value, name=name, shape=shape, device=device)
        if not bool(torch.isfinite(value[active]).all()):
            raise ValueError(f"{name} has nonfinite active values")
        if logprob and bool((value[active] > 0).any()):
            raise ValueError(f"{name} has positive log probabilities")
        return torch.where(active, value, 0.0)

    current = clean(current_logprobs, "current_logprobs", logprob=True)
    if advantages.shape == shape[:1]:
        advantages = advantages[:, None].expand(shape)
    adv = clean(advantages.detach(), "advantages", logprob=False)
    if spec.objective == "legacy_q4":
        if previous_logprobs is not None:
            raise ValueError("legacy_q4 does not accept previous_logprobs")
        previous = current.detach()
        ratios = torch.ones_like(current)
    else:
        if previous_logprobs is None:
            raise ValueError(
                "previous_logprobs are required; sampler probabilities are not a substitute"
            )
        previous = clean(previous_logprobs.detach(), "previous_logprobs", logprob=True)
        delta = current - previous
        if spec.objective == "gspo":
            delta = (delta.sum(-1) / counts.clamp_min(1))[:, None].expand(shape)
        ratios = delta.exp()
        if not bool(torch.isfinite(ratios[active]).all()):
            raise ValueError("policy ratio overflow")

    weights = torch.ones_like(current)
    if spec.correction == "tis":
        if generation_logprobs is None:
            raise ValueError("TIS requires generation_logprobs")
        assert spec.correction_cap is not None
        generation = clean(
            generation_logprobs.detach(), "generation_logprobs", logprob=True
        )
        correction_delta = previous - generation
        if spec.objective == "gspo":
            correction_delta = correction_delta.sum(-1, keepdim=True).expand(shape)
        # Clamp in log space before exp: equivalent TIS without exp overflow.
        weights = correction_delta.clamp(max=log(spec.correction_cap)).exp().detach()
    elif generation_logprobs is not None:
        raise ValueError(
            "generation_logprobs supplied but sampler correction is disabled"
        )

    clipped = ratios.clamp(1 - spec.clip_lower, 1 + spec.clip_upper)
    if spec.objective == "legacy_q4":
        values = -weights * adv * current
    elif spec.objective == "cispo":
        values = -weights * adv * clipped.detach() * current
    else:
        values = weights * torch.maximum(-adv * ratios, -adv * clipped)
    values = torch.where(active, values, 0.0)
    if spec.reduction == "token":
        loss = values.sum() / active_tokens
    else:
        loss = (values.sum(-1) / counts.clamp_min(1)).sum() / active_sequences
    if not bool(torch.isfinite(loss)):
        raise ValueError("nonfinite actor loss")
    return LossResult(
        loss,
        torch.where(active, ratios.detach(), 0.0),
        torch.where(active, weights, 0.0),
        active_tokens,
        active_sequences,
    )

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

"""Group advantages and GDPO using only PyTorch and explicit validity masks."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import torch


@dataclass(frozen=True, kw_only=True)
class AdvantageSpec:
    """In-process baseline settings; normalization uses unbiased sample std.

    With leave-one-out, BOTH baseline and std use the other valid members,
    following this NeMo checkout. Singleton groups produce zero. A singleton
    peer set (two-member LOO group) is centered but not normalized.
    """

    baseline: Literal["mean", "leave_one_out"]
    normalize: bool
    epsilon: float

    def __post_init__(self) -> None:
        if self.baseline not in {"mean", "leave_one_out"}:
            raise ValueError("unknown baseline")
        if type(self.normalize) is not bool:
            raise ValueError("normalize must be boolean")
        if (
            type(self.epsilon) not in (float, int)
            or not isfinite(self.epsilon)
            or self.epsilon <= 0
        ):
            raise ValueError("epsilon must be positive and finite")


def _validate(
    rewards: torch.Tensor, group_ids: torch.Tensor, valid_mask: torch.Tensor
) -> torch.Tensor:
    if rewards.ndim != 1 or not rewards.is_floating_point():
        raise ValueError("rewards must be floating point [B]")
    if group_ids.shape != rewards.shape or group_ids.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("group_ids must be integer [B]")
    if valid_mask.shape != rewards.shape or valid_mask.dtype != torch.bool:
        raise ValueError("valid_mask must be boolean [B]")
    if group_ids.device != rewards.device or valid_mask.device != rewards.device:
        raise ValueError("all inputs must share a device")
    if not bool(torch.isfinite(rewards[valid_mask]).all()):
        raise ValueError("valid rewards must be finite")
    return (
        rewards.detach() if rewards.dtype == torch.float64 else rewards.detach().float()
    )


@torch.no_grad()
def group_advantages(
    rewards: torch.Tensor,
    group_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    spec: AdvantageSpec,
) -> torch.Tensor:
    """Return detached [B] advantages, zero for invalid/singleton/flat groups.

    Group IDs identify independent rollout groups, not merely task roots.
    Invalid rewards may be NaN: they never participate in the statistics.
    Token-level expansion remains the caller's responsibility.
    """
    rewards = _validate(rewards, group_ids, valid_mask)
    output = torch.zeros_like(rewards)
    for group in torch.unique(group_ids[valid_mask]):
        indices = torch.where(valid_mask & (group_ids == group))[0]
        values = rewards[indices]
        if len(indices) < 2 or bool((values == values[0]).all()):
            continue
        for offset, index in enumerate(indices):
            peers = (
                values
                if spec.baseline == "mean"
                else torch.cat((values[:offset], values[offset + 1 :]))
            )
            value = rewards[index] - peers.mean()
            if (
                spec.normalize
                and len(peers) > 1
                and not bool((peers == peers[0]).all())
            ):
                std = peers.std(correction=1)
                if bool(std > 0):
                    value = value / (std + spec.epsilon)
            output[index] = value
    if not bool(torch.isfinite(output).all()):
        raise ValueError("advantage overflow")
    return output


@torch.no_grad()
def gdpo_advantages(
    components: Mapping[str, torch.Tensor],
    group_ids: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    spec: AdvantageSpec,
    weights: Mapping[str, float],
) -> torch.Tensor:
    """Normalize each reward component per group, then whiten their weighted sum.

    Component weights must name every component exactly. Global whitening uses
    only valid samples and unbiased sample std, as in NeMo's GDPO estimator.
    Invalid outputs are explicitly zero rather than relying on a later loss mask.
    """
    if len(components) < 2 or any(
        not isinstance(key, str) or not key for key in components
    ):
        raise ValueError("GDPO requires at least two named reward components")
    if set(weights) != set(components):
        raise ValueError("weights must name exactly the reward components")
    if any(
        type(value) not in (int, float) or not isfinite(value)
        for value in weights.values()
    ):
        raise ValueError("component weights must be finite")
    if not any(weights.values()):
        raise ValueError("all GDPO weights are zero")
    parts = [
        group_advantages(components[key], group_ids, valid_mask, spec=spec)
        * weights[key]
        for key in sorted(components)
    ]
    total = torch.stack(parts).sum(0)
    if not bool(torch.isfinite(total[valid_mask]).all()):
        raise ValueError("GDPO component sum overflow")
    output = torch.zeros_like(total)
    valid = total[valid_mask]
    if len(valid) <= 1:
        return output
    centered = valid - valid.mean()
    std = valid.std(correction=1)
    if not bool(torch.isfinite(std)):
        raise ValueError("GDPO normalization overflow")
    output[valid_mask] = centered / std if bool(std > 0) else centered
    return output

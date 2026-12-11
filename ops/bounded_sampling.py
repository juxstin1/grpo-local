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

"""Bounded group selection for a single frozen rollout policy; stdlib only."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from math import isfinite


@dataclass(frozen=True, kw_only=True)
class SamplingConfig:
    """Limits in prompt groups and individual episode attempts.

    Every candidate group receives exactly ``group_size`` callback calls.
    A new group starts only if that entire allocation fits ``max_attempts``.
    Invalid episodes consume budget too; they are never retried internally.
    """

    target_groups: int
    group_size: int
    max_attempts: int

    def __post_init__(self) -> None:
        for name, value in (
            ("target_groups", self.target_groups),
            ("group_size", self.group_size),
            ("max_attempts", self.max_attempts),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.group_size < 2:
            raise ValueError("group_size must be at least 2")


@dataclass(frozen=True, kw_only=True)
class Attempt:
    """Reference to one episode retained by the caller.

    A valid attempt has a finite reward and no invalid_reason. An invalid
    attempt has a nonempty invalid_reason and reward=None, never reward=0.
    sample_id must be unique across this collection, including invalid attempts.
    """

    sample_id: str
    reward: float | None = None
    invalid_reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id must be a nonempty string")
        if self.invalid_reason is not None:
            if (
                not isinstance(self.invalid_reason, str)
                or not self.invalid_reason.strip()
                or self.reward is not None
            ):
                raise ValueError("invalid attempts need a reason and reward=None")
        elif (
            not isinstance(self.reward, (int, float))
            or isinstance(self.reward, bool)
            or not isfinite(self.reward)
        ):
            raise ValueError("valid attempts need a finite numeric reward")


@dataclass(frozen=True)
class SelectedGroup:
    """Valid episode references from one prompt, in generation order."""

    group_id: str
    attempts: tuple[Attempt, ...]


class StopReason(str, Enum):
    """Why collection ended; only COMPLETE permits a training batch."""

    COMPLETE = "complete"
    BUDGET_EXHAUSTED = "budget_exhausted"
    SOURCE_EXHAUSTED = "source_exhausted"


@dataclass(frozen=True)
class SamplingResult:
    """Selection plus accounting for all attempted episodes, not just survivors."""

    reason: StopReason
    selected_groups: tuple[SelectedGroup, ...]
    attempts: int
    valid_attempts: int
    invalid_attempts: tuple[Attempt, ...]
    groups_seen: int
    flat_groups: int
    insufficient_groups: int

    def training_groups(self) -> tuple[SelectedGroup, ...]:
        """Return a complete batch or raise instead of silently training short."""
        if self.reason != StopReason.COMPLETE:
            raise RuntimeError(f"incomplete sampling batch: {self.reason.value}")
        return self.selected_groups


def collect_groups(
    group_ids: Iterable[str],
    generate: Callable[[str, int], Attempt],
    *,
    config: SamplingConfig,
) -> SamplingResult:
    """Collect informative prompt groups within a strict episode-call budget.

    Selection mirrors NeMo-RL's exact reward-variation filter. A group survives
    only if at least two valid attempts remain and their rewards differ.
    Invalid attempts cannot influence the filter or later group advantages.

    Args:
        group_ids: Unique collection IDs, each resolving to one fixed prompt.
            The caller must provide eligible training tasks only.
        generate: Called with a group ID and a zero-based attempt index.
            Each call must represent ONE episode, without hidden retries.
            Return an invalid Attempt for expected infrastructure failures.
            Unexpected exceptions propagate; they are never scored as failures.
        config: Target number of surviving groups and attempt limits.

    Returns:
        Selection references and counters. Call training_groups() to require
        a complete batch before passing the referenced episodes to a trainer.

    Raises:
        ValueError: Group or sample IDs are empty or reused.
        TypeError: The callback returns something other than Attempt.

    The caller owns episode data, timeouts, token limits, policy identity and
    task eligibility. Keep policy weights, prompt rendering and reward policy
    fixed throughout collection. This function does not start models, compute
    advantages, update weights, or carry batches across optimizer steps.
    """
    source = iter(group_ids)
    seen_groups: set[str] = set()
    seen_samples: set[str] = set()
    selected: list[SelectedGroup] = []
    invalid: list[Attempt] = []
    attempts = valid_attempts = flat_groups = insufficient_groups = 0

    while len(selected) < config.target_groups:
        if config.max_attempts - attempts < config.group_size:
            reason = StopReason.BUDGET_EXHAUSTED
            break
        try:
            group_id = next(source)
        except StopIteration:
            reason = StopReason.SOURCE_EXHAUSTED
            break
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError("group IDs must be nonempty strings")
        if group_id in seen_groups:
            raise ValueError(f"duplicate group ID: {group_id}")
        seen_groups.add(group_id)
        valid: list[Attempt] = []
        for index in range(config.group_size):
            attempts += 1
            attempt = generate(group_id, index)
            if not isinstance(attempt, Attempt):
                raise TypeError("generate must return Attempt")
            if attempt.sample_id in seen_samples:
                raise ValueError(f"duplicate sample ID: {attempt.sample_id}")
            seen_samples.add(attempt.sample_id)
            if attempt.invalid_reason is not None:
                invalid.append(attempt)
            else:
                valid_attempts += 1
                valid.append(attempt)
        if len(valid) < 2:
            insufficient_groups += 1
        elif all(attempt.reward == valid[0].reward for attempt in valid[1:]):
            flat_groups += 1
        else:
            selected.append(SelectedGroup(group_id, tuple(valid)))
    else:
        reason = StopReason.COMPLETE

    return SamplingResult(
        reason=reason,
        selected_groups=tuple(selected),
        attempts=attempts,
        valid_attempts=valid_attempts,
        invalid_attempts=tuple(invalid),
        groups_seen=len(seen_groups),
        flat_groups=flat_groups,
        insufficient_groups=insufficient_groups,
    )

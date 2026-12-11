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

"""Offline-capable adapter from bounded sampling to grpo-local episode records."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TypedDict, TypeVar

import training_runtime
from bounded_sampling import Attempt, SamplingConfig, SamplingResult, collect_groups

VERSION = "bounded-dynamic-v1"
TaskT = TypeVar("TaskT")


class SamplingPolicy(TypedDict):
    version: str
    banned_token_ids: list[int]
    probability_space: str
    temperature: float


class SequenceRecord(TypedDict):
    prompt_ids: list[int]
    gen_ids: list[int]
    lp_q4: list[float]
    sampling_policy: SamplingPolicy


class EpisodeRecord(TypedDict):
    reward: float
    seqs: list[SequenceRecord]


class InvalidEpisode(Exception):
    """An expected transport/admission failure, with no training reward."""


class RequestBudgetExhausted(Exception):
    """No further completion request may be sent in this optimizer step."""


@dataclass(frozen=True, kw_only=True)
class DynamicConfig:
    sampling: SamplingConfig
    max_requests: int
    max_retries: int = 0

    def __post_init__(self) -> None:
        if type(self.max_requests) is not int or self.max_requests < 1:
            raise ValueError("sampling-max-requests must be a positive integer")
        if type(self.max_retries) is not int or self.max_retries < 0:
            raise ValueError("sampling-max-retries must be a nonnegative integer")


@dataclass
class RequestBudget:
    """Serial request counter, shared by all episodes/turns in one batch.

    Call take immediately before each HTTP completion request. The counter
    includes failed requests and retries; max_retries is a per-turn ceiling.
    """

    config: DynamicConfig
    requests: int = 0
    retries: int = 0

    def take(self, retry_index: int) -> None:
        if retry_index > self.config.max_retries:
            raise InvalidEpisode("completion retry limit reached")
        if self.requests >= self.config.max_requests:
            raise RequestBudgetExhausted("completion request budget exhausted")
        self.requests += 1
        self.retries += int(retry_index > 0)


@dataclass
class EpisodeBatch:
    """Original records and selection references; no retokenization or copies."""

    selection: SamplingResult | None
    episodes: dict[str, EpisodeRecord]
    rejected: list[Attempt]
    episode_attempts: int
    budget: RequestBudget
    request_exhausted: bool = False

    def training_groups(self) -> list[list[EpisodeRecord]]:
        """Reject an incomplete batch before calling any optimizer code."""
        if self.request_exhausted:
            raise RuntimeError("incomplete sampling batch: request_budget_exhausted")
        if self.selection is None:
            raise RuntimeError("sampling selection missing")
        return [
            [self.episodes[attempt.sample_id] for attempt in group.attempts]
            for group in self.selection.training_groups()
        ]

    def receipt(self) -> dict:
        """Return JSON-compatible counters and IDs for all selection outcomes."""
        return dict(
            version=VERSION,
            status="request_budget_exhausted"
            if self.request_exhausted
            else self.selection.reason.value,
            limits=asdict(self.budget.config),
            episode_attempts=self.episode_attempts,
            completion_requests=self.budget.requests,
            retry_requests=self.budget.retries,
            selection=asdict(self.selection) if self.selection is not None else None,
            rejected=[asdict(attempt) for attempt in self.rejected],
            scored_sample_ids=list(self.episodes),
        )


def validate_trainable(episode: EpisodeRecord, max_train_tokens: int) -> None:
    """Require every round to fit, so later length filtering cannot kill a group."""
    training_runtime.summarize([episode])
    if not episode["seqs"]:
        raise InvalidEpisode("no trainable sequences")
    for sequence in episode["seqs"]:
        training_runtime.validate_sampling_sequence(sequence)
        if not sequence["prompt_ids"] or not sequence["gen_ids"]:
            raise InvalidEpisode("empty prompt or sampled token sequence")
        if len(sequence["prompt_ids"]) + len(sequence["gen_ids"]) > max_train_tokens:
            raise InvalidEpisode("sequence exceeds max_train_tokens")


def collect_training_batch(
    next_task: Callable[[], TaskT],
    run_episode: Callable[[TaskT, str, RequestBudget], EpisodeRecord],
    *,
    config: DynamicConfig,
    tag: str,
    max_train_tokens: int,
) -> EpisodeBatch:
    """Refill serially using the admitted task source and one frozen policy.

    The callback must forward RequestBudget to every completion call. Only
    InvalidEpisode is converted to an invalid attempt; configuration and
    unexpected errors abort collection. Completed scored records remain in
    episodes for diagnostics even when too long to train. Selected records
    retain their identity, token IDs, log probabilities and all extra fields.
    """
    if type(max_train_tokens) is not int or max_train_tokens < 1:
        raise ValueError("max_train_tokens must be a positive integer")
    batch = EpisodeBatch(None, {}, [], 0, RequestBudget(config))
    current: dict[str, TaskT] = {}

    def groups():
        index = 0
        while batch.budget.requests < config.max_requests:
            try:
                task = next_task()
            except StopIteration:
                return
            group_id = f"{tag}-g{index}"
            current.clear()
            current[group_id] = task
            yield group_id
            index += 1
        raise RequestBudgetExhausted("completion request budget exhausted")

    def generate(group_id: str, index: int) -> Attempt:
        if batch.budget.requests >= config.max_requests:
            raise RequestBudgetExhausted("completion request budget exhausted")
        sample_id = f"{group_id}-a{index}"
        batch.episode_attempts += 1
        try:
            episode = run_episode(current[group_id], sample_id, batch.budget)
            batch.episodes[sample_id] = episode
            validate_trainable(episode, max_train_tokens)
        except InvalidEpisode as exc:
            attempt = Attempt(sample_id=sample_id, invalid_reason=str(exc))
            batch.rejected.append(attempt)
            return attempt
        except RequestBudgetExhausted:
            batch.rejected.append(
                Attempt(sample_id=sample_id, invalid_reason="request_budget_exhausted")
            )
            raise
        return Attempt(sample_id=sample_id, reward=episode["reward"])

    try:
        batch.selection = collect_groups(groups(), generate, config=config.sampling)
    except RequestBudgetExhausted:
        batch.request_exhausted = True
    return batch


def config_from_options(
    *,
    enabled: bool,
    target_groups: int,
    group_size: int,
    max_attempts: int | None,
    max_requests: int | None,
    max_retries: int,
    extend: int,
    parallel: int,
) -> DynamicConfig | None:
    """Validate opt-in settings before models or services can be loaded."""
    if not enabled:
        if max_attempts is not None or max_requests is not None or max_retries != 0:
            raise ValueError("sampling limits require --dynamic-sampling")
        return None
    if extend != 0 or parallel != 1:
        raise ValueError("dynamic sampling requires --extend 0 and --parallel 1")
    if max_attempts is None or max_requests is None:
        raise ValueError(
            "dynamic sampling requires explicit attempt and request limits"
        )
    return DynamicConfig(
        sampling=SamplingConfig(
            target_groups=target_groups,
            group_size=group_size,
            max_attempts=max_attempts,
        ),
        max_requests=max_requests,
        max_retries=max_retries,
    )

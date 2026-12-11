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
#
# Independent implementation informed by the final-state comparison in Gym:
# https://github.com/NVIDIA-NeMo/Gym/blob/1b4458a3e2faf76f8de3d140bcbdef2c0b0bfd91/resources_servers/workplace_assistant/utils.py
# No upstream datasets or pandas/tool-server implementation are copied.

"""Bounded, in-memory email/calendar episodes; no external tool effects."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone


class ContractError(ValueError):
    """Invalid task or episode configuration, never a model reward."""


class ActionError(ValueError):
    """An agent supplied an invalid or unsuccessful simulated action."""


class EpisodeClosedError(RuntimeError):
    """No actions may follow verification or budget exhaustion."""


def _fields(value: object, names: set[str]) -> dict:
    if not isinstance(value, dict) or set(value) != names:
        raise ActionError(f"Expected exactly these fields: {sorted(names)}")
    return value


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 10000:
        raise ActionError("Expected nonempty text of at most 10000 characters")
    return value


def _addresses(value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not 1 <= len(value) <= 20:
        raise ActionError("Expected 1 to 20 addresses")
    addresses = tuple(_text(item) for item in value)
    if len(set(addresses)) != len(addresses) or any(
        not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", item) for item in addresses
    ):
        raise ActionError("Invalid or duplicate addresses")
    return tuple(sorted(addresses))


def _time(value: object) -> datetime:
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:00Z", value
    ):
        raise ActionError("Use UTC minute precision: YYYY-MM-DDTHH:MM:00Z")
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:00Z").replace(
            tzinfo=timezone.utc
        )
    except ValueError as exc:
        raise ActionError("Invalid calendar timestamp") from exc


@dataclass(frozen=True)
class Email:
    id: str
    sender: str
    subject: str
    body: str


@dataclass(frozen=True)
class Event:
    id: str
    title: str
    start: str
    duration_minutes: int
    attendees: tuple[str, ...]


@dataclass(frozen=True)
class SentMail:
    id: str
    to: tuple[str, ...]
    subject: str
    body: str


@dataclass(frozen=True)
class State:
    inbox: tuple[Email, ...]
    calendar: tuple[Event, ...]
    sent: tuple[SentMail, ...]

    def to_record(self) -> dict:
        """Return detached JSON-compatible state, including simulated sent mail."""
        return json.loads(json.dumps(asdict(self)))


def _event(record: object) -> Event:
    value = _fields(record, {"id", "title", "start", "duration_minutes", "attendees"})
    start = _time(value["start"])
    duration = value["duration_minutes"]
    if type(duration) is not int or not 1 <= duration <= 1440:
        raise ActionError("Duration must be an integer from 1 to 1440 minutes")
    try:
        start + timedelta(minutes=duration)
    except OverflowError as exc:
        raise ActionError("Event end is outside the supported date range") from exc
    return Event(
        _text(value["id"]),
        _text(value["title"]),
        value["start"],
        duration,
        _addresses(value["attendees"]),
    )


def _overlaps(left: Event, right: Event) -> bool:
    a, b = _time(left.start), _time(right.start)
    return a < b + timedelta(minutes=right.duration_minutes) and b < a + timedelta(
        minutes=left.duration_minutes
    )


def _state(record: object) -> State:
    value = _fields(record, {"inbox", "calendar", "sent"})
    for rows in value.values():
        if not isinstance(rows, list) or len(rows) > 1000:
            raise ActionError("State tables must be lists with at most 1000 rows")
    inbox = []
    for row in value["inbox"]:
        item = _fields(row, {"id", "sender", "subject", "body"})
        inbox.append(
            Email(
                _text(item["id"]),
                _addresses([item["sender"]])[0],
                _text(item["subject"]),
                _text(item["body"]),
            )
        )
    calendar = [_event(row) for row in value["calendar"]]
    sent = []
    for row in value["sent"]:
        item = _fields(row, {"id", "to", "subject", "body"})
        sent.append(
            SentMail(
                _text(item["id"]),
                _addresses(item["to"]),
                _text(item["subject"]),
                _text(item["body"]),
            )
        )
    for table in (inbox, calendar, sent):
        if len({row.id for row in table}) != len(table):
            raise ActionError("Duplicate state row IDs")
    for index, event in enumerate(calendar):
        if any(_overlaps(event, other) for other in calendar[index + 1 :]):
            raise ActionError("Calendar contains overlapping events")
    return State(
        tuple(sorted(inbox, key=lambda row: row.id)),
        tuple(sorted(calendar, key=lambda row: row.id)),
        tuple(sorted(sent, key=lambda row: row.id)),
    )


@dataclass(frozen=True)
class Task:
    id: str
    split: str
    prompt: str
    initial: State
    expected: State

    @classmethod
    def from_record(cls, record: object) -> Task:
        """Validate a trusted task-author record; errors invalidate the task."""
        try:
            value = _fields(record, {"id", "split", "prompt", "initial", "expected"})
            if value["split"] not in ("train", "eval", "fixture"):
                raise ActionError("Split must be train, eval or fixture")
            return cls(
                _text(value["id"]),
                value["split"],
                _text(value["prompt"]),
                _state(value["initial"]),
                _state(value["expected"]),
            )
        except ActionError as exc:
            raise ContractError(str(exc)) from exc

    def to_record(self) -> dict:
        """Return task-author data. Expected state must never enter agent input."""
        return json.loads(json.dumps(asdict(self)))


@dataclass(frozen=True)
class StepResult:
    ok: bool
    value: object
    error: str | None
    steps_remaining: int


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reward: int
    mismatched_tables: tuple[str, ...]
    failed_actions: int
    steps: int
    task_id: str
    task_sha256: str
    verifier_version: str = "workplace-state-v1"


def tool_schemas() -> list[dict]:
    """Return fresh Responses-style tool declarations for the four actions."""
    text = {"type": "string", "minLength": 1, "maxLength": 10000}
    addresses = {
        "type": "array",
        "items": text,
        "minItems": 1,
        "maxItems": 20,
        "uniqueItems": True,
    }
    properties = {
        "read_email": {"email_id": text},
        "list_calendar": {},
        "create_event": {
            "title": text,
            "start": text,
            "duration_minutes": {"type": "integer", "minimum": 1, "maximum": 1440},
            "attendees": addresses,
        },
        "send_email": {"to": addresses, "subject": text, "body": text},
    }
    return copy.deepcopy(
        [
            {
                "type": "function",
                "name": name,
                "description": "Operate on this episode's simulated data only.",
                "parameters": {
                    "type": "object",
                    "properties": fields,
                    "required": list(fields),
                    "additionalProperties": False,
                },
            }
            for name, fields in properties.items()
        ]
    )


class WorkplaceEnv:
    """Single-owner episode. Failed agent actions consume budget and fail grading.

    Unexpected implementation exceptions propagate. Verification closes the episode.
    No real email, calendar, filesystem, model or network tool is invoked.
    """

    def __init__(self, task: Task, *, max_steps: int = 16) -> None:
        if type(max_steps) is not int or not 1 <= max_steps <= 100:
            raise ContractError("max_steps must be an integer from 1 to 100")
        self._task = Task.from_record(task.to_record())
        self._max_steps = max_steps
        self._state = self._task.initial
        self._steps = 0
        self._failed = 0
        self._closed = False
        self._invalid = False
        self._trace: list[dict] = []
        self._task_hash = hashlib.sha256(
            json.dumps(
                self._task.to_record(), sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()

    def reset(self) -> dict:
        """Restore the same task's initial state and clear the episode ledger."""
        self._state = self._task.initial
        self._steps = self._failed = 0
        self._closed = False
        self._invalid = False
        self._trace = []
        return self.observation()

    def observation(self) -> dict:
        """Expose prompt, email index and schemas, excluding the grading target."""
        return {
            "task_id": self._task.id,
            "prompt": self._task.prompt,
            "emails": [
                {"id": row.id, "sender": row.sender, "subject": row.subject}
                for row in self._state.inbox
            ],
            "tools": tool_schemas(),
            "steps_remaining": self._max_steps - self._steps,
        }

    def snapshot(self) -> dict:
        """Return a detached audit copy of the current simulated state."""
        return self._state.to_record()

    def trace(self) -> list[dict]:
        """Return detached action outcomes; this is not the success authority."""
        return copy.deepcopy(self._trace)

    def step(self, name: str, arguments: object) -> StepResult:
        """Apply one atomic action, recording action errors without mutating state."""
        if self._invalid:
            raise RuntimeError(
                "Episode invalidated by a simulator failure; reset required"
            )
        if self._closed or self._steps >= self._max_steps:
            raise EpisodeClosedError(
                "Episode is closed or its action budget is exhausted"
            )
        self._steps += 1
        self._invalid = True
        try:
            value = self._execute(name, arguments)
        except ActionError as exc:
            self._failed += 1
            result = StepResult(False, None, str(exc), self._max_steps - self._steps)
        else:
            result = StepResult(True, value, None, self._max_steps - self._steps)
        self._trace.append(
            copy.deepcopy(
                {"name": name, "arguments": arguments, "result": asdict(result)}
            )
        )
        self._invalid = False
        return result

    def _execute(self, name: str, arguments: object) -> object:
        if name == "read_email":
            args = _fields(arguments, {"email_id"})
            identity = _text(args["email_id"])
            for row in self._state.inbox:
                if row.id == identity:
                    return asdict(row)
            raise ActionError("Unknown email ID")
        if name == "list_calendar":
            _fields(arguments, set())
            return self._state.to_record()["calendar"]
        if name == "create_event":
            args = _fields(
                arguments, {"title", "start", "duration_minutes", "attendees"}
            )
            identity = self._next_id("event", {row.id for row in self._state.calendar})
            event = _event({**args, "id": identity})
            if len(self._state.calendar) >= 1000:
                raise ActionError("Calendar is full")
            if any(_overlaps(event, row) for row in self._state.calendar):
                raise ActionError("Calendar conflict")
            self._state = State(
                self._state.inbox,
                tuple(sorted((*self._state.calendar, event), key=lambda row: row.id)),
                self._state.sent,
            )
            return self._state.to_record()["calendar"][
                next(
                    i
                    for i, row in enumerate(self._state.calendar)
                    if row.id == identity
                )
            ]
        if name == "send_email":
            args = _fields(arguments, {"to", "subject", "body"})
            message = SentMail(
                self._next_id("sent", {row.id for row in self._state.sent}),
                _addresses(args["to"]),
                _text(args["subject"]),
                _text(args["body"]),
            )
            if len(self._state.sent) >= 1000:
                raise ActionError("Sent mailbox is full")
            self._state = State(
                self._state.inbox,
                self._state.calendar,
                tuple(sorted((*self._state.sent, message), key=lambda row: row.id)),
            )
            return {"id": message.id, "status": "simulated_sent"}
        raise ActionError("Unknown tool name")

    @staticmethod
    def _next_id(prefix: str, existing: set[str]) -> str:
        index = 1
        while f"{prefix}-{index}" in existing:
            index += 1
        return f"{prefix}-{index}"

    def verify(self) -> Verdict:
        """Close and grade actual final state; action traces cannot claim success."""
        if self._invalid:
            raise RuntimeError(
                "Simulator failure invalidates the episode; no reward available"
            )
        self._closed = True
        actual, expected = self._state.to_record(), self._task.expected.to_record()
        mismatch = tuple(
            key for key in ("inbox", "calendar", "sent") if actual[key] != expected[key]
        )
        passed = not mismatch and self._failed == 0
        return Verdict(
            passed,
            int(passed),
            mismatch,
            self._failed,
            self._steps,
            self._task.id,
            self._task_hash,
        )


def make_email_calendar_task(seed: int, *, split: str = "fixture") -> Task:
    """Generate a fresh deterministic task; split labels do not grant admission.

    The same seed denotes the same scenario across splits. Callers must partition
    seeds themselves to prevent training/evaluation overlap.
    """
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ContractError("seed must be an integer in [0, 2**32)")
    digest = hashlib.sha256(f"workplace-v1:{seed}".encode()).digest()
    day = datetime(2027, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=int.from_bytes(digest[:2]) % 365
    )
    start = day.replace(hour=9 + digest[2] % 6).strftime("%Y-%m-%dT%H:%M:00Z")
    duration = (30, 45, 60)[digest[3] % 3]
    sender = f"colleague-{seed}@example.test"
    title = f"Planning {seed}"
    subject, body = (
        f"Confirmed: {title}",
        f"Scheduled {title} at {start} for {duration} minutes.",
    )
    initial = {
        "inbox": [
            {
                "id": "mail-1",
                "sender": sender,
                "subject": title,
                "body": f"Create '{title}' at {start} for {duration} minutes, inviting only {sender}. "
                f"Send only me a confirmation with subject '{subject}' and exact body '{body}'.",
            }
        ],
        "calendar": [
            {
                "id": "event-1",
                "title": "Existing appointment",
                "start": day.replace(hour=8).strftime("%Y-%m-%dT%H:%M:00Z"),
                "duration_minutes": 30,
                "attendees": ["owner@example.test"],
            }
        ],
        "sent": [],
    }
    expected = copy.deepcopy(initial)
    expected["calendar"].append(
        {
            "id": "event-2",
            "title": title,
            "start": start,
            "duration_minutes": duration,
            "attendees": [sender],
        }
    )
    expected["sent"].append(
        {"id": "sent-1", "to": [sender], "subject": subject, "body": body}
    )
    return Task.from_record(
        {
            "id": f"email-calendar-v1-{seed}",
            "split": split,
            "prompt": "Read mail-1, schedule the requested meeting and send its requested confirmation. "
            "Preserve existing appointments; make no other changes. Times are UTC.",
            "initial": initial,
            "expected": expected,
        }
    )


def main() -> None:
    """Print a task-author JSON fixture without running an agent or any tools."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--split", choices=("fixture", "train", "eval"), default="fixture"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            make_email_calendar_task(args.seed, split=args.split).to_record(), indent=2
        )
    )


if __name__ == "__main__":
    main()

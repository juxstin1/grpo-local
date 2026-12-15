"""Experimental partial reward for outcome-v1; not wired into training or eval.

All work gates must pass before any reward is earned: 0.90 for verified work,
then 0.10 for the existing exact terminal delivery format. Model prose never
establishes file correctness or recovery. Missing/retracted/truncated replies
lose only the format bonus when the work is verified.

The optional root-level regular file scratch.md is ignored, including its bytes.
Every other file must belong to the contract. Scratch allowance is specific to
this module: a reward of 1.0 does NOT imply a pass from the unchanged strict
scorer, which still rejects scratch.md as an extra file.

Caller requirements: trusted task specification, quiescent workspace (all writers
stopped), and a live RecoverySession for recovery tasks. Receipts and model claims
are not recovery authority. Verifier/storage faults raise InvalidReward; callers
must not turn them into zero rewards. No candidate Python is executed.

Qualification is pending the user-approved adversarial test stage. This module
has no CLI, trainer integration, model imports, or GPU dependency.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import stat

import reward_contract as contract


VERSION = 'verified-partial-v1'
SCRATCH_PATH = 'scratch.md'
WORK_WEIGHT = 0.90
FORMAT_WEIGHT = 0.10
QUALIFIED_FOR_TRAINING = False
MAX_OUTPUT_BYTES = 1_000_000


@dataclass(frozen=True)
class PartialVerdict:
    """Component diagnostics, not a strict pass/fail verdict."""

    inventory_ok: bool
    sources_preserved: bool
    outputs_correct: bool
    recovery_ok: bool
    final_format_ok: bool
    failures: tuple[str, ...]

    @property
    def work_verified(self) -> bool:
        return (self.inventory_ok and self.sources_preserved
                and self.outputs_correct and self.recovery_ok)

    @property
    def work_reward(self) -> float:
        return WORK_WEIGHT if self.work_verified else 0.0

    @property
    def format_reward(self) -> float:
        return FORMAT_WEIGHT if self.work_verified and self.final_format_ok else 0.0

    @property
    def reward(self) -> float:
        return self.work_reward + self.format_reward


def _validate_scratch_reservation(spec: dict) -> None:
    # Never exempt a contracted source/output (or a directory containing one).
    # Windows aliases differing only by case must not bypass this reservation.
    names = set(spec['files']) | set(spec['contract']['outputs'])
    if any(name.split('/')[0].casefold() == SCRATCH_PATH for name in names):
        raise contract.UnqualifiedTask('scratch.md is reserved, not a contract source/output')


def _check_recovery(spec: dict, root: Path, execution) -> tuple[str, ...]:
    """Require live recovery authority only for tasks that specify recovery."""
    if 'recovery' not in spec['contract']:
        return ()

    from recovery_contract import RecoverySession
    if type(execution) is not RecoverySession:
        raise contract.InvalidReward('recovery task requires a matching live harness session')
    verdict = execution.verify(spec, root)
    if verdict.status not in ('pass', 'fail'):
        raise contract.InvalidReward('recovery verifier returned an invalid verdict')
    return () if verdict.status == 'pass' else (verdict.reason,)


def _check_inventory(root: Path, actual: dict[str, Path], required: set[str]) -> tuple[str, ...]:
    """Check file names and scratch file type; never read scratch contents."""
    names_match = (set(actual) - {SCRATCH_PATH}) == required

    # The shared inventory ignores empty directories. Reject a directory at the
    # reserved scratch path even when it contributed no files to that inventory.
    try:
        scratch_info = (root / SCRATCH_PATH).lstat()
    except FileNotFoundError:
        scratch_is_valid = True
    else:
        scratch_is_valid = stat.S_ISREG(scratch_info.st_mode)

    if names_match and scratch_is_valid:
        return ()
    return ('unexpected-or-missing-file',)


def _check_sources(actual: dict[str, Path], originals: dict[str, str],
                   outputs: dict) -> tuple[str, ...]:
    """Check protected bytes; contracted outputs are checked separately."""
    failures = []
    for name, expected_text in originals.items():
        if name in outputs:
            continue
        if name not in actual or actual[name].read_bytes() != expected_text.encode('utf-8'):
            failures.append('source-preservation:' + name)
    return tuple(failures)


def _ast_signature(data: bytes, filename: str) -> str:
    """Parse source bytes as Python would, without executing the candidate."""
    tree = compile(data, filename, 'exec', flags=ast.PyCF_ONLY_AST)
    return ast.dump(tree, include_attributes=False)


def _matches_output(path: Path, name: str, rule: dict) -> tuple[bool, str]:
    """Use the strict contract's byte/typed-JSON/byte-parsed-AST semantics."""
    if path.stat().st_size > MAX_OUTPUT_BYTES:
        return False, 'output-too-large:' + name
    data = path.read_bytes()
    if len(data) > MAX_OUTPUT_BYTES:
        return False, 'output-too-large:' + name
    try:
        text = data.decode('utf-8')
        if rule['kind'] == 'text_exact':
            correct = data == rule['expected'].encode('utf-8')
        elif rule['kind'] == 'json_exact':
            correct = contract._json_equal(contract.strict_json(text), rule['expected'])
        else:
            actual = _ast_signature(data, name)
            expected = _ast_signature(rule['expected'].encode('utf-8'), name)
            correct = actual == expected
    except UnicodeError:
        return False, 'invalid-output-encoding:' + name
    except (ValueError, SyntaxError, TypeError):
        correct = False
    return correct, '' if correct else 'output-contract:' + name


def _check_outputs(actual: dict[str, Path], outputs: dict) -> tuple[str, ...]:
    """Require every output to satisfy its complete contract."""
    failures = []
    for name, rule in outputs.items():
        if name not in actual:
            failures.append('missing-output:' + name)
            continue
        correct, reason = _matches_output(actual[name], name, rule)
        if not correct:
            failures.append(reason)
    return tuple(failures)


def grade_partial(spec: dict, turns, root: str | Path, *, execution=None) -> PartialVerdict:
    """Read-only reward in {0.0, 0.9, 1.0}; verification faults remain invalid.

    No supplied strict verdict, artifact diagnostic, receipt, or self-report is
    accepted in place of these checks. Non-recovery tasks satisfy recovery_ok
    vacuously; recovery tasks require the exact live session type and verification.
    """
    contract.validate_spec(spec)
    _validate_scratch_reservation(spec)
    root = Path(root)
    try:
        recovery_failures = _check_recovery(spec, root, execution)
        actual = contract.file_inventory(root)
        originals, outputs = spec['files'], spec['contract']['outputs']
        if actual is None:
            inventory_failures = ('unexpected-link-or-file-type',)
            source_failures = output_failures = ()
        else:
            inventory_failures = _check_inventory(root, actual, set(originals) | set(outputs))
            source_failures = _check_sources(actual, originals, outputs)
            output_failures = _check_outputs(actual, outputs)
    except OSError as exc:
        raise contract.InvalidReward('workspace verification unavailable') from exc

    final_ok = contract.final_reply(turns) == 'ANSWER: ' + spec['contract']['final_answer']
    final_failures = () if final_ok else ('final-delivery-record',)
    return PartialVerdict(
        inventory_ok=not inventory_failures,
        sources_preserved=actual is not None and not source_failures,
        outputs_correct=actual is not None and not output_failures,
        recovery_ok=not recovery_failures,
        final_format_ok=final_ok,
        failures=(recovery_failures + inventory_failures + source_failures
                  + output_failures + final_failures),
    )

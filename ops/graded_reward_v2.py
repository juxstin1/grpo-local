"""Verified partial reward with final-line-v2; not wired into training or eval.

Reuse v1's entire 0.90 work verification, including its scratch allowance and live
recovery requirement. Replace only the format flag/failure and thus the 0.10
bonus. Failed work still earns zero. Verifier faults still propagate as invalid.
"""
from dataclasses import replace

import graded_reward as legacy
from final_line_v2 import final_format_ok

VERSION = 'verified-partial-final-line-v2'
QUALIFIED_FOR_TRAINING = False
WORK_WEIGHT = legacy.WORK_WEIGHT
FORMAT_WEIGHT = legacy.FORMAT_WEIGHT


def grade_partial(spec, turns, root, *, execution=None):
    previous = legacy.grade_partial(spec, turns, root, execution=execution)
    final_ok = final_format_ok(turns, spec['contract']['final_answer'])
    work_failures = tuple(reason for reason in previous.failures
                          if reason != 'final-delivery-record')
    failures = work_failures + (() if final_ok else ('final-delivery-record',))
    return replace(previous, final_format_ok=final_ok, failures=failures)

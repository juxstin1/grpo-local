"""Experimental v3 format bonus; frozen v1 verified-work reward is unchanged."""
from dataclasses import replace

import graded_reward as legacy
import reward_contract as contract
from final_line_v3 import final_format_ok

VERSION = 'verified-partial-final-line-v3'
QUALIFIED_FOR_TRAINING = False
WORK_WEIGHT = legacy.WORK_WEIGHT
FORMAT_WEIGHT = legacy.FORMAT_WEIGHT


def grade_partial(spec, turns, root, *, execution=None):
    contract.validate_spec(spec)
    # Validate reply types and mirror equality before v1 can inspect the reply.
    final_ok = final_format_ok(turns, spec['contract']['final_answer'])
    previous = legacy.grade_partial(spec, turns, root, execution=execution)
    work_failures = tuple(reason for reason in previous.failures
                          if reason != 'final-delivery-record')
    failures = work_failures + (() if final_ok else ('final-delivery-record',))
    return replace(previous, final_format_ok=final_ok, failures=failures)

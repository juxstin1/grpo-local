"""Training reward: frozen verified-work gates plus final-line-v4 delivery."""
from dataclasses import replace
import graded_reward as legacy
import reward_contract as contract
from final_line_v4 import final_format_ok

VERSION = 'verified-partial-final-line-v4'
WORK_WEIGHT = legacy.WORK_WEIGHT
FORMAT_WEIGHT = legacy.FORMAT_WEIGHT


def grade_partial(spec, turns, root, *, execution=None):
    contract.validate_spec(spec)
    final_ok = final_format_ok(turns, spec['contract']['final_answer'])
    previous = legacy.grade_partial(spec, turns, root, execution=execution)
    failures = tuple(x for x in previous.failures if x != 'final-delivery-record')
    return replace(previous, final_format_ok=final_ok,
                   failures=failures + (() if final_ok else ('final-delivery-record',)))

"""Unchanged verified-work gates; explicit v5 edge-tag delivery cleanup."""
from dataclasses import replace
import graded_reward_v4 as frozen
from final_line_v5 import final_format_ok

VERSION = 'verified-partial-final-line-v5-leading-cleanup'
WORK_WEIGHT = frozen.WORK_WEIGHT
FORMAT_WEIGHT = frozen.FORMAT_WEIGHT


def grade_partial(spec, turns, root, *, execution=None):
    previous = frozen.grade_partial(spec, turns, root, execution=execution)
    final_ok = final_format_ok(turns, spec['contract']['final_answer'])
    failures = tuple(x for x in previous.failures if x != 'final-delivery-record')
    return replace(previous, final_format_ok=final_ok,
        failures=failures + (() if final_ok else ('final-delivery-record',)))

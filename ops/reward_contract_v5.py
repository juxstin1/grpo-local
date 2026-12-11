"""Strict v5 counterpart of the training edge-tag normalization policy."""
from types import SimpleNamespace
import reward_contract as legacy
from final_line_v5 import last_delivery_line, matches_required_line

VERSION = 'final-line-v5-leading-cleanup'


def grade(spec, turns, root, *, execution=None):
    legacy.validate_spec(spec)
    line = last_delivery_line(turns)
    delivery = line if matches_required_line(line, spec['contract']['final_answer']) else '[v5 mismatch]'
    view = SimpleNamespace(content=delivery, resp_text=delivery, action=None, extra=(), truncated=False)
    return legacy.grade(spec, [view], root, execution=execution)

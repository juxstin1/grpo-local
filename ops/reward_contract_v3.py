"""Versioned strict delivery rule; reuse all frozen v1 work/recovery checks."""
from types import SimpleNamespace

import reward_contract as legacy
from final_line_v3 import last_delivery_line, matches_required_line

VERSION = 'final-line-v3'
QUALIFIED_FOR_TRAINING = False


def grade(spec, turns, root, *, execution=None):
    legacy.validate_spec(spec)
    line = last_delivery_line(turns)
    delivery = (line if matches_required_line(line, spec['contract']['final_answer'])
                else '[final-line-v3 format mismatch]')
    # The validated candidate contains no thinking markers. The old verifier
    # sees only this internal delivery view; original turns remain untouched.
    view = SimpleNamespace(content=delivery, resp_text=delivery,
                           action=None, extra=(), truncated=False)
    return legacy.grade(spec, [view], root, execution=execution)

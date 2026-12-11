"""Strict final-line-v2 entry point; existing outcome-v1 verifier is unchanged.

An internal delivery-only view adapts the new format rule to the old verifier.
Only an actually matching terminal line can enter that view as a valid delivery.
Original turns and saved verdicts are never changed. All original recovery,
inventory, source and output checks still execute in the original verifier.
"""
from types import SimpleNamespace

import reward_contract as legacy
from final_line_v2 import last_delivery_line, matches_required_line

VERSION = 'final-line-v2'
QUALIFIED_FOR_TRAINING = False


def grade(spec, turns, root, *, execution=None):
    legacy.validate_spec(spec)
    line = last_delivery_line(turns)
    if matches_required_line(line, spec['contract']['final_answer']):
        # The line is already outside any thinking block. Mark that boundary in
        # this internal view so v1 does not reinterpret a literal '<think>' in
        # an otherwise valid answer. No accepted line can contain '</think>':
        # last_delivery_line has already selected text after its final occurrence.
        delivery = '</think>' + line
    else:
        # Never let v1's whole-reply strip() accept a v2 leading-space failure.
        # Empty delivery preserves v1's no-complete-final-reply classification.
        delivery = '' if line is None else '[final-line-v2 format mismatch]'
    view = SimpleNamespace(resp_text=delivery, content=delivery,
                           action=None, extra=(), truncated=False)
    return legacy.grade(spec, [view], root, execution=execution)

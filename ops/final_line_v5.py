"""Explicit edge-tag cleanup followed by the frozen v4 delivery checks."""
from types import SimpleNamespace
from final_line_v3 import reply_text, matches_required_line
import final_line_v4 as frozen
from reply_cleanup_v1 import clean_reply

VERSION = 'final-line-v5-leading-cleanup'


def last_delivery_line(turns):
    if not turns:
        return None
    turn = turns[-1]
    # Validate the untouched mirrors first: cleanup cannot conceal record corruption.
    text = clean_reply(reply_text(turn))
    view = SimpleNamespace(content=text, resp_text=text,
        action=getattr(turn, 'action', None), extra=getattr(turn, 'extra', ()),
        truncated=getattr(turn, 'truncated', False))
    return frozen.last_delivery_line([view])


def final_format_ok(turns, final_answer):
    return matches_required_line(last_delivery_line(turns), final_answer)

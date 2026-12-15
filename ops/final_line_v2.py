"""Shared final-line-v2 protocol; no artifact checks or phrase grading."""
from __future__ import annotations

import re

VERSION = 'final-line-v2'


def last_delivery_line(turns) -> str | None:
    """Return the last nonblank line of the complete terminal reply.

    Retain the v1 action/truncation and thinking-boundary guards, but never strip
    leading whitespace from the reply or its delivery line. LF, CRLF and CR are
    line boundaries. Only trailing whitespace (str.rstrip) is removed per line;
    whitespace-only lines after delivery are ignored. Earlier turns never count.
    """
    if not turns:
        return None
    turn = turns[-1]
    if (getattr(turn, 'action', None) is not None
            or getattr(turn, 'extra', None) or getattr(turn, 'truncated', False)):
        return None
    text = getattr(turn, 'resp_text', '') or getattr(turn, 'content', '') or ''
    if '</think>' in text:
        text = text.rsplit('</think>', 1)[1]
    elif '<think>' in text:
        return None
    for line in reversed(re.split(r'\r\n|\r|\n', text)):
        candidate = line.rstrip()
        if candidate:
            return candidate
    return None


def matches_required_line(line: str | None, final_answer: str) -> bool:
    """Compare UTF-8 bytes exactly; no leading trim or Unicode normalization."""
    if line is None:
        return False
    try:
        return line.encode('utf-8') == ('ANSWER: ' + final_answer).encode('utf-8')
    except UnicodeError:
        return False


def final_format_ok(turns, final_answer: str) -> bool:
    return matches_required_line(last_delivery_line(turns), final_answer)

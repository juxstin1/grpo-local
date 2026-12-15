"""v3 syntax checks, with uniqueness restricted to standalone answer records."""
from final_line_v3 import reply_text, thinking_balanced, matches_required_line

VERSION = 'final-line-v4'


def last_delivery_line(turns):
    if not turns:
        return None
    turn = turns[-1]
    text = reply_text(turn)
    if (getattr(turn, 'action', None) is not None or getattr(turn, 'extra', None)
            or getattr(turn, 'truncated', False)):
        return None
    if not thinking_balanced(text) or '<tool_call>' in text or '</tool_call>' in text:
        return None
    # A leading reasoning block is a channel boundary, even when its closing
    # token and the first visible character share a physical line. Retain the
    # reasoning lines for duplicate detection; never search past arbitrary tags.
    if text.startswith('<think>'):
        reasoning, visible = text[len('<think>'):].split('</think>', 1)
        if '<think>' in visible or '</think>' in visible or not visible.strip():
            return None
        text = reasoning + '\n' + visible
    elif '<think>' in text or '</think>' in text:
        return None
    lines = text.splitlines()
    while lines and not lines[-1].rstrip():
        lines.pop()
    if not lines or not thinking_balanced(text):
        return None
    # Whitespace/case variants of a standalone record still count as duplicates.
    # Inline mentions (including quoted task instructions) are ordinary prose.
    if any(''.join(line.split()).lower().startswith('answer:') for line in lines[:-1]):
        return None
    candidate = lines[-1].rstrip()
    if '<think>' in candidate or '</think>' in candidate:
        return None
    return candidate


def final_format_ok(turns, final_answer):
    return matches_required_line(last_delivery_line(turns), final_answer)

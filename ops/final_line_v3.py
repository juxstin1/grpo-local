"""Raw final-reply validation shared by the two offline v3 scorers.

Content is canonical; resp_text must be its exact UTF-8 mirror. Nothing is
removed from the reply before answer uniqueness or thinking syntax is checked.
"""
from reward_contract import InvalidReward

VERSION = 'final-line-v3'
OPEN_TAG = '<think>'
CLOSE_TAG = '</think>'


def reply_text(turn) -> str:
    """Reject malformed or inconsistent records instead of selecting a fallback."""
    encoded = {}
    for field in ('content', 'resp_text'):
        value = getattr(turn, field, None)
        if not isinstance(value, str):
            raise InvalidReward('final-reply-field-not-string: ' + field)
        try:
            encoded[field] = value.encode('utf-8')
        except UnicodeError as exc:
            raise InvalidReward('final-reply-field-not-utf8: ' + field) from exc
    if encoded['content'] != encoded['resp_text']:
        raise InvalidReward('final-reply-fields-disagree')
    return turn.content


def thinking_balanced(text: str) -> bool:
    """Accept only balanced, non-nested literal blocks; never delete their text."""
    position = 0
    inside = False
    while True:
        opening = text.find(OPEN_TAG, position)
        closing = text.find(CLOSE_TAG, position)
        if opening == -1 and closing == -1:
            return not inside
        if opening != -1 and (closing == -1 or opening < closing):
            if inside:
                return False
            inside = True
            position = opening + len(OPEN_TAG)
        else:
            if not inside:
                return False
            inside = False
            position = closing + len(CLOSE_TAG)


def last_delivery_line(turns) -> str | None:
    """Return the sole eligible answer line, without altering the original turns."""
    if not turns:
        return None
    turn = turns[-1]
    text = reply_text(turn)
    if (getattr(turn, 'action', None) is not None
            or getattr(turn, 'extra', None) or getattr(turn, 'truncated', False)):
        return None
    lines = text.splitlines()
    while lines and not lines[-1].rstrip():
        lines.pop()
    if not lines:
        return None
    candidate = lines[-1].rstrip()
    if any('answer:' in ''.join(line.split()).lower() for line in lines[:-1]):
        return None
    if OPEN_TAG in candidate or CLOSE_TAG in candidate:
        return None
    if not thinking_balanced(text):
        return None
    return candidate


def matches_required_line(line: str | None, final_answer: str) -> bool:
    """Compare exact UTF-8 bytes, preserving leading and internal whitespace."""
    if line is None:
        return False
    try:
        return line.encode('utf-8') == ('ANSWER: ' + final_answer).encode('utf-8')
    except UnicodeError:
        return False


def final_format_ok(turns, final_answer: str) -> bool:
    return matches_required_line(last_delivery_line(turns), final_answer)

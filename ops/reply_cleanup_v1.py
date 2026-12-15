"""Remove stray leading thinking tags, preserving substantive blocks and raw callers."""

VERSION = 'stray-leading-tags-v1'
OPEN = '<think>'
CLOSE = '</think>'
def clean_reply(text):
    """Only leading tags authorize adjacent whitespace removal; ordinary text stays exact.

    A nonempty matched thinking block stays intact for the existing channel parser.
    Empty leading blocks and unmatched leading tags are presentation noise
    in the explicitly thinking-off policy. Interior/trailing tags are untouched.
    """
    while True:
        before = text
        left = text.lstrip()
        if left.startswith(CLOSE):
            text = left[len(CLOSE):].lstrip()
        elif left.startswith(OPEN):
            end = left.find(CLOSE, len(OPEN))
            if end == -1:
                text = left[len(OPEN):].lstrip()
            elif not left[len(OPEN):end].strip():
                text = left[end + len(CLOSE):].lstrip()
        if text == before:
            return text

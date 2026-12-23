"""Text normalisation used for every disagreement figure in this study.

Rules, applied in order: lower case; curly quotes to straight; every character
that is not a letter, digit, apostrophe or space becomes a space; apostrophes at
word edges are dropped; whitespace is collapsed. Numbers are left as written, so
"5" and "five" count as different words. MINDS-14 transcripts mostly spell
numbers out, so this choice can only raise the disagreement, never hide it.
"""

import re

_NON_WORD = re.compile(r"[^a-z0-9' ]+")
_EDGE_APOS = re.compile(r"(?<![a-z0-9])'|'(?![a-z0-9])")
_SPACE = re.compile(r"\s+")


def normalise(text: str) -> str:
    t = text.lower().replace("’", "'").replace("‘", "'")
    t = _NON_WORD.sub(" ", t)
    t = _EDGE_APOS.sub(" ", t)
    return _SPACE.sub(" ", t).strip()


def split_sentences(text: str) -> list[str]:
    """Split a reply into sentences on . ! ? followed by space or end."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]

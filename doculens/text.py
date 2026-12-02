"""Shared text normalisation.

One conservative stemmer, used by every component that compares a question to
document text: the extractive generator, the grounding check, the table agent's
column and row matching, and the router's corpus affinity.

Without it, "epochs" does not match "epoch", "improved" does not match
"improve", and "decreases" does not match "decrease" - and since those matches
are what the relevance, grounding and routing scores are built from, the whole
pipeline quietly loses recall on ordinary English inflection.

The rules are deliberately cautious. An aggressive stemmer would turn "rating"
into "rat" and "pruning" into "prun" while also mangling technical tokens like
"IP54" or "FY25", so suffixes are only stripped when a reasonable stem survives,
and tokens containing digits are never touched.
"""

from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9.%$/\-]*")

MIN_STEM = 4

# Phase 1: inflectional suffixes. Order matters - longer first.
INFLECTIONS: tuple[tuple[str, str], ...] = (
    ("sses", "ss"),
    ("ies", "y"),
    ("ing", ""),
    ("ed", ""),
    ("ly", ""),
    ("s", ""),
)

# A stem ending in one of these doubled is collapsed after stripping ing/ed, so
# "overfitting" and "overfit" land on the same form.
DOUBLES = tuple(c * 2 for c in "bdfgmnprt")


def _strip(token: str, suffix: str, replacement: str) -> str | None:
    if not token.endswith(suffix) or len(token) <= len(suffix):
        return None
    candidate = token[: -len(suffix)] + replacement
    return candidate if len(candidate) >= MIN_STEM else None


def stem(token: str) -> str:
    """Reduce a token to a comparison form.

    Two phases, because one pass cannot make "values" and "value" agree: plural
    and tense suffixes come off first, then a trailing silent "e". Applying both
    in sequence gives values -> value -> valu and value -> valu.

    Tokens containing digits are returned unchanged: "81.7", "IP54" and "FY25"
    are identifiers, and trimming a character changes what they mean rather than
    how they are inflected.
    """
    if any(ch.isdigit() for ch in token):
        return token

    for suffix, replacement in INFLECTIONS:
        candidate = _strip(token, suffix, replacement)
        if candidate is None:
            continue
        if suffix in ("ing", "ed") and candidate.endswith(DOUBLES):
            collapsed = candidate[:-1]
            if len(collapsed) >= MIN_STEM:
                candidate = collapsed
        token = candidate
        break

    if token.endswith("e"):
        candidate = _strip(token, "e", "")
        if candidate is not None:
            token = candidate
    return token


TRAILING = ".-/%$"


def tokens(text: str, stopwords: set[str] | None = None, min_len: int = 2) -> set[str]:
    """Stemmed content tokens of a string.

    The token pattern keeps "." and "-" inside a token so that "81.7", "3.3 V"
    and "sk-live-..." survive intact. The cost is that a word at the end of a
    sentence keeps its full stop, so "enclosure." never matches "enclosure" -
    which silently breaks every overlap score in the system. Trailing
    punctuation is therefore stripped after matching, while internal punctuation
    is left alone.
    """
    stopwords = stopwords or frozenset()
    out: set[str] = set()
    for raw in TOKEN_RE.findall(text.lower()):
        raw = raw.rstrip(TRAILING)
        if not raw or raw in stopwords or len(raw) < min_len:
            continue
        s = stem(raw)
        if s in stopwords:
            continue
        out.add(s)
    return out


STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were", "for", "on",
    "at", "by", "with", "as", "that", "this", "it", "its", "from", "be", "been", "has", "have",
    "had", "which", "than", "then", "but", "not", "no", "only", "also", "per", "into", "after",
    "before", "because", "so", "if", "when", "while", "does", "do", "did", "there", "their",
    "what", "why", "who", "how", "much", "many", "according", "us", "we", "i", "you", "they",
    # Modals and quantifiers. These carry no topic, but a question like "who
    # should I contact" shares "should" with half the manual, which is enough
    # for an unrelated sentence to look relevant.
    "should", "would", "could", "shall", "will", "can", "may", "might", "must",
    "about", "some", "any", "each", "every", "other", "more", "most", "such", "very",
    "just", "them", "these", "those", "being", "over", "under", "between", "during", "both",
}

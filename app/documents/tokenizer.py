"""Split text into search words, for any script."""

from __future__ import annotations

import re
import sys
import unicodedata
from functools import lru_cache
from typing import List

# Chinese, Japanese, Korean, Thai, Lao, Khmer and Burmese. These are written
# without spaces between words (or, for Korean, with particles attached), so
# they are matched as overlapping pairs of characters.
_UNSPACED = (
    "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf"
    "\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U0003ffff"
)
UNSPACED_SCRIPT = re.compile(f"[{_UNSPACED}]")


def _mark_ranges() -> str:
    """All combining marks as a regex range.

    \\w does not match them, and without them every Hindi, Tamil or Bengali
    word would be cut at its vowel signs.
    """
    ranges, start = [], None
    for code in range(sys.maxunicode + 1):
        if unicodedata.category(chr(code)).startswith("M"):
            start = code if start is None else start
        elif start is not None:
            ranges.append(f"{chr(start)}-{chr(code - 1)}")
            start = None
    return "".join(ranges)


_TOKEN = re.compile(f"[{_UNSPACED}]+|(?:(?![{_UNSPACED}])[\\w{_mark_ranges()}])+")
_LATIN_ACCENTS = re.compile("(?<=[a-z])[\u0300-\u036f]+")
_CONTRACTION = re.compile(r"['\u2019](?:s|t|re|ve|ll|d|m)\b")

# Question words and glue words only. Without this list "what is the ..." would
# match every English passage and a search could never come back empty.
_STOPWORDS = frozenset(
    """
    a about an and any are as at be been being but by can could did do does doing don
    for from had has have he her his how i if in into is isn it its let ll me my no not
    of on or our please s she should so some t tell than that the their them then there
    these they this those to us was we were what when where which who whom whose why
    will with would you your
    al con como cual cuales de del donde el en es esta este la las lo los para pero por que
    se si sin son su sus un una uno unos y
    au aux avec ce ces cette dans des du elle est et il ils je l d le les leur mais ne nous
    ou par pas pour qu quel quelle qui sa ses son sont sur une vous
    als auf aus bei bin das dem den der die ein eine einem einen einer eines er fur hat ich
    im ist kann mit nach nicht oder sie sind und von vom war was wie wir wo zu zum zur
    ao aos com da das do dos e em na nas nao no nos o os ou pela pelo quais qual quando sao
    um uma che chi cosa della delle di gli il nel nella ogni per piu quale sono
    """.split()
)


def tokenize(text: str) -> List[str]:
    if text.isascii():
        # Same result as below, several times faster. Every passage is
        # tokenised on every search.
        words = re.findall(r"\w+", _CONTRACTION.sub("", text.lower()))
        return [_stem(word) for word in words if word not in _STOPWORDS]
    text = unicodedata.normalize("NFKC", text).lower().replace("\u200c", "").replace("\u200d", "")
    text = _CONTRACTION.sub("", text)
    # Accents are optional when people type a query, but only on Latin letters:
    # in other scripts the marks are part of the word.
    text = _LATIN_ACCENTS.sub("", unicodedata.normalize("NFD", text))
    text = unicodedata.normalize("NFC", text)
    tokens: List[str] = []
    for word in _TOKEN.findall(text):
        if UNSPACED_SCRIPT.match(word):
            tokens.extend(word[i : i + 2] for i in range(max(1, len(word) - 1)))
        elif word not in _STOPWORDS:
            tokens.append(_stem(word))
    return tokens


@lru_cache(maxsize=50_000)
def _stem(word: str) -> str:
    """Drop common English endings so "refunds" and "refunded" meet "refund"."""
    if len(word) <= 3 or not (word.isascii() and word.isalpha()):
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for ending in ("ing", "ed"):
        root = word[: -len(ending)]
        if word.endswith(ending) and len(root) >= 3 and re.search("[aeiouy]", root):
            if root[-1] == root[-2] and root[-1] not in "aeiou":
                root = root[:-1]
            return root
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word

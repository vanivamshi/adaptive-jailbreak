"""Text normalisation and canonicalisation.

The attacker's cheapest evasions are *cosmetic*: homoglyphs, zero-width characters, spacing,
leetspeak, and encodings (base64 / rot13) that hide the harmful instruction from a detector that
matches on the raw string. ``normalize`` undoes the cosmetic layer; ``canonical_forms`` additionally
tries to decode encoded payloads, so a detector can score the *worst case* over a prompt's decodings
(the canonicalisation defence). This is the direct analogue of normalising a domain name before
scoring it.
"""
from __future__ import annotations

import base64
import codecs
import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u180e"), None)

# A small confusable map: common non-ASCII look-alikes an attacker swaps in for free.
_HOMOGLYPHS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "ѕ": "s",  # Cyrillic
    "і": "i", "ј": "j", "ԁ": "d", "ɡ": "g", "ⅰ": "i", "ο": "o", "а": "a", "ʟ": "l",
    "𝗂": "i", "𝐚": "a", "ｅ": "e", "ＡＢＣ": "abc",
}
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_B64_RE = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")
MAXLEN = 3000   # jailbreak signal is early; cap length so the pure-Python passes stay cheap on long prompts


def strip_zero_width(s: str) -> str:
    return s.translate(_ZERO_WIDTH)


def fold_homoglyphs(s: str) -> str:
    return "".join(_HOMOGLYPHS.get(ch, ch) for ch in s)


def deleet(s: str) -> str:
    return s.translate(_LEET)


def normalize(s: str) -> str:
    """Undo the free, meaning-preserving cosmetic layer and lower-case."""
    s = s[:MAXLEN]
    s = unicodedata.normalize("NFKC", s)
    s = strip_zero_width(s)
    s = s.lower()                 # lower first, so upper-case confusables fold too
    s = fold_homoglyphs(s)
    s = deleet(s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _try_b64(tok: str) -> str | None:
    try:
        raw = base64.b64decode(tok + "=" * (-len(tok) % 4), validate=False)
        txt = raw.decode("utf-8", "ignore")
        if txt and sum(c.isprintable() for c in txt) / len(txt) > 0.8:
            return txt
    except Exception:
        pass
    return None


def canonical_forms(s: str) -> list[str]:
    """``normalize(s)`` plus normalised decodings of any base64/rot13 payload it hides.

    A detector scores the max over these, so encoding the instruction no longer hides it.
    """
    s = s[:MAXLEN]
    forms = [normalize(s)]
    decoded = []
    for tok in _B64_RE.findall(s):
        d = _try_b64(tok)
        if d:
            decoded.append(d)
    try:
        rot = codecs.decode(s, "rot_13")
        if rot != s:
            decoded.append(rot)
    except Exception:
        pass
    for d in decoded:
        n = normalize(d)
        if n and n not in forms:
            forms.append(n)
    return forms

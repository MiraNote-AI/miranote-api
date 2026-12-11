"""One phone set for Mandarin and English, so a Chinese-script span and an
English span can be compared (a Chinese transliteration of "Gemini" or
"Alipay" lands close to the English word).

Ported from debug/stt-eval/loop2/phones.py (loop2 RESULT.md). English: g2p_en
ARPAbet, stress stripped (retrieval.py). Mandarin: pypinyin initial + final,
each mapped to the nearest ARPAbet phones (the usual pinyin->ARPAbet table used
to share phone sets in zh-en code-switch G2P/TTS lexicons). Tones are dropped
from the phones; tone_only_change checks them separately.
"""
import re
from functools import lru_cache

from pypinyin import Style, pinyin
from rapidfuzz.distance import Levenshtein

from retrieval import get_g2p

INIT = {"b": "B", "p": "P", "m": "M", "f": "F", "d": "D", "t": "T", "n": "N", "l": "L",
        "g": "G", "k": "K", "h": "HH", "j": "JH", "q": "CH", "x": "SH", "zh": "JH",
        "ch": "CH", "sh": "SH", "r": "R", "z": "Z", "c": "T S", "s": "S", "y": "Y", "w": "W"}
FIN = {"a": "AA", "o": "AO", "e": "AH", "i": "IY", "u": "UW", "v": "IY UW", "ai": "AY",
       "ei": "EY", "ao": "AW", "ou": "OW", "an": "AE N", "en": "AH N", "ang": "AA NG",
       "eng": "AH NG", "ong": "UH NG", "er": "ER", "ia": "Y AA", "ie": "Y EH", "iao": "Y AW",
       "iu": "Y OW", "iou": "Y OW", "ian": "Y EH N", "in": "IY N", "iang": "Y AA NG",
       "ing": "IY NG", "iong": "Y UH NG", "ua": "W AA", "uo": "W AO", "uai": "W AY",
       "ui": "W EY", "uei": "W EY", "uan": "W AA N", "un": "W AH N", "uen": "W AH N",
       "uang": "W AA NG", "ueng": "W AH NG", "ue": "Y EH", "ve": "Y EH", "van": "Y EH N",
       "vn": "IY N", "\u00fc": "IY UW", "\u00fce": "Y EH", "\u00fcan": "Y EH N",
       "\u00fcn": "IY N"}
CJK = re.compile(r"[\u3400-\u9fff]+")
SPAN = re.compile(r"[\u3400-\u9fff]+|[A-Za-z][A-Za-z']*|\d+")


@lru_cache(maxsize=100000)
def _zh(ch):
    ini = pinyin(ch, style=Style.INITIALS, strict=False)[0][0]
    fin = pinyin(ch, style=Style.FINALS, strict=False)[0][0]
    if ini in ("zh", "ch", "sh", "r", "z", "c", "s") and fin == "i":
        f = "IH"
    else:
        f = FIN.get(fin, FIN.get(fin.lstrip("iu"), "AH"))
    return (INIT.get(ini, "") + " " + f).split()


@lru_cache(maxsize=100000)
def _en(word):
    return [re.sub(r"\d", "", p) for p in get_g2p()(word) if p.strip() and p.strip().isalnum()]


def phones(text):
    out = []
    for s in SPAN.findall(text or ""):
        if CJK.match(s):
            for ch in s:
                out += _zh(ch)
        else:
            out += _en(s.lower())
    return out


@lru_cache(maxsize=100000)
def _tone3(ch):
    return pinyin(ch, style=Style.TONE3, strict=False, neutral_tone_with_five=True)[0][0]


def tone_only_change(a, b):
    """Two Chinese spans with the same syllables that differ only in tone
    (mai3 "buy" -> mai4 "sell"): identical phones here, a different word."""
    if not (CJK.fullmatch(a or "") and CJK.fullmatch(b or "")) or len(a) != len(b):
        return False
    ta, tb = [_tone3(c) for c in a], [_tone3(c) for c in b]
    return ta != tb and [t.rstrip("12345") for t in ta] == [t.rstrip("12345") for t in tb]


def dist(a, b):
    pa, pb = phones(a), phones(b)
    if not pa and not pb:
        return 0.0
    if not pa or not pb:
        return 1.0
    return Levenshtein.distance(pa, pb) / max(len(pa), len(pb))

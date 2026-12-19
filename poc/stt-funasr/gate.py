"""Phonetically gated merge of the context decode (h1) into the no-context
decode (h0). Ported from debug/stt-eval/loop2/gate.py (loop2 RESULT.md, step 4).

Why: free-form context made Qwen3-ASR translate code-switched speech into
English and copy history into short clips (loop2 LOG e2/e3). Published fixes
keep the audio-grounded first pass and admit a context-driven change only after
a verify step against what was heard: DeRAGEC (2506.07510), RLLM-CF
(2505.24347), PY-GEC (2409.13262).
Here: align h0 and h1 on normalised tokens; for each differing span, take h1's
version only if both spans are short (<= maxlen tokens) and their phonetic
distance (shared pinyin->ARPAbet phone set, phones.py) is <= thr. Pure
insertions and deletions are never taken. So context can fix how a word is
spelled (entities, English terms), never what was said.

Sound-alike is not same-meaning, so a replacement is also refused when it
changes a word that carries the meaning on its own: a negation (can -> can't,
bu4), a number (15 -> 50, thirteen -> thirty, si4 -> shi2) or a pronoun
(he -> she), or when it only changes Chinese tones (mai3 "buy" -> mai4
"sell"). Tones are dropped in the phone comparison, so this is checked apart.
"""
import difflib
import re

from phones import dist as phon_dist
from phones import tone_only_change

# Units (gate.units keys) whose change alters what was said, whatever it
# sounds like. CJK: bu4 mei2 wu2 wei4 bie2; ling2..yi4 and liang3; wo3 ni3
# nin2. The three written forms of ta1 (he/she/it) sound the same, so the
# audio cannot tell them apart and a swap between them is not a change.
# English "i" is left out: it is also the letter ("A I" -> "AI").
NEGATIONS = {"not", "no", "never", "cannot", "nor", "none", "nobody", "nothing",
             "neither", "nowhere"} | set("\u4e0d\u6ca1\u65e0\u672a\u522b")
NUMBERS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
           "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
           "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
           "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred",
           "thousand", "million", "billion",
           # ordinals: thirteenth -> thirtieth is thirteen -> thirty on a date
           "first", "second", "third", "fourth", "fifth", "sixth", "seventh",
           "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth",
           "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth",
           "nineteenth", "twentieth", "thirtieth", "fortieth", "fiftieth",
           "sixtieth", "seventieth", "eightieth", "ninetieth", "hundredth",
           "thousandth", "millionth", "billionth"} | set(
    "\u96f6\u3007\u4e00\u4e8c\u4e24\u4e09\u56db\u4e94\u516d\u4e03\u516b"
    "\u4e5d\u5341\u767e\u5343\u4e07\u4ebf")
PRONOUNS = {"me", "my", "mine", "you", "your", "yours", "he", "him", "his",
            "she", "her", "hers", "it", "its", "we", "us", "our", "ours", "they",
            "them", "their", "theirs"} | set("\u6211\u4f60\u60a8")
TA1 = set("\u4ed6\u5979\u5b83")

UNIT = re.compile(r"[\u3400-\u9fff]|[A-Za-z0-9']+|[^\sA-Za-z0-9\u3400-\u9fff]+|\s+")
CONTENT = re.compile(r"[\u3400-\u9fff]|[A-Za-z0-9']+")


def units(text):
    """Surface units; content units carry a normalised key, others key None."""
    out = []
    for u in UNIT.findall(text or ""):
        out.append((u, u.lower().replace("'", "") if CONTENT.fullmatch(u) else None))
    return out


def span_text(us):
    s = ""
    for u, k in us:
        if k is None:
            continue
        if s and re.match(r"[A-Za-z0-9]", u) and re.search(r"[A-Za-z0-9]$", s):
            s += " "
        s += u
    return s


def meaning_marks(us):
    """The negations, numbers and pronouns of a span, in order. A negation is
    one mark whatever its form, so can't -> won't is not a change of polarity.
    A pronoun inside a contraction counts as the pronoun: he's -> she's is
    he -> she (the key "hes" alone matches nothing)."""
    out = []
    for u, k in us:
        word = u.lower().split("'")[0]
        if u.lower().endswith("n't") or k in NEGATIONS:
            out.append("<neg>")
        elif re.search(r"\d", k) or k in NUMBERS or k in PRONOUNS:
            out.append(k)
        elif word in PRONOUNS:
            out.append(word)
        elif k in TA1:
            out.append("<ta1>")
    return out


def merge(a_text, b_text, thr, maxlen):
    """Return (merged text, number of accepted h1 edits)."""
    ua, ub = units(a_text), units(b_text)
    ia = [i for i, (_, k) in enumerate(ua) if k]
    ib = [i for i, (_, k) in enumerate(ub) if k]
    ka, kb = [ua[i][1] for i in ia], [ub[i][1] for i in ib]
    sm = difflib.SequenceMatcher(a=ka, b=kb, autojunk=False)
    replace_at = {}  # A content-index range -> replacement surface
    accepted = 0
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if op == "equal":
            continue
        if (a1 - a0) > maxlen or (b1 - b0) > maxlen or (a1 == a0) or (b1 == b0):
            continue  # pure insertions/deletions and long rewrites are never taken
        span_a, span_b = [ua[i] for i in ia[a0:a1]], [ub[i] for i in ib[b0:b1]]
        if meaning_marks(span_a) != meaning_marks(span_b):
            continue  # sounds alike, says something else
        sa, sb = span_text(span_a), span_text(span_b)
        if tone_only_change(sa, sb):
            continue
        if phon_dist(sa, sb) <= thr:
            replace_at[(a0, a1)] = sb
            accepted += 1
    if not replace_at:
        return a_text, 0
    out, ci, skip_until = [], 0, -1
    starts = {a0: (a1, s) for (a0, a1), s in replace_at.items()}
    for i, (u, k) in enumerate(ua):
        if k is None:
            if ci > skip_until:
                out.append(u)
            continue
        if ci in starts:
            a1, s = starts[ci]
            if out and re.search(r"[A-Za-z0-9]$", "".join(out)) and re.match(r"[A-Za-z0-9]", s):
                out.append(" ")
            out.append(s)
            skip_until = a1 - 1
        elif ci > skip_until:
            out.append(u)
        ci += 1
    return "".join(out), accepted

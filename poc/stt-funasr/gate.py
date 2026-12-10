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
"""
import difflib
import re

from phones import dist as phon_dist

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
        sa = span_text([ua[i] for i in ia[a0:a1]])
        sb = span_text([ub[i] for i in ib[b0:b1]])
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

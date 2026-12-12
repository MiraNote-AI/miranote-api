"""Rule-based disfluency cleanup of a transcript (no model).

Same rules as the loop2 --clean scoring view (debug/stt-eval/loop2/score2.py
tokens()): drop pure fillers, then collapse immediate repeats of 1-3 token
units, repeated until nothing changes -- except a CJK character doubled with
nothing in between, which is a word (see _reduplication), and a repeat that
holds a term (see _holds_term). Tokens are gate.units content units
(one CJK character, or one English word/number). Applied to surface text, so
punctuation and spacing survive: a removed unit takes the separators after it
with it (the ones before it when it is the last word).

Never touched: discourse words with content (na4ge / zhe4ge / jiu4shi4).
"""
import re

from gate import units

# score2.py FILLERS; "e2" (U+989D) only as a standalone token, since inside a
# word it is a content character (jin1e2 "amount", e2wai4 "extra").
FILLERS = set("\u554a \u54e6 \u5443 \u55ef \u8bf6 \u54ce \u5509 \u5662 "
              "um uh uhm umm mm hmm mhm oh ah er eh".split())
STANDALONE_FILLERS = {"\u989d"}


def clean(text: str, terms=()) -> str:
    """`terms`: the request's lexicon; a repeat holding one is kept."""
    us = units(text)
    content = [i for i, (_, k) in enumerate(us) if k]
    term_keys = [ks for ks in ([k for _, k in units(t) if k] for t in terms) if ks]
    mixed = any(not us[i][1].isascii() for i in content)
    drop = set()

    def standalone(pos):
        """Content unit content[pos] has no content unit directly beside it."""
        i = content[pos]
        before = pos > 0 and content[pos - 1] == i - 1
        after = pos + 1 < len(content) and content[pos + 1] == i + 1
        return not before and not after

    for pos, i in enumerate(content):
        key = us[i][1]
        if key in FILLERS or (key in STANDALONE_FILLERS and standalone(pos)):
            drop.add(i)
    keep = [i for i in content if i not in drop]
    changed = True
    while changed:
        changed = False
        for n in (3, 2, 1):
            j = 0
            while j + 2 * n <= len(keep):
                span = [us[i][1] for i in keep[j:j + n]]
                if span == [us[i][1] for i in keep[j + n:j + 2 * n]] \
                        and not (n == 1 and _reduplication(us, keep[j], keep[j + 1])) \
                        and not _holds_term(span, term_keys, mixed):
                    drop.update(keep[j:j + n])  # drop the first copy, keep the restart
                    del keep[j:j + n]
                    changed = True
                else:
                    j += 1
    if not drop:
        return text
    out = []
    last = keep[-1] if keep else -1
    skip_sep = False
    for i, (u, k) in enumerate(us):
        if k:
            skip_sep = i in drop and i < last
            if i not in drop:
                out.append(u)
        elif not skip_sep and not (i > last and _dropped_tail(us, drop, last, i)):
            out.append(u)
    return _tidy("".join(out))


def _reduplication(us, i, j):
    """Two copies of one CJK character with nothing between them: a word in its
    own right (gang1gang1 "just now", ma1ma1, ling2ling2 in a number, a
    doubled-syllable name), not a stutter. A stutter of one character that the
    speaker restarts after a pause ("wo3, wo3 ...") has a separator between."""
    return j == i + 1 and not us[i][0].isascii()


def _holds_term(span, term_keys, mixed):
    """A repeated term is usually said twice on purpose ("AI mode, AI mode",
    "host yi1xia4, host yi1xia4"), and dropping a copy loses an entity the
    reference keeps. Terms: the request's lexicon (span inside a term or a term
    inside the span), and any English word of 2+ letters inside Chinese text --
    the eval's entity set (score2.targets_of) counts those as entities."""
    if mixed and any(k.isascii() and k.isalpha() and len(k) >= 2 for k in span):
        return True
    return any(_sub(span, ks) or _sub(ks, span) for ks in term_keys)


def _sub(small, big):
    n = len(small)
    return any(big[i:i + n] == small for i in range(len(big) - n + 1))


def _dropped_tail(us, drop, last, i):
    """Separator after the last kept word: keep only the final run, so
    "ok, ah." becomes "ok." rather than "ok,."."""
    return any(j in drop for j in range(i + 1, len(us)) if us[j][1])


def _tidy(s: str) -> str:
    return re.sub(r" {2,}", " ", s).strip()

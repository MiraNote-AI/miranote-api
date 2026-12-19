"""Rule-based disfluency cleanup of a transcript (no model).

Same rules as the loop2 --clean scoring view (debug/stt-eval/loop2/score2.py
tokens()): drop pure fillers, then collapse immediate repeats of 1-3 token
units, repeated until nothing changes -- except a repeat that is a word or
said on purpose (see _spoken_repeat) and a repeat that holds a term (see
_holds_term). A word fragment cut off with a dash and restarted ("pro-
program") goes too. Tokens are gate.units content units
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
# English words whose doubling is grammar or a fixed phrase ("she had had
# enough", "I know that that works", "bye bye").
DOUBLES = {"had", "that", "bye"}
# Interjections said three or more times on purpose ("no no no"; dui4 hao3
# xing2 shi4 "right, right, right").
INTERJECTIONS = {"no", "yes", "yeah", "yep", "ok", "okay", "bye", "hey", "ha",
                 "wow", "right"} | set("\u5bf9\u597d\u884c\u662f")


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
    for j in range(len(keep) - 2, -1, -1):
        if _cut_fragment(us, keep[j], keep[j + 1]):
            drop.add(keep[j])
            del keep[j]
    changed = True
    while changed:
        changed = False
        for n in (3, 2, 1):
            j = 0
            while j + 2 * n <= len(keep):
                span = [us[i][1] for i in keep[j:j + n]]
                if span == [us[i][1] for i in keep[j + n:j + 2 * n]] \
                        and not _spoken_repeat(us, keep, j, n) \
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


def _spoken_repeat(us, keep, j, n):
    """The two copies of keep[j:j + n] are speech, not a stutter.

    CJK: one or two characters doubled with nothing in between are a word or
    a reduplication (gang1gang1 "just now", ma1ma1, ling2ling2 in a number;
    yan2jiu1yan2jiu1 "look into it", yi1ge4yi1ge4 "one by one"). A stutter
    that the speaker restarts after a pause ("wo3, wo3 ...") has a separator
    between. Also an English word of DOUBLES, and an interjection said 3+
    times in a row.

    A run of one unit said 4+ times ("no no no no") is decided by the
    one-unit rule, not matched as 2- or 3-unit copies, so how often it was
    said does not change whether it stays.
    """
    copies = keep[j:j + 2 * n]
    if not us[copies[0]][0].isascii() and n <= 2 and copies[-1] - copies[0] == 2 * n - 1:
        return True
    if n != 1:
        if len({us[i][1] for i in copies}) == 1:
            return _spoken_repeat(us, keep, j, 1)
        return False
    key = us[keep[j]][1]
    return key in DOUBLES or (key in INTERJECTIONS and _run_length(us, keep, j) >= 3)


def _run_length(us, keep, j):
    """How many times keep[j]'s unit is said in a row around position j."""
    key, lo, hi = us[keep[j]][1], j, j
    while lo > 0 and us[keep[lo - 1]][1] == key:
        lo -= 1
    while hi + 1 < len(keep) and us[keep[hi + 1]][1] == key:
        hi += 1
    return hi - lo + 1


def _cut_fragment(us, i, j):
    """English word cut off with a dash, then said in full: "pro- program".
    Letters only: "10 - 100" is a range, and dropping the 10 changes it."""
    head, full = us[i][1], us[j][1]
    between = "".join(u for u, _ in us[i + 1:j])
    return (head.isascii() and head.isalpha() and full.startswith(head) and len(head) < len(full)
            and re.match(r"\s*[-\u2013\u2014]+\s", between) is not None)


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

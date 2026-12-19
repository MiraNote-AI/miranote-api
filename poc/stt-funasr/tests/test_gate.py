"""gate.merge: a sound-alike replacement is taken unless it changes meaning."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from gate import merge  # noqa: E402

WO_YAO, SHU = "我要", "书"                 # wo3yao4 "I want to"; shu1 "book"
MAI3, MAI4 = "买", "卖"                        # buy; sell
WO_YOU, GE = "我有", "个"                  # wo3you3 "I have"; ge4
SI4, SHI2 = "四", "十"                         # four; ten


def take(h0, h1):
    return merge(h0, h1, 0.7, 6)


# The #155 review's probes: each was taken at threshold 0.7.
@pytest.mark.parametrize("h0, h1", [
    ("I can go", "I can't go"),
    ("it is done", "it isn't done"),
    ("I need 15 copies", "I need 50 copies"),
    ("I am thirteen now", "I am thirty now"),
    ("he said yes", "she said yes"),
    (WO_YOU + SI4 + GE, WO_YOU + SHI2 + GE),
    (WO_YAO + MAI3 + SHU, WO_YAO + MAI4 + SHU),
])
def test_meaning_changes_are_refused(h0, h1):
    assert take(h0, h1) == (h0, 0)


# The same probes with the pronoun inside a contraction: "he's" keys as
# "hes", which is not in PRONOUNS, so he's -> she's was taken.
@pytest.mark.parametrize("h0, h1", [
    ("he's here now", "she's here now"),
    ("he'll come today", "she'll come today"),
    ("he'd like it", "she'd like it"),
    ("we're late again", "they're late again"),
])
def test_pronoun_swaps_inside_contractions_are_refused(h0, h1):
    assert take(h0, h1) == (h0, 0)


# The thirteen -> thirty probe as an ordinal (a date, a floor): ordinals were
# not in NUMBERS, so these were taken.
@pytest.mark.parametrize("h0, h1", [
    ("on the thirteenth of May", "on the thirtieth of May"),
    ("the fourteenth floor", "the fortieth floor"),
    ("my fifteenth try", "my fiftieth try"),
])
def test_ordinal_changes_are_refused(h0, h1):
    assert take(h0, h1) == (h0, 0)


@pytest.mark.parametrize("h0, h1", [
    ("I opened notion today", "I opened Nocean today"),      # tests/test_service.py
    ("I can't go", "I cannot go"),                           # same polarity
    ("we use jemini daily", "we use Gemini daily"),
    ("made by A I today", "made by AI today"),               # "I" the letter
])
def test_spelling_fixes_are_still_taken(h0, h1):
    assert take(h0, h1) == (h1, 1)


def test_same_tone_homophone_is_still_taken():
    zai4, zai4b = "在", "再"                  # zai4 "at" / zai4 "again"
    h0 = "我明天" + zai4 + "来"       # wo3 ming2tian1 _ lai2
    h1 = "我明天" + zai4b + "来"
    assert take(h0, h1) == (h1, 1)

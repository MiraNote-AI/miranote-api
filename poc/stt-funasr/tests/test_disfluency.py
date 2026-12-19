"""disfluency.clean: fillers and stutter repeats go, words and punctuation stay."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from disfluency import clean  # noqa: E402

EN, WO, JUE, DE = "\u55ef", "\u6211", "\u89c9", "\u5f97"   # filler en4; wo3; jue2 de5
COMMA, STOP = "\uff0c", "\u3002"


@pytest.mark.parametrize("text, expected", [
    ("I I went um home", "I went home"),
    ("Hello. Um, I went to to the store.", "Hello. I went to the store."),
    ("ok, ah.", "ok."),
    (EN + COMMA + WO + JUE + DE, WO + JUE + DE),                       # leading filler
    (WO + COMMA + WO + JUE + DE, WO + JUE + DE),                       # restart after a pause
    (WO + JUE + DE + COMMA + WO + JUE + DE + STOP, WO + JUE + DE + STOP),  # 2-char repeat
    ("plain text", "plain text"),
    ("", ""),
])
def test_clean(text, expected):
    assert clean(text) == expected


@pytest.mark.parametrize("word", [
    "\u521a\u521a",              # gang1gang1 "just now"
    "\u5988\u5988",              # ma1ma1
    "\u96f6\u96f6\u4e94",        # ling2ling2wu3, a number
])
def test_doubled_cjk_character_is_a_word(word):
    assert clean(word) == word


def test_e2_is_a_filler_only_on_its_own():
    amount = "\u91d1\u989d"     # jin1e2 "amount"
    assert clean(amount) == amount
    assert clean("\u989d" + COMMA + WO) == WO


def test_discourse_words_stay():
    nage, jiushi = "\u90a3\u4e2a", "\u5c31\u662f"
    assert clean(nage + jiushi + WO) == nage + jiushi + WO


def test_repeated_terms_stay():
    de, yixia = "\u7684", "\u4e00\u4e0b"
    ai_mode = "AI mode" + de + "AI mode"
    assert clean(ai_mode) == ai_mode                        # English inside Chinese
    host = "host" + yixia + COMMA + "host" + yixia
    assert clean(host) == host
    mug = "\u9a6c\u514b\u676f"                              # ma3ke4bei1, a lexicon term
    assert clean(mug + COMMA + mug + WO) == mug + WO
    assert clean(mug + COMMA + mug + WO, terms=[mug]) == mug + COMMA + mug + WO
    assert clean("I I went") == "I went"                    # all-English text still collapses


# The #155 review's examples: repeats that are words or said on purpose.
@pytest.mark.parametrize("text", [
    "研究研究",              # yan2jiu1yan2jiu1 "look into it"
    "一个一个",              # yi1ge4yi1ge4 "one by one"
    "she had had enough",
    "I know that that works",
    "bye bye",
    "no no no",
    "对，对，对",        # dui4, dui4, dui4 "right, right, right"
])
def test_meaningful_repeats_stay(text):
    assert clean(text) == text


@pytest.mark.parametrize("text, expected", [
    ("I need a pro- program", "I need a program"),
    ("no no I went", "no I went"),                     # two "no": a stutter
    ("it is re-read twice", "it is re-read twice"),   # a word, not a fragment
    ("give me an answer", "give me an answer"),
])
def test_only_dashed_fragments_and_stutters_go(text, expected):
    assert clean(text) == expected


# Said four times, the 2-unit pass matched "no no" against "no no" before the
# 1-unit rule saw the run, and "no no no no" came out as "no". A run of one
# unit is now decided by the 1-unit rule, however long it is.
@pytest.mark.parametrize("text, expected", [
    ("no no no no", "no no no no"),
    ("yes yes yes yes yes yes", "yes yes yes yes yes yes"),
    ("对，对，对，对",          # dui4 x4, with commas
     "对，对，对，对"),
    ("I I I I went", "I went"),                               # a stutter still goes
    (WO + COMMA + WO + COMMA + WO + COMMA + WO + JUE + DE, WO + JUE + DE),
])
def test_a_run_of_one_word_does_not_depend_on_its_length(text, expected):
    assert clean(text) == expected


# A number before a spaced dash is a range, not a cut-off word: "10" is a
# prefix of "100", so "from 10 - 100 people" came out "from 100 people".
@pytest.mark.parametrize("text", [
    "from 10 - 100 people",
    "from 10 – 100 people",                          # en dash
    "pages 1 - 12 today",
])
def test_a_number_range_is_not_a_cut_off_word(text):
    assert clean(text) == text

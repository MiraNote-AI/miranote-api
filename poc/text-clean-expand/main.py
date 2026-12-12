"""
MiraNote POC -- Text Clean & Expand API
Clean: fix typos/punctuation/grammar and structure the text, preserve original meaning.
Expand: finish the note -- the note as written plus one or two closing sentences.
"""

from __future__ import annotations

import json
import os
import re
import asyncio
from bisect import bisect_left
from difflib import SequenceMatcher
from pathlib import Path
from typing import Annotated, Callable, List, Literal, Optional, get_args

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints, model_validator
from dotenv import load_dotenv

import ai_auth
from openai import OpenAI

load_dotenv()

LLM_API_KEY = os.getenv("LLM_API_KEY")
LLM_BASE_URL = os.getenv("LLM_BASE_URL")
MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

if not LLM_API_KEY:
    raise RuntimeError("LLM_API_KEY is required. Set it in .env")

client_kwargs = {"api_key": LLM_API_KEY}
if LLM_BASE_URL:
    client_kwargs["base_url"] = LLM_BASE_URL
client = OpenAI(**client_kwargs)

app = FastAPI(title="MiraNote Text Clean & Expand", version="0.1.0")

# Reachable from the public internet through the Cloudflare tunnel, so every
# request needs our access token or (while ACCEPT_BETA_TOKENS is on) the beta
# token. Installed before CORSMiddleware on purpose: the most recently added
# middleware is the outermost, and CORS must stay outside the gate to answer a
# browser preflight, which carries no Authorization header.
# /mood keeps taking the beta token until App Attest lands (design 6.5);
# signed in, it is metered like the rest.
# /clean, /shorten, /keywords and /caption share the "expand" bucket rather
# than each getting a feature of their own: all four are the same one-shot
# MODEL call /expand already meters, so a separate cap per route would add
# accounting without changing what it protects (api #151 follow-up).
ai_auth.install(
    app,
    metered={
        "/clean": ai_auth.Metered("expand", model=MODEL),
        "/expand": ai_auth.Metered("expand", model=MODEL),
        "/polish": ai_auth.Metered("expand", model=MODEL),
        "/rewrite": ai_auth.Metered("expand", model=MODEL),
        "/shorten": ai_auth.Metered("expand", model=MODEL),
        "/keywords": ai_auth.Metered("expand", model=MODEL),
        "/caption": ai_auth.Metered("expand", model=MODEL),
        "/mood": ai_auth.Metered("mood", model=MODEL),
    },
    beta_always={"/mood"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# -- Prompts (loaded from external files to keep source CJK-free) --

_PROMPT_DIR = Path(__file__).parent / "prompts"
CLEAN_SYSTEM = (_PROMPT_DIR / "clean.txt").read_text(encoding="utf-8")
EXPAND_SYSTEM = (_PROMPT_DIR / "expand.txt").read_text(encoding="utf-8")
POLISH_SYSTEM = (_PROMPT_DIR / "polish.txt").read_text(encoding="utf-8")
REWRITE_SYSTEM = (_PROMPT_DIR / "rewrite.txt").read_text(encoding="utf-8")
SHORTEN_SYSTEM = (_PROMPT_DIR / "shorten.txt").read_text(encoding="utf-8")
KEYWORDS_SYSTEM = (_PROMPT_DIR / "keywords.txt").read_text(encoding="utf-8")
CAPTION_SYSTEM = (_PROMPT_DIR / "caption.txt").read_text(encoding="utf-8")
MOOD_SYSTEM = (_PROMPT_DIR / "mood.txt").read_text(encoding="utf-8")
# Added after the route's own prompt when /clean or /rewrite gets selected
# words (#238).
SELECTION_SYSTEM = (_PROMPT_DIR / "selection.txt").read_text(encoding="utf-8")
# /expand's insert mode: sentences after selected words, mid-block (#238).
EXPAND_INSERT_SYSTEM = (_PROMPT_DIR / "expand_insert.txt").read_text(encoding="utf-8")
CLEAN_SELECTION_RULE = (
    "Fix only typos, spelling, punctuation and grammar inside the selection; "
    "keep every word that is already correct."
)


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, description="User's raw text input")
    context: Optional[str] = Field(None, description="Optional surrounding context for better expansion")


class CleanResponse(BaseModel):
    original: str
    cleaned: str


class ExpandResponse(BaseModel):
    original: str
    expanded: str
    # Insert mode only (#238): the characters inserted between the block's
    # head and tail. The route leaves the key out when it is None.
    added: Optional[str] = None


class PolishResponse(BaseModel):
    original: str
    polished: str


# Unlike /polish, /rewrite caps every field: that bounds what one call and
# its language retry cost, and keeps the prompt well inside the model's
# context window. The caps count code points, as len() does: a Chinese
# character is one, an emoji with a skin tone or U+FE0F is two or more
# (Swift's String.count calls it one).
# The block's cap is lower than the context's because the reply is a whole
# new block and must fit in max_tokens=2048: deepseek-chat spends about 0.6
# token per Chinese character, so 3000 leaves room for a block that grows a
# little. A larger max_tokens is no way out, since the beta sits behind
# Cloudflare's 100 s timeout: a longer reply would trade a cut one for a 524.
REWRITE_TEXT_CAP = 3000
REWRITE_INSTRUCTION_CAP = 500
REWRITE_CONTEXT_CAP = 8000
# Selected words (#238): `before` and `after` are the rest of the block on
# each side of the selection. The app cuts each to this many code points on
# its far side and keeps its own full copy for the splice.
SELECTION_SIDE_CAP = 4000


def _tag_pattern(*names: str) -> "re.Pattern[str]":
    """Our tag `names` in any case, with spaces or line breaks, attributes,
    a self-closing slash, or fullwidth angle brackets (U+FF1C, U+FF1E)."""
    return re.compile(
        r"[<\uff1c]\s*(?:/\s*)?(?:" + "|".join(names) + r")\b[^<>\uff1c\uff1e]*[>\uff1e]", re.IGNORECASE
    )


_REWRITE_TAG = _tag_pattern("request", "block", "context")
# /clean and /rewrite with selected words: today's names and the three new ones.
_SELECTION_TAG = _tag_pattern("request", "block", "context", "before", "after", "selection")
# /expand's insert mode.
_NOTE_TAG = _tag_pattern("note", "selected", "insert", "context")


def _strip_tags(s: str, tag: "re.Pattern[str]" = _REWRITE_TAG) -> str:
    """`s` without our tag names. Repeated until none is left: one pass
    over "</req</request>uest>" leaves "</request>"."""
    while True:
        s, n = tag.subn("", s)
        if not n:
            return s


def _side_field(side: str):
    return Field(
        None,
        max_length=SELECTION_SIDE_CAP,
        description=f"With selected words: the block {side} them, \"\" at the block's edge",
    )


class CleanRequest(TextRequest):
    """/clean's request: TextRequest, plus the words around a selection (#238)."""

    before: Optional[str] = _side_field("before")
    after: Optional[str] = _side_field("after")


class RewriteRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=REWRITE_TEXT_CAP, description="The block to rewrite")
    instruction: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=REWRITE_INSTRUCTION_CAP)
    ] = Field(..., description="The user's own words for the edit, e.g. 'make it warmer'")
    context: Optional[str] = Field(
        None, max_length=REWRITE_CONTEXT_CAP, description="Optional nearby text from the same note"
    )
    before: Optional[str] = _side_field("before")
    after: Optional[str] = _side_field("after")


class ExpandRequest(TextRequest):
    """/expand's request (#238). With `before` / `after`, `text` is the
    selected words, and before + text + after is the whole block. The app
    finds the insert point and sends the start of `after` up to it as
    `until_insert`; the server never looks for it."""

    before: Optional[str] = _side_field("before")
    after: Optional[str] = _side_field("after")
    until_insert: str = Field(
        "", max_length=SELECTION_SIDE_CAP, description="The start of `after`, up to the insert point"
    )

    @model_validator(mode="after")
    def _until_insert_starts_after(self):
        if self.after is None and self.until_insert:
            raise ValueError("until_insert needs after")
        if self.after is not None and not self.after.startswith(self.until_insert):
            raise ValueError("until_insert must be the start of after")
        return self


class RewriteResponse(BaseModel):
    original: str
    rewritten: str


class ShortenRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to shorten")
    target: Literal["30%", "50%", "tweet"] = Field(
        "50%", description="How aggressively to shorten"
    )


class ShortenResponse(BaseModel):
    original: str
    shortened: str
    target: str


class KeywordsRequest(BaseModel):
    text: str = Field(..., min_length=1)
    max: int = Field(10, ge=1, le=20, description="Maximum keywords to return")


class Keyword(BaseModel):
    term: str = Field(..., min_length=1, max_length=64)
    score: int = Field(..., ge=1, le=10)


class KeywordsResponse(BaseModel):
    original: str
    keywords: List[Keyword]


class CaptionRequest(BaseModel):
    text: str = Field(..., min_length=1)
    style: Literal["instagram", "diary", "tweet"] = Field("instagram")


class CaptionResponse(BaseModel):
    original: str
    caption: str
    style: str


Mood = Literal["joyful", "calm", "tender", "low", "tense", "neutral"]
MOOD_WORD = re.compile(r"\b(" + "|".join(get_args(Mood)) + r")\b", re.IGNORECASE)
MOOD_TEXT_CAP = 4000


class MoodRequest(BaseModel):
    # The app sends at most 2000 characters; the endpoint cuts longer text to
    # MOOD_TEXT_CAP code points so a direct caller can't run up the LLM bill.
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        ..., description="Page words plus short photo descriptions, any language"
    )


class MoodResponse(BaseModel):
    mood: Mood


def _contains_cjk(text: str) -> bool:
    # CJK Unified Ideographs, U+4E00..U+9FFF (chr() keeps this file ASCII-only)
    return any(chr(0x4E00) <= ch <= chr(0x9FFF) for ch in text)


# Han characters (CJK Unified Ideographs and Extension A) and Latin words.
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_WORD = re.compile("[A-Za-z]+")


def main_language(text: str) -> Optional[str]:
    """'zh' or 'en' when `text` is clearly one of them, else None.

    Han characters are counted against Latin words, and one side must have
    at least twice the other: short notes switch languages all the time
    ("write an iOS app in Swift" as 2 Han characters and 3 English terms),
    and a mix like that has no main language to force a reply into. None
    also when the text has neither (digits, emoji). Japanese kanji are Han
    characters too, so Japanese counts as Chinese (kana are not counted);
    that is known and not handled (#131).
    """
    han = len(_HAN.findall(text))
    latin = len(_LATIN_WORD.findall(text))
    if not han and not latin:
        return None
    if han >= 2 * latin:
        return "zh"
    if latin >= 2 * han:
        return "en"
    return None


# Common simplified/traditional variant pairs. Spot-checking these is enough to
# catch gross script drift (a fully traditional reply to a simplified note);
# texts that hit neither set are treated as indeterminate and never retried.
# Pairs: hui/shuo/ji(record)/jiang/kai/guan/men/wen/shi/dong/che/jian/chang/
# tou/dian/xian/fa/jing/ge/men(plural)/zhe/wei/xue/xie/yu/wan
_SIMPLIFIED_CHARS = frozenset(map(chr, [
    0x4F1A, 0x8BF4, 0x8BB0, 0x8BB2, 0x5F00, 0x5173, 0x95E8, 0x95EE, 0x65F6,
    0x4E1C, 0x8F66, 0x89C1, 0x957F, 0x5934, 0x70B9, 0x73B0, 0x53D1, 0x7ECF,
    0x4E2A, 0x4EEC, 0x8FD9, 0x4E3A, 0x5B66, 0x5199, 0x4E0E, 0x4E07,
]))
_TRADITIONAL_CHARS = frozenset(map(chr, [
    0x6703, 0x8AAA, 0x8A18, 0x8B1B, 0x958B, 0x95DC, 0x9580, 0x554F, 0x6642,
    0x6771, 0x8ECA, 0x898B, 0x9577, 0x982D, 0x9EDE, 0x73FE, 0x767C, 0x7D93,
    0x500B, 0x5011, 0x9019, 0x70BA, 0x5B78, 0x5BEB, 0x8207, 0x842C,
]))


def _chinese_script(text: str) -> Optional[str]:
    """'simplified' / 'traditional' when clearly one of them, else None."""
    has_simp = any(ch in _SIMPLIFIED_CHARS for ch in text)
    has_trad = any(ch in _TRADITIONAL_CHARS for ch in text)
    if has_simp and not has_trad:
        return "simplified"
    if has_trad and not has_simp:
        return "traditional"
    return None


def _language_correction(ref: str, reply: str, any_chinese: bool = False) -> Optional[str]:
    """A corrective instruction when the reply's language does not match the
    reference text, or None when it matches (or is indeterminate).

    The languages compared are main languages: an English note that names
    one Chinese place is English, and a mixed note has none, so its reply is
    never retried for language. With `any_chinese` (/keywords), a text is
    Chinese when it has any Chinese character, as before #131: its reply is
    JSON whose terms each keep their own language, and the English key
    names would outvote short Chinese terms."""
    if any_chinese:
        ref_lang = "zh" if _contains_cjk(ref) else "en"
        reply_lang = "zh" if _contains_cjk(reply) else "en"
    else:
        ref_lang, reply_lang = main_language(ref), main_language(reply)
    if ref_lang and reply_lang and ref_lang != reply_lang:
        if ref_lang == "zh":
            return (
                "Your reply is in the wrong language. The note contains Chinese, "
                "so rewrite your entire reply in Chinese. Keep English technical "
                "terms as-is. Do not translate the note itself. Every other rule "
                "in the system prompt still applies to the rewrite."
            )
        # An English note that names something in Chinese: the name stays,
        # so no "no Chinese characters" here.
        if _HAN.search(ref):
            return (
                "Your reply is in the wrong language. The note is written mainly "
                "in English, so rewrite your entire reply in English. Keep words "
                "from the other language (names, places, terms) as written. "
                "Every other rule in the system prompt still applies to the rewrite."
            )
        return (
            "Your reply is in the wrong language. The note is entirely in "
            "English, so rewrite your entire reply in English only, with "
            "no Chinese characters. Every other rule in the system prompt "
            "still applies to the rewrite."
        )
    if _contains_cjk(ref):
        ref_script = _chinese_script(ref)
        reply_script = _chinese_script(reply)
        if ref_script and reply_script and ref_script != reply_script:
            return (
                f"Your reply uses {reply_script} Chinese characters, but the "
                f"note is written in {ref_script} Chinese. Rewrite your entire "
                f"reply using {ref_script} Chinese characters. Every other rule "
                "in the system prompt still applies to the rewrite."
            )
    return None


async def _completion(
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    reject_cut: bool = False,
    thinking_off: bool = False,
) -> str:
    """One LLM call. With `reject_cut`, an empty or max_tokens-cut reply is a
    502: a thinking model can spend the whole budget on reasoning.
    `thinking_off` asks the model to skip reasoning (DeepSeek's switch;
    deepseek-chat accepts and ignores it)."""
    extra = {"extra_body": {"thinking": {"type": "disabled"}}} if thinking_off else {}
    for attempt in range(3):
        try:
            resp = await asyncio.to_thread(
                client.chat.completions.create,
                model=MODEL,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                **extra,
            )
            choice = resp.choices[0]
            reply = choice.message.content.strip()
        except Exception as e:
            if "429" in str(e) and attempt < 2:
                wait = 45 * (attempt + 1)
                print(f"Rate limited, waiting {wait}s (attempt {attempt + 1}/3)")
                await asyncio.sleep(wait)
            else:
                raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")
        else:
            if reject_cut and (not reply or choice.finish_reason == "length"):
                raise HTTPException(status_code=502, detail="LLM reply was empty or cut off")
            return reply
    raise HTTPException(status_code=502, detail="LLM call failed after retries")


_GROUNDING_CHECK_SYSTEM = (
    "You are a strict fact checker for a journal app. Compare NOTE and "
    "EXPANSION. List every concrete factual claim in EXPANSION that is not "
    "supported by NOTE: events, actions, people, places, times, numbers, "
    "objects, quoted dialogue. Feelings, generic reflections, intentions, and "
    "rephrasings of NOTE content are fine and must NOT be listed. "
    "Reply with a JSON array of short strings quoting the invented claims, "
    "[] if there are none. Reply with JSON only, no other text."
)
# /expand's insert mode (#238) puts its sentences inside the note, where an
# invented detail reads as the writer's own. On real notes it gave actions
# to someone else and added details of taste, look and how a body felt,
# opinions and causes the note never had, so its checker lists those too.
_INSERT_GROUNDING_CHECK_SYSTEM = (
    "You are a strict fact checker for a journal app. Compare NOTE and "
    "EXPANSION, one or two sentences to be added inside NOTE. List every "
    "claim in EXPANSION that NOTE does not support:\n"
    "- concrete facts NOTE never states: events, actions, people, places, "
    "times, numbers, objects, quoted dialogue;\n"
    "- actions given to a different person than in NOTE, or changed from "
    "what NOTE says was done;\n"
    "- sensory or physical descriptions of things NOTE does not describe: "
    "how something tasted, looked, sounded, smelled or felt, or how a body "
    "felt;\n"
    "- opinions about things NOTE has no opinion on;\n"
    "- causes and effects NOTE does not state.\n"
    "Feelings and reflections about what NOTE says, and rephrasings of NOTE "
    "content, are fine and must NOT be listed. "
    "Reply with a JSON array of short strings quoting the unsupported claims, "
    "[] if there are none. Reply with JSON only, no other text."
)


async def _grounding_violations(note: str, expansion: str, system: str = _GROUNDING_CHECK_SYSTEM) -> list[str]:
    """Concrete facts in `expansion` that `note` never stated, by the
    checker prompt `system` ([] on checker failure -- the checker must never
    take the endpoint down)."""
    try:
        raw = await _completion(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": f"NOTE:\n{note}\n\nEXPANSION:\n{expansion}"},
            ],
            max_tokens=512,
            temperature=0.0,
        )
    except HTTPException:
        return []
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        parsed = json.loads(raw)
        return [str(v) for v in parsed] if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


async def _correction(reply: str, messages: list[dict], *args) -> str:
    """One correction call (`_completion(messages, *args)`), or `reply` as
    it is when that call fails. The first call already succeeded and is
    charged (design 6.1: a call that answers is `ok`); a 502 here would
    throw that paid reply away and leave the unit uncharged."""
    try:
        return await _completion(messages, *args)
    except HTTPException as e:
        print(f"Correction call failed, keeping the reply in hand: {e.detail}")
        return reply


async def call_llm(
    system: str,
    user_text: str,
    max_tokens: int = 2048,
    language_ref: Optional[str] = None,
    temperature: float = 1.0,
    grounding_check: bool = False,
    reject_cut: bool = False,
    thinking_off: bool = False,
    any_chinese: bool = False,
    shape: Optional[Callable[[str], str]] = None,
    grounding_note: Optional[str] = None,
    grounding_system: Optional[str] = None,
) -> str:
    """Call the LLM; the reply must match the main language of
    `language_ref` (defaults to `user_text`): Chinese stays Chinese
    (simplified stays simplified, traditional stays traditional), English
    stays English. `any_chinese` is for /keywords (see _language_correction).
    `shape` turns each model reply into the part the route uses (/expand:
    the closing addition), before it is checked, so the checks and their
    retries read that part only. The grounding check compares the reply
    with `grounding_note` (defaults to `user_text`; /expand's insert mode
    gives the plain block, without its tags), by the checker prompt
    `grounding_system` (defaults to _GROUNDING_CHECK_SYSTEM; insert mode
    gives its stricter one).

    The model sometimes ignores these rules in the prompt, so violations are
    detected here and corrected with one explicit retry. If the retry
    violates too, or fails, the reply is returned as-is: an imperfect reply
    is still usable, a 502 is not. The grounded rewrite is the exception:
    when it fails, the answer is a 502, since the reply in hand has
    invented facts.
    """
    if shape is None:
        shape = lambda reply: reply  # noqa: E731
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_text},
    ]
    reply = shape(await _completion(messages, max_tokens, temperature, reject_cut, thinking_off))

    ref = user_text if language_ref is None else language_ref
    if language_note := _language_correction(ref, reply, any_chinese):
        messages += [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": language_note},
        ]
        reply = shape(await _correction(reply, messages, max_tokens, temperature, reject_cut, thinking_off))

    # Fabrication is checked last, on whatever reply survived the retry:
    # a fact-checker pass lists invented specifics, one rewrite removes them.
    # An empty reply has nothing to check.
    if grounding_check and reply:
        violations = await _grounding_violations(
            user_text if grounding_note is None else grounding_note,
            reply,
            _GROUNDING_CHECK_SYSTEM if grounding_system is None else grounding_system,
        )
        if violations:
            listed = "\n".join(f"- {v}" for v in violations)
            messages += [
                {"role": "assistant", "content": reply},
                {
                    "role": "user",
                    "content": (
                        "These details in your reply are NOT in the note -- "
                        f"they are invented:\n{listed}\n"
                        "Rewrite your reply without them. Keep everything that "
                        "IS grounded in the note, same language, same voice."
                    ),
                },
            ]
            # Not _correction: the reply in hand is the one the checker just
            # flagged as inventing facts. If the rewrite fails, a 502 (not
            # charged) beats serving it.
            reply = shape(await _completion(messages, max_tokens, temperature))
    return reply


# -- Expand: the note as written, then a short closing addition (#132) --

EXPAND_MAX_SENTENCES = 2
# A sentence ends at . ! ? before a space or the end of the text (so the
# point in 3.5 does not end one), or at the full-width U+3002,
# U+FF01, U+FF1F anywhere; closing quotes and brackets right after the mark
# stay with its sentence.
_SENTENCE_END = re.compile(
    r"[.!?]+[\"')\]\u2019\u201d]*(?=\s|$)"
    r"|[\u3002\uff01\uff1f]+[\"')\]\u2019\u201d\u300d\u300f\uff09]*"
)
# Marks that attach to the word before them: an addition starting with one
# carries on the note's last sentence, with no space before it.
_ATTACHING = frozenset(",.;:!?)]\u3001\u3002\uff0c\uff1b\uff1a\uff01\uff1f\uff09")
# Han characters plus CJK and full-width punctuation: a note ending in one
# takes the addition with no space.
_CJK_END = re.compile(r"[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")
_ASCII_ALNUM = re.compile("[A-Za-z0-9]")
# A full stop after one of these ends no sentence: "Met Dr. Smith today."
_ABBREVIATIONS = frozenset(
    "mr mrs ms mx dr prof sr jr st mt fr rev gen col capt lt sgt vs e.g i.e cf approx".split()
)
_WORD_BEFORE = re.compile(r"[A-Za-z][A-Za-z.]*$")
# Words a sentence does not stop on. After one of them, an addition that
# starts with a capital is a name finishing the sentence ("Lunch with" +
# "Mei and Tom."), not a new sentence; a capital on a word that names no
# one ("and" + "The kids ...") is put in lowercase (_carry_on, #139).
_OPEN_WORDS = frozenset(
    "a an the my our your their and or but of to with from at for by into onto than via".split()
)
_LAST_WORD = re.compile(r"([A-Za-z]+)[^A-Za-z]*$")
# Words for comparing reply sentences with the note: runs of letters and
# digits, each Han or kana character a word of its own.
_HAN_OR_KANA = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
_WORD = re.compile(rf"[{_HAN_OR_KANA}]|[^\W_{_HAN_OR_KANA}]+")
# Words that carry no content of their own: pronouns, articles, forms of
# be/have/do, conjunctions, prepositions, a few adverbs, and the common
# Chinese function characters (I, you, he/she/it, plural, of, done, is,
# at, very, also, all, then, still, again, and, this, that, measure word,
# -ing, -ed, and four question and mood particles). A reply sentence
# restates a note sentence only by its other words, so "It was sunny." is
# no repeat of "It was fun." (#137).
_FRAME_WORDS = frozenset(
    "a an the i me my we us our you your he him his she her it its they them their "
    "this that these those is am are was were be been being do does did "
    "have has had and or but so to of in on at for with by from as up "
    "then too very just really".split()
) | frozenset(
    "\u6211\u4f60\u4ed6\u5979\u5b83\u4eec\u7684\u4e86\u662f\u5728\u5f88\u4e5f\u90fd"
    "\u5c31\u8fd8\u53c8\u548c\u8fd9\u90a3\u4e2a\u7740\u8fc7\u5417\u5462\u5427\u554a"
)
# English words that never name anyone: _FRAME_WORDS without "I". After a
# note that stops on an _OPEN_WORDS word, an addition that starts with one
# of them in a capital ("...this afternoon and" + "The kids ran ...") is a
# new sentence where the note's should carry on (#139).
_NOT_NAMES = frozenset(w for w in _FRAME_WORDS if w.isascii()) - {"i"}
_FIRST_WORD = re.compile(r"[^\W\d_]+")
# The note's last word, with nothing but spaces or marks after it. The
# lookbehind starts a match only at the start of a word: without it, a long
# run of letters before a digit costs quadratic time.
_STOPS_ON = re.compile(r"(?<![A-Za-z])([A-Za-z]+)\W*$")
# How much a reply sentence must share with a note sentence, in content
# words, to restate it without the same words: anywhere in the reply, at
# least _REPEAT_MIN_SHARED of them in order and difflib's ratio on the two
# content lists at _REPEAT_LIKENESS (so one word changed in a long sentence
# still restates it, but "Dinner with Sam was great." does not restate "Had
# dinner with Sam."); and once the reply is repeating the note, for the
# note sentence in the same place, at least two, being _REPEAT_COVERAGE of
# that sentence's content words and half of the reply sentence's own.
_REPEAT_MIN_SHARED = 3
_REPEAT_LIKENESS = 0.8
_REPEAT_COVERAGE = 0.8
# A list item: a bullet (- * + or a bullet or middle dot) or a number
# (1. 1) or one with the Chinese enumeration comma) before its text.
_LIST_ITEM = re.compile(r"[ \t]*(?:[-*+\u2022\u00b7]|\d{1,3}[.)\u3001])[ \t]+\S")
_BLANK_LINE = re.compile(r"\n[ \t]*\r?\n")
# Marks a repeat leaves before the addition once the note is taken off.
_LEADING_MARKS = "".join(_ATTACHING) + "\t\n\r "


def _sentence_ends(text: str) -> List[int]:
    """Where each sentence of `text` ends (the offset just after its end
    mark). A full stop after a title or abbreviation ("Dr.", "e.g.") is not
    one."""
    ends = []
    for m in _SENTENCE_END.finditer(text):
        if m.group() == ".":
            word = _WORD_BEFORE.search(text[max(0, m.start() - 10) : m.start()])
            if word and word.group().lower() in _ABBREVIATIONS:
                continue
        ends.append(m.end())
    return ends


def _sentences(text: str) -> List[str]:
    """`text` cut after each sentence end, as written; a last piece without
    an end mark counts as a sentence too."""
    pieces, start = [], 0
    for end in _sentence_ends(text) + [len(text)]:
        if text[start:end].strip():
            pieces.append(text[start:end])
        start = end
    return pieces


def _ends_in_list_item(note: str) -> bool:
    """The note's last line is a bullet or numbered list item, with no line
    break after it."""
    tail = note.rstrip(" \t")
    return not tail.endswith(("\n", "\r")) and bool(_LIST_ITEM.match(tail.rsplit("\n", 1)[-1]))


def _line_break(note: str) -> str:
    """How the note separates its paragraphs: a blank line if it has one,
    else a single line break (CRLF in a CRLF note)."""
    nl = "\r\n" if "\r\n" in note else "\n"
    return nl * 2 if _BLANK_LINE.search(note) else nl


def _ends_sentence(text: str) -> bool:
    """`text` ends with a sentence end mark (trailing whitespace aside)."""
    body = text.rstrip()
    return bool(body) and len(body) in _sentence_ends(body)


def _note_is_open(note: str) -> bool:
    """The note stops mid-sentence: its last line has no end mark, is not a
    list item, and no line break follows it."""
    tail = note.rstrip(" \t")
    if not tail.strip() or tail.endswith(("\n", "\r")) or _ends_in_list_item(note):
        return False
    return not _ends_sentence(tail)


def _join_language(note: str) -> str:
    """The #131 main language of the note; with none, its last character
    decides ('zh' after Han or full-width punctuation, else 'en')."""
    lang = main_language(note)
    if lang is None:
        lang = "zh" if _CJK_END.match(note.rstrip()[-1:]) else "en"
    return lang


def _finishes_note(note: str, addition: str) -> bool:
    """Whether `addition` starts by finishing the note's last sentence. Only
    an open note can be finished. A first letter that is not a capital
    (lowercase, a digit, a mark, a Han character) finishes it; a capital
    starts a new sentence, unless the note stops on an _OPEN_WORDS word or
    is Chinese (no capitals to go by)."""
    if not _note_is_open(note):
        return False
    if not addition[:1].isupper():
        return True
    if _join_language(note) == "zh":
        return True
    last = _LAST_WORD.search(note)
    return bool(last) and last.group(1).lower() in _OPEN_WORDS


def _after_note(reply: str, note: str) -> str:
    """`reply` with `note` taken off its front, comparing letters and digits
    only (case, whitespace and punctuation aside, so a repeat with its
    capitals or commas fixed still counts). "" when the reply stops inside
    the note: a repeat cut short adds nothing. `reply` itself when it does
    not start with the note, or when the note ends inside one of the
    reply's words ("Din" in "Dinner")."""
    i = 0
    for ch in note:
        if not ch.isalnum():
            continue
        while i < len(reply) and not reply[i].isalnum():
            i += 1
        if i == len(reply):
            return ""
        if reply[i].lower() != ch.lower():
            return reply
        i += 1
    if i and _ASCII_ALNUM.match(reply[i - 1]) and _ASCII_ALNUM.match(reply[i : i + 1]):
        return reply
    return reply[i:]


def _words(text: str) -> List[str]:
    """The lowercase _WORD words of `text`."""
    return _WORD.findall(text.lower())


def _content(words: List[str]) -> List[str]:
    """`words` without _FRAME_WORDS and one-letter Latin words ("I", "a",
    the "w" of "w/")."""
    return [w for w in words if w not in _FRAME_WORDS and (len(w) > 1 or not w.isascii())]


def _restates(piece: tuple, unit: tuple, in_place: bool) -> bool:
    """Whether a reply sentence restates a note sentence, each given as
    (words, content words): the same words, the same content words, or
    _REPEAT_MIN_SHARED content words in common, in order, with
    _REPEAT_LIKENESS between the two content lists. `in_place` (the note
    sentence a repeat under way has reached): also when at least two shared
    content words make _REPEAT_COVERAGE of that sentence's and half of the
    reply sentence's own."""
    (words, content), (unit_words, unit_content) = piece, unit
    if words == unit_words or (content and content == unit_content):
        return True
    if len(set(content) & set(unit_content)) < 2:
        return False
    matcher = SequenceMatcher(None, content, unit_content, autojunk=False)
    shared = sum(block.size for block in matcher.get_matching_blocks())
    if shared >= _REPEAT_MIN_SHARED and 2 * shared >= _REPEAT_LIKENESS * (len(content) + len(unit_content)):
        return True
    return (
        in_place
        and shared >= 2
        and shared >= _REPEAT_COVERAGE * len(unit_content)
        and 2 * shared >= len(content)
    )


def _sentence_units(text: str) -> List[tuple]:
    """The sentences of `text`, line by line, each as (words, content
    words), for _restates."""
    units = []
    for line in text.splitlines():
        for sentence in _sentences(line):
            words = _words(sentence)
            if words:
                units.append((words, _content(words)))
    return units


def _without_repeat(pieces: List[str], note: str) -> List[str]:
    """`pieces` (reply sentences) without the leading ones that are already
    in the note: all their words, three or more, in a row in the note as
    written (the last one may be cut short when the sentence has no end
    mark, a reply stopped mid-word), or restating one of the note's
    sentences (_restates). Once the reply is repeating the note, the
    sentence in the place of the note's next one may restate it more
    loosely. Sharing only a frame ("It was ...", "We ... a lot") is not
    restating."""
    units = _sentence_units(note)
    note_run = " " + " ".join(_words(note)) + " "
    n = 0
    while n < len(pieces):
        words = _words(pieces[n])
        if not words:
            break
        piece = (words, _content(words))
        run = " " + " ".join(words) + (" " if _ends_sentence(pieces[n]) else "")
        if (
            (len(words) >= 3 and run in note_run)
            or any(_restates(piece, unit, False) for unit in units)
            or (0 < n < len(units) and _restates(piece, units[n], True))
        ):
            n += 1
            continue
        break
    return pieces[n:]


def _closing_addition(note: str, reply: str) -> str:
    """The addition in a model reply to /expand: what follows the note if
    the reply repeats it (or the reply without its leading sentences that
    repeat the note), cut to its last EXPAND_MAX_SENTENCES sentences
    (the ones that close the note). When the note stops mid-sentence and the
    first piece finishes that sentence, the piece is kept and the cap
    applies to the sentences after it. "" when no letter or digit is left."""
    pieces = _without_repeat(_sentences(_after_note(reply, note)), note)
    if pieces and _finishes_note(note, pieces[0].lstrip()):
        pieces = pieces[:1] + pieces[1:][-EXPAND_MAX_SENTENCES:]
    else:
        pieces = pieces[-EXPAND_MAX_SENTENCES:]
    addition = _carry_on(note, "".join(pieces).strip())
    if not _note_is_open(note):
        # The repeat's own end mark (". It was calm."): the note has one.
        addition = addition.lstrip(_LEADING_MARKS)
    # Marks alone ("Done" + ".") add no words: no addition, not charged.
    return addition if any(ch.isalnum() for ch in addition) else ""


def _carry_on(note: str, addition: str) -> str:
    """`addition` with its first letter in lowercase when it must carry on
    the note's last sentence but starts a new one: the note is open, not
    Chinese, and stops on an _OPEN_WORDS word, and the addition's first
    word is a _NOT_NAMES word with a capital ("...this afternoon and" +
    "The kids ran ..." -> "the kids ran ..."). A name ("Lunch with" + "Mei
    and Tom."), "I" ("I'm") and a word in capitals ("IT") are kept as
    written, and so is everything after the first letter (#139)."""
    first = _FIRST_WORD.match(addition)
    if not first:
        return addition
    word = first.group()
    if word.lower() not in _NOT_NAMES or not word[0].isupper() or word[1:] != word[1:].lower():
        return addition
    if not _note_is_open(note) or _join_language(note) == "zh":
        return addition
    last = _STOPS_ON.search(note)
    if not last or last.group(1).lower() not in _OPEN_WORDS:
        return addition
    return addition[0].lower() + addition[1:]


def _join_addition(note: str, addition: str) -> str:
    """`note`, byte for byte, then `addition`: after one space in an English
    note, directly in a Chinese one. A note ending in whitespace (a line
    break) already has its separator, and an addition starting with a comma
    or full stop carries on the last sentence. With no main language, the
    note's last character decides. An English note that stops on a letter
    or digit with no end mark, followed by a new sentence (not one finishing
    the note's), gets a full stop at the joint: "Met Dr. Smith today. I feel
    better." After a list item the addition starts on its own line, after
    the note's own paragraph break (_line_break). The note itself is never
    changed."""
    if _ends_in_list_item(note):
        return note + _line_break(note) + addition
    if note[-1:].isspace() or addition[:1] in _ATTACHING:
        return note + addition
    if _join_language(note) == "zh":
        return note + addition
    if note[-1].isalnum() and _note_is_open(note) and not _finishes_note(note, addition):
        return note + ". " + addition
    return note + " " + addition


# -- Selected words: a replacement fitted between `before` and `after` (#238) --

# A letter or digit inside a word: a cut between two of them splits it. Han
# and kana characters are words of their own (as in _WORD).
_IN_WORD = re.compile(rf"[^\W_{_HAN_OR_KANA}]")
# Sentence end marks, and the closers _SENTENCE_END keeps with a sentence.
_END_MARKS = ".!?\u3002\uff01\uff1f"
_CLOSERS = "\"')]\u2019\u201d\u300d\u300f\uff09"
_LINE_BREAK = re.compile(r"\r\n|\r|\n")


def _splits_word(text: str, i: int) -> bool:
    """A cut of `text` at `i` falls inside a word."""
    return 0 < i < len(text) and bool(_IN_WORD.match(text[i - 1])) and bool(_IN_WORD.match(text[i]))


def _edge_marks(text: str, at_end: bool) -> str:
    """The marks (no letter, digit or space) `text` ends with, or starts
    with, spaces aside. A loop, not a regex: "[^\\w\\s]+$" is quadratic on a
    long run of marks."""
    text = text.rstrip() if at_end else text.lstrip()
    n = 0
    for ch in reversed(text) if at_end else text:
        if ch.isalnum() or ch.isspace():
            break
        n += 1
    return text[len(text) - n :] if at_end else text[:n]


def _letters(text: str):
    """The letters and digits of `text`, each lowercased on its own, and
    where each one is in `text`."""
    where = [i for i, ch in enumerate(text) if ch.isalnum()]
    folded = []
    for i in where:
        low = text[i].lower()
        folded.append(low if len(low) == 1 else text[i])
    return "".join(folded), where


def _without_echo_of_before(before: str, reply: str) -> str:
    """`reply` without the end of `before` at its start, compared on letters
    and digits only, as _after_note does. The echo is two words or more and
    starts at a word start in `before`: a reply that starts with the one
    word `before` ends on ("...until the" + "The streetlamps ...") is new
    words, not an echo."""
    b, b_at = _letters(before)
    r, r_at = _letters(reply)
    for k in range(min(len(b), len(r)), 0, -1):
        if not b.endswith(r[:k]):
            continue
        start, end = b_at[len(b) - k], r_at[k - 1] + 1
        if _splits_word(before, start) or _splits_word(reply, end):
            continue
        if len(_words(before[start:])) < 2:
            break  # a shorter echo has fewer words still
        rest = reply[end:].lstrip()
        # The marks between the echo and the new words are the joint
        # `before` already has: "After dinner," + " we ...".
        marks = _edge_marks(before, at_end=True)
        if marks and rest.startswith(marks):
            rest = rest[len(marks) :].lstrip()
        return rest
    return reply


def _without_echo_of_after(reply: str, after: str) -> str:
    """`reply` without the start of `after` at its end: the mirror of
    _without_echo_of_before."""
    a, a_at = _letters(after)
    r, r_at = _letters(reply)
    for k in range(min(len(a), len(r)), 0, -1):
        if not r.endswith(a[:k]):
            continue
        start, end = r_at[len(r) - k], a_at[k - 1] + 1
        if _splits_word(reply, start) or _splits_word(after, end):
            continue
        if len(_words(after[:end])) < 2:
            break
        rest = reply[:start].rstrip()
        marks = _edge_marks(after, at_end=False)
        if marks and rest.endswith(marks):
            rest = rest[: -len(marks)].rstrip()
        return rest
    return reply


def _whole_lines(before: str, after: str) -> bool:
    """The selection starts a line (or the block) and ends one."""
    start = before.rstrip(" \t")
    end = after.lstrip(" \t")
    return (not start or start.endswith(("\n", "\r"))) and (not end or end.startswith(("\n", "\r")))


def _mid_sentence(before: str) -> bool:
    """`before` stops inside a sentence: words with no end mark after them
    and no line break."""
    body = before.rstrip(" \t")
    return bool(body.strip()) and not body.endswith(("\n", "\r")) and not _ends_sentence(body)


def _carries_on(after: str) -> bool:
    """`after` carries the selection's sentence on: it starts (spaces
    aside, not after a line break) with a lowercase letter, a mark or a Han
    character."""
    first = after.lstrip(" \t")[:1]
    if not first or first.isspace():
        return False
    return first.islower() or not first.isalnum() or bool(_HAN.match(first))


def _fit_selection(before: str, selection: str, reply: str, after: str) -> str:
    """A model reply for selected words, fitted back between `before` and
    `after` (which the app puts back exactly as they are). "" when nothing
    is left.
    1. Echoes of `before` at the reply's start and of `after` at its end go.
    2. Unless the selection is whole lines, line breaks become one space
       (nothing in Chinese).
    3. After a `before` that stops mid-sentence, a lowercase selection's
       replacement does not start with a capital that names no one (the
       #139 _NOT_NAMES rule: "The" -> "the"; "Mei", "I" and "IT" stay).
    4. A selection with no end mark, followed by words that carry its
       sentence on, gets a replacement with no end mark either; closers
       stay."""
    if before:
        reply = _without_echo_of_before(before, reply)
    if after:
        reply = _without_echo_of_after(reply, after)
    if not _whole_lines(before, after):
        lines = (line.strip(" \t") for line in _LINE_BREAK.split(reply))
        reply = ("" if _join_language(selection) == "zh" else " ").join(line for line in lines if line)
    reply = reply.strip()
    first = _FIRST_WORD.match(reply)
    if first and _mid_sentence(before) and selection[:1].islower():
        word = first.group()
        if word.lower() in _NOT_NAMES and word[0].isupper() and word[1:] == word[1:].lower():
            reply = reply[0].lower() + reply[1:]
    if not _ends_sentence(selection) and _carries_on(after) and _ends_sentence(reply):
        body = reply.rstrip(_CLOSERS)
        reply = body.rstrip(_END_MARKS).rstrip() + reply[len(body) :]
    return reply


def _with_selection_rules(system: str) -> str:
    """A route's system prompt, then the rules for selected words."""
    return system.rstrip() + "\n\n" + SELECTION_SYSTEM


def _selection_message(before: str, selection: str, after: str) -> str:
    """The selection and the words around it, as tagged data. Our tag names
    are dropped from each field so none can close its section and forge
    another."""
    data = lambda s: _strip_tags(s, _SELECTION_TAG)  # noqa: E731
    return (
        f"<before>\n{data(before)}\n</before>\n\n"
        f"<selection>\n{data(selection)}\n</selection>\n\n"
        f"<after>\n{data(after)}\n</after>"
    )


# -- Expand's insert mode: sentences after selected words, mid-block (#238) --


def _without_tail_repeats(pieces: List[str], tail: str) -> List[str]:
    """`pieces` (reply sentences) without the ones that restate or pre-empt
    `tail`, the words after the insert point: all their words, three or
    more, in a row in the tail (the last one may be cut short when the
    sentence has no end mark); restating one of the tail's sentences
    (_restates); or restating the tail's first sentence, the one they lead
    into, in the looser in-place way. A last piece with no end mark that is
    the start of the tail is an echo cut short."""
    units = _sentence_units(tail)
    tail_run = " " + " ".join(_words(tail)) + " "
    kept = []
    for i, text in enumerate(pieces):
        words = _words(text)
        if not words:
            continue
        piece = (words, _content(words))
        ends = _ends_sentence(text)
        run = " " + " ".join(words) + (" " if ends else "")
        if (
            (len(words) >= 3 and run in tail_run)
            or any(_restates(piece, unit, False) for unit in units)
            or (units and _restates(piece, units[0], True))
            or (i == len(pieces) - 1 and not ends and tail_run.startswith(run))
        ):
            continue
        kept.append(text)
    return kept


def _starts_with_capital(head: str) -> bool:
    """The last sentence of `head` starts with a capital (an opening quote
    or bracket aside)."""
    lines = [line for line in head.splitlines() if line.strip()]
    sentences = _sentences(lines[-1]) if lines else []
    return bool(sentences) and sentences[-1].lstrip(" \t\"'(\u201c\u2018")[:1].isupper()


# Marks that end a clause inside a sentence (comma, semicolon, colon, and
# their full-width and Chinese forms).
_CLAUSE_MARKS = ",;:\u3001\uff0c\uff1b\uff1a"
_HAN_OR_KANA_CHAR = re.compile(f"[{_HAN_OR_KANA}]")


def _clauses(piece: str) -> List[str]:
    """`piece` cut after each clause mark; the mark and the spaces after it
    stay with the clause before it, so the pieces join back to `piece`."""
    clauses, start, i = [], 0, 0
    while i < len(piece):
        if piece[i] in _CLAUSE_MARKS:
            i += 1
            while i < len(piece) and piece[i].isspace():
                i += 1
            clauses.append(piece[start:i])
            start = i
        else:
            i += 1
    if start < len(piece):
        clauses.append(piece[start:])
    return clauses


def _long_enough_to_copy(words: List[str]) -> bool:
    """Words long enough to count as a copy: four Han or kana characters,
    or two Latin words (the echo floor of _fit_selection), one Latin word
    counting as two characters. A shorter match is a shared word or name."""
    return sum(1 if _HAN_OR_KANA_CHAR.match(w) else 2 for w in words) >= 4


def _without_copies(pieces: List[str], head: str, block: str) -> List[str]:
    """`pieces` (reply sentences) without the clauses copied from the note,
    word for word (_words: a word per Han or kana character, so Chinese and
    Japanese copies are found by character):
    - at the start of the addition, every clause copied from the head's last
      sentence, the one that ends at the insert point;
    - anywhere, every run of whole clauses that is a whole sentence of the
      block.
    A clause goes with its trailing comma or mark. What is left of a sentence
    is kept if it is still one (two words or more, one with content), with
    the sentence's end mark and first capital, and no leading "and"; else
    the sentence goes. Clauses under _long_enough_to_copy are not copies."""
    lines = [line for line in head.splitlines() if line.strip()]
    last = _sentences(lines[-1])[-1] if lines else ""
    last_run = " " + " ".join(_words(last)) + " "
    sentences = set()
    for line in block.splitlines():
        for sentence in _sentences(line):
            words = tuple(_words(sentence))
            if _long_enough_to_copy(list(words)):
                sentences.add(words)
    kept = []
    for piece in pieces:
        clauses = _clauses(piece)
        words = [_words(c) for c in clauses]
        copied = [False] * len(clauses)
        if not kept:
            for i, w in enumerate(words):
                if not (w and _long_enough_to_copy(w) and " " + " ".join(w) + " " in last_run):
                    break
                copied[i] = True
        # Whole sentences of the block: found in the piece's words, kept only
        # where they start and end on clause boundaries. A find per
        # sentence, not a loop over runs of clauses, so a reply full of
        # commas stays linear.
        starts, piece_words = [], []
        for w in words:
            starts.append(len(piece_words))
            piece_words += w
        bounds = set(starts) | {len(piece_words)}
        piece_run = " " + " ".join(piece_words) + " "
        at, offset = {}, 1
        for n, w in enumerate(piece_words):
            at[offset] = n
            offset += len(w) + 1
        for sentence in sentences:
            needle = " " + " ".join(sentence) + " "
            k = piece_run.find(needle)
            while k != -1:
                i = at[k + 1]
                j = i + len(sentence)
                if i in bounds and j in bounds:
                    for c in range(bisect_left(starts, i), bisect_left(starts, j)):
                        copied[c] = True
                k = piece_run.find(needle, k + 1)
        if not any(copied):
            kept.append(piece)
            continue
        rest = "".join(c for c, gone in zip(clauses, copied) if not gone).strip()
        rest = rest.rstrip(_CLAUSE_MARKS + " \t")
        if copied[0]:
            rest = re.sub(r"^and\s+", "", rest, flags=re.IGNORECASE)
            if piece.lstrip()[:1].isupper() and rest[:1].islower():
                rest = rest[0].upper() + rest[1:]
        # The sentence's end mark, when its clause went (not its closers:
        # their opening quote or bracket may have gone too).
        body = piece.rstrip().rstrip(_CLOSERS)
        ending = body[len(body.rstrip(_END_MARKS)) :]
        if ending and rest.rstrip(_CLOSERS)[-1:] not in _END_MARKS:
            rest += ending
        rest_words = _words(rest)
        if len(rest_words) >= 2 and _content(rest_words):
            kept.append(piece[: len(piece) - len(piece.lstrip())] + rest)
    return kept


def _insert_addition(head: str, reply: str, tail: str) -> str:
    """The addition in a model reply to /expand's insert mode, or "" when
    no letter or digit is left: the reply without clauses copied from the
    note (_without_copies), without what repeats the note so far (as in
    _closing_addition) and without what restates or pre-empts `tail`, cut
    to its FIRST EXPAND_MAX_SENTENCES sentences (they follow the selected
    words; today's mode keeps the last ones, which close the note). It ends
    with an end mark ("." or, in Chinese, U+3002), and after a head that
    ends a sentence it starts with a capital when the writer's last
    sentence does."""
    pieces = _without_copies(_sentences(_after_note(reply, head)), head, head + tail)
    pieces = _without_repeat(pieces, head)
    pieces = _without_tail_repeats(pieces, tail)[:EXPAND_MAX_SENTENCES]
    addition = "".join(pieces).strip().lstrip(_LEADING_MARKS)
    if not any(ch.isalnum() for ch in addition):
        return ""
    zh = _join_language(head) == "zh"
    last = addition.rstrip(_CLOSERS)[-1:]
    if not last or last not in _END_MARKS + "\u2026":
        addition += "\u3002" if zh else "."
    if not zh and addition[:1].islower() and _ends_sentence(head) and _starts_with_capital(head):
        addition = addition[0].upper() + addition[1:]
    return addition


def _join_insert(head: str, addition: str, tail: str) -> str:
    """`added`: the exact characters between `head` and `tail`, which stay
    byte for byte.
    - Left: when the tail starts with a line break and the head's last line
      has no end mark and is no list item, the addition goes on its own line
      (the tail's own line break); nothing is added to the writer's line.
      Otherwise _join_addition: a space after a sentence end (nothing in
      Chinese), and after a list its own line.
    - Right: one space when the tail starts right after it with no space,
      outside Chinese ("river.The ducks"); otherwise the tail keeps its own
      separator.
    _carry_on and _finishes_note do not apply: the insert point is a
    sentence, line or list end, never inside a sentence."""
    lines = head.splitlines()
    last_line = lines[-1] if lines else head
    if (
        tail.startswith(("\n", "\r"))
        and not head.endswith(("\n", "\r"))
        and not _ends_sentence(last_line)
        and not _ends_in_list_item(head)
    ):
        middle = ("\r\n" if tail.startswith("\r\n") else tail[0]) + addition
    else:
        middle = _join_addition(head, addition)[len(head) :]
    if tail and not tail[:1].isspace() and _join_language(head) != "zh":
        middle += " "
    return middle


def _no_replacement() -> HTTPException:
    """The 502 for a reply that leaves nothing for the selected words (not
    charged)."""
    print("Selection: the model gave no replacement; answering 502")
    return HTTPException(status_code=502, detail="LLM reply left nothing for the selected words")


@app.post("/clean", response_model=CleanResponse)
async def clean_text(req: CleanRequest):
    """Clean up messy text: fix typos, punctuation, grammar and structure long text. Adds nothing (#132).
    With `before` / `after`, `text` is the selected words: only they are
    fixed, and `cleaned` is their replacement (#238)."""
    if req.before is None and req.after is None:
        cleaned = await call_llm(CLEAN_SYSTEM, req.text, max_tokens=2048, temperature=0.3)
        return CleanResponse(original=req.text, cleaned=cleaned)
    before, after = req.before or "", req.after or ""
    # `context` stays ignored, as in today's /clean. reject_cut: the reply
    # replaces the words in place, so a cut one would drop their end.
    cleaned = await call_llm(
        _with_selection_rules(CLEAN_SYSTEM) + "\n\n" + CLEAN_SELECTION_RULE,
        _selection_message(before, req.text, after),
        max_tokens=2048,
        language_ref=req.text,
        temperature=0.3,
        reject_cut=True,
        shape=lambda reply: _fit_selection(before, req.text, reply, after),
    )
    if not cleaned:
        raise _no_replacement()
    return CleanResponse(original=req.text, cleaned=cleaned)


@app.post("/expand", response_model=ExpandResponse, response_model_exclude_none=True)
async def expand_text(req: ExpandRequest):
    """Finish the note: the note exactly as written, then one or two closing
    sentences in the writer's voice (#132). With selected words (`before` /
    `after`), one or two sentences about them at the insert point the app
    sends, and `added` (#238)."""
    if req.before is None and req.after is None:
        return await _expand_note(req.text, req.context)
    before, after = req.before or "", req.after or ""
    tail = after[len(req.until_insert) :]
    if not tail.strip():
        # Only whitespace after the insert point: the selection is in the
        # block's last sentence or reaches its end. That is today's Expand on
        # the whole block, as if the app had sent {text: block}, #139's
        # open-word join included.
        return await _expand_note(before + req.text + after, req.context)
    return await _expand_insert(before, req.text, req.until_insert, tail, req.context)


def _no_addition() -> HTTPException:
    """Empty, or the note repeated and nothing more. A 200 would show the
    same words under Expand and charge a signed-in writer for nothing; a
    502, like a failed grounded rewrite, is settled failed (not charged),
    the app keeps the words and offers to try again, and a retry usually
    brings an addition."""
    print("Expand: the model gave no addition; answering 502")
    return HTTPException(status_code=502, detail="LLM reply added nothing to the note")


async def _expand_note(text: str, context: Optional[str]) -> ExpandResponse:
    """Today's /expand: `text`, then a closing addition (#132)."""
    user_msg = text
    if context:
        user_msg = f"Context:\n{context}\n\nCurrent input:\n{text}"
    # The model is asked for the addition only. Whatever it sends, the note
    # never comes from the model: a reply that repeats the note loses it,
    # and the two-sentence cut is the fence against novelizing (the prompt's
    # own length rule alone is ignored). max_tokens stays roomy so a reply
    # that repeats a long note still reaches its addition.
    # 0.3: some creative room, but low enough to curb invented specifics.
    addition = await call_llm(
        EXPAND_SYSTEM,
        user_msg,
        max_tokens=2048,
        language_ref=text,
        temperature=0.3,
        grounding_check=True,
        shape=lambda reply: _closing_addition(text, reply),
    )
    if not addition:
        raise _no_addition()
    return ExpandResponse(original=text, expanded=_join_addition(text, addition))


async def _expand_insert(
    before: str, selected: str, until_insert: str, tail: str, context: Optional[str]
) -> ExpandResponse:
    """Insert mode: one or two sentences about the `selected` words, at the
    insert point between head (before + selected + until_insert) and
    `tail`. The writer's words stay byte for byte: expanded is head + added
    + tail."""
    head = before + selected + until_insert
    block = head + tail
    # The note and context are tagged data; our tag names are dropped from
    # every field so none can close its section or move <insert/>.
    data = lambda s: _strip_tags(s, _NOTE_TAG)  # noqa: E731
    user_msg = (
        f"<note>\n{data(before)}<selected>{data(selected)}</selected>"
        f"{data(until_insert)}<insert/>{data(tail)}\n</note>"
    )
    if context:
        user_msg += f"\n\n<context>\n{data(context)}\n</context>"
    # The language and the facts are the whole block's: the check reads the
    # plain block, not the tagged message, with insert mode's own checker.
    addition = await call_llm(
        EXPAND_INSERT_SYSTEM,
        user_msg,
        max_tokens=2048,
        language_ref=block,
        temperature=0.3,
        grounding_check=True,
        grounding_note=block,
        grounding_system=_INSERT_GROUNDING_CHECK_SYSTEM,
        shape=lambda reply: _insert_addition(head, reply, tail),
    )
    if not addition:
        raise _no_addition()
    added = _join_insert(head, addition, tail)
    return ExpandResponse(original=block, expanded=head + added + tail, added=added)


@app.post("/polish", response_model=PolishResponse)
async def polish_text(req: TextRequest):
    """Polish: final editing pass. Improve word choice and flow, preserve structure and meaning."""
    polished = await call_llm(POLISH_SYSTEM, req.text, max_tokens=2048, temperature=0.3)
    return PolishResponse(original=req.text, polished=polished)


@app.post("/rewrite", response_model=RewriteResponse)
async def rewrite_text(req: RewriteRequest):
    """Rewrite one block following the user's free-form instruction. With
    `before` / `after`, `text` is the selected words: only they change, and
    `rewritten` is their replacement (#238)."""
    # The instruction and context are tagged data in the user turn, never
    # part of the system prompt. The reply follows the block's language
    # (with selected words, theirs), not the instruction's.
    # Our tag names are dropped from the fields so none can close its
    # section and forge another.
    selection = req.before is not None or req.after is not None
    before, after = req.before or "", req.after or ""
    data = (lambda s: _strip_tags(s, _SELECTION_TAG)) if selection else _strip_tags
    user_msg = f"<request>\n{data(req.instruction)}\n</request>\n\n"
    if selection:
        user_msg += _selection_message(before, req.text, after)
    else:
        user_msg += f"<block>\n{data(req.text)}\n</block>"
    if req.context:
        user_msg += f"\n\n<context>\n{data(req.context)}\n</context>"
    # reject_cut: the app shows the reply in place of the block, so an empty
    # reply would blank it and a max_tokens-cut one would drop its end; a 502
    # (not charged) leaves the block as it is.
    rewritten = await call_llm(
        _with_selection_rules(REWRITE_SYSTEM) if selection else REWRITE_SYSTEM,
        user_msg,
        max_tokens=2048,
        language_ref=req.text,
        temperature=0.3,
        reject_cut=True,
        shape=(lambda reply: _fit_selection(before, req.text, reply, after)) if selection else None,
    )
    if selection and not rewritten:
        raise _no_replacement()
    return RewriteResponse(original=req.text, rewritten=rewritten)


@app.post("/shorten", response_model=ShortenResponse)
async def shorten_text(req: ShortenRequest):
    """Shorten: produce a shorter version preserving meaning. Target controls aggressiveness."""
    user_msg = f"Target: {req.target}\n\n{req.text}"
    # language_ref: the target line's words are not the note's.
    shortened = await call_llm(
        SHORTEN_SYSTEM, user_msg, max_tokens=2048, language_ref=req.text, temperature=0.3
    )
    return ShortenResponse(original=req.text, shortened=shortened, target=req.target)


@app.post("/keywords", response_model=KeywordsResponse)
async def keywords_endpoint(req: KeywordsRequest):
    """Extract 5-10 salient keywords as [{term, score}]. Score is 1-10 LLM-assigned salience."""
    user_msg = f"max={req.max}\n\n{req.text}"
    raw = await call_llm(KEYWORDS_SYSTEM, user_msg, max_tokens=1024, temperature=0.2, any_chinese=True)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=502,
            detail=f"LLM emitted invalid JSON: {raw[:200]}",
        )
    try:
        keywords_list = [Keyword(**k) for k in parsed][: req.max]
    except Exception as e:  # noqa: BLE001
        raise HTTPException(
            status_code=502,
            detail=f"LLM emitted unexpected schema: {raw[:200]} ({e})",
        )
    return KeywordsResponse(original=req.text, keywords=keywords_list)


@app.post("/caption", response_model=CaptionResponse)
async def caption_endpoint(req: CaptionRequest):
    """Generate a 1-2 sentence caption in the given style."""
    user_msg = f"style={req.style}\n\n{req.text}"
    # language_ref: the style line's words are not the note's.
    caption = await call_llm(CAPTION_SYSTEM, user_msg, max_tokens=512, language_ref=req.text)
    return CaptionResponse(original=req.text, caption=caption, style=req.style)


def _parse_mood(raw: str) -> Mood:
    """The first of the six mood words in `raw`, whatever markdown,
    punctuation or explanation surrounds it. A reply with none is a 502, so
    the app retries later instead of caching a guessed "neutral"."""
    match = MOOD_WORD.search(raw)
    if match is None:
        raise HTTPException(status_code=502, detail="LLM reply named no mood")
    return match.group(1).lower()


@app.post("/mood", response_model=MoodResponse)
async def mood_endpoint(req: MoodRequest):
    """Classify a journal page's overall mood into one of six fixed values."""
    # language_ref is a fixed English word: the reply is always an English
    # label, so a Chinese page must not trigger the language-match retry
    # (a Chinese label still gets one retry asking for English).
    # Thinking is off: on a mixed-feelings page a reasoning model can spend
    # any max_tokens before answering. The answer itself is one word.
    raw = await call_llm(
        MOOD_SYSTEM,
        req.text[:MOOD_TEXT_CAP],
        max_tokens=256,
        language_ref="mood",
        temperature=0.0,
        reject_cut=True,
        thinking_off=True,
    )
    return MoodResponse(mood=_parse_mood(raw))


@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL}


# -- Static files (frontend) --
STATIC_DIR = Path(__file__).parent / "static"

@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

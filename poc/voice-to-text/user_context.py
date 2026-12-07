"""Per-request user context for transcription.

The iOS app builds this on the device and sends it with each /transcribe call
as the optional multipart field `context`:

    {"hotwords": ["MiraNote", ...], "corrections": [{"from": "TJ", "to": "Trader Joe's"}]}

The server uses it for that request only. It is never stored, and never
logged: callers may log counts() and nothing else from this module.

Limits (see README.md): hotwords <= 200 items, corrections <= 100 pairs, every
string 1-40 characters, the whole field <= 16 KB. Over the limit is cut by
order -- first items matter most -- and silently; only a structurally broken
field is an error (ContextError, answered with HTTP 400).

ASCII only (org Rule 3).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

MAX_HOTWORDS = 200
MAX_CORRECTIONS = 100
MAX_TERM_CHARS = 40
MAX_FIELD_BYTES = 16 * 1024
# Refuse to even parse something absurd; a legitimate field is under 16 KB.
MAX_RAW_BYTES = 1024 * 1024

# Whisper's initial_prompt is a style/vocabulary nudge, not a transcript; a long
# one eats the 224-token prompt window and starts being repeated back.
WHISPER_PROMPT_MAX_TERMS = 40
WHISPER_PROMPT_MAX_CHARS = 200


class ContextError(ValueError):
    """The `context` field is not the documented shape."""


@dataclass
class UserContext:
    hotwords: List[str] = field(default_factory=list)
    corrections: List[Tuple[str, str]] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.hotwords or self.corrections)

    def counts(self) -> str:
        return f"hotwords={len(self.hotwords)} corrections={len(self.corrections)}"

    def asr_hotwords(self, limit: Optional[int] = None) -> List[str]:
        """Terms to bias an ASR engine toward, best first, deduped: the targets
        of past corrections (words this user demonstrably means), then the
        lexicon in the order the client sent it. `limit` keeps the head."""
        words = _dedupe([to for _, to in self.corrections] + self.hotwords)
        return words if limit is None else words[:max(0, limit)]

    def whisper_prompt(self) -> str:
        """A short initial_prompt for Whisper, empty when there is nothing."""
        out, size = [], 0
        for term in self.asr_hotwords()[:WHISPER_PROMPT_MAX_TERMS]:
            if size + len(term) + 2 > WHISPER_PROMPT_MAX_CHARS:
                break
            out.append(term)
            size += len(term) + 2
        return ", ".join(out)


def _clean(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    value = re.sub(r"\s+", " ", value).strip()
    if not value or len(value) > MAX_TERM_CHARS:
        return None
    return value


def _dedupe(words: List[str]) -> List[str]:
    seen, out = set(), []
    for word in words:
        key = word.lower()
        if key not in seen:
            seen.add(key)
            out.append(word)
    return out


def _size(hotwords: List[str], corrections: List[Tuple[str, str]]) -> int:
    return len(json.dumps(
        {"hotwords": hotwords,
         "corrections": [{"from": a, "to": b} for a, b in corrections]},
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8"))


def parse_context(raw: Optional[str]) -> UserContext:
    """Parse and bound the `context` form field. Absent or blank -> empty."""
    if raw is None or not raw.strip():
        return UserContext()
    if len(raw) > MAX_RAW_BYTES:
        raise ContextError("context is far over the 16 KB limit")
    try:
        data: Dict[str, Any] = json.loads(raw)
    except ValueError:
        raise ContextError("context is not valid JSON")
    if not isinstance(data, dict):
        raise ContextError("context must be a JSON object")
    raw_hot = data.get("hotwords", [])
    raw_cor = data.get("corrections", [])
    if not isinstance(raw_hot, list):
        raise ContextError("context.hotwords must be a list of strings")
    if not isinstance(raw_cor, list):
        raise ContextError("context.corrections must be a list of {from, to} objects")

    hotwords = _dedupe([w for w in (_clean(x) for x in raw_hot) if w])[:MAX_HOTWORDS]
    corrections: List[Tuple[str, str]] = []
    for item in raw_cor:
        if not isinstance(item, dict):
            continue
        a, b = _clean(item.get("from")), _clean(item.get("to"))
        if a and b and a != b:
            corrections.append((a, b))
    corrections = corrections[:MAX_CORRECTIONS]

    # Fit the 16 KB budget by dropping from the tail of the longer list.
    while (hotwords or corrections) and _size(hotwords, corrections) > MAX_FIELD_BYTES:
        if len(hotwords) >= len(corrections):
            hotwords.pop()
        else:
            corrections.pop()
    return UserContext(hotwords, corrections)


def correction_block(ctx: UserContext) -> str:
    """Text added to the LLM correction prompt, empty when no context."""
    if not ctx:
        return ""
    lines = [
        "User vocabulary for this transcript only. Fix a word ONLY when it was "
        "misheard and the vocabulary or the past corrections below show what was "
        "meant. Do not rewrite, rephrase, reorder or restyle anything else.",
    ]
    if ctx.hotwords:
        lines.append("Vocabulary: " + ", ".join(ctx.hotwords))
    if ctx.corrections:
        lines.append("Past corrections made by this user (heard -> meant):")
        lines += [f"- {a} -> {b}" for a, b in ctx.corrections]
    return "\n".join(lines)

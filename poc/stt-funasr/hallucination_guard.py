"""Whisper-style decode-loop fallback (Radford et al. 2022 section 4.5).

Ported verbatim from debug/stt-eval/rep1_ctc_retrieval/hallucination_guard.py
(SOLUTION.md, RESULT_final.md). compression_ratio() is byte-for-byte
openai-whisper's own function (whisper/utils.py): gzip/zlib-compress the UTF-8
text and divide the original length by the compressed length -- a decode stuck
in a repetition loop compresses far better (higher ratio) than normal speech.
COMPRESSION_RATIO_THRESHOLD = 2.4 is whisper's own default (whisper/transcribe.py,
"if the gzip compression ratio is higher than this value, treat the decoding as
failed").

The length-ratio check has no Whisper analog (Whisper decodes once per segment;
this pipeline is two-pass and already has a trusted pass-1 hypothesis for every
utterance to compare against) -- it is this replication's own extension of the
same principle (a decode wildly longer than a trusted reference is suspect).
LENGTH_RATIO_THRESHOLD is tuned on the ASCEND dev split only, never on test or
our own clips.
"""
import zlib

COMPRESSION_RATIO_THRESHOLD = 2.4
LENGTH_RATIO_THRESHOLD = 4.0  # tuned on dev, see debug/stt-eval/rep1_ctc_retrieval


def compression_ratio(text) -> float:
    text_bytes = text.encode("utf-8")
    compressed = zlib.compress(text_bytes)
    return len(text_bytes) / max(1, len(compressed))


def check_hallucination(pass1_text, pass2_text):
    """Returns (should_fall_back, reason, value) -- reason is "compression_ratio" or
    "length_ratio" or None."""
    if not pass2_text:
        return False, None, None
    cr = compression_ratio(pass2_text)
    if cr > COMPRESSION_RATIO_THRESHOLD:
        return True, "compression_ratio", cr
    p1_len = max(1, len(pass1_text or ""))
    ratio = len(pass2_text) / p1_len
    if ratio > LENGTH_RATIO_THRESHOLD:
        return True, "length_ratio", ratio
    return False, None, None

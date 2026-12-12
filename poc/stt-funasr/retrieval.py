"""CTC-retrieved hotword selection (Fun-ASR RAG recipe / CTC-assisted contextual ASR).

Ported verbatim from debug/stt-eval/rep1_ctc_retrieval/retrieval.py (SOLUTION.md,
RESULT_final.md): replicates the retrieval step described in the Fun-ASR report
(2509.12508, section on RAG hotwords) and the CTC-assisted LLM contextual ASR
paper (2411.06437): represent every candidate hotword and the CTC hypothesis
phonetically -- toneless pinyin for Chinese spans, phonemes for everything else
-- then keep the top-K candidates whose sliding-window edit distance to the
hypothesis is under a threshold.

Both papers are silent on which "word-piece"/phoneme representation they use for
the non-Chinese side. This picks G2P (CMU-dict ARPAbet via g2p_en), not a BPE
tokenizer's token-id sequence -- BPE is not robust to single-character
substitutions ("Gemini" vs "Jemenai" tokenize into disjoint ids despite being
phonetically close), which defeats the point of a *phonetic* match. ARPAbet
phonemes (stress digits stripped, mirroring "toneless" pinyin) behave the same
way pinyin does for Chinese: two near-homophones land close in edit distance.

K and the distance threshold are tuned once on a dev split (see
debug/stt-eval/rep1_ctc_retrieval/tune_retrieval_v2.py) and never touched on
test data. Production uses K=20, threshold=0.3 (RESULT_final.md).
"""
import re

from g2p_en import G2p
from pypinyin import Style, lazy_pinyin
from rapidfuzz.distance import Levenshtein

CJK_RE = re.compile(r"[\u3400-\u9fff]")
SPAN_RE = re.compile(r"[\u3400-\u9fff]+|[^\u3400-\u9fff]+")
STRESS_RE = re.compile(r"\d")

_G2P = None


def get_g2p():
    global _G2P
    if _G2P is None:
        _G2P = G2p()
    return _G2P


def phonetic_symbols(text):
    """Text -> a flat list of hashable symbols: one toneless-pinyin string per CJK
    character, one stress-stripped ARPAbet phoneme per non-CJK word. Order-preserving."""
    text = (text or "").strip()
    if not text:
        return []
    g2p = get_g2p()
    symbols = []
    for span in SPAN_RE.findall(text):
        if CJK_RE.match(span):
            symbols.extend(lazy_pinyin(span, style=Style.NORMAL, errors="default"))
        else:
            span = span.strip()
            if span:
                for ph in g2p(span):
                    ph = ph.strip()
                    if ph and ph.isalnum():  # drop g2p_en's inter-word " " markers
                        symbols.append(STRESS_RE.sub("", ph))
    return symbols


def _edit_distance(a, b):
    """Levenshtein distance over two symbol sequences (rapidfuzz's C implementation;
    symbols are strings, treated as opaque tokens)."""
    return Levenshtein.distance(a, b)


def best_window_distance(cand_symbols, hyp_symbols):
    """Minimum edit distance between cand_symbols and any window of hyp_symbols whose
    length is within 1 of len(cand_symbols) (tolerates one insertion/deletion worth of
    misrecognition), normalized by the longer of the two lengths. Returns 1.0 (worst)
    if either sequence is empty."""
    L = len(cand_symbols)
    if L == 0 or not hyp_symbols:
        return 1.0
    best = None
    for win_len in (L - 1, L, L + 1):
        if win_len < 1 or win_len > len(hyp_symbols):
            continue
        for start in range(0, len(hyp_symbols) - win_len + 1):
            window = hyp_symbols[start : start + win_len]
            d = _edit_distance(cand_symbols, window)
            ratio = d / max(L, win_len)
            if best is None or ratio < best:
                best = ratio
    if best is None:  # hyp shorter than L-1: compare against the whole thing
        d = _edit_distance(cand_symbols, hyp_symbols)
        best = d / max(L, len(hyp_symbols))
    return best


def retrieve(hypothesis_text, candidates, k=8, threshold=0.4):
    """Pick the top-K candidate hotwords whose phonetic distance to hypothesis_text is
    under threshold. candidates: list of str (deduplicated, order not meaningful).
    Returns a list of (term, score) sorted by ascending score (best match first),
    length <= k."""
    hyp_symbols = phonetic_symbols(hypothesis_text)
    scored = []
    for term in dict.fromkeys(candidates):  # de-dup, keep first occurrence order
        cand_symbols = phonetic_symbols(term)
        score = best_window_distance(cand_symbols, hyp_symbols)
        if score <= threshold:
            scored.append((term, score))
    scored.sort(key=lambda x: x[1])
    return scored[:k]

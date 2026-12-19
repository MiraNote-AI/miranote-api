r"""Leave-one-out eval of per-user context against the running service.

    .venv\Scripts\python.exe ctx_eval.py --eval-dir D:\...\stt-eval --out D:\...\ctx_eval

For each clip the "user's journal" is the reference transcripts of the OTHER
clips from the same source (real clips for real, synthetic mix clips for
synthetic). From them it builds, like the iOS extractor would, a lexicon of the
most frequent English words and proper nouns (cap 200), plus a handful of
correction pairs mined from errors the plain engine made on those other clips.
Three modes are run over HTTP: none (no hotwords at all), defaults (the
service's shared list), and user (user context ahead of the defaults, exactly
what voice-to-text sends). No audio or reference text is written to the repo;
results go to --out.

--url and --token-env default to the local stt-funasr service and its own
STT_FUNASR_TOKEN (service.py); the token comes from that environment
variable only, never from the TestFlight beta token. This script speaks
stt-funasr's /transcribe (use_default_hotwords and hotwords in, text out),
not MiraNote's voice-to-text route, whose answer has no `text`: the tooling
token (TOOLING_TOKENS, api #160) is for scripts that call that route, not
for this one. Since 2026-12-18 the beta's dictation runs on the stt-funasr
instance behind https://beta-stt.miranote.app, so a run against that
instance -- through the tunnel or on its own host -- competes with
testers' calls.
"""
import argparse
import collections
import importlib.util
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

import jieba.posseg as pseg
import jiwer
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "voice-to-text"))
import user_context  # noqa: E402

LATIN = re.compile(r"[A-Za-z][A-Za-z0-9'&.-]*[A-Za-z0-9]|[A-Za-z]")
PROPER_FLAGS = {"nr", "ns", "nt", "nz"}   # person, place, organisation, other proper
MAX_LEXICON = 200
N_PAIRS = 8


def load_score(eval_dir):
    spec = importlib.util.spec_from_file_location("score", eval_dir / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_lexicon(refs):
    """Most frequent English words and proper nouns across the journal."""
    count, first, casing = collections.Counter(), {}, collections.defaultdict(collections.Counter)
    for text in refs:
        for w in LATIN.findall(text):
            if len(w) < 2:
                continue
            key = w.lower()
            count[key] += 1
            first.setdefault(key, len(first))
            casing[key][w] += 1
        for pair in pseg.cut(re.sub(r"[A-Za-z0-9 ]+", " ", text)):
            if pair.flag in PROPER_FLAGS and len(pair.word) >= 2:
                key = pair.word
                count[key] += 1
                first.setdefault(key, len(first))
                casing[key][key] += 1
    ranked = sorted(count, key=lambda k: (-count[k], first[k]))[:MAX_LEXICON]
    return [casing[k].most_common(1)[0][0] for k in ranked]


def join_tokens(tokens):
    out = ""
    for t in tokens:
        out += (" " if out and t.isascii() and out[-1].isascii() else "") + t
    return out


def mine_pairs(score, items, plain):
    """Substitution chunks where the reference side contains an English word."""
    found = collections.Counter()
    for ref, clip_id in items:
        r, h = score.tokens(ref), score.tokens(plain[clip_id])
        out = jiwer.process_words(" ".join(r), " ".join(h) or "<empty>")
        for chunk in out.alignments[0]:
            if chunk.type != "substitute":
                continue
            ref_t = r[chunk.ref_start_idx:chunk.ref_end_idx]
            hyp_t = h[chunk.hyp_start_idx:chunk.hyp_end_idx]
            if any(t.isascii() and t.isalpha() for t in ref_t) and ref_t != hyp_t:
                a, b = join_tokens(hyp_t), join_tokens(ref_t)
                if 0 < len(a) <= 40 and 0 < len(b) <= 40:
                    found[(a, b)] += 1
    return [{"from": a, "to": b} for (a, b), _ in found.most_common(N_PAIRS)]


def token(env_var: str) -> str:
    value = os.environ.get(env_var)
    if not value:
        raise SystemExit(
            f"{env_var} is not set: export the bearer token of the stt-funasr "
            "instance at --url (STT_FUNASR_TOKEN for a local one, service.py). "
            "Never the TestFlight beta token."
        )
    return value


def transcribe(url, headers, path, extra):
    t0 = time.perf_counter()
    with open(path, "rb") as handle:
        resp = requests.post(url + "/transcribe", headers=headers, timeout=180,
                             files={"file": (path.name, handle, "audio/wav")}, data=extra)
    resp.raise_for_status()
    return resp.json()["text"], time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8790")
    ap.add_argument("--token-env", default="STT_FUNASR_TOKEN")
    args = ap.parse_args()
    eval_dir, out_dir = Path(args.eval_dir), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    score = load_score(eval_dir)
    headers = {"Authorization": f"Bearer {token(args.token_env)}"}

    rows = []
    for name in ("manifest_synthetic.jsonl", "manifest_real.jsonl"):
        with open(eval_dir / "data" / name, encoding="utf-8") as handle:
            rows += [json.loads(line) for line in handle]
    rows = [r for r in rows if r["ref"] and (r["source"] == "real" or r["bucket"] == "mix")]
    by_source = {s: [r for r in rows if r["source"] == s] for s in ("real", "synthetic")}

    # Plain run first: it is both the "none" mode and the error source for pairs.
    got = {"none": {}, "defaults": {}, "user": {}}
    contexts = {}
    for r in rows:
        path = eval_dir / r["path"]
        got["none"][r["id"]] = transcribe(args.url, headers, path, {"use_default_hotwords": "false"})
        got["defaults"][r["id"]] = transcribe(args.url, headers, path, {"use_default_hotwords": "true"})
        print("plain/defaults", r["id"], flush=True)
    plain = {k: v[0] for k, v in got["none"].items()}

    for src, items in by_source.items():
        for r in items:
            others = [o for o in items if o["id"] != r["id"]]
            raw = {
                "hotwords": build_lexicon([o["ref"] for o in others]),
                "corrections": mine_pairs(score, [(o["ref"], o["id"]) for o in others], plain),
            }
            ctx = user_context.parse_context(json.dumps(raw, ensure_ascii=False))
            contexts[r["id"]] = {"hotwords": ctx.hotwords, "corrections": ctx.corrections}
            sent = ctx.asr_hotwords(int(os.getenv("STT_FUNASR_USER_HOTWORDS", "50")))
            got["user"][r["id"]] = transcribe(
                args.url, headers, eval_dir / r["path"],
                {"use_default_hotwords": "true", "hotwords": json.dumps(sent, ensure_ascii=False)})
            print("user", r["id"], f"{len(ctx.hotwords)} words {len(ctx.corrections)} pairs", flush=True)

    with open(out_dir / "results.json", "w", encoding="utf-8") as handle:
        json.dump({"modes": {m: {k: {"hyp": v[0], "s": round(v[1], 3)} for k, v in d.items()}
                             for m, d in got.items()},
                   "contexts": contexts}, handle, ensure_ascii=False, indent=1)

    groups = [("real mix", lambda r: r["source"] == "real" and r["bucket"] == "mix"),
              ("real all", lambda r: r["source"] == "real"),
              ("synthetic mix", lambda r: r["source"] == "synthetic")]
    lines = ["| set | mode | MER | EN-term recall | median s | p95 s | n |", "|---|---|---|---|---|---|---|"]
    for gname, pred in groups:
        items = [r for r in rows if pred(r)]
        for mode in ("none", "defaults", "user"):
            refs = [r["ref"] for r in items]
            hyps = [got[mode][r["id"]][0] for r in items]
            er, _ = score.error_rate(refs, hyps)
            lats = sorted(got[mode][r["id"]][1] for r in items)
            lat, p95 = statistics.median(lats), lats[min(len(lats) - 1, int(round(0.95 * (len(lats) - 1))))]
            lines.append(f"| {gname} | {mode} | {er * 100:.1f}% | "
                         f"{score.latin_recall(refs, hyps) * 100:.0f}% | {lat:.2f} | {p95:.2f} | {len(items)} |")
    report = "\n".join(lines)
    (out_dir / "summary.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

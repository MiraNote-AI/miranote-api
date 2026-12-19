"""Benchmark the running service over HTTP against the stt-eval corpus.

    .venv\Scripts\python.exe bench.py --eval-dir D:\dev\jobs\...\stt-eval \
        --url http://127.0.0.1:8790 --token-env STT_FUNASR_TOKEN

The corpus (clips, references) is not in this repo; --eval-dir points at the
extracted stt-eval folder, whose score.py supplies the error-rate tokenizer so
numbers stay comparable with its REPORT.md. Runs each clip twice, without and
with the default hotwords, and prints MER/CER/WER per bucket plus latency.

--url and --token-env default to the local stt-funasr service and its own
STT_FUNASR_TOKEN (service.py); the token comes from that environment
variable only, never from the TestFlight beta token. This script speaks
stt-funasr's /transcribe (use_default_hotwords in; text, latency_s and
duration_s out), not MiraNote's voice-to-text route, whose answer has none
of those: the tooling token (TOOLING_TOKENS, api #160) is for scripts that
call that route, not for this one. Since 2026-12-18 the beta's dictation
runs on the stt-funasr instance behind https://beta-stt.miranote.app, so a
run against that instance -- through the tunnel or on its own host --
competes with testers' calls.
"""
import argparse
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path

import requests


def load_score(eval_dir: Path):
    spec = importlib.util.spec_from_file_location("score", eval_dir / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def manifest(eval_dir: Path):
    rows = []
    for name in ("manifest_synthetic.jsonl", "manifest_real.jsonl"):
        with open(eval_dir / "data" / name, encoding="utf-8") as handle:
            rows += [json.loads(line) for line in handle]
    return [r for r in rows if r["ref"] and r["bucket"] in ("zh", "en", "mix")]


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def token(env_var: str) -> str:
    value = os.environ.get(env_var)
    if not value:
        raise SystemExit(
            f"{env_var} is not set: export the bearer token of the stt-funasr "
            "instance at --url (STT_FUNASR_TOKEN for a local one, service.py). "
            "Never the TestFlight beta token."
        )
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8790")
    ap.add_argument("--token-env", default="STT_FUNASR_TOKEN")
    ap.add_argument("--out", default="bench_out")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    score = load_score(eval_dir)
    rows = manifest(eval_dir)
    headers = {"Authorization": f"Bearer {token(args.token_env)}"}
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    results = {}
    for mode, use_default in (("plain", "false"), ("hotwords", "true")):
        got = {}
        for r in rows:
            path = eval_dir / r["path"]
            t0 = time.perf_counter()
            with open(path, "rb") as handle:
                resp = requests.post(
                    args.url + "/transcribe", headers=headers, timeout=120,
                    files={"file": (path.name, handle, "audio/wav")},
                    data={"use_default_hotwords": use_default},
                )
            wall = time.perf_counter() - t0
            resp.raise_for_status()
            body = resp.json()
            got[r["id"]] = {"hyp": body["text"], "wall_s": wall,
                            "server_s": body["latency_s"], "duration_s": body["duration_s"]}
            print(mode, r["id"], f"{wall:.2f}s", flush=True)
        results[mode] = got
        with open(out_dir / f"{mode}.jsonl", "w", encoding="utf-8") as handle:
            for k, v in got.items():
                handle.write(json.dumps({"id": k, **v}, ensure_ascii=False) + "\n")

    lines = ["| mode | source | zh CER | en WER | mix MER | mix EN recall | all | median s | p95 s | n |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for mode, got in results.items():
        for src in ("synthetic", "real", None):
            cells, lat, n_all = [], [], 0
            for b in ("zh", "en", "mix", None):
                items = [m for m in rows if (src is None or m["source"] == src)
                         and (b is None or m["bucket"] == b)]
                if not items:
                    cells += ["-", "-"] if b == "mix" else ["-"]
                    continue
                refs = [m["ref"] for m in items]
                hyps = [got[m["id"]]["hyp"] for m in items]
                er, _ = score.error_rate(refs, hyps)
                cells.append(f"{er * 100:.1f}%")
                if b == "mix":
                    cells.append(f"{score.latin_recall(refs, hyps) * 100:.0f}%")
                if b is None:
                    n_all = len(items)
                    lat = [got[m["id"]]["wall_s"] for m in items]
            lines.append(f"| {mode} | {src or 'both'} | " + " | ".join(cells) +
                         f" | {statistics.median(lat):.2f} | {pct(lat, 0.95):.2f} | {n_all} |")
    report = "\n".join(lines)
    (out_dir / "summary.md").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()

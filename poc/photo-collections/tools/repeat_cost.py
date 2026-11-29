"""Cost report for repeat-theme pushes, from a copied ledger.json and a
compose.jsonl. Reads only the two paths given; prints no theme names and no
photo ids (theme ids are cut to 8 characters).

    python tools/repeat_cost.py --ledger <copy> --log <compose.jsonl> [--since yyyy-mm-dd]

Rules:
- Repeat pushes are ledger rows with mode == "repeat" and not isDebug. Rows
  without a mode are life fragments. --since keeps rows whose scheduledFor
  date (first 10 characters) is on or after the given day.
- Round cost is the sum of roundUsages[].costCny; round-2 calls is
  roundTwoCalls, else len(roundUsages).
- Compose cost is the sum of costCny over compose.jsonl job lines whose
  group_key equals the row's groupKey. Round lines (they carry a "kind" key)
  and cc_ test submissions are skipped, as in log_stats.py.
- Life-fragment mean per push: the mean costCny of the remaining compose jobs,
  i.e. those whose group_key is not one of the ledger's repeat groupKeys
  (all repeat rows, whatever --since or isDebug say).
- Estimate: a user gets a repeat push on 1 night in 4 (the rotation), so
  per night = (mean repeat push + 3 x life mean) / 4; per month = 30 nights.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

TEST_PREFIX = "cc_"
ROTATION = 4
NIGHTS_PER_MONTH = 30


def _jobs(log_path: Path) -> List[dict]:
    jobs = []
    for raw in Path(log_path).read_text(encoding="utf-8").split("\n"):
        try:
            entry = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(entry, dict) or "kind" in entry:
            continue
        if str(entry.get("group_key") or "").startswith(TEST_PREFIX):
            continue
        if isinstance(entry.get("costCny"), (int, float)):
            jobs.append(entry)
    return jobs


def _num(value) -> float:
    return float(value) if isinstance(value, (int, float)) else 0.0


def summarize(ledger_path: Path, log_path: Path, *, since: Optional[str] = None) -> dict:
    rows = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
    rows = [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
    repeat_keys = {r.get("groupKey") for r in rows if r.get("mode") == "repeat"}
    jobs = _jobs(log_path)
    compose_by_key: Dict[str, float] = {}
    life_costs = []
    for job in jobs:
        key = job.get("group_key")
        if key in repeat_keys:
            compose_by_key[key] = compose_by_key.get(key, 0.0) + job["costCny"]
        else:
            life_costs.append(job["costCny"])

    pushes = []
    for r in rows:
        if r.get("mode") != "repeat" or r.get("isDebug"):
            continue
        day = str(r.get("scheduledFor") or "")[:10]
        if since and day < since:
            continue
        usages = r.get("roundUsages")
        usages = [u for u in usages if isinstance(u, dict)] if isinstance(usages, list) else []
        calls = r.get("roundTwoCalls")
        if not isinstance(calls, int):
            calls = len(usages)
        round_cost = sum(_num(u.get("costCny")) for u in usages)
        compose_cost = compose_by_key.get(r.get("groupKey"), 0.0)
        pushes.append({"groupKey": r.get("groupKey"), "date": day,
                       "themeId": str(r.get("themeId") or "")[:8],
                       "round2_calls": calls, "round_cost": round_cost,
                       "compose_cost": compose_cost})

    total = sum(p["round_cost"] + p["compose_cost"] for p in pushes)
    mean = total / len(pushes) if pushes else 0.0
    life_mean = sum(life_costs) / len(life_costs) if life_costs else 0.0
    per_night = (mean + (ROTATION - 1) * life_mean) / ROTATION
    return {"pushes": pushes, "total_cny": total, "mean_per_push_cny": mean,
            "life_mean_cny": life_mean, "per_night_cny": per_night,
            "per_month_cny": per_night * NIGHTS_PER_MONTH}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ledger", required=True, type=Path)
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--since", default=None, help="yyyy-mm-dd")
    args = ap.parse_args(argv)
    for p in (args.ledger, args.log):
        if not p.exists():
            print("no file at {}".format(p))
            return 1
    s = summarize(args.ledger, args.log, since=args.since)
    print("{:<10} {:<8} {:>5} {:>10} {:>10}".format("date", "theme", "calls", "round", "compose"))
    for p in s["pushes"]:
        print("{:<10} {:<8} {:>5} {:>10.4f} {:>10.4f}".format(
            p["date"], p["themeId"], p["round2_calls"], p["round_cost"], p["compose_cost"]))
    print("pushes: {}".format(len(s["pushes"])))
    print("total: {:.4f} CNY".format(s["total_cny"]))
    print("mean per push: {:.4f} CNY".format(s["mean_per_push_cny"]))
    print("life-fragment mean per push: {:.4f} CNY".format(s["life_mean_cny"]))
    print("estimate per user per night: {:.4f} CNY".format(s["per_night_cny"]))
    print("estimate per user per month: {:.4f} CNY".format(s["per_month_cny"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

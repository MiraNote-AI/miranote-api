import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import repeat_cost  # noqa: E402


def _write(tmp_path, rows, lines):
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps(rows), encoding="utf-8")
    log = tmp_path / "compose.jsonl"
    log.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    return ledger, log


def _row(group, theme, day, costs, **extra):
    row = {"mode": "repeat", "isDebug": False, "groupKey": group, "themeId": theme,
           "scheduledFor": day,
           "roundUsages": [{"promptTokens": 1, "completionTokens": 1, "costCny": c, "model": "m"}
                           for c in costs]}
    row.update(extra)
    return row


def test_repeat_cost_buckets_mixed_log(tmp_path):
    rows = [
        _row("g1", "aaaaaaaa-1111", "2026-11-20", [0.004, 0.006], roundTwoCalls=3),
        _row("g2", "bbbbbbbb-2222", "2026-11-21", [0.01]),
        _row("gd", "cccccccc", "2026-11-21", [9.0], isDebug=True),
        {"groupKey": "life1", "scheduledFor": "2026-11-21"},  # no mode: life fragment
    ]
    lines = [
        {"group_key": "g1", "costCny": 0.03, "status": "ok"},
        {"group_key": "g2", "costCny": 0.05, "status": "ok"},
        {"group_key": "life1", "costCny": 0.02, "status": "ok"},
        {"group_key": "life2", "costCny": 0.04, "status": "ok"},
        {"group_key": "cc_test", "costCny": 5.0},
        {"kind": "round2", "group_key": "g1", "costCny": 7.0},
        {"kind": "round1", "costCny": 7.0},
    ]
    ledger, log = _write(tmp_path, rows, lines)
    s = repeat_cost.summarize(ledger, log)
    assert [p["groupKey"] for p in s["pushes"]] == ["g1", "g2"]
    assert s["pushes"][0]["round2_calls"] == 3
    assert s["pushes"][1]["round2_calls"] == 1
    assert s["pushes"][0]["round_cost"] == pytest.approx(0.01)
    assert s["pushes"][0]["compose_cost"] == pytest.approx(0.03)
    assert s["life_mean_cny"] == pytest.approx(0.03)
    assert s["total_cny"] == pytest.approx(0.01 + 0.03 + 0.01 + 0.05)

    since = repeat_cost.summarize(ledger, log, since="2026-11-21")
    assert [p["groupKey"] for p in since["pushes"]] == ["g2"]


def test_repeat_cost_ledger_without_usage(tmp_path):
    rows = [{"mode": "repeat", "isDebug": False, "groupKey": "g1", "themeId": "t"}]
    ledger, log = _write(tmp_path, rows, [])
    s = repeat_cost.summarize(ledger, log)
    assert s["pushes"][0]["round2_calls"] == 0
    assert s["total_cny"] == 0
    assert s["mean_per_push_cny"] == 0
    assert s["life_mean_cny"] == 0
    assert s["per_night_cny"] == 0


def test_repeat_cost_per_push_and_estimate(tmp_path):
    rows = [_row("g1", "t1", "2026-11-20", [0.01]), _row("g2", "t2", "2026-11-21", [0.02])]
    lines = [{"group_key": "l1", "costCny": 0.1}, {"group_key": "l2", "costCny": 0.3}]
    ledger, log = _write(tmp_path, rows, lines)
    s = repeat_cost.summarize(ledger, log)
    assert s["mean_per_push_cny"] == pytest.approx(0.015)
    assert s["life_mean_cny"] == pytest.approx(0.2)
    assert s["per_night_cny"] == pytest.approx((0.015 + 3 * 0.2) / 4)
    assert s["per_month_cny"] == pytest.approx(s["per_night_cny"] * 30)


def test_repeat_cost_cli_prints_no_names(tmp_path, capsys):
    rows = [_row("g1", "abcdef0123456789", "2026-11-20", [0.01], themeName="SECRETNAME")]
    ledger, log = _write(tmp_path, rows, [])
    assert repeat_cost.main(["--ledger", str(ledger), "--log", str(log)]) == 0
    out = capsys.readouterr().out
    assert "abcdef01" in out and "abcdef012" not in out
    assert "SECRETNAME" not in out

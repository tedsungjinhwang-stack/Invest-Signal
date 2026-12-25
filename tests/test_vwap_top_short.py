"""📉 세션VWAP 상단 숏(12-25 · SKYAI) — 펌핑 → 1h 단기선 터치·하방 돌파 → 반등해 세션 VWAP 상단."""

import numpy as np
import pandas as pd

from invest_signal import notify, scanner
from invest_signal.indicators import supertrend_full
from invest_signal.signals import vwap_top_short as vt


def _frame(mode="돌파", pump_to=2.6):
    """15m: 1.0 횡보 9일 → 하루 펌핑 → 하루 고점 횡보 → 새 세션 3시간째에 급락(돌파)·꼬리(터치)·그대로(없음) → 반등."""
    k, sw = pump_to, 0.02 * np.sin(np.arange(96 + 12) * np.pi / 2)          # 펌핑·고점 횡보 모두 1h 폭 ±2%
    dip = {"돌파": np.linspace(0.94, 0.75, 4), "터치": np.full(4, 0.94), "없음": np.full(4, 0.94)}[mode]
    c = np.r_[1.0 + 0.004 * np.sin(np.arange(9 * 96) / 5), np.linspace(1.0, k * 0.97, 96) + k * sw[:96], k * (0.97 + sw),
              k * dip, np.linspace(k * dip[-1], k * 1.0, 16), np.full(6, k * 1.0)]
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range("2026-12-01", periods=len(c), freq="15min", tz="UTC")
    df = pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.001, "Low": np.minimum(o, c) * 0.999,
                       "Close": c, "Volume": 1000.0}, index=idx)
    if mode == "터치":                                                       # 꼬리만 상승선 바로 아래로
        a = 9 * 96 + 96 + 96 + 12
        h = df.iloc[:a].resample("1h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"})
        df.iloc[a + 1, 2] = supertrend_full(h, 22, 3.0)["line"].iloc[-1] * 0.999
    return df


def _first(df, params=vt.Params()):
    xs = vt._touches(df, params)
    assert xs
    return xs[-1]


def test_detects_only_when_touched_and_only_recent():
    df = _frame()
    x = _first(df)
    assert x["arm_kind"] == "돌파" and x["pump"] > 1.2 and x["arm"] < x["bar"]
    row = df.iloc[x["pos"]]
    assert row.High >= x["upper"] > x["vwap"]
    assert vt.detect(df.iloc[:x["pos"]], "XUSDT") == []                    # 닿기 직전 봉까지는 없다
    ev = vt.detect(df.iloc[:x["pos"] + 1], "XUSDT")                        # 닿은 15m봉이 끝나면 바로
    assert len(ev) == 1 and ev[0].price == row.Close
    keys = {e.dedup_key for m in range(1, 5) for e in vt.detect(df.iloc[:x["pos"] + m], "XUSDT")}
    assert keys == {ev[0].dedup_key}                                       # 다음 스캔들도 같은 자리(중복 알림 없음)
    assert vt.detect(df.iloc[:x["pos"] + 5], "XUSDT") == []                # 한 시간 지난 건 안 낸다


def test_touch_and_break_both_count_but_plain_retest_does_not():
    assert _first(_frame("돌파"))["arm_kind"] == "돌파"
    assert _first(_frame("터치"))["arm_kind"] == "터치"
    assert vt._touches(_frame("없음"), vt.Params()) == []                     # 상승선을 안 건드리면 없다


def test_needs_big_pump():
    small = _frame(pump_to=1.8)                                            # +80%
    assert vt._touches(small, vt.Params()) == [] and vt.detect(small, "XUSDT") == []
    assert vt._touches(small, vt.Params(min_pump=0.5))


def test_partial_first_hour_does_not_change_result():
    df = _frame()
    a, b = _first(df), _first(df.iloc[2:])
    assert a["bar"] == b["bar"] and a["pos"] == b["pos"] + 2 and abs(a["upper"] - b["upper"]) < 1e-9


def test_scanner_and_line():
    df = _frame()
    df = df.iloc[:_first(df)["pos"] + 1]
    cfg = {"signal": {"vwap_top_short": {"enabled": True}}}
    tick = {"XUSDT": {"quote_volume": 5e7, "change_pct": 0.25}}
    ev = scanner._scan_vwap_top_short(cfg, {"XUSDT": df, "NONE": None}, tick, log=lambda *a: None)
    line = notify._event_line(ev[0], "u", "X", "crypto")
    assert "펌핑" in line and "1h 단기선 하방돌파(" in line and "세션VWAP 상단" in line and "직전 고점" in line
    assert "$50M" in line and "24h +25%" in line and "회복구간" not in line
    thin = {"XUSDT": {"quote_volume": 1e6}}
    assert scanner._scan_vwap_top_short(cfg, {"XUSDT": df}, thin, log=lambda *a: None) == []
    assert scanner._scan_vwap_top_short({"signal": {}}, {"XUSDT": df}, tick) == []

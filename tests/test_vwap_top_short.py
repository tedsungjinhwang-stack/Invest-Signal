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
    day = pd.Timestamp("2026-12-12", tz="UTC")                             # 반등하는 마지막 세션
    assert [x for x in vt._touches(_frame("돌파"), vt.Params()) if x["bar"] >= day]
    assert not [x for x in vt._touches(_frame("없음"), vt.Params()) if x["bar"] >= day]   # 상승선을 안 건드리면 없다


def test_star_and_optional_pump_floor():
    big, small = _frame(), _frame(pump_to=1.8)                             # +160% · +80%
    at = lambda f: f.iloc[:_first(f)["pos"] + 1]                           # noqa: E731
    assert vt.detect(at(big), "XUSDT")[0].detail["star"] is True
    assert vt.detect(at(small), "XUSDT")[0].detail["star"] is False
    assert vt.detect(at(small), "XUSDT", vt.Params(min_pump=1.2)) == []


def _flat(gain, n=1088, days_ago=0.0, turn=1e6):
    """15m 횡보하다 days_ago일 전에 끝나는 하루 동안 gain만큼 오른 코인(그 뒤 제자리로)."""
    c = np.ones(n)
    e = n - int(days_ago * 96)
    c[e - 96:e] = np.linspace(1, 1 + gain, 96)
    c[e:] = 1 + gain if days_ago == 0 else 1.0
    idx = pd.date_range("2026-12-01", periods=n, freq="15min", tz="UTC")
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": 1.0, "QuoteVolume": turn}, index=idx)


def test_top_watch_keeps_former_top_coins():
    fr = {f"C{i}": _flat(0.10 + i / 100) for i in range(8)}                # 지금 TOP5 = C3~C7
    fr |= {"OLD": _flat(0.9, days_ago=2), "GONE": _flat(0.9, days_ago=6), "THIN": _flat(2.0, turn=1e3), "NONE": None}
    w = vt.top_watch(fr)
    assert w["C7"]["now"] == 1 and "OLD" in w and w["OLD"]["now"] is None   # 이틀 전 1위 — 지금은 순위 밖이어도 감시
    assert w["OLD"]["rank"] == 1 and w["OLD"]["gain"] > 0.8
    assert (fr["OLD"].index[-1] - w["OLD"]["last"]).total_seconds() / 86400 < 2.1
    assert "GONE" not in w and "THIN" not in w and "NONE" not in w          # 3일 지남 · 거래대금 미달
    assert "GONE" in vt.top_watch(fr, vt.Params(top_days=7))


def test_partial_first_hour_does_not_change_result():
    df = _frame()
    a, b = _first(df), _first(df.iloc[2:])
    assert a["bar"] == b["bar"] and a["pos"] == b["pos"] + 2 and abs(a["upper"] - b["upper"]) < 1e-9


def test_scanner_and_line():
    df = _frame()
    df = df.iloc[:_first(df)["pos"] + 1].assign(QuoteVolume=1e6)
    cfg = {"signal": {"vwap_top_short": {"enabled": True}}}
    tick = {"XUSDT": {"quote_volume": 5e7, "change_pct": 0.25}}
    ev = scanner._scan_vwap_top_short(cfg, {"XUSDT": df, "NONE": None}, tick, log=lambda *a: None)
    line = notify._event_line(ev[0], "u", "X", "crypto")
    assert "⭐10일 +" in line and "1h 단기선 하방돌파(" in line and "세션VWAP 상단" in line and "직전 고점" in line
    assert "$50M" in line and "24h +25%" in line and "회복구간" not in line
    ev[0].detail.update(top_now=None, top_rank=2, top_gain=0.41, star=False,
                        top_last=(ev[0].bar_time - pd.Timedelta(hours=20)).isoformat())
    line = notify._event_line(ev[0], "u", "X", "crypto")
    assert "👀상승률 2위였던 코인(20시간 전까지 TOP5 · 그때 +41%)" in line and "⭐" not in line and "🔥" not in line
    ev[0].detail["top_now"] = 3
    assert "🔥지금 상승률 3위" in notify._event_line(ev[0], "u", "X", "crypto")
    never = {"XUSDT": df.assign(QuoteVolume=1e3)}                          # TOP5에 든 적 없으면(대금 미달) 안 낸다
    assert scanner._scan_vwap_top_short(cfg, never, tick, log=lambda *a: None) == []
    assert scanner._scan_vwap_top_short(cfg, {"XUSDT": df}, {"XUSDT": {"quote_volume": 1e6}}, log=lambda *a: None) == []
    assert scanner._scan_vwap_top_short({"signal": {}}, {"XUSDT": df}, tick) == []

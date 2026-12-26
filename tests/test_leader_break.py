"""⚡ 모멘텀 — 24h 상승률 순위 · 감시 목록 · 1h 단기선 돌파/터치."""

import numpy as np
import pandas as pd

from invest_signal import notify
from invest_signal.indicators import supertrend_full
from invest_signal.signals import leader_break as lb

T = {"A": {"change_pct": 0.5, "quote_volume": 2e7}, "B": {"change_pct": 0.9, "quote_volume": 1e6},
     "C": {"change_pct": 0.3, "quote_volume": 9e6}, "D": {"change_pct": 0.1, "quote_volume": 5e7}}


def _h1(c):
    c = np.asarray(c, float)
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range("2026-11-01", periods=len(c), freq="1h", tz="UTC")
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.004, "Low": np.minimum(o, c) * 0.996, "Close": c, "Volume": 1.0}, index=idx)


def _down_then(last):
    """500h 천천히 하락(단기선 하락) 뒤 last를 이어 붙인다."""
    return _h1(np.r_[np.linspace(2.0, 1.0, 500), last])


def test_leaders_need_turnover_and_universe():
    p = lb.Params(top_n=2)
    assert [s for s, _ in lb.leaders(T, set(T), p)] == ["A", "C"]          # B는 거래대금 미달
    assert [s for s, _ in lb.leaders(T, {"C", "D"}, p)] == ["C", "D"]


def test_watch_list_keeps_recent_leaders_with_turnover():
    top = lb.leaders(T, set(T), lb.Params(top_n=1))
    got = lb.watch_list(top, {"C": 1, "D": 2, "B": 3, "Z": 4, "A": 5}, set(T), lb.Params(), T)
    assert got == [("A", None), ("D", 2), ("C", 1)]                        # 최근 등재 순 · B 대금 미달 · Z 상장폐지


def test_break_and_touch_events_on_closed_bars_only():
    p = lb.Params()
    df = _down_then([1.0, 1.15])                                           # 단기선을 종가로 넘김 → 상승 전환
    end = df.index[-1] + pd.Timedelta(hours=1)
    assert [k for k, _ in lb.events_1h(df, end, p)] == [lb.BREAK]
    assert lb.events_1h(df, end - pd.Timedelta(minutes=1), p) == []        # 아직 안 끝난 봉
    base = _down_then([1.0, 1.0])
    line = supertrend_full(base, 22, 3.0)["line"].iloc[-1]
    df = base.copy()
    df.iloc[-1, 1] = line * 1.001                                          # 꼬리만 위 저항선에 닿음
    assert [k for k, _ in lb.events_1h(df, end, p)] == [lb.TOUCH]


def test_detect_and_line():
    h1 = _down_then([1.0, 1.15])
    now = h1.index[-1] + pd.Timedelta(hours=1)
    i15 = pd.date_range(end=now - pd.Timedelta(minutes=15), periods=60, freq="15min")
    df15 = pd.DataFrame({"Close": np.linspace(1.0, 1.15, 60)}, index=i15)
    ev = lb.detect(h1, df15, "XUSDT", now)
    assert ev.bar_time == now and ev.price == 1.15 and ev.detail["triggers"] == [lb.BREAK] and ev.detail["align"] == "역배열"
    ev.detail.update(rank=2, gain_24h=0.31, turnover_24h=2.5e7)
    line = notify.event_line(ev)
    assert "⚠️ · 🆕1h단기선돌파 · 2위 · " in line and "상승초기" not in line and line.endswith("24h +31% · $25M · 20선 위")
    ev.detail.update(rank=None, watch_days=3, best_rank=1)
    ev.detail["align"] = "정배열"
    assert notify.event_line(ev).endswith("20선 위 · ↑정배열")
    assert "추적 3일차 · 최고 1위" in notify.event_line(ev) and "⚠️" not in notify.event_line(ev)
    assert lb.detect(h1.iloc[-300:], df15, "XUSDT", now) is None            # MA480을 못 재는 새 종목은 안 본다
    assert lb.detect(None, df15, "XUSDT", now) is None

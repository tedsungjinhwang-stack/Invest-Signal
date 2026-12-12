"""📉 파동끝 숏(12-07) — C파 시작→첫 고점 뒤 0.382 되돌림 · 역피보 1.13 도달 · 하락 다이버."""

import numpy as np
import pandas as pd

from invest_signal import notify
from invest_signal.signals import wave_short as ws


def _frame(pull_to=1.26, extra=0):
    """횡보(1.00~1.01) → 260 저점 0.95(S) → 261~280 급등 1.45(H1) → 되돌림 pull_to → 천천히 올라 1.13(≈1.519)."""
    base = 1.005 + 0.005 * np.sin(np.arange(260) / 3)
    rally = np.linspace(0.96, 1.45, 20)
    back = np.linspace(1.42, pull_to + 0.01, 8)
    up = np.linspace(pull_to + 0.02, 1.53, 22)
    c = np.r_[base, [0.95], rally, back, up, np.full(extra, 1.5)]
    hi, lo = c * 1.002, c * 0.998
    lo[260] = 0.95 * 0.998
    lo[281:289] = np.minimum(lo[281:289], back - 0.01)
    lo[287] = pull_to
    idx = pd.date_range("2026-12-01", periods=len(c), freq="15min", tz="UTC")
    return pd.DataFrame({"Open": c, "High": hi, "Low": lo, "Close": c, "Volume": 1.0}, index=idx)


def test_short_at_inverse_fib_113_with_bear_divergence():
    df = _frame()
    ev = ws.detect(df, "XUSDT")
    assert len(ev) == 1
    d = ev[0].detail
    assert 0.36 <= d["retrace"] <= 0.40 and d["div"] and d["rsi_now"] < d["rsi_top"]
    s, h = d["wave_start"], d["wave_top"]
    assert abs(d["levels"]["1.13"] - (s + 1.13 * (h - s))) < 1e-3 and set(d["levels"]) == {"1.13", "1.272", "1.618"}
    first = int(np.flatnonzero(df.High.to_numpy() >= s + 1.13 * (h - s))[0])
    assert ev[0].bar_time == df.index[first] and first >= len(df) - 5               # 1.13에 처음 닿은 봉
    d.update(turnover_24h=5e6, gain_24h=0.4)
    line = notify._event_line(ev[0], "u", "X", "crypto")
    assert "1~3파 +53% · 4파 되돌림 0.38" in line and "1.13 1.519" in line and "하락다이버" in line and "$5.0M" in line
    assert ws.detect(_frame(extra=10), "XUSDT") == []                         # 지나간 건 안 낸다


def test_shallow_or_deep_pullback_is_skipped():
    assert ws.detect(_frame(pull_to=1.36), "XUSDT") == []      # ≈0.18 되돌림 — 얕다
    assert ws.detect(_frame(pull_to=1.10), "XUSDT") == []      # ≈0.70 되돌림 — 기본 0.33~0.45 밖
    assert len(ws.detect(_frame(pull_to=1.10), "XUSDT", ws.Params(retr_max=0.786))) == 1


def test_needs_bear_divergence_unless_disabled(monkeypatch):
    monkeypatch.setattr(ws, "_rsi", lambda c, n: np.arange(len(c), dtype=float))   # RSI가 계속 오르면 다이버 아님
    assert ws.detect(_frame(), "XUSDT") == []
    ev = ws.detect(_frame(), "XUSDT", ws.Params(need_div=False))
    assert len(ev) == 1 and not ev[0].detail["div"] and "하락다이버" not in notify._event_line(ev[0], "u", "X", "crypto")


def test_section_title():
    ev = ws.detect(_frame(), "XUSDT")
    msg = notify.format_events(ev, [], {}, title=notify.fire_only_title(ev, ("wave_short",)))
    assert msg.startswith("📉 <b>파동끝 숏</b> · ") and "\n📉 <b>파동끝 숏</b>\n" in msg


def test_oi_divergence_helper():
    """12-12 — 1.13 닿은 때 OI(USD)가 첫 고점(H1) 때보다 낮으면 OI 다이버."""
    idx = pd.date_range("2026-12-01", periods=10, freq="15min", tz="UTC")
    oi = pd.Series([100, 110, 120, 118, 115, 112, 108, 105, 103, 101.0], index=idx)
    d = ws.oi_divergence(oi, idx[1], idx[6])          # 고점 봉 끝(idx2=120) vs 닿은 봉 끝(idx7=105)
    assert d["oi_div"] and d["oi_top"] == 120 and d["oi_now"] == 105
    assert not ws.oi_divergence(oi, idx[0], idx[0])["oi_div"]
    assert ws.oi_divergence(None, idx[1], idx[6]) is None
    ev = ws.detect(_frame(), "XUSDT")[0]
    ev.detail.update(d)
    assert "OI 다이버(첫 고점 대비 -12%)" in notify._event_line(ev, "u", "X", "crypto")

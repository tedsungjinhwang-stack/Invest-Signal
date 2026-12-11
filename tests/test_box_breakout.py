import numpy as np
import pandas as pd

from invest_signal import notify
from invest_signal.signals import box_breakout as bb


def _frame(breakout=True, wide=False):
    p = np.r_[np.full(300, 0.9), np.linspace(0.9, 1.3, 100), np.linspace(1.3, 1.1, 150),
              1.1 + 0.02 * np.sin(np.arange(150)) * (4 if wide else 1)]
    v = np.full(len(p), 1000.0)
    if breakout:
        p = np.r_[p, 1.16]
        v = np.r_[v, 20000.0]
    idx = pd.date_range("2026-12-01", periods=len(p), freq="15min", tz="UTC")
    hi, lo = p * 1.002, p * 0.998
    if breakout:
        hi[-1], lo[-1] = 1.161, 1.10
    return pd.DataFrame({"Open": p, "High": hi, "Low": lo, "Close": p, "QuoteVolume": v}, index=idx)


def test_box_breakout_detects_and_formats():
    df = _frame()
    ev = bb.detect(df, None, "XUSDT")
    assert len(ev) == 1
    d = ev[0].detail
    assert d["box_hours"] >= 24 and d["box_width"] < 0.12 and d["vol_mult"] >= 5 and d["breakout"] > 0
    assert d["box_low"] < d["stop"] < d["box_high"] == d["entry"] < ev[0].price < d["target"]
    assert d["close_pos"] > 0.9 and d["below_30d"] is not None
    line = notify._event_line(ev[0], "https://x", "X", "crypto")
    assert "박스 " in line and "거래량 20배" in line and "🎯목표" in line and "박스 중간" in line and ("눌림 진입" in line or "바로 진입" in line)


def test_box_breakout_rejects():
    assert bb.detect(_frame(breakout=False), None, "XUSDT") == []           # 돌파 봉 없음
    assert bb.detect(_frame(wide=True), None, "XUSDT") == []                # 박스 폭이 넓으면(10% 밴드 밖) 박스 아님
    df = _frame(); df.iloc[-1, df.columns.get_loc("QuoteVolume")] = 3000.0
    assert bb.detect(df, None, "XUSDT") == []                               # 거래량 5배 미만
    up = _frame(); up["Close"] = up["Close"] + np.linspace(0, 3, len(up)); up["High"] = up["Close"] * 1.002; up["Low"] = up["Close"] * 0.998
    assert bb.detect(up, None, "XUSDT") == []                               # 정배열(120>240) 자리


def test_quarter_vwap_cross_mark():
    df = _frame()
    idx4 = pd.date_range("2026-11-25", periods=60, freq="4h", tz="UTC")
    g = pd.DataFrame({"High": 1.13, "Low": 1.11, "Close": 1.12, "Volume": 1000.0}, index=idx4)   # 분기 VWAP 1.12
    d = bb.detect(df, g, "XUSDT")[0].detail
    assert abs(d["qvwap"] - 1.12) < 1e-9 and d["qcross"]                  # 직전 종가(~1.1) < 1.12 ≤ 돌파 종가 1.16
    line = notify._event_line(bb.detect(df, g, "XUSDT")[0], "https://x", "X", "crypto")
    assert "🔷분기VWAP 1.12 돌파" in line
    g2 = g.assign(High=1.21, Low=1.19, Close=1.2)                          # 분기 VWAP 1.2 — 아직 아래
    assert not bb.detect(df, g2, "XUSDT")[0].detail["qcross"]
    assert bb.detect(df, None, "XUSDT")[0].detail["qvwap"] is None


def test_long_supertrend_must_be_up():
    """12-11(BIO) — 15m 장기 수트(30×6)가 하락(가격이 장기선 아래)인 돌파는 안 낸다."""
    df, g = _frame(), None
    ev = bb.detect(df, g, "XUSDT")
    assert ev
    from invest_signal.indicators import supertrend_full
    k = df.index.get_loc(ev[0].bar_time)
    assert supertrend_full(df, 30, 6.0)["dir"].iloc[k] > 0
    import unittest.mock as um
    down = pd.DataFrame({"dir": -1.0, "line": df["Close"] * 1.05}, index=df.index)
    with um.patch.object(bb, "supertrend_full", return_value=down):
        assert bb.detect(df, g, "XUSDT") == []
    assert bb.detect(df, g, "XUSDT", bb.Params(long_st=None))

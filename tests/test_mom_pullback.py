"""🚀 모멘텀 눌림목(12-26 · CATI) — 파동마다 0.236+ 되돌림 → 세션 VWAP 상단 다시 터치."""

import numpy as np
import pandas as pd

from invest_signal import notify
from invest_signal.signals import mom_pullback as mp
from invest_signal.signals.hour1 import Hour1


def _frame(peak=1.30, pull=1.20, start="2026-12-08", back=1.29):
    """15m: 9일 횡보(1.0) → 6시간 상승(peak) → 다음 세션에 pull까지 눌림(6시간) → 다시 back까지 반등(3시간)."""
    c = np.r_[1.0 + 0.003 * np.sin(np.arange(9 * 96 + 72) / 5), np.linspace(1.0, peak, 24), np.linspace(peak, pull, 24),
              np.linspace(pull, back, 12)]
    o = np.r_[c[0], c[:-1]]
    idx = pd.date_range(start, periods=len(c), freq="15min", tz="UTC")
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.001, "Low": np.minimum(o, c) * 0.999, "Close": c, "Volume": 1000.0}, index=idx)


def _h4(df, before=60):
    """df 앞쪽을 채우는 4h봉(가격 1.0) + df를 묶은 4h봉."""
    pre = pd.date_range(end=df.index[0] - pd.Timedelta(hours=4), periods=before * 6, freq="4h")
    a = pd.DataFrame({"Open": 1.0, "High": 1.003, "Low": 0.997, "Close": 1.0, "Volume": 16000.0}, index=pre)
    return pd.concat([a, df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})])


def test_retouch_after_pullback_fires_once():
    df = _frame()
    h4 = _h4(df)
    xs = mp._touches(df, h4, mp.Params())
    assert len(xs) == 1
    x = xs[0]
    assert abs(x["leg"] - 0.30) < 0.02 and 0.25 < x["retr"] < 0.45 and x["upper"] > x["month"]
    assert mp.detect(df.iloc[:x["pos"]], h4, "XUSDT") == []                 # 닿기 직전까지는 없다
    ev = mp.detect(df.iloc[:x["pos"] + 1], h4, "XUSDT")
    assert len(ev) == 1 and ev[0].price == df.Close.iloc[x["pos"]]
    d = ev[0].detail
    assert d["stop"] < d["pull_low"] < ev[0].price < d["peak"] < d["target"]
    d.update(gain_24h=0.12, turnover_24h=5e6)
    line = notify.event_line(ev[0])
    assert "파동 +31%(" in line and "되돌림 " in line and "세션VWAP 상단" in line and "눌림 저점" in line and "$5.0M" in line


def test_conditions():
    touches = lambda df, p=mp.Params(): mp._touches(df, _h4(df), p)          # noqa: E731
    assert touches(_frame(peak=1.12, pull=1.06, back=1.115)) == []           # 파동 +12%는 작다
    assert touches(_frame(peak=1.12, pull=1.06, back=1.115), mp.Params(min_leg=0.08))
    assert touches(_frame(pull=1.26)) == []                                  # 되돌림 13%
    assert touches(_frame(start="2026-11-22")) == []                         # 자리가 12월 2일 — 월초 3일은 안 본다
    df = _frame()
    assert mp._touches(df, None, mp.Params()) == []                          # 월 VWAP을 못 재면 안 낸다
    high = _h4(df)
    high.iloc[:-60, :4] *= 3                                                 # 월 VWAP 상단이 가격보다 위
    high.loc[high.index < df.index[0], ["Open", "High", "Low", "Close"]] = 3.0
    assert mp._touches(df, high, mp.Params()) == []


def test_waves_restart_from_last_pullback_low():
    """맨 처음 저점이 아니라 파동마다 — 새 고점이 나면 직전 눌림 저점이 다음 파동의 시작."""
    p = [1.0, 1.4, 1.2, 1.6, 1.45, 1.47]                                    # 1.0→1.4 · 눌림 1.2(50%) · →1.6 · 눌림 1.45
    c = np.concatenate([np.linspace(a, b, 40, endpoint=False) for a, b in zip(p, p[1:])])
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"Open": o, "High": np.maximum(o, c), "Low": np.minimum(o, c), "Close": c, "Volume": 1.0},
                      index=pd.date_range("2026-12-08", periods=len(c), freq="15min", tz="UTC"))
    S, P, L, _ = mp.waves(Hour1(df), 0.236)
    assert abs(S[-1] - 1.2) < 0.01 and abs(P[-1] - 1.6) < 0.01 and abs(L[-1] - 1.45) < 0.01
    S2, *_ = mp.waves(Hour1(df), 0.6)                                       # 50% 눌림을 파동으로 안 치면 처음 저점부터
    assert abs(S2[-1] - 1.0) < 0.01


def test_month_upper_joins_4h_history():
    """15m로 못 덮는 월초를 4h로 이으면, 처음부터 1h로 잰 값과 거의 같다."""
    rng = np.random.default_rng(1)
    c = 1 + np.cumsum(rng.normal(size=24 * 96)) * 0.002
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.001, "Low": np.minimum(o, c) * 0.999, "Close": c, "Volume": rng.uniform(1, 9, len(c))},
                      index=pd.date_range("2026-12-01", periods=len(c), freq="15min", tz="UTC"))
    h4 = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    full = mp.month_upper(Hour1(df), None)[-1]
    part = mp.month_upper(Hour1(df.iloc[-1000:]), h4)[-1]
    assert abs(part / full - 1) < 0.003
    assert np.isnan(mp.month_upper(Hour1(df.iloc[-1000:]), None)[-1])


def test_waves_ignore_ripples_inside_one_hour():
    """1h봉 하나 안에서 찔렀다 되돌린 15m 잔물결은 파동이 아니다(15m으로 재면 CATI 자리를 놓쳤다)."""
    c = np.linspace(1.0, 1.4, 80)
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"Open": o, "High": np.maximum(o, c), "Low": np.minimum(o, c), "Close": c, "Volume": 1.0},
                      index=pd.date_range("2026-12-08", periods=80, freq="15min", tz="UTC"))
    df.iloc[41, 2] = 1.12                                                   # 11번째 시간 가운데에서 꼬리로 깊게 찌름
    S, P, *_ = mp.waves(Hour1(df), 0.236)
    assert S[-1] == 1.0 and abs(P[-1] - 1.4) < 1e-9

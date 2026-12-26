"""🚀 모멘텀 눌림목(12-26 요청 · CATI) — 크게 오른 코인이 파동의 0.236 이상 되돌리며 세션 VWAP 상단 아래로 떨어졌다가
다시 세션 VWAP 상단에 닿는 순간(1h 차트 · 롱).

  ① 가격이 월 VWAP 상단(+1σ) 위 — 월초 3일은 월 VWAP이 막 새로 시작해 뜻이 없으므로 안 본다
  ② 파동마다(요청): 직전 눌림 저점(S) → 고점(P)이 +15% 이상. 맨 처음 저점이 아니라 그 파동의 시작부터 잰다
  ③ P에서 (P−S)의 0.236 이상 되돌림(L) · 직전 1h봉이 세션 상단 아래에서 마감
  ④ 진행 중인 1h봉의 고가가 세션(09시 KST 시작) 상단에 닿으면 알린다. 같은 고점에서는 눌림이 더 깊어져야 다시 알린다

CATI 12-24 13:30(0.0318→0.0398, 눌림 0.0365) · 12-25 06:00(0.0365→0.0436, 눌림 0.0412) → 12-26 0.0658.
백테스트는 config.yaml의 mom_pullback 주석.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import SignalEvent
from .hour1 import Hour1, band

NAME = "mom_pullback"
LABEL = "모멘텀 눌림목"
INTERVAL = "1h"
CRYPTO_ONLY = True
STAGE = "세션상단재터치"
KLINE_LIMIT = 1000                     # 15m 1,000봉 ≈ 10일. 그 전의 월 VWAP은 4h봉으로 잇는다


@dataclass(frozen=True)
class Params:
    min_retr: float = 0.236            # 되돌림 하한(새 파동으로 넘어가는 기준도 같다)
    min_leg: float = 0.15              # 파동(S→P) 상승 폭 하한
    skip_month_days: int = 3           # 매달 1~3일(UTC)은 안 본다
    min_session_bars: int = 2          # 세션 첫 2시간은 상단이 VWAP에 붙어 있어 안 본다
    band_mult: float = 1.0
    rearm_bars: int = 6                # 같은 코인은 6시간에 한 번
    min_bars: int = 80                 # 1h봉이 이보다 적으면(막 상장) 안 본다
    grace_bars: int = 4                # 마지막 15m 4봉 안에 닿은 것만
    min_turnover_usd: float = 1_500_000


def month_upper(h: Hour1, df4h: pd.DataFrame | None, mult: float = 1.0) -> np.ndarray:
    """1h봉마다 월 VWAP 상단. 15m로 못 덮는 월초 구간은 4h봉으로 채운다(못 채우면 그 달은 NaN)."""
    idx, tp = h.h1.index, (h.hi + h.lo + h.c) / 3
    add = [h.v, tp * h.v, tp * tp * h.v]
    month = idx.year * 12 + idx.month
    out, t0 = np.full(h.n, np.nan), idx[0].ceil("4h")
    for m in np.unique(month):
        sel = np.flatnonzero(month == m)
        start = idx[sel[0]].normalize().replace(day=1)
        base = np.zeros(3)
        if idx[sel[0]] > start:                                # 달 중간부터 15m가 있다 — 앞은 4h로
            old = None if df4h is None else df4h[(df4h.index >= start) & (df4h.index < t0)]
            if old is None or not len(old) or old.index[0] > start + pd.Timedelta(days=1) and df4h.index[0] < start:
                continue
            v = old["Volume"].to_numpy(float)
            t = ((old["High"] + old["Low"] + old["Close"]) / 3).to_numpy(float)
            base = np.array([v.sum(), (t * v).sum(), (t * t * v).sum()])
            sel = sel[idx[sel] >= t0]
        if len(sel):
            out[sel] = band(*(b + np.cumsum(a[sel]) for b, a in zip(base, add)), mult)[1]
    return out


def waves(h: Hour1, min_retr: float) -> tuple[np.ndarray, ...]:
    """1h봉이 끝날 때마다의 파동 — (S 시작 저점, P 고점, L 눌림 저점·없으면 inf, P가 난 1h봉).
    P를 넘으면 새 고점이고, 그 전에 min_retr 이상 되돌렸으면 그 눌림 저점이 새 파동의 시작이다.
    차트에서 보는 대로 1h봉으로 잰다 — 15m으로 재면 봉 하나 안의 잔물결까지 파동이 돼서 CATI 자리를 놓친다."""
    S, P, L, at = np.empty(h.n), np.empty(h.n), np.empty(h.n), np.zeros(h.n, dtype=int)
    s, p, low, pk = h.lo[0], h.hi[0], np.inf, 0
    for k in range(h.n):
        if h.lo[k] < s:
            s, p, low, pk = h.lo[k], h.hi[k], np.inf, k
        elif h.hi[k] > p:
            if low < np.inf and p - low >= min_retr * (p - s):
                s = low
            p, low, pk = h.hi[k], np.inf, k
        elif k:
            low = min(low, h.lo[k])
        S[k], P[k], L[k], at[k] = s, p, low, pk
    return S, P, L, at


def _touches(df15: pd.DataFrame, df4h: pd.DataFrame | None, params: Params) -> list[dict]:
    if df15 is None or not len(df15) or "Volume" not in df15:
        return []
    h = Hour1(df15, params.band_mult)
    if h.n < params.min_bars + 1:
        return []
    mu, (S, P, L, at) = month_upper(h, df4h, params.band_mult), waves(h, params.min_retr)
    ms, day, out, last = params.min_session_bars, h.h1.index.day, [], (None, None, -10 ** 9)
    for k in range(params.min_bars, h.n):
        s, p, low = S[k - 1], P[k - 1], L[k - 1]
        if (not low < np.inf or p / s - 1 < params.min_leg or p - low < params.min_retr * (p - s)
                or day[k] <= params.skip_month_days or h.sidx[k] < ms
                or not (h.sidx[k - 1] < ms or h.c[k - 1] < h.up[k - 1])
                or k - last[2] < params.rearm_bars
                or (last[0] == p and low >= last[1])):          # 같은 고점 · 더 깊어지지 않은 눌림 → 이미 알린 자리
            continue
        hit = h.touch(k)
        if not hit or not hit[1] > mu[k - 1]:                   # 월 상단을 못 재면(NaN) False → 안 낸다
            continue
        last = (p, low, k)
        out.append({"pos": h.skip + hit[0], "bar": h.h1.index[k], "upper": hit[1], "month": float(mu[k - 1]),
                    "start": float(s), "peak": float(p), "low": float(low), "leg": float(p / s - 1),
                    "retr": float((p - low) / (p - s)), "peak_time": h.h1.index[at[k - 1]]})
    return out


def detect(df15: pd.DataFrame, df4h: pd.DataFrame | None, symbol: str, params: Params = Params()) -> list[SignalEvent]:
    """마지막 grace_bars개 15m봉 안에 세션 VWAP 상단을 다시 건드린 자리. 가격은 마지막 15m 종가(지금 가격)."""
    if df15 is None or not len(df15):
        return []
    if float(df15["High"].max()) / float(df15["Low"].min()) - 1 < params.min_leg:
        return []                                               # 열흘 폭이 파동 하한도 안 되면 바로 끝낸다(전 종목을 도니까)
    out, price = [], float(df15["Close"].iloc[-1])
    for x in _touches(df15, df4h, params):
        if x["pos"] < len(df15) - params.grace_bars:
            continue
        out.append(SignalEvent(symbol=symbol, signal=NAME, bar_time=x["bar"], price=price, detail={
            "label": LABEL, "interval": INTERVAL, "stage": STAGE, "vwap_top": x["upper"], "month_top": x["month"],
            "leg": x["leg"], "retrace": x["retr"], "leg_start": x["start"], "peak": x["peak"], "pull_low": x["low"],
            "peak_time": x["peak_time"].isoformat(),
            "stop": x["low"] * 0.997, "target": max(x["peak"] * 1.05, price * 1.02)}))
    return out

"""15m봉으로 1h 차트를 실시간으로 보는 도구 — 📉세션VWAP 상단 숏 · 🚀모멘텀 눌림목이 같이 쓴다.

1h봉이 끝나길 기다리지 않는다: 15m봉이 하나 끝날 때마다 '그때까지의 1h봉'과 '그때의 세션(UTC 하루) VWAP 상단'을 잰다.
TradingView 1h 차트의 VWAP(Session · 표준편차 1)을 진행 중 봉에서 보는 값과 같다.
"""

import numpy as np
import pandas as pd


class Hour1:
    """df15(Open·High·Low·Close·Volume, UTC 인덱스)를 1h로 묶은 배열들. 앞쪽 잘린 1h봉은 버린다.

    h1 완성된(마지막은 진행 중일 수 있는) 1h봉 · o/hi/lo/c · up 1h봉이 끝났을 때의 세션 상단 · sidx 세션 안 몇 번째 봉(0부터)
    first[k]~first[k+1] k번째 1h봉에 든 15m봉 위치(q 기준) · skip 버린 앞쪽 15m봉 수(df15 위치 = q 위치 + skip)"""

    def __init__(self, df15: pd.DataFrame, band_mult: float = 1.0):
        self.mult = band_mult
        self.skip = int((df15.index < df15.index[0].ceil("h")).sum())
        q = self.q = df15.iloc[self.skip:]
        self.n = 0
        if not len(q):
            return
        hour = q.index.floor("h")
        g = q.groupby(hour, sort=False)
        h1 = self.h1 = g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        self.n = len(h1)
        self.r_hi, self.r_lo = g["High"].cummax().to_numpy(float), g["Low"].cummin().to_numpy(float)
        self.r_v, self.r_c = g["Volume"].cumsum().to_numpy(float), q["Close"].to_numpy(float)
        self.first = np.r_[np.flatnonzero(np.r_[True, hour[1:] != hour[:-1]]), len(q)]
        self.o, self.hi, self.lo, self.c, v = (h1[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
        self.v, day = v, h1.index.floor("D")
        tp = (self.hi + self.lo + self.c) / 3
        self.sums = [pd.Series(x).groupby(day).cumsum().to_numpy() for x in (v, tp * v, tp * tp * v)]
        self.sidx = pd.Series(1, index=range(self.n)).groupby(day).cumsum().to_numpy() - 1
        self.up = band(*self.sums, band_mult)[1]

    def touch(self, k: int) -> tuple[int, float, float] | None:
        """k번째 1h봉(세션 첫 봉 제외)이 진행되며 세션 상단에 처음 닿은 15m봉 — (q 위치, 그때 상단, 그때 VWAP).
        시가가 이미 상단 위면 닿은 게 아니다."""
        a, b = self.first[k], self.first[k + 1]
        t, w = (self.r_hi[a:b] + self.r_lo[a:b] + self.r_c[a:b]) / 3, self.r_v[a:b]
        s0, s1, s2 = (s[k - 1] for s in self.sums)
        vw, up = band(s0 + w, s1 + t * w, s2 + t * t * w, self.mult)
        hit = np.flatnonzero((self.r_hi[a:b] >= up) & (self.o[k] < up))
        if not len(hit):
            return None
        j = int(hit[0])
        return int(a) + j, float(up[j]), float(vw[j])


def band(s0, s1, s2, mult: float = 1.0):
    """누적합(거래량 · 가격×거래량 · 가격²×거래량) → (VWAP, 상단밴드)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        vw = s1 / s0
        return vw, vw + mult * np.sqrt(np.clip(s2 / s0 - vw * vw, 0, None))

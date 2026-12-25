"""📉 세션VWAP 상단 숏(12-25 요청 · SKYAI) — 크게 펌핑한 코인이 내려오다가 1h 단기 추세선을 건드리고(터치·하방 돌파)
다시 반등해 그날 세션 VWAP 상단(+1σ)에 닿는 순간.

1h 단기 수퍼트렌드(22 × 3)가 상승인 동안 저가가 그 상승선에 닿거나 아래로 뚫은 봉(arm) 뒤 24시간 안에, 진행 중인 1h봉의
고가가 세션(UTC 하루 = 09시 KST 시작) VWAP 상단에 처음 닿으면 알린다. arm 하나에 한 번. 15m봉이 끝날 때마다 '그때까지의
1h봉'으로 재므로 1h 차트에서 실시간으로 보는 값과 같고, 다음 스캔에서 다시 재도 같은 자리가 나온다.

어떤 코인을 보나(12-25 요청) = 모멘텀 감시 목록: 최근 top_days일 안에 한 번이라도 24h 상승률 TOP5였던 코인(top_watch).
내려오는 동안엔 순위에서 이미 밀려 있으므로 '지금 TOP5'만 보면 놓친다(SKYAI 12-15·16은 그때 100위 밖).
⭐ = 그중 최근 72h 고점이 10일 저점의 +120% 이상(star_pump).

SKYAI: 12-15 21시 터치 → 22시 상단 · 12-15 22시 돌파 → 12-16 08시 상단 · 12-21 11시 돌파 → 13시 상단(그 뒤 −61%).

백테스트는 config.yaml의 vwap_top_short 주석.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..indicators import supertrend_full
from . import SignalEvent

NAME = "vwap_top_short"
LABEL = "세션VWAP 상단 숏"
INTERVAL = "1h"
CRYPTO_ONLY = True
STAGE = "VWAP상단"
KLINE_LIMIT = 1000                     # 15m 1,000봉 = 1h 약 250봉(10일 저점 240h + 여유)


@dataclass(frozen=True)
class Params:
    st: tuple = (22, 3.0)              # 1h 단기 수퍼트렌드(ATR 기간, 배수)
    band_mult: float = 1.0             # 세션 VWAP 표준편차 배수
    arm_bars: int = 24                 # 추세선 터치·돌파 뒤 이 시간(1h봉) 안에
    min_session_bars: int = 2          # 세션 첫 2시간은 상단이 VWAP에 붙어 있어 안 본다
    peak_bars: int = 72                # 고점 = 직전 72h 최고가
    low_bars: int = 240                # 저점 = 직전 10일 최저가
    min_pump: float | None = None      # 고점 ÷ 저점 − 1 하한(None이면 안 봄)
    star_pump: float = 1.2             # ⭐ 고점 ÷ 저점 − 1
    top_n: int = 5                     # 감시 목록 = 24h 상승률 TOP n이었던 코인
    top_days: float = 3.0              # 마지막으로 TOP n이었던 뒤 며칠 감시하나
    top_min_turnover_usd: float = 8_000_000   # 순위 매길 때 24h 거래대금 하한(📈 24h 상승률 TOP과 같게)
    min_bars: int = 100                # 1h봉이 이보다 적으면(막 상장) 안 본다
    grace_bars: int = 4                # 마지막 15m 4봉 안에 닿은 것만(스캔 한 번 빠져도 받게)
    min_turnover_usd: float = 1_500_000


def top_watch(frames15: dict, params: Params = Params()) -> dict[str, dict]:
    """모멘텀 감시 목록 — 최근 top_days일의 :00·:30 스캔 시점마다 24h 상승률 순위를 다시 매겨 TOP n에 든 적 있는 코인.

    {심볼: rank(최고 순위) · gain(TOP n일 때 24h 상승률 최고) · last(마지막으로 TOP n이던 시각) · now(지금 순위 — TOP n 밖이면 None)}.
    15m봉에서 바로 재므로 따로 저장할 상태가 없다."""
    keep = int(params.top_days * 96) + 96 + 2
    cols = {s: f.iloc[-keep:] for s, f in frames15.items()
            if f is not None and len(f) > 96 and "QuoteVolume" in f}
    if not cols:
        return {}
    c = pd.DataFrame({s: f["Close"] for s, f in cols.items()}).sort_index()
    turn = pd.DataFrame({s: f["QuoteVolume"] for s, f in cols.items()}).sort_index().rolling(96).sum()
    gain = (c / c.shift(96) - 1).where(turn >= params.top_min_turnover_usd)
    gain = gain[gain.index.minute.isin((15, 45))].iloc[-int(params.top_days * 48):]     # :15·:45봉 끝 = :30·:00
    if not len(gain):
        return {}
    rank = gain.rank(axis=1, ascending=False, method="first")
    top = rank <= params.top_n
    out = {}
    for s in top.columns[top.any()]:
        m = top[s].to_numpy()
        last = int(np.flatnonzero(m)[-1])
        out[s] = {"rank": int(rank[s].to_numpy()[m].min()), "gain": float(gain[s].to_numpy()[m].max()),
                  "last": gain.index[last] + pd.Timedelta(minutes=15),
                  "now": int(rank[s].iloc[-1]) if last == len(m) - 1 else None}
    return out


def _touches(df15: pd.DataFrame, params: Params) -> list[dict]:
    return _walk(df15, params)[0]


def waiting(df15: pd.DataFrame, params: Params = Params()) -> bool:
    """상승선을 건드려 놓고 아직 상단에 안 닿은 상태인가 — 다음 전체 스캔 전까지 닿으면 바로 자리가 되는 코인."""
    return _walk(df15, params)[1]


def _walk(df15: pd.DataFrame, params: Params) -> tuple[list[dict], bool]:
    """처음부터 차례로 arm → 첫 상단 터치를 모은다. pos = 닿은 것이 확인된 15m봉 위치(df15 기준).
    둘째 값은 끝까지 갔을 때 상단 터치를 기다리는 arm이 남아 있는지."""
    if df15 is None or not len(df15) or "Volume" not in df15:
        return [], False
    skip = int((df15.index < df15.index[0].ceil("h")).sum())       # 앞쪽 잘린 1h봉은 버린다
    q = df15.iloc[skip:]
    if not len(q):
        return [], False
    hour = q.index.floor("h")
    g = q.groupby(hour, sort=False)
    h1 = g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    n = len(h1)
    if n < params.min_bars + 1:
        return [], False
    # 15m봉이 끝날 때마다의 진행 중 1h봉
    r_hi, r_lo = g["High"].cummax().to_numpy(float), g["Low"].cummin().to_numpy(float)
    r_v, r_c = g["Volume"].cumsum().to_numpy(float), q["Close"].to_numpy(float)
    first = np.r_[np.flatnonzero(np.r_[True, hour[1:] != hour[:-1]]), len(q)]

    o, hi, lo, c, v = (h1[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    day = h1.index.floor("D")
    tp = (hi + lo + c) / 3
    s0, s1, s2 = (pd.Series(x).groupby(day).cumsum().to_numpy() for x in (v, tp * v, tp * tp * v))
    sidx = pd.Series(1, index=range(n)).groupby(day).cumsum().to_numpy() - 1

    def upper(w0, w1, w2):
        with np.errstate(invalid="ignore", divide="ignore"):
            vw = w1 / w0
            return vw, vw + params.band_mult * np.sqrt(np.clip(w2 / w0 - vw * vw, 0, None))

    _, up = upper(s0, s1, s2)
    st = supertrend_full(h1, int(params.st[0]), float(params.st[1]))
    d, ln = st["dir"].to_numpy(float), st["line"].to_numpy(float)
    ms, out = params.min_session_bars, []
    arm, kind, used = -10 ** 9, None, True
    for k in range(1, n):
        if (not used and k - arm <= params.arm_bars and k >= params.min_bars and sidx[k] >= ms
                and (sidx[k - 1] < ms or hi[k - 1] < up[k - 1])):
            a, b = first[k], first[k + 1]
            t = (r_hi[a:b] + r_lo[a:b] + r_c[a:b]) / 3
            w = r_v[a:b]
            vw_r, up_r = upper(s0[k - 1] + w, s1[k - 1] + t * w, s2[k - 1] + t * t * w)
            hit = np.flatnonzero((r_hi[a:b] >= up_r) & (o[k] < up_r))
            if len(hit):
                peak = float(hi[max(0, k - params.peak_bars):k].max())
                pump = peak / float(lo[max(0, k - params.low_bars):k].min()) - 1
                if params.min_pump is None or pump >= params.min_pump:
                    j = int(hit[0])
                    out.append({"pos": skip + int(a) + j, "bar": h1.index[k], "arm": h1.index[arm], "arm_kind": kind,
                                "upper": float(up_r[j]), "vwap": float(vw_r[j]), "peak": peak, "pump": float(pump)})
                    used = True
        if d[k - 1] > 0 and lo[k] <= ln[k - 1]:          # 상승선 터치(상승 유지) 또는 하방 돌파(하락 전환)
            arm, kind, used = k, ("돌파" if d[k] < 0 else "터치"), False
    return out, bool(not used and n - 1 - arm <= params.arm_bars)


def detect(df15: pd.DataFrame, symbol: str, params: Params = Params()) -> list[SignalEvent]:
    """마지막 grace_bars개 15m봉 안에 세션 VWAP 상단에 닿은 자리. 가격은 마지막 15m 종가(지금 가격)."""
    if df15 is None or not len(df15):
        return []
    if params.min_pump is not None:                      # 펌핑이 아니면 바로 끝낸다(전 종목을 도니까)
        recent = float(df15["High"].iloc[-4 * (params.peak_bars + 2):].max())
        if recent / float(df15["Low"].min()) - 1 < params.min_pump:
            return []
    out, price = [], float(df15["Close"].iloc[-1])
    for x in _touches(df15, params):
        if x["pos"] < len(df15) - params.grace_bars:
            continue
        out.append(SignalEvent(symbol=symbol, signal=NAME, bar_time=x["bar"], price=price, detail={
            "label": LABEL, "interval": INTERVAL, "stage": STAGE, "arm_time": x["arm"].isoformat(),
            "arm_kind": x["arm_kind"], "vwap_top": x["upper"], "vwap_mid": x["vwap"],
            "pump": x["pump"], "peak": x["peak"], "star": bool(x["pump"] >= params.star_pump)}))
    return out

"""📦 15분 박스권 돌파(12-11 요청 · TAG 12-11 12:00 KST) — 15m가 하루 넘게 좁은 박스에 갇혀 있다가 거래량이 터지며
박스 상단 위로 마감한 봉.

이평선 자리(요청): 15m 120선 < 240선(짧은 눈금 역배열)이고 480선은 240선 아래(긴 눈금은 바닥을 다진 쪽).
TAG 12-11: 60h 동안 10% 폭 박스 · 12:00 봉 거래량 142배 · 박스 상단 +7%에 마감 → 16:00 +45%.

퍼프 522종 두 달(10-01~12-04) 백테스트(이평선 자리 · 박스 24h+ · 폭 12% 이하 · 거래량 5배+ · 24h $1M+):
  324건(하루 ~5.6) · 48h 최고 중앙 +4.5% · 박스 하단 붕괴 46% — 하락장이라 박스 돌파는 대부분 다시 박스로 들어왔다.
  매매(돌파 봉 종가 진입 · 박스 상단 −1% 손절 · 박스 높이 ×2 익절 · 48h) 평균 −0.27%(10월 −0.3 · 이후 −0.2).
  ⭐ 돌파 봉이 고가 근처(위 15% 안)에서 마감 & 30일 고점보다 23%+ 아래: 38건(하루 ~0.7) · +1.29%(10월 +2.2 · 이후 +1.0)
  · 박스 하단 붕괴 29% · 48h 최고 중앙 +8.2%.
  🔷 돌파 봉이 분기 VWAP까지 위로 뚫음(12-11 · TAG): 33건(하루 ~0.6) · 48h 최고 중앙 +7.5%(전체 +4.5%) · 7일 +20% 24%(16%)
  · +0.47%(10월 +0.4 · 이후 +1.0) — 더 크게 가지만 박스 하단 붕괴도 55%로 많다.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..indicators import anchored_vwap, supertrend_full
from . import SignalEvent

NAME = "box_breakout"
LABEL = "15분 박스권 돌파"
INTERVAL = "15m"
CRYPTO_ONLY = True
STAGE = "📦박스돌파"


@dataclass(frozen=True)
class Params:
    box_bars: int = 96              # 박스 상단·하단 = 돌파 봉 전 24h 고가·저가
    box_max_width: float = 0.12     # 그 박스 폭(상단/하단 − 1) 상한
    band: float = 0.10              # 박스 길이 = 돌파 봉에서 거꾸로 고/저 폭이 이 안에 머문 시간
    min_box_bars: int = 96          # 박스 길이 하한(24h)
    vol_mult: float = 5.0           # 돌파 봉 거래대금 ÷ 직전 96봉 평균
    align: tuple = (120, 240, 480)  # 120 < 240 · 480 < 240
    rearm_bars: int = 96            # 같은 종목은 24h에 한 번
    grace_bars: int = 4
    min_turnover_usd: float = 1_000_000
    star_closepos: float = 0.85     # ⭐ 돌파 봉 종가가 그 봉 고가 근처(봉 길이의 위 15% 안)
    star_below_30d: float = -0.23   # ⭐ 지금가가 30일 고점보다 23%+ 아래
    # 12-11 요청(BIO) — 돌파 봉에서 15m 장기 수퍼트렌드(30×6)가 상승(가격이 장기선 위)이어야 한다.
    # BIO 12-11 23:15 KST는 장기선 −1.1% 아래(하락)였는데 알림이 갔다. 2달 324건 중 하락은 5건뿐(대부분 이미 위).
    long_st: tuple | None = (30, 6.0)


def _qv(df15: pd.DataFrame) -> np.ndarray:
    return (df15["QuoteVolume"] if "QuoteVolume" in df15 else df15["Volume"] * df15["Close"]).to_numpy(float)


def _box_bars(hi: np.ndarray, lo: np.ndarray, k: int, band: float, cap: int = 2000) -> int:
    """돌파 봉(k) 전에서 거꾸로 고가/저가 폭이 band 안에 머문 봉 수."""
    m = 0
    while k - m - 1 >= 0 and m < cap:
        a = k - m - 1
        if np.nanmax(hi[a:k]) / np.nanmin(lo[a:k]) - 1 > band:
            break
        m += 1
    return m


def _high_30d(df15: pd.DataFrame, df4h: pd.DataFrame | None, k: int) -> float | None:
    """돌파 봉 전 30일 고가 — 15m는 10일치라 4h 프레임(그 봉이 든 4h봉 전까지)과 그 뒤 15m 고가를 합친다."""
    at = df15.index[k]
    hs = [float(np.nanmax(df15["High"].to_numpy(float)[max(0, k - 2880):k]))] if k > 0 else []
    if df4h is not None and len(df4h):
        g = df4h[(df4h.index < pd.Timestamp(at).floor("4h")) & (df4h.index >= at - pd.Timedelta(days=30))]
        if len(g):
            hs.append(float(g["High"].max()))
    return max(hs) if hs else None


def _quarter_vwap(df4h: pd.DataFrame | None, at) -> float | None:
    """분기 앵커드 VWAP — 4h 프레임으로, 돌파 봉이 든 4h봉 전까지 값(그 봉 거래량은 안 쓴다)."""
    if df4h is None or len(df4h) == 0 or "Volume" not in df4h:
        return None
    g = df4h[df4h.index < pd.Timestamp(at).floor("4h")]
    if not len(g):
        return None
    q = anchored_vwap(g, "Q")
    if q is None or q.empty or not np.isfinite(q.iloc[-1]):
        return None
    # 분기가 막 바뀐 뒤엔 직전 4h봉이 지난 분기 것일 수 있다 — 같은 분기일 때만
    if g.index[-1].tz_convert(None).to_period("Q") != pd.Timestamp(at).tz_convert(None).to_period("Q"):
        return None
    return float(q.iloc[-1])


def _breakouts(df15: pd.DataFrame, params: Params) -> np.ndarray:
    """박스 돌파 봉 마스크(박스 길이 제외) — 이평선 자리 · 박스 폭 · 박스 상단 위 마감 · 거래량."""
    hi, lo, c = (df15[x].to_numpy(float) for x in ("High", "Low", "Close"))
    qv = _qv(df15)
    s = df15["Close"]
    m1, m2, m3 = (s.rolling(int(w)).mean().to_numpy() for w in params.align)
    bh = pd.Series(hi).shift(1).rolling(params.box_bars).max().to_numpy()
    bl = pd.Series(lo).shift(1).rolling(params.box_bars).min().to_numpy()
    vm = qv / pd.Series(qv).shift(1).rolling(params.box_bars).mean().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = (m1 < m2) & (m3 < m2) & (c > bh) & (bh / bl - 1 <= params.box_max_width) & (vm >= params.vol_mult)
    return ok, bh, bl, vm


def detect(df15: pd.DataFrame, df4h: pd.DataFrame | None, symbol: str,
           params: Params = Params()) -> list[SignalEvent]:
    """마지막 grace_bars+1봉 안에 박스 상단 위로 마감한 15m 돌파 봉(같은 종목 24h에 한 번)."""
    if df15 is None or len(df15) < max(params.align) + params.box_bars + 2:
        return []
    hi, lo, c = (df15[x].to_numpy(float) for x in ("High", "Low", "Close"))
    qv = _qv(df15)
    n = len(c)
    ok, bh, bl, vm = _breakouts(df15, params)
    out, last, st_dir = [], -10 ** 9, None
    for k in np.flatnonzero(ok):
        if k < n - 1 - params.grace_bars - params.rearm_bars or k - last < params.rearm_bars:
            continue
        m = _box_bars(hi, lo, k, params.band)
        if m < params.min_box_bars:
            continue
        if params.long_st:
            if st_dir is None:
                st_dir = supertrend_full(df15, *params.long_st)["dir"].to_numpy(float)
            if not st_dir[k] > 0:                  # 장기선 아래 돌파는 건너뜀(뒤에 장기선까지 넘는 돌파는 다시 볼 수 있게)
                continue
        last = k                                   # 앞선 돌파가 있으면 24h 안 다음 돌파는 다시 안 낸다
        if k < n - 1 - params.grace_bars:
            continue
        e, H, L = float(c[k]), float(bh[k]), float(bl[k])
        rng = hi[k] - lo[k]
        closepos = float((c[k] - lo[k]) / rng) if rng > 0 else 1.0
        h30 = _high_30d(df15, df4h, k)
        below = float(e / h30 - 1) if h30 else None
        star = bool(closepos >= params.star_closepos and below is not None and below <= params.star_below_30d)
        qvw = _quarter_vwap(df4h, df15.index[k])
        qcross = bool(qvw is not None and (H < qvw <= e or c[k - 1] < qvw <= e))
        d = {"label": LABEL, "interval": INTERVAL, "stage": STAGE,
             "box_high": H, "box_low": L, "box_width": H / L - 1, "box_hours": m / 4,
             "breakout": e / H - 1, "vol_mult": float(vm[k]), "bar_usd": float(qv[k]),
             "close_pos": closepos, "below_30d": below, "star": star, "qvwap": qvw, "qcross": qcross,
             # 12-11 눌림 진입 백테스트(2달 · 📦324건): 박스 상단 +3% 먼저 오른 뒤 2h 안 상단 재터치 → 진입,
             # 손절 박스 중간, 목표 상단+박스높이×2(48h) = 55건 +1.7% / 🔷 7건 +4.7%. 48h까지 기다리면 +0.2%.
             # ⭐는 잘 안 눌림(눌림 없이 간 17건 48h 고점 중앙 +11.7%) → 바로 진입이 +2.5~3.2%로 더 나음.
             "entry": H, "entry_run": H * 1.03, "entry_hours": 2,
             "stop": (H + L) / 2, "target": H + 2 * (H - L)}
        out.append(SignalEvent(symbol=symbol, signal=NAME, bar_time=df15.index[k], price=e, detail=d))
    return out

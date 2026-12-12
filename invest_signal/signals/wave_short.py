"""📉 파동끝 숏(12-07 요청 · AVAAI) — 상승 파동이 끝나는 자리를 숏으로 잡는다.

C파 시작점(S)에서 첫 고점(H1)까지(1~3파) 뒤 그 파동의 **0.382 근처를 되돌리고**(4파 — 하락 다이버 징조),
다시 H1을 넘어(5파) **역피보 1.13~1.272(S→H1 길이 기준)** 에 닿는 15m봉 — 그때 RSI가 H1 때보다 낮으면
(하락 다이버) 알린다.

AVAAI 12-07: S 0.008833(12-07 00:00) → H1 0.01549(05:45) · 06:00 저점 0.013009(0.373 되돌림) ·
1.13 = 0.01635를 07:45에 닿음(고가 0.018026) → 08:30 폭락 0.0062(−60%).

S는 차트를 보는 사람처럼 고른다 — H1 전 48h 안의 스윙 저점 중 (H1~S 사이에 S보다 낮거나 H1보다 높은 봉이
없고) 그 되돌림 비율이 retr 범위에 드는 것, 여럿이면 0.382에 가장 가까운 것. 15m 장기 수트는 횡보 깃발에서
안 꺾여(AVAAI) C파 시작을 못 잡는다.

퍼프 522종 30일(15m) 백테스트, 진입 = 1.13 · −10% 익절 / +5% 손절 · 24h:
  되돌림 0.33~0.45 + 하락 다이버 89건: 숏 승 52%(앞 59/뒤 44) · 패 43% · 기대값 +3.0% · 24h −20% 29%
  다이버 없음 101건: 승 32% · 패 62% · 기대값 0% / 되돌림 0.33 미만: 기대값 −0.1%(얕으면 안 된다)
  1.618까지 뚫는 것도 42% — 손절 자리를 꼭 둔다.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import SignalEvent

NAME = "wave_short"
LABEL = "파동끝 숏"
INTERVAL = "15m"
CRYPTO_ONLY = True


@dataclass(frozen=True)
class Params:
    pivot: int = 8                   # 스윙 저점(S) — 앞뒤 8봉(2h) 최저 · H1 — 앞 8봉 최고이고 다음 봉이 못 넘음
    lookback: int = 192              # S는 H1 전 48h 안
    min_wave: float = 0.2            # S→H1 +20% 이상
    retr_min: float = 0.33           # H1 뒤 첫 되돌림 비율(0.382 근처) — 실사용은 config(12-12: 0.236~0.382)
    retr_max: float = 0.45
    zone: tuple = (1.13, 1.272)      # 역피보(S→H1 길이) — 1.13에 닿는 봉에서 알린다
    break_bars: int = 48             # H1 뒤 12h 안에 H1을 다시 넘어야
    touch_bars: int = 48             # 그 뒤 12h 안에 1.13 — 그 전에 되돌림 저점(L1)을 깨면 무효
    need_div: bool = True            # 닿은 봉 RSI < H1 봉 RSI(하락 다이버)
    rsi_len: int = 14
    rearm_bars: int = 48             # 같은 종목은 12h에 한 번 — 단 새 H1이 직전 알림 가격 +5%를 넘었으면(앞 숏은 손절) 다시
    grace_bars: int = 4
    min_turnover_usd: float = 1_500_000
    # 12-12(요청) RSI 다이버에 더해 OI 다이버도 — 1.13 닿은 봉 OI(USD 가치) < 첫 고점(H1) 봉 OI. OI는 스캐너가 따로 받는다.
    need_oi_div: bool = False


def _rsi(c: np.ndarray, n: int) -> np.ndarray:
    d = np.diff(c, prepend=np.nan)
    up = pd.Series(np.clip(d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    dn = pd.Series(np.clip(-d, 0, None)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn)).to_numpy()


def _setups(df15: pd.DataFrame, params: Params):
    """(H1 봉, S 봉, 되돌림 저점, 1.13 닿은 봉) — 앞에서부터 rearm을 지키며."""
    hi, lo, c = (df15[k].to_numpy(float) for k in ("High", "Low", "Close"))
    n, p = len(c), params.pivot
    if n < params.lookback + 2 * p + 10:
        return []
    left_max = pd.Series(hi).rolling(p + 1).max().to_numpy()
    nxt = np.r_[hi[1:], np.inf]
    ph = np.flatnonzero((hi == left_max) & (nxt < hi))
    lmin = pd.Series(lo).rolling(2 * p + 1, center=True).min().to_numpy()
    pl = np.flatnonzero(lo == lmin)
    out, last, last_px = [], -10 ** 9, np.inf
    for j in ph:
        if j < params.lookback or (j <= last and hi[j] <= last_px * 1.05):
            continue
        h = hi[j]
        after = np.flatnonzero(hi[j + 1:min(n, j + 1 + params.break_bars)] > h)
        if not len(after) or after[0] == 0:
            continue
        b = j + 1 + int(after[0])
        l1 = float(lo[j + 1:b].min())
        best = None
        for i in pl[(pl < j - 2) & (pl >= j - params.lookback)]:
            s = lo[i]
            if not s < l1 or hi[i:j].max() > h or lo[i:j + 1].min() < s:
                continue
            w = h - s
            if w / s < params.min_wave:
                continue
            r = (h - l1) / w
            if params.retr_min <= r <= params.retr_max and (best is None or abs(r - 0.382) < abs(best[1] - 0.382)):
                best = (int(i), float(r))
        if best is None:
            continue
        i, r = best
        s, w = float(lo[i]), float(h - lo[i])
        z1 = s + params.zone[0] * w
        for q in range(b, min(n, b + params.touch_bars)):
            if lo[q] < l1:
                break
            if hi[q] >= z1:
                # 12-07 AVAAI — 05:15 숏(03:45 고점 기준) 뒤 07:45 더 큰 파동의 1.13: 새 H1이 앞 알림 +5% 위면 다시 낸다
                if q - last >= params.rearm_bars or h > last_px * 1.05:
                    out.append((j, i, l1, r, q))
                    last, last_px = q, float(c[q])
                break
    return out


def oi_divergence(oi: pd.Series | None, top_time, touch_time) -> dict | None:
    """OI 다이버(12-12) — 첫 고점(H1) 봉이 끝난 시점 OI vs 1.13 닿은 봉이 끝난 시점(진행 중이면 최신) OI.
    oi는 15m 스냅샷(USD 가치). 못 재면 None. 한 달(11-07~12-06) RSI 다이버 130건 중 OI 다이버 7건:
    1.13~1.272에서 꺾여 4파 저점까지 57%(전체 36%) · 1.272 뚫림 43%(64%) · 숏 평균 +3.8%(+1.5%) — 표본 적음."""
    if oi is None or not len(oi):
        return None
    step = pd.Timedelta(minutes=15)
    a = oi.asof(pd.Timestamp(top_time) + step)
    b = oi.asof(pd.Timestamp(touch_time) + step)
    if not (a == a and b == b and a > 0):
        return None
    return {"oi_top": float(a), "oi_now": float(b), "oi_chg": float(b / a - 1), "oi_div": bool(b < a)}


def detect(df15: pd.DataFrame, symbol: str, params: Params = Params()) -> list[SignalEvent]:
    """마지막 grace_bars+1봉 안에 역피보 1.13에 닿은 파동끝 숏 자리."""
    if df15 is None or len(df15) == 0:
        return []
    hi, lo, c = (df15[k].to_numpy(float) for k in ("High", "Low", "Close"))
    n = len(c)
    rsi = _rsi(c, params.rsi_len)
    out = []
    for j, i, l1, r, q in _setups(df15, params):
        if q < n - 1 - params.grace_bars:
            continue
        div = bool(rsi[q] < rsi[j])
        if params.need_div and not div:
            continue
        s, h = float(lo[i]), float(hi[j])
        w = h - s
        d = {"label": LABEL, "interval": INTERVAL, "stage": "1.13도달",
             "wave_start": s, "wave_top": h, "start_time": df15.index[i].isoformat(),
             "top_time": df15.index[j].isoformat(), "wave": w / s, "retrace": r, "retrace_low": l1,
             "levels": {f"{x:g}": float(f"{s + x * w:.4g}") for x in (1.13, 1.272, 1.618)},
             "rsi_top": float(rsi[j]), "rsi_now": float(rsi[q]), "div": div}
        out.append(SignalEvent(symbol=symbol, signal=NAME, bar_time=df15.index[q], price=float(c[q]), detail=d))
    return out

"""⚡ 모멘텀 — 24h 상승률 TOP5(또는 최근 10일 안에 TOP5였던) 종목이 1h 단기선을 돌파하거나 터치한 봉.

단기선 = 1h 수퍼트렌드(22 × 3). 마감된 1h봉에서만 본다.
  1h단기선돌파  단기 수트가 하락→상승으로 뒤집힌 봉
  1h단기선터치  하락 중인 단기선(위 저항선)을 봉의 고가~저가가 걸친 봉
종목당 24h에 한 번. 대상을 뽑는 24h 상승률 순위(leaders)는 📈 순위표로도 쓴다.

12-26 — 꺼져 있던 다른 사건(🎯눌림목 타점들 · 1h 장기선 · 월 VWAP · 3파 · 🔥 등)을 지웠다(요청). 예전 코드는 git 기록에.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..indicators import alignment, pct_over, sma, supertrend_full
from . import SignalEvent

NAME = "leader_break"
LABEL = "모멘텀"
CRYPTO_ONLY = True
INTERVAL = "15m"
KLINE_LIMIT = 200                      # 15m — 20선·4h 수익률까지
ALIGN_MAS = (120, 240, 480)            # 1h 배열 표시(↑정배열 등)
ALIGN_LIMIT = 1000                     # 1h — MA480 + 여유
BREAK, TOUCH = "1h단기선돌파", "1h단기선터치"


@dataclass(frozen=True)
class Params:
    top_n: int = 5                     # 24h 상승률 상위 몇 종을 볼지(순위표도 같은 수)
    min_turnover_usd: float = 8_000_000   # 순위·감시 후보의 24h 거래대금 하한
    watch_days: int = 10               # 순위에서 밀린 뒤 계속 볼 날 수
    max_watch: int = 120
    st: tuple = (22, 3.0)              # 1h 단기 수퍼트렌드
    grace_bars: int = 2                # 최근 마감 1h봉 몇 개를 볼지(스캔 한 번을 놓쳐도 잡게)
    ma: int = 20                       # 15m 20선 위/아래 표시
    rearm_hours: int = 24


def leaders(ticker: dict[str, dict], symbols: set[str], params: Params = Params()) -> list[tuple[str, dict]]:
    """24h 상승률 상위 top_n종 — (심볼, 통계) 목록을 상승률 내림차순으로. 거래대금 하한을 넘는 스캔 대상만 후보다."""
    cand = [(s, t) for s, t in ticker.items() if s in symbols and t["quote_volume"] >= params.min_turnover_usd]
    cand.sort(key=lambda kv: kv[1]["change_pct"], reverse=True)
    return cand[:max(0, params.top_n)]


def watch_list(top: list[tuple[str, dict]], recent: dict, symbols: set[str], params: Params = Params(),
               ticker: dict[str, dict] | None = None) -> list[tuple[str, object]]:
    """이번 스캔에서 볼 종목 — 지금 상위권(None) + 최근 상위권이었던 종목(마지막 등재 시각), 최근 등재 순.
    이월분에도 거래대금 하한을 적용한다(상위권 뒤 거래가 말라붙는 종목이 많다)."""
    out: list = [(s, None) for s, _ in top]
    in_top = {s for s, _ in top}

    def liquid(sym: str) -> bool:
        return ticker is None or (ticker.get(sym) or {}).get("quote_volume", 0) >= params.min_turnover_usd

    carried = sorted((s for s in recent if s not in in_top and s in symbols and liquid(s)),
                     key=lambda s: recent[s], reverse=True)
    out.extend((s, recent[s]) for s in carried[:max(0, params.max_watch - len(out))])
    return out


def events_1h(df1h: pd.DataFrame | None, now: pd.Timestamp, params: Params = Params()) -> list[tuple[str, pd.Timestamp]]:
    """마감된 최근 1h봉의 단기선 사건 — (이름, 그 봉의 마감 시각). 한 봉이 둘 다면 돌파다."""
    hour = pd.Timedelta(hours=1)
    if df1h is None:
        return []
    h = df1h[df1h.index + hour <= now]
    if len(h) < params.st[0] + 2:
        return []
    st = supertrend_full(h, int(params.st[0]), float(params.st[1]))
    d, line = st["dir"].to_numpy(float), st["line"].to_numpy(float)
    hi, lo = h["High"].to_numpy(float), h["Low"].to_numpy(float)
    out = []
    for t in range(max(1, len(h) - max(1, params.grace_bars)), len(h)):
        if d[t] > 0 and d[t - 1] < 0:
            out.append((BREAK, h.index[t] + hour))
        elif d[t] < 0 and not np.isnan(line[t]) and lo[t] <= line[t] <= hi[t]:
            out.append((TOUCH, h.index[t] + hour))
    return out


def detect(df1h: pd.DataFrame | None, df15: pd.DataFrame, symbol: str, now: pd.Timestamp,
           params: Params = Params()) -> SignalEvent | None:
    """종목당 하나로 묶은 사건. 1h 이력이 짧아(MA480) 배열을 못 재는 종목은 안 본다. 가격은 15m 마지막 종가."""
    align = None if df1h is None else alignment(df1h, ALIGN_MAS)
    trig = events_1h(df1h, now, params) if align else []
    if not trig:
        return None
    close = df15["Close"]
    n = len(close)
    detail = {"label": LABEL, "interval": INTERVAL, "align": align, "ma_period": params.ma,
              "triggers": sorted({x for x, _ in trig}, key=(BREAK, TOUCH).index),
              "ret_1h": pct_over(close, 4, n - 1), "ret_4h": pct_over(close, 16, n - 1)}
    if n >= params.ma:
        detail["above_ma"] = bool(float(close.iloc[-1]) >= float(sma(close, params.ma).iloc[-1]))
    return SignalEvent(symbol=symbol, signal=NAME, bar_time=pd.Timestamp(max(t for _, t in trig)),
                       price=float(close.iloc[-1]), detail=detail)

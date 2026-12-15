"""상승초입 — 15m 역배열 또는 정배열 · 종가가 월 VWAP 상단밴드 근처 · 24h 플러스.

  ① 15m 배열 — 둘 중 **하나**만 서면 된다.
       역배열 MA240 < MA480 < MA960 (2.5일 < 5일 < 10일) — 짧은 눈금은 아직
       하락 구조인데 가격이 밴드까지 올라왔다.
       정배열 MA120 > MA240 > MA480 (1.25일 > 2.5일 > 5일) — 짧은 눈금이
       이미 돌아서 올라가는 중에 밴드에 닿았다.
  ② 종가가 **월 앵커드 VWAP 상단밴드(+1σ) 근처**(±near_pct).
  ③ **24h 상승률이 min_ret_24h(기본 0) 이상** — 떨어지다가 밴드에 걸린
     종목을 뺀다. 09-24 스냅샷에서 이게 없을 때 조건 안 26종 중 25종이
     24h −5~−10%로 밀려 내려와 밴드에 닿은 종목이었다.

> 조건 변천: 가격 조건은 '분기 상단과 월 상단 **사이**' → '15m 960선 근처'
> → '월·분기 상단 중 하나 근처' → 지금의 '월 상단 근처'가 됐다. '월 상단 >
> 분기 상단' 조건은 뺐다 — 분기 첫 달(1·4·7·10월)에는 두 밴드가 같은 날부터
> 누적해서 똑같아지므로 한 달 내내 한 건도 안 나왔다(7월 실측 0%).

**월초 가드.** 월 VWAP은 매달 1일에 새로 시작해서, 월초에는 σ가 작아
상단밴드가 VWAP에 붙어 있다. 그대로면 '상단밴드 근처'가 사실상 'VWAP 근처'라
1일에는 24h 플러스 종목의 49%가 걸렸다(월 중순 ≈10%). 그래서 **±near_pct
구간이 VWAP을 품지 않을 때만**(상단 × (1 − near_pct) > VWAP) 판정한다 —
1일 49% → 2%, 월 중순은 거의 그대로(9.8% → 8.2%). `band_gap: false`면 끈다.

VWAP 밴드는 TradingView의 Anchored VWAP(Standard Deviation 모드)과 같은
식이다: 소스 (고+저+종)/3, 거래량 가중 표준편차, 배수 1.

**프레임이 둘이다.** ①은 15m, ②의 밴드는 4h로 잰다 — 월 앵커드 VWAP을
15m으로 계산하려면 월말엔 ≈3,000봉이라 종목당 요청이 세 번이 된다. 4h
프레임은 스캔이 이미 받아 두고, 실측으로 밴드 값 차이가 0.04~0.4%였다.

**조건에 처음 들어온 봉에서 알리고, 머무는 동안 추적한다.** 상태 조건이라
매 스캔 다시 알리면 같은 말을 반복하게 된다.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..indicators import anchored_vwap_bands, supertrend_full
from . import SignalEvent

NAME = "vwap_onset"
LABEL = "상승초입"
CRYPTO_ONLY = True
INTERVAL = "15m"
# 역배열의 MA960 + 판정 여유. 바이낸스 요청당 상한이 1000이라 이게 최대다 —
# 마지막 41봉에서만 MA960이 서고, 신규 판정(grace 4봉)에는 넉넉하다.
# 정배열(MA480까지)은 마지막 521봉을 잴 수 있다.
KLINE_LIMIT = 1000


@dataclass(frozen=True)
class Params:
    # ① 역배열 쪽(10-11~ band): 15m MA240 < **종가 < 월 VWAP 상단선**, 그리고 15m 장기 수퍼트렌드
    #    (30×6)가 상승(상승 전환 뒤). bear_mode="align"이면 예전 240 < 480 < 960 쌓임.
    bear_mode: str = "band"
    bear_lower_ma: int = 240             # 아래 선 — 15m MA240
    bear_upper: object = "band"          # 위 선 — "band"(월 VWAP 상단선, 10-11 최종) 또는 MA 기간
    bear_st_up: bool = True
    bear_st: tuple = (30, 6.0)           # 장기 수퍼트렌드 (ATR 기간, 배수)
    bear_st_tf: str = "15m"              # 장기 수트를 볼 봉 — 15m(10-11 최종) 또는 30m(15m를 묶는다)
    # 장기 수트가 **최근 bear_st_flip_bars봉 안에** 하락→상승으로 돌파·전환했어야 한다(10-11). 0이면
    # 지금 상승이기만 하면 된다.
    bear_st_flip_bars: int = 96          # bear_st_tf 봉 수 — 15m × 96 = 24시간
    bear_align: tuple = (240, 480, 960)  # ① 15m 역배열 판정선 (bear_mode="align"일 때)
    bull_align: tuple = (120, 240, 480)  # ① 15m 정배열 판정선 — 둘 중 하나면 된다
    bull_enabled: bool = True            # False면 정배열 쪽은 안 본다 (역배열 자리만)
    band_anchor: str = "M"              # ② 이 앵커드 VWAP의 상단밴드 (M=월)
    band_mult: float = 1.0              # ② 표준편차 배수
    near_pct: float = 0.02              # ② 종가가 상단밴드의 ±2% 안
    near_enabled: bool = True           # False면 역배열 자리(band)는 ±near_pct를 안 본다 —
                                        # '240선 < 종가 < 월상단'이 이미 자리다(10-11). 정배열은 그대로 본다.
    band_gap: bool = True               # ② 월초 가드 — ±구간이 VWAP을 품으면 안 본다
    min_ret_24h: float | None = 0.0     # ③ 24h 상승률 하한 — None이면 안 본다
    # ② 추가(10-10 요청) — 월 VWAP 상단선이 15m MA(upper_above_ma) **위**여야 한다. None이면 안 본다.
    # MA960은 1,000봉 중 마지막 41봉에서만 서므로, 못 재는 앞쪽 봉은 통과로 둔다(재알림 판정용).
    upper_above_ma: int | None = 960
    rearm_bars: int = 96                # 나갔다 이만큼 안에 다시 들어오면 새로 안 알린다
    grace_bars: int = 4                 # 15m × 4 = 1시간(스캔 주기)
    min_turnover_usd: float = 1_000_000
    track_bars: int = 96                # 추적 상한 — 96봉 = 하루
    # 🔥 떡상 조짐 — 알림 순간 1h 단위로 막 점화됐는데(1h MA20 대비 +4% 이상, 15m 80봉
    # 평균으로 잰다) 주간으로는 아직 덜 오른(4h 7일 저점 대비 +25% 이내) 자리.
    fire_enabled: bool = True
    fire_ma1h20_min: float = 0.04
    fire_from_low_max: float = 0.25
    # 💥 거래량 폭증(11-25~) — 상승초입 자리(ok)에 **이미 있는** 동안 15m 거래량이 직전 24h(96봉)
    # 평균의 burst_vol_mult배 이상, 그 봉 거래대금 ≥ burst_min_bar_usd. 진입 봉이 아니어도 된다 —
    # 24h 거래대금이 하한 아래일 때 들어와 버린 종목(SAHARA·BIGTIME 11-24)을 터지는 순간 잡는다.
    # 24h 거래대금 하한은 따로(burst_min_turnover_usd). 같은 종목은 burst_rearm_bars 안에 한 번.
    burst_enabled: bool = False
    burst_vol_mult: float = 10.0
    burst_min_bar_usd: float = 500_000
    burst_min_turnover_usd: float = 5_000_000
    burst_rearm_bars: int = 96
    # 💥가 든 1h봉의 1h 장기 수트(30×6)가 상승이어야 한다(11-28) — 판정 단계에서 거른다(걸린 봉은
    # rearm을 안 쓴다). 💥 21일: +20% 먼저 27%→33% · 2.618R+ 22%→29% · 하루 16→10건. 빅타임은
    # 15:15 첫 폭증(장기선 아래) 대신 23:00 돌파봉에서 잡힌다.
    burst_need_1h_st: bool = False
    # ↩️ 💥 뒤 되돌림 알림(11-28) — 1파의 이만큼 처음 되돌린 봉에서(None이면 끔)
    burst_pullback: float | None = None
    burst_pullback_bars: int = 96
    # 🔤ABC파동 예상(11-29) — 되돌림 봉 종가가 1h 단기 수트(22×3, 상승) 선보다 이만큼 위면 표시·맨 위.
    # 💥 되돌림 540건: +4%+ 39%가 1파 고점 돌파 64%(앞/뒤 68·62) vs 전체 53%. None이면 끔.
    burst_abc_min: float | None = None
    # 월초(11-30 · 12-01 JCT): 매달 1일 월 VWAP이 새로 시작해 상단밴드가 VWAP에 붙어 구간 판정이 거의 막힌다.
    # 이 날수(UTC 1~N일) 동안은 월 대신 분기 VWAP·상단밴드로 판정한다. 0이면 끔.
    month_start_quarter_days: int = 0
    burst_score: bool = False           # ⭐3파 기대 점수(12-03) — 되돌림 줄에 표시·정렬
    burst_reach: bool = False           # 🏁 💥 1파가 직전 파동 1:1에 닿은 봉 알림(12-02)
    burst_1h_touch_ok: bool = False     # 💥 1h 장기 수트 하락이어도 그 봉이 선에 닿았으면 인정(12-06)
    # 💪매수유지(11-30) — 되돌림 동안 시장가 매수 비율 − 1파 동안 비율이 이 값 이상이면 표시.
    # 💥 되돌림 540건: −2%p 이상 177건 1파 고점 돌파 62~72%(앞/뒤 같은 방향) vs 미만 363건 48%. None이면 끔.
    burst_hold_min: float | None = None
    # 3️⃣ 💥 뒤 3파 확정(11-28) — 💥 뒤 1파 고점을 다시 넘는 15m봉. 🎯2.618형 / ⚠️1배형 판정
    burst_confirm: bool = False
    # 🌱 장기선 돌파 초입 되돌림(12-06 요청) — 15m 120<240<480 역배열 · 장기 수트(30×6)가 상승 돌파한 지
    # early_bars 안 · 1파(돌파 전 24h 최저 → 고점, +early_leg_min 이상)의 early_pullback 이상 되돌린 상태에서
    # 1파 시작부터 누적 CVD(시장가 매수−매도 대금)가 양수인 첫 15m봉. 💥 폭증과 무관하다. None이면 끔.
    # 퍼프 522종 30일(24h $8M+ · 1파 5%+): CVD 양수 587건 1파 고점 돌파 73% · −7% 먼저 40% vs 음수 714건 61% · 47%.
    early_pullback: float | None = None
    early_bars: int = 96
    early_leg_min: float = 0.05
    early_align: tuple = (120, 240, 480)
    # 12-08(요청 · BB) — 역배열이던 게 맨 앞 선(120)만 다음 선(240) 위로 막 올라간 경우도 인정: 최근 이만큼 봉 안에
    # 완전 역배열이었고, 나머지(240<480)는 그대로이며, 120이 240보다 early_align_cross_max 이하로만 위. 0이면 안 본다.
    early_align_grace: int = 0
    early_align_cross_max: float = 0.03
    # 12-12(요청 · BIO) — 120<240이고 480이 240 아래(TAG 모양 · 완전 역배열 아님)도 인정. ⚠️ 표시를 붙인다.
    # 두 달: 🌱 🚀·🧱 하루 +0.7건 · C파 도달 69%(지금과 같음) · 붕괴 33%(지금 26%) · 7일 평균 −0.5%(지금 +1.3%)
    early_align_tag: bool = False
    # 12-12(요청 · BIO) — 그 모양(align_tag)일 때만 🚀·🧱의 '7일 매물 중심 ±9% 밖' 조건을 풀고 ⚠️ 표시.
    # 두 달: 하루 +1.7건 · C파 62% · 붕괴 35% · 7일 평균 +0.4%(완전 역배열까지 풀면 −2.4%라 거기는 안 푼다)
    early_tag_poc7: bool = False
    # 12-15(요청 · LSK) — 🚀·🧱의 '1파 전 박스 36h 이하' 조건을 풀고 길면 ⚠️ 표시. LSK 12-15 23:30 KST는 박스 210h ·
    # ⭐5로 빠졌다(그 뒤 +11%). 두 달: 하루 +2.6건 · 붕괴 ~40% · 7일 평균 ~−1.9%(72h+는 ⭐4+여도 붕괴 66%).
    early_long_box: bool = False
    # 12-08(요청 · BB) — 1파 시작부터 누적 CVD 하한(1파~지금 거래대금 대비 비율). None이면 '> 0'(예전 그대로)
    early_cvd_min_ratio: float | None = None
    early_cvd: bool = True
    early_score: bool = False           # ⭐N/6 크게 움직일 점수(12-07) — 줄 표시·정렬. 재료는 early_score() 참고
    # 📦 박스 위험(12-07) — early_box_risk() 5개 중 이만큼 이상이면 안 보낸다. None이면 안 본다.
    early_box_max: int | None = None
    # 🏆 만 받기(12-07 요청) — ↩️💥되돌림: 🅱️B파 예상 & SOS & (스윕 또는 스프링) · 🌱: 네 조건 & 스윕. 나머지는 안 보낸다.
    burst_trophy_only: bool = False
    early_trophy_only: bool = False
    # ↩️ 🏆 매물대(12-07) — 30일(4h 180봉) 매물 중심(POC)이 지금가 +이만큼 안(이미 매물대를 되찾음)일 때만 🏆. None이면 안 본다.
    burst_trophy_poc30: float | None = None
    # ↩️ 🏆 위 4h 하락 오더블록(12-07 · 두 달 검증) — 지금가 +이만큼 안에 안 뚫린 4h 하락 OB가 있으면 🏆 아님. None이면 안 본다.
    burst_trophy_ob4: float | None = None
    # ↩️ 🏆 추세 조건(12-07 · 두 달 검증) — 1파 고점이 W0 전 7일 고점을 넘었거나 지금가가 일봉 20선 위. 붕괴 22→10%
    burst_trophy_trend: bool = False
    # 12-07(요청) — 위 추세 조건에서 7일 고점 돌파를 필수로(일봉 20선은 🌟 표시만). 두 달 159→53건(하루 ~0.8) ·
    # 붕괴 11% · +6.87%(10월 +5.6 · 기존 +8.8) · 20선 위만(돌파 없음)은 +0.98%(기존 −1.1)라 뺐다
    burst_trophy_brk_only: bool = False
    # 12-08(요청 · 에덴) — 🏆 조건 중 '스윕·스프링'·'7일 고점 돌파'를 못 맞춘 ↩️(B파·SOS·위 4h OB 없음은 맞춤)도
    # ⚠️ 표시를 달아 보낸다. 두 달(24h $8M+): 하루 ~4.5건 · 평균 −0.4% — 약한 자리
    burst_warn: bool = False
    # 🛣️ 길 비어있음 — 75일(4h 450봉) 매물 중 지금가 +20~50% 구간 비율이 이만큼 이하면 표시
    burst_road_mid: float = 0.15
    # 🚀 만 받기(12-07 요청) — 🌱 15분 돌파 되돌림: ⭐3+ & 매물대(박스 짧음·바로 위 얇음) & 붕괴방지. early_rocket() 참고
    early_rocket_only: bool = False
    # 🧱 매물벽(12-07 요청 · 제타) — 🚀 조건 중 '바로 위 매물 얇음'만 못 맞춘 ⭐4+도 🧱 표시로 보낸다(거르지 않음).
    # 38일 35건(하루 ~0.9) · 48h 붕괴 63% · 7일 손절 먼저 81% · 평균 −8.4% · 7일 +50% 8% — 뚫으면 크게(제타 +141%)
    early_wall: bool = False
    # 12-08(요청 · BB) — 되돌림이 1파 OB·FVG를 다 뚫어도 🚀·🧱에서 빼지 않고 ⚠️ 표시만. 두 달 12건(하루 ~0.2) ·
    # 48h 붕괴 58% · 7일 손절 먼저 67% · −5.2%(10월 +3.7 · 이후 −8.2) — 약한 자리
    early_zones_warn: bool = False


def _band_on_15m(df15: pd.DataFrame, df4h: pd.DataFrame, anchor: str,
                 mult: float) -> pd.DataFrame | None:
    """4h로 낸 VWAP·상단밴드를 15m 인덱스에 얹는다(계단식 전방 채움).

    4h 한 봉 안의 15m 열여섯 봉은 같은 밴드 값을 본다 — 밴드가 4시간에
    한 번 갱신된다는 뜻이고, VWAP이 느리게 움직이니 문제가 되지 않는다.
    """
    got = anchored_vwap_bands(df4h, anchor, mult)
    if got is None:
        return None
    both = pd.DataFrame({"vwap": got[0], "upper": got[2]}).dropna()
    if both.empty:
        return None
    return both.reindex(df15.index, method="ffill")


def _stacked(c: pd.Series, periods: tuple, rising: bool) -> tuple:
    """(배열이 섰는가, 잴 수 있는가) — 짧은 선부터 차례로 비교한다.

    rising=True면 정배열(짧은 선이 위), False면 역배열(짧은 선이 아래).
    제일 긴 선이 아직 안 섰으면 '안 섰다'로 본다(판정 불가).
    """
    mas = [c.rolling(k).mean() for k in periods]
    ok = pd.Series(True, index=c.index)
    for a, b in zip(mas, mas[1:]):
        ok &= (a > b) if rising else (a < b)
    known = ~mas[-1].isna()
    return ok & known, known


def _st_on_15m(df15: pd.DataFrame, params: Params) -> tuple:
    """장기 수퍼트렌드를 bear_st_tf(15m/30m) 봉으로 재서 15m 봉마다 (상승이고 최근 전환, 잴 수 있나).

    30m는 15m 둘을 묶는다(다 찬 봉만). 15m 봉에는 그 봉 마감 시각까지 **마감된** 30m봉 값을 붙인다.
    """
    p, m = int(params.bear_st[0]), float(params.bear_st[1])
    if params.bear_st_tf == "30m":
        g = df15.resample("30min")
        f = g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        f = f[g["Close"].count() == 2].dropna()
        step = pd.Timedelta(minutes=30)
    else:
        f, step = df15, pd.Timedelta(minutes=15)
    if len(f) < p + 2:
        nan = pd.Series(False, index=df15.index)
        return nan, nan
    d = supertrend_full(f, p, m)["dir"]
    ok = d > 0
    if params.bear_st_flip_bars > 0:
        flip = ((d > 0) & (d.shift(1) < 0)).astype(float)
        ok &= flip.rolling(params.bear_st_flip_bars, min_periods=1).max() > 0
    known = d.notna()
    close_t = df15.index + pd.Timedelta(minutes=15)
    ok = pd.Series(ok.to_numpy(), index=f.index + step).reindex(close_t, method="ffill")
    known = pd.Series(known.to_numpy(), index=f.index + step).reindex(close_t, method="ffill")
    return (pd.Series(ok.fillna(False).astype(bool).to_numpy(), index=df15.index),
            pd.Series(known.fillna(False).astype(bool).to_numpy(), index=df15.index))


def _between(df15: pd.DataFrame, params: Params, upper: pd.Series | None = None) -> tuple:
    """(역배열 쪽 자리, 잴 수 있는가) — 10-11~.

    bear_upper="band"(기본): MA(bear_lower_ma) < 종가 < 월 VWAP 상단선.
    bear_upper=정수: MA(bear_lower_ma) < 종가 < MA(그 정수)(예전 240~960 · 240~480).
    bear_st_up이면 장기 수퍼트렌드(bear_st, bear_st_tf 봉)가 상승이고 최근 bear_st_flip_bars봉 안에
    하락→상승으로 전환(캔들이 장기선을 돌파)했다.
    """
    c = df15["Close"]
    lo = c.rolling(params.bear_lower_ma).mean()
    if params.bear_upper == "band":
        hi = upper if upper is not None else pd.Series(np.nan, index=c.index)
    else:
        hi = c.rolling(int(params.bear_upper)).mean()
    ok = (lo < hi) & (c > lo) & (c < hi)
    known = lo.notna() & hi.notna()
    if params.bear_st_up:
        st_ok, st_known = _st_on_15m(df15, params)
        ok &= st_ok
        known &= st_known
    return ok & known, known


def _state(df15: pd.DataFrame, df4h: pd.DataFrame,
           params: Params) -> pd.DataFrame | None:
    """15m 봉마다 ①②③ 판정 — 못 재면 None.

    정배열은 MA480까지만 보므로 역배열(MA960)보다 일찍 잴 수 있다. 어느
    한쪽이라도 잴 수 있으면 판정한다.
    """
    bear_need = (params.bear_lower_ma if params.bear_mode == "band" else max(params.bear_align))
    need = min(bear_need, max(params.bull_align)) if params.bull_enabled else bear_need
    if len(df15) < need + 2 or df4h is None or len(df4h) < 10:
        return None
    band = _band_on_15m(df15, df4h, params.band_anchor, params.band_mult)
    if band is None:
        return None
    if params.month_start_quarter_days > 0 and params.band_anchor == "M":
        q = _band_on_15m(df15, df4h, "Q", params.band_mult)
        if q is not None:
            early = (df15.index.day <= params.month_start_quarter_days)
            band = band.copy()
            band.loc[early, ["vwap", "upper"]] = q.loc[early, ["vwap", "upper"]].to_numpy()
    c = df15["Close"]
    if params.bear_mode == "band":
        bear, bear_known = _between(df15, params, band.upper)
    else:
        bear, bear_known = _stacked(c, params.bear_align, rising=False)
    if params.bull_enabled:
        bull, _ = _stacked(c, params.bull_align, rising=True)
    else:
        bull = pd.Series(False, index=c.index)
    dist = c / band.upper - 1
    near = dist.abs() <= params.near_pct
    rest = pd.Series(True, index=c.index)
    if params.band_gap:
        rest &= band.upper * (1 - params.near_pct) > band.vwap
    if params.upper_above_ma:
        ma = c.rolling(params.upper_above_ma).mean()
        rest &= (band.upper > ma) | ma.isna()
    if params.near_enabled or params.bear_mode != "band":
        rest &= near                    # ② 상단밴드 근처 — 끄면 정배열만 따로 본다
    # ③ 24h = 15m 96봉 전 종가 대비. 봉마다 재야 진입 봉을 정할 수 있다
    # (스캔 시점의 티커 값은 스캐너가 한 번 더 거른다).
    d1 = c / c.shift(96) - 1
    if params.min_ret_24h is not None:
        rest &= d1 >= params.min_ret_24h
    # 7d = 15m 672봉. 1,000봉을 받으므로 마지막 구간에서는 늘 구할 수 있다.
    d7 = c / c.shift(7 * 96) - 1
    # 🔥 재료 — 1h MA20 이격(15m 80봉 평균)과 4h 7일 저점 대비(마감된 4h봉까지)
    ma1h20 = c / c.rolling(80).mean() - 1
    low7 = df4h["Close"] / df4h["Low"].rolling(42).min() - 1
    low7 = pd.Series(low7.to_numpy(), index=df4h.index + pd.Timedelta(hours=4))
    f7l = low7.reindex(df15.index + pd.Timedelta(minutes=15), method="ffill").to_numpy()
    ma960 = c.rolling(960).mean()      # 표시용(11-27) — 종가가 15m 960선(=1h 240선) 아래인지
    return pd.DataFrame({"close": c, "ma960": ma960, "bear": bear, "bull": bull,
                         "bear_known": bear_known, "upper": band.upper,
                         "vwap": band.vwap, "dist": dist,
                         "ret_24h": d1, "ret_7d": d7, "rest": rest,
                         "ma1h20": ma1h20, "from_7d_low": f7l,
                         "ok": (bear | (bull & near)) & rest})


def _detail(row, params: Params) -> dict:
    """줄에 실을 값 — 어느 배열로 섰는지, 밴드에 얼마나 붙었는지, 수익률."""
    # 10-11부터 band 모드는 이평 배열을 안 본다 — '역배열' 표시는 옛 이름이라 band 모드에선 안 단다(11-28)
    d = {"label": LABEL, "interval": INTERVAL,
         "trend": (None if params.bear_mode == "band" and row.bear else ("역배열" if row.bear else "정배열")),
         "near_band": params.band_anchor,
         "band_dist": float(row.dist),        # 종가 ÷ 상단밴드 − 1
         "band_upper": float(row.upper)}
    if pd.notna(row.ret_24h):
        d["ret_24h"] = float(row.ret_24h)   # 티커 값(gain_24h)이 있으면 그게 우선
    if pd.notna(row.ret_7d):
        d["ret_7d"] = float(row.ret_7d)
    m960 = getattr(row, "ma960", None)
    if m960 is not None and pd.notna(m960) and m960 > 0:
        d["ma960_dist"] = float(row.close / m960 - 1)
    f = fire(row, params)
    if f is not None:
        d["fire"] = f
    return d


def fire(row, params: Params = Params()) -> bool | None:
    """🔥 떡상 조짐 — 1h MA20보다 +4% 이상 위 **그리고** 7일 저점 대비 +25% 이내.

    퍼프 백테스트(07-20~09-21)에서 같은 날 뜬 상승초입끼리 비교해, 초입 자격이 있는
    알림(7일 저점 +25% 이내) 중 🔥 쪽이 '−15%보다 +30% 먼저' 비율이 앞·뒤 기간 모두
    높았다(+8.1·+8.8%p). 실제 알림 3일 결과도 같은 방향(+20% 먼저 33% vs 7%, 1h MA20
    조건). 이미 달린 종목(🚀 겹침·⚡ 상위권)은 추격형이라 저점 조건으로 뺀다.
    """
    if not params.fire_enabled:
        return None
    m, lo = getattr(row, "ma1h20", None), getattr(row, "from_7d_low", None)
    if m is None or lo is None or pd.isna(m) or pd.isna(lo):
        return None
    return bool(m >= params.fire_ma1h20_min and lo <= params.fire_from_low_max)


def _entries(ok: np.ndarray, rearm: int) -> np.ndarray:
    """조건에 **새로 들어온** 봉 — 직전 rearm개 봉에 한 번도 안 서 있었어야 한다.

    ±2% 경계를 드나드는 종목이 많다. 직전 봉만 보면 경계에서 깜빡일 때마다
    새 알림이 나간다 — 실측(현물 221종, 24h)에서 진입이 295회였고, 한 번 나간
    뒤 24h 안의 재진입을 묶으니 65회가 됐다. 묶인 재진입은 추적 줄로 이어진다.
    """
    run = pd.Series(ok).rolling(max(1, rearm), min_periods=1).max().shift(1)
    return ok & ~run.fillna(0).astype(bool).to_numpy()


def detect(df15: pd.DataFrame, df4h: pd.DataFrame, symbol: str,
           params: Params = Params()) -> list[SignalEvent]:
    """조건에 **새로 들어온** 봉을 찾는다(_entries 참고).

    마지막 grace_bars+1개 봉을 후보로 본다 — 스캔이 한 시간 간격이라
    그 사이 지나간 봉도 소급해 잡는다.
    """
    st = _state(df15, df4h, params)
    if st is None:
        return []
    n = len(st)
    new = _entries(st.ok.to_numpy(bool), params.rearm_bars)
    out = []
    for t in range(max(1, n - 1 - params.grace_bars), n):
        if not new[t]:
            continue
        row = st.iloc[t]
        d = _detail(row, params)
        d["grade"] = grade(df15, t)
        out.append(SignalEvent(symbol=symbol, signal=NAME, bar_time=st.index[t],
                               price=float(row.close), detail=d))
    return out


BURST_STAGE = "거래량폭증"
GOOD = "🎯2.618후보"
WEAK = "⚠️1배형"


def burst_grade(df15: pd.DataFrame, t: int, upper_dist: float) -> str | None:
    """💥거래량폭증 등급(11-27 · 💥 336건 학습/검증, 무브·사하라·빅타임 통과) —
    🎯 24h 대금이 7일 평균의 1.63배+ · 종가가 월상단보다 3%+ 아래(위로 여유) — 3일 +20% 먼저 33%→52%
    (기준 22%/34%) · 2.618R+ 41%/48%(21%/25%). ⚠️는 상승초입과 같은 규칙(grade)."""
    if t < 96 + 672 or t >= len(df15):
        return None
    usd = ((df15["High"] + df15["Low"] + df15["Close"]) / 3 * df15["Volume"]).to_numpy(float)
    day = pd.Series(usd).rolling(96).sum().to_numpy()
    vs7 = day[t] / np.nanmean(day[t - 672:t])
    if vs7 >= 1.63 and upper_dist <= -0.03:
        return GOOD
    g = grade(df15, t)
    return g if g == WEAK else None


def grade(df15: pd.DataFrame, t: int) -> str | None:
    """상승초입 등급(11-27 · 퍼프 1,344건 학습/검증, 손절=15m 장기 수트선 1R) —
    🎯 최근 4h(16봉) 안 15m 거래량 7배+ · 24h 대금이 7일 평균의 1.32배+ (2.618R+ 학습 26% → 검증 28%, 평균 9%/17%)
    ⚠️ 이 봉 거래량 1.2배 미만 · 직전 24h 고저폭 7% 미만 (1R 미만 87% → 71%)."""
    if t < 96 + 672 or t >= len(df15):
        return None
    v = df15["Volume"].to_numpy(float)
    hi, lo = df15["High"].to_numpy(float), df15["Low"].to_numpy(float)
    usd = ((df15["High"] + df15["Low"] + df15["Close"]) / 3 * df15["Volume"]).to_numpy(float)
    mult = v / pd.Series(v).shift(1).rolling(96).mean().to_numpy()
    day = pd.Series(usd).rolling(96).sum().to_numpy()
    v16 = np.nanmax(mult[t - 15:t + 1])
    vs7 = day[t] / np.nanmean(day[t - 672:t])
    if v16 >= 7.0 and vs7 >= 1.32:
        return GOOD
    base = np.nanmax(hi[t - 96:t]) / np.nanmin(lo[t - 96:t]) - 1
    if mult[t] < 1.2 and base < 0.07:
        return WEAK
    return None


def _h1(df15: pd.DataFrame) -> pd.DataFrame:
    """15m → 1h. 다 찬 1h봉 + **마지막(진행 중) 1h봉은 지금까지의 15m로**(12-02 · BARD).
    진행 중 1h봉을 버리면 정시 사이 스캔(:30)에서 그 시간 💥가 1h 장기 수트 판정을 못 받아
    다음 정시까지 밀렸다(14:00 💥 → 14:15 되돌림이 15:04에). 과거 봉은 예전과 같다."""
    g = df15.resample("1h")
    h1 = g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    cnt = g["Close"].count()
    keep = cnt == 4
    if len(keep):
        keep.iloc[-1] = cnt.iloc[-1] > 0
    return h1[keep].dropna()


def _st1h_line(df15: pd.DataFrame) -> np.ndarray:
    """15m 봉마다 그 봉이 든 1h봉(진행 중이면 지금까지)의 1h 장기 수트(30×6) 선 값 — 못 재면 NaN."""
    h1 = _h1(df15)
    if len(h1) < 32:
        return np.full(len(df15), np.nan)
    line = supertrend_full(h1, 30, 6.0)["line"]
    return line.reindex(df15.index.floor("1h")).to_numpy(float)


def _st1h_up(df15: pd.DataFrame) -> np.ndarray:
    """15m 봉마다 '그 봉이 든 1h봉(진행 중이면 지금까지)의 1h 장기 수트(30×6)가 상승인가'."""
    h1 = _h1(df15)
    if len(h1) < 32:
        return np.zeros(len(df15), bool)
    d = supertrend_full(h1, 30, 6.0)["dir"]
    return (d.reindex(df15.index.floor("1h")).to_numpy(float) > 0)


def _fast1h(df15: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """15m 봉마다 1h 단기 수트(22×3)의 (선, 방향) — 그 봉이 든 1h봉(진행 중이면 지금까지의 15m로 만든 값)."""
    h1 = _h1(df15)
    if len(h1) < 24:
        nan = np.full(len(df15), np.nan)
        return nan, nan
    st = supertrend_full(h1, 22, 3.0)
    key = df15.index.floor("1h")
    return (st["line"].reindex(key, method="ffill").to_numpy(float),
            st["dir"].reindex(key, method="ffill").to_numpy(float))


def _rsi1h(df15: pd.DataFrame) -> np.ndarray:
    """15m 봉마다 그 봉이 든 1h봉(진행 중이면 지금까지)의 RSI(14)."""
    h1 = _h1(df15)
    if len(h1) < 16:
        return np.full(len(df15), np.nan)
    d = h1["Close"].diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14).mean()
    r = 100 - 100 / (1 + up / dn)
    return r.reindex(df15.index.floor("1h")).to_numpy(float)


SCORE_PARTS = ("RSI", "ABC", "꼬리회복", "매수유지")


def _pullback_score(df15: pd.DataFrame, k: int, d: dict, top: float, leg: float, params: Params) -> dict:
    """⭐3파 기대 점수(12-03) — 되돌림 알림 봉에서 넷 중 몇 개를 채웠나.
    💥 되돌림 1,458건(08-05~11-28) 1파 고점 돌파: 4개 81%(8·9·10·11월 81/80/79/83) · 3개 70% ·
    2개 57% · 0~1개 53%. 각 조건은 매달 같은 방향이었다. 몇 배까지 갈지(1.618·2.618)는 못 가른다.
      RSI      1h RSI(14) ≥ 65            (65+ 69% vs 55 미만 44%)
      ABC      1h 단기 수트 상승 · 종가가 선 +4%+ 위   (66%)
      꼬리회복  알림 봉 종가 되돌림 < 35%(저가로 38.2%를 찍고 종가는 회복)  (67% vs 42%+ 47%)
      매수유지  되돌림 시장가 매수 비율이 1파 대비 2%p 넘게 안 줄었다  (61%)"""
    r = _rsi1h(df15)[k]
    if "abc" in d:
        abc = bool(d["abc"])
    else:
        fl, fd = _fast1h(df15)
        abc = bool(not np.isnan(fl[k]) and fd[k] > 0 and df15["Close"].iat[k] / fl[k] - 1 >= 0.04)
    close_retr = float((top - df15["Close"].iat[k]) / leg)
    hold = d.get("buy_hold")
    if hold is None:
        hold = bool(_buy_hold(df15, *d["_seg"], -0.02).get("buy_hold")) if "_seg" in d else False
    parts = {"RSI": bool(not np.isnan(r) and r >= 65), "ABC": abc, "꼬리회복": close_retr < 0.35,
             "매수유지": bool(hold)}
    return {"rsi1h": None if np.isnan(r) else float(r), "close_retr": close_retr,
            "score": int(sum(parts.values())), "score_parts": [p for p in SCORE_PARTS if parts[p]]}


def _buy_hold(df15: pd.DataFrame, w0i: int, ti: int, k: int, min_diff: float) -> dict:
    """💪매수유지 — 1파(w0i~ti)와 되돌림(ti+1~k) 동안 시장가 매수(테이커) 대금 ÷ 거래대금.
    열이 없거나 비면(11-30 전 캐시 봉 등) 빈 dict."""
    if "TakerBuyQuote" not in df15 or "QuoteVolume" not in df15 or k <= ti:
        return {}
    tb = df15["TakerBuyQuote"].to_numpy(float)
    qv = df15["QuoteVolume"].to_numpy(float)
    seg1, seg2 = slice(w0i, ti + 1), slice(ti + 1, k + 1)
    if np.isnan(tb[seg1]).any() or np.isnan(tb[seg2]).any() or qv[seg1].sum() <= 0 or qv[seg2].sum() <= 0:
        return {}
    r1, r2 = float(tb[seg1].sum() / qv[seg1].sum()), float(tb[seg2].sum() / qv[seg2].sum())
    return {"taker_w1": r1, "taker_pb": r2, "buy_hold": bool(r2 - r1 >= min_diff)}


def _burst_bars(df15: pd.DataFrame, df4h: pd.DataFrame, params: Params):
    """(st, 💥 새 봉 마스크, 거래량 배수, 봉 대금) — 판정 못 하면 None."""
    st = _state(df15, df4h, params)
    if st is None:
        return None
    v = df15["Volume"]
    mult = v / v.shift(1).rolling(96).mean()
    usd = (df15["High"] + df15["Low"] + df15["Close"]) / 3 * v
    # 24h 대금(96봉 합)도 여기서 건다 — 하한에 걸려 안 나간 봉이 rearm을 잡아먹으면 대금이 차오른
    # 뒤의 폭증을 놓친다(MOVE 11-25: 15:15봉 $1.6M에 막혀 17:15 · 18:15를 놓쳤다). 스캐너가 티커로 한 번 더 본다.
    day = usd.rolling(96, min_periods=1).sum()
    hit = (st.ok & (mult >= params.burst_vol_mult) & (usd >= params.burst_min_bar_usd)
           & (day >= params.burst_min_turnover_usd)).to_numpy(bool)
    if params.burst_need_1h_st:
        ok1h = _st1h_up(df15)
        if params.burst_1h_touch_ok:
            # 12-06 · XVG: 1h 장기 수트가 하락이어도 그 봉 고가가 선(저항)에 닿았으면 인정 — 위로 가려고 건드린 자리
            line = _st1h_line(df15)
            ok1h = ok1h | (~np.isnan(line) & (df15["High"].to_numpy(float) >= line))
        hit = hit & ok1h
    return st, _entries(hit, params.burst_rearm_bars), mult, usd


def bursts(df15: pd.DataFrame, df4h: pd.DataFrame, symbol: str,
           params: Params = Params()) -> list[SignalEvent]:
    """💥 상승초입 자리에서 15m 거래량이 터진 봉 — 마지막 grace_bars+1봉 중, 직전 burst_rearm_bars봉에
    같은 조건 봉이 없었던 것. 봉 거래대금은 (고+저+종)/3 × 거래량으로 어림한다(캔들엔 대금이 없다).
    """
    if not params.burst_enabled:
        return []
    got = _burst_bars(df15, df4h, params)
    if got is None:
        return []
    st, new, mult, usd = got
    n = len(st)
    out = []
    for t in range(max(1, n - 1 - params.grace_bars), n):
        if not new[t]:
            continue
        row = st.iloc[t]
        d = _detail(row, params)
        d.update(stage=BURST_STAGE, burst_vol_mult=float(mult.iloc[t]), burst_bar_usd=float(usd.iloc[t]))
        d["grade"] = burst_grade(df15, t, float(row.dist))
        out.append(SignalEvent(symbol=symbol, signal=NAME, bar_time=st.index[t],
                               price=float(row.close), detail=d))
    return out


PULLBACK_STAGE = "💥되돌림"
PULLBACK_LEVELS = (0.382, 0.5, 0.618, 0.786)
DONE_1TO1 = "✅파동완성"
DONE_OVER = "✅파동완성·⛔숏금지"
DONE_MIN, DONE_MAX = 0.786, 1.7     # 12-05 0.9 → 0.786(요청 · TAKE C파 0.90배 → 1:0.786 완성으로 본다)


def _break_start(up1h: np.ndarray | None, w0i: int) -> int | None:
    """1파 시작(w0i) 전 마지막 1h 장기 수트 하락 전환 봉 — 직전 파동은 그 뒤 저점부터 센다(12-02 · BILL)."""
    if up1h is None:
        return None
    flips = np.flatnonzero(up1h[:-1] & ~up1h[1:]) + 1
    flips = flips[flips < w0i]
    return int(flips[-1]) if len(flips) else None


def prior_ext(hi: np.ndarray, lo: np.ndarray, w0i: int, leg: float, lookback: int = 672,
              max_age: int = 192, max_retr: float = 0.786, start: int | None = None) -> float | None:
    """💥 1파가 사실은 **더 큰 흐름의 3파 1:1 완성**인지(11-28 · GUN) — 1파 시작(W0) 전 7일 안의
    최저가 A → 그 뒤 최고가 B를 직전 파동으로 보고, 1파 길이 ÷ (B−A)를 낸다. W0가 A보다 높고
    (B 뒤 23.6%+ 되돌린 2파 저점) 직전 파동이 +5% 이상일 때만, 아니면 None.
    0.9배+면 💥가 직전 파동의 1:1 이상을 채운 자리다(GUN 1.04배 · TAG 1.79배) — 그 되돌림은 진입 자리가
    아니라 "✅파동완성" 알림으로만 낸다. 💥 되돌림 538건(10-07~11-28, 7일)에서 0.9~1.15배 48건은
    3파 확정 50%·1배+ 21%(전체 54%·30%), W0 이탈 50%(전체 41%)."""
    a0 = max(0, w0i - lookback)
    if start is not None:
        # 1h 장기 상승 수트가 깨졌으면 그 전 구조는 무효 — 하락 전환 뒤 저점부터(12-02 · BILL 11-29 저점 → 1.24배).
        # 💥 되돌림 732건 백테스트에서 7일 최저와 ✅·⛔ 성적이 같아(고점돌파 55%·47~50%) 카운팅이 차트에 가까운 쪽으로.
        a0 = max(a0, start)
    if w0i - 3 - a0 <= 4:
        return None
    ai = a0 + int(np.nanargmin(lo[a0:w0i - 3]))
    a, w0 = lo[ai], lo[w0i]
    if not a < w0:
        return None
    bi = ai + int(np.nanargmax(hi[ai:w0i + 1]))
    b = float(hi[bi])
    prior = b - a
    # 2파 되돌림은 B 뒤 실제 최저(B~W0)로 잰다 — W0(💥 전 24h 최저)보다 앞에서 더 깊이 빠졌으면 그게 2파 저점이고,
    # 78.6%를 넘게 빠졌으면 A·B 구조는 깨진 것(12-03 로직 점검)
    w2 = float(np.nanmin(lo[bi:w0i + 1]))
    if prior / a < 0.05 or not 0.236 <= (b - w2) / prior <= max_retr:
        return None
    if w0i - bi > max_age:
        # 직전 고점이 1파 시작보다 2일(192봉) 넘게 앞이면 같은 흐름이 아니다(11-30 · SWARMS 5일 전 고점·72% 되돌림
        # → 그 뒤 2.618형). 💥 되돌림 ✅ 115건 중 2일 안·되돌림 78.6% 이하 75건은 1.618+ 12%, 빠진 40건은 20%.
        return None
    return float(leg / prior)


def inner_ab(hi: np.ndarray, lo: np.ndarray, w0i: int, t: int,
             line1: np.ndarray | None = None, up1h: np.ndarray | None = None) -> tuple[float, float] | None:
    """💥 직전 24h 안(1파 시작 W0 ~ 💥 봉 전)의 A·B — (A 고점, B 저점) 또는 None(12-05 · TAKE).
    A 고점 = W0 뒤 그때까지의 최고가를 새로 쓴 봉 j, B = j 다음 봉 ~ 💥 전 최저가(같은 봉 안 순서는 모르니 j는 뺀다).
    **A가 하락 중인 1h 장기 수트선을 고가로 건드렸고(선 이상)** +5% 이상, B가 A의 38.2%(35%부터)~78.6%를 되돌렸을 때만.
    (1h 장기 수트가 이미 상승인 1파 안의 작은 흔들림 — GUN·BILL·RE·MARSCOIN — 은 A·B로 안 본다.)
    여러 개면 가장 최근 A. 있으면 💥 상승은 C파다 — C 길이는 B부터 잰다.
    TAKE 12-05: 08:00 0.03209 → 10:15 0.06334(하락 1h 장기선 0.0571 돌파) → 10:30 0.05155(37.7%) → 18:00 💥."""
    if line1 is None or up1h is None:
        return None
    w0 = float(lo[w0i])
    best = None
    run = w0
    for j in range(w0i + 1, t - 1):
        if hi[j] <= run:
            continue
        run = float(hi[j])
        a = run
        if a / w0 - 1 < 0.05:
            continue
        b = float(np.nanmin(lo[j + 1:t]))
        if not b > w0:
            continue
        r = (a - b) / (a - w0)
        touched = (not up1h[j]) and not np.isnan(line1[j]) and a >= line1[j]
        if touched and 0.35 <= r <= 0.786:           # 38.2%를 꼬리 오차 감안해 35%부터(TAKE 37.7%)
            best = (a, b)
    return best


def prior_len(hi: np.ndarray, lo: np.ndarray, w0i: int, start: int | None = None) -> float | None:
    """직전 파동 길이(B−A) — prior_ext와 같은 규칙. 없으면 None."""
    e = prior_ext(hi, lo, w0i, 1.0, start=start)
    return None if e is None else 1.0 / e


REACH_STAGE = "💥1:1도달"
REACH_LEVELS = (1.0, 1.272, 1.618)


def reaches(df15: pd.DataFrame, df4h: pd.DataFrame, symbol: str,
            params: Params = Params()) -> list[SignalEvent]:
    """🏁 💥 1파가 직전 파동의 1:1에 닿은 첫 15m봉(12-02 · BILL — 05시 고점에서 받았어야 했다).
    1파 시작·직전 파동은 ✅파동완성과 같은 규칙. 💥부터 24h 안, 38.2% 되돌림·1파 시작 이탈 전까지만 본다.
    마지막 grace_bars+1봉 안이면 낸다(진입이 아니라 '파동 완성 구간에 들어왔다'는 알림)."""
    if not (params.burst_enabled and params.burst_reach):
        return []
    got = _burst_bars(df15, df4h, params)
    if got is None:
        return []
    st, new, mult, _ = got
    hi, lo, c = (df15[k].to_numpy(float) for k in ("High", "Low", "Close"))
    n = len(df15)
    win = int(params.burst_pullback_bars)
    out = []
    for t in np.flatnonzero(new):
        if t < n - 1 - win - params.grace_bars - 1:
            continue
        w0i = max(0, t - 96) + int(np.nanargmin(lo[max(0, t - 96):t + 1]))
        w0 = float(lo[w0i])
        ab = inner_ab(hi, lo, w0i, t, _st1h_line(df15), _st1h_up(df15))
        if ab is not None:
            prior, base = ab[0] - w0, ab[1]        # 💥가 24h 안 A·B 뒤 C파 — 1:1은 B + A 길이(12-05 · TAKE)
        else:
            prior, base = prior_len(hi, lo, w0i, start=_break_start(_st1h_up(df15), w0i)), w0
        if prior is None:
            continue
        top = float(np.nanmax(hi[w0i:t])) if t > w0i else w0
        for k in range(t, min(n, t + win + 1)):
            if lo[k] <= w0:
                break
            # 1:1 전에 38.2% 되돌림이 먼저 왔으면 그건 ↩️되돌림 몫 — **그 봉 전까지의 고점**으로 본다
            # (12-03 · MARSCOIN: 💥 봉 자신의 아래꼬리를 되돌림으로 잡아 🏁가 안 나갔다)
            if k > t and top / w0 - 1 >= 0.05 and lo[k] <= top - (params.burst_pullback or 0.382) * (top - w0):
                break
            top = max(top, hi[k])
            if top - base >= prior * REACH_LEVELS[0]:
                if k >= n - 1 - params.grace_bars:
                    d = _detail(st.iloc[k], params)
                    d.update(stage=REACH_STAGE, burst_time=df15.index[t].isoformat(), wave_start=w0,
                             wave_top=float(top), prior_ext=float((top - base) / prior), burst_vol_mult=float(mult.iloc[t]),
                             levels={f"{x:g}": float(f"{base + x * prior:.4g}") for x in REACH_LEVELS})
                    out.append(SignalEvent(symbol=symbol, signal=NAME, bar_time=df15.index[k],
                                           price=float(c[k]), detail=d))
                break
    return out


def _done_tag(ext: float | None) -> str | None:
    """0.786~1.7배 ✅파동완성(12-05 0.9 → 0.786) — 0.9~1.7배 💥 되돌림 112건은 C파 시작 이탈 46%(전체 42%, 앞/뒤 달 45/46%).
    1.7배 초과 ✅파동완성·⛔숏금지 — 95건 이탈 41%·1배+ 33%로 평범하다(새 큰 파동일 수 있어 숏도 말린다)."""
    if ext is None or ext < DONE_MIN:
        return None
    return DONE_1TO1 if ext <= DONE_MAX else DONE_OVER


def pullbacks(df15: pd.DataFrame, df4h: pd.DataFrame, symbol: str,
              params: Params = Params()) -> list[SignalEvent]:
    """↩️ 💥 뒤 되돌림(11-28) — 💥 봉부터 burst_pullback_bars(24h) 안에 1파의 burst_pullback(38.2%)를
    처음 되돌린 15m봉(마지막 grace_bars+1봉 안). 1파 시작 = 💥 봉까지 24h 최저가, 1파 고점 = 💥 뒤 지금까지
    최고가(1파 시작 대비 +5% 이상일 때만). 그 전에 1파 시작을 깨면 무효. 줄에 분할 진입 자리(38.2·50·61.8·78.6%)와
    무효선을 적는다 — 무브·빅타임은 61.8~68%, 사하라는 45%에서 2파가 끝났다."""
    if not (params.burst_enabled and params.burst_pullback):
        return []
    got = _burst_bars(df15, df4h, params)
    if got is None:
        return []
    st, new, mult, _ = got
    hi, lo, c = (df15[k].to_numpy(float) for k in ("High", "Low", "Close"))
    n = len(df15)
    win = int(params.burst_pullback_bars)
    out = []
    for t in np.flatnonzero(new):
        if t < n - 1 - win - params.grace_bars - 1:
            continue
        w0i = max(0, t - 96) + int(np.nanargmin(lo[max(0, t - 96):t + 1]))
        w0 = float(lo[w0i])
        ti = w0i + int(np.nanargmax(hi[w0i:t + 1]))
        top = float(hi[ti])                      # 💥 전에 이미 찍은 고점도 1파 고점이다(ACE 11-28 — 펌핑 뒤 음봉 💥)
        for k in range(t + 1, min(n, t + win + 1)):
            if lo[k] <= w0:
                break
            level = top - params.burst_pullback * (top - w0)
            if top / w0 - 1 >= 0.05 and lo[k] <= level:
                if k >= n - 1 - params.grace_bars:
                    leg = top - w0
                    d = _detail(st.iloc[k], params)
                    d.update(stage=PULLBACK_STAGE, burst_time=df15.index[t].isoformat(),
                             wave_start=w0, wave_top=float(top),
                             retrace=float((top - lo[k]) / leg),          # 그 봉 저가 기준(알림 기준과 같게)
                             levels={f"{x * 100:g}": float(f"{top - x * leg:.4g}") for x in PULLBACK_LEVELS})
                    ab = inner_ab(hi, lo, w0i, t, _st1h_line(df15), _st1h_up(df15))
                    if ab is not None:
                        ext = float((top - ab[1]) / (ab[0] - w0))    # 24h 안 A·B 뒤 C파(12-05 · TAKE)
                    else:
                        ext = prior_ext(hi, lo, w0i, leg, start=_break_start(_st1h_up(df15), w0i))
                    d.update(prior_ext=ext, done_1to1=_done_tag(ext), burst_vol_mult=float(mult.iloc[t]),
                             # 12-03 — 💥 전 A·B(1h 장기 수트 꺾인 뒤 상승·되돌림)가 없으면 이 되돌림은 B파,
                             # 있으면 💥가 C파(0.9배 미만이면 진행 중 · 이상이면 ✅파동완성 쪽)
                             wave_pos=("B" if ext is None else ("C" if ext < DONE_MIN else None)))
                    if params.burst_abc_min is not None:
                        fl, fd = _fast1h(df15)
                        dist = float(c[k] / fl[k] - 1) if not np.isnan(fl[k]) else None
                        d.update(fast1h_dist=dist, abc=bool(dist is not None and fd[k] > 0
                                                           and dist >= params.burst_abc_min
                                                           and not d.get("done_1to1")))
                    if params.burst_hold_min is not None:
                        d.update(_buy_hold(df15, w0i, ti, k, params.burst_hold_min))
                    if params.burst_score:
                        d.update(_pullback_score(df15, k, d, top, leg, params))
                    # 🏆(12-07) — 🅱️B파 예상 & 💪SOS & (💧스윕 또는 🌱스프링). ↩️ 454건(30일): 127건(하루 ~4)
                    # 롱(1파 시작 손절·고점+5% 익절·48h) +0.96%(앞 +1.5/뒤 +0.5) · 붕괴 31%(전체 44%)
                    sw, sp, so = _sweep(lo, w0i, ti, k), _spring(lo, c, w0i), _sos(df15, w0i, ti)
                    base = bool(d.get("wave_pos") == "B" and not d.get("done_1to1") and so)
                    trophy = bool(base and (sw or sp))
                    ob_block = False
                    if base and (params.burst_trophy_poc30 is not None or params.burst_trophy_ob4 is not None):
                        d.update(_burst_supply(df4h, df15.index[k], float(c[k])), alert_price=float(c[k]),
                                 ob4_above=_bear_ob_above(df4h, df15.index[k], float(c[k])))
                        d.update(_barrier(d, d["ob4_above"], float(c[k])))
                        if params.burst_trophy_poc30 is not None:
                            # 12-07 — 30일 매물 중심 회복만(38일 +0.87→+4.26%) — 단 10월(처음 보는 기간)엔 +1.75→+0.30%로 안 맞음
                            trophy = trophy and d["poc30"] is not None and d["poc30"] <= params.burst_trophy_poc30
                        if params.burst_trophy_ob4 is not None:
                            # 12-07 두 달(10-01~12-04) — 위 +5% 안 4h 하락 OB 없음: 220→159건(하루 ~2.4) · 붕괴 26→19% ·
                            # +1.33→+2.26%(13일씩 5구간 모두 +) · 있으면 붕괴 38% · −1.08%(5구간 모두 −)
                            ob = d["ob4_above"]
                            ob_block = ob is not None and ob <= params.burst_trophy_ob4
                            trophy = trophy and not ob_block
                        if params.burst_trophy_trend:
                            # 12-07 두 달(10-01~12-04) — 1파가 7일 고점 돌파 또는 일봉 20선 위: 🏆 159→81건(하루 ~1.2) ·
                            # 붕괴 22→10%(10월 14→7 · 기존 28→14) · +2.26→+4.83%(13일씩 5구간 모두 +) · 빠지는 쪽 붕괴 35% · −0.4%
                            p0 = max(0, w0i - 672)
                            d["brk7d"] = bool(w0i - p0 > 0 and top > np.nanmax(hi[p0:w0i]))
                            d["d_ma20"] = _daily_ma20_dist(df4h, df15.index[k], float(c[k]))
                            above = d["d_ma20"] is not None and d["d_ma20"] > 0
                            trophy = trophy and (d["brk7d"] if params.burst_trophy_brk_only else (d["brk7d"] or above))
                            d["star20"] = bool(trophy and d["brk7d"] and above)   # 🌟 돌파 & 20선 위 — 31건 +9.09%
                        # 참고 표시(거르지 않음) — 🛣️ 위 +20~50% 매물 얇음 · ⚓ 되돌림이 1파 매물 중심까지(두 달 검증에선 효과 약함)
                        d["road"] = bool(trophy and d["mid75"] is not None and d["mid75"] <= params.burst_road_mid)
                        d["leg_poc_tap"] = bool(trophy and _leg_poc_tap(df15, w0i, ti, k))
                    d.update(sweep=sw, spring=sp, sos=so, trophy=trophy)
                    # ⚠️(12-08 · 에덴) — 🏆 못 됐지만 B파·SOS·위 4h OB 없음은 맞춘 것: 빠진 조건을 적어 보낸다
                    warn = []
                    if params.burst_warn and base and not trophy and not ob_block:
                        if not (sw or sp):
                            warn.append("스윕·스프링 없음")
                        if params.burst_trophy_trend and not d.get("brk7d"):
                            warn.append("7일고점 못 넘음")
                    d["warn_parts"] = warn or None
                    if params.burst_trophy_only and not (d["trophy"] or d["warn_parts"]):
                        break
                    out.append(SignalEvent(symbol=symbol, signal=NAME, bar_time=df15.index[k],
                                           price=float(c[k]), detail=d))
                break
            if hi[k] > top:
                top, ti = hi[k], k
    return out


# ── 🏆 판정 재료(12-07) — 퍼프 522종 30일(10-28~12-05) 백테스트에서 그대로 옮긴 계산 ──────────────────────

def _sweep(lo: np.ndarray, xi: int, ai: int, q: int) -> bool:
    """💧 ICT 유동성 스윕 — 되돌림(1파 고점 뒤 ~ q)이 1파 안에서 생긴 스윙 저점(좌우 2봉 최저)을 깼다."""
    pb_low = float(np.nanmin(lo[ai + 1:q + 1])) if q > ai else float(lo[q])
    return any(pb_low < lo[i] for i in range(xi + 2, ai - 1) if lo[i] == np.nanmin(lo[i - 2:i + 3]))


def _spring(lo: np.ndarray, c: np.ndarray, xi: int) -> bool:
    """🌱 와이코프 스프링 — 1파 시작(xi)이 직전 3일(288봉) 박스 하단을 3% 안으로 깼다가 3봉 안에 종가로 되찾음."""
    a0 = max(0, xi - 288)
    if xi - 8 <= a0:
        return False
    rl = float(np.nanmin(lo[a0:xi - 8]))
    return bool(rl * 0.97 <= lo[xi] < rl and np.nanmax(c[xi:xi + 3]) > rl)


def _sos(df15: pd.DataFrame, xi: int, ai: int) -> bool:
    """💪 와이코프 SOS — 1파 안에 폭 ≥ ATR14×2 · 거래대금 ≥ 96봉 평균×2 · 종가가 봉 위 25% 안인 장대양봉."""
    hi, lo, c = (df15[k].to_numpy(float) for k in ("High", "Low", "Close"))
    v = (df15["QuoteVolume"] if "QuoteVolume" in df15 else df15["Volume"] * df15["Close"]).to_numpy(float)
    rng = hi - lo
    atr = pd.Series(rng).rolling(14).mean().to_numpy()
    va = pd.Series(v).rolling(96).mean().to_numpy()
    for i in range(xi, ai + 1):
        r = rng[i]
        if r > 0 and r >= 2 * atr[i] and v[i] >= 2 * va[i] and (c[i] - lo[i]) >= 0.75 * r:
            return True
    return False


def _vp_bins(hi: np.ndarray, lo: np.ndarray, v: np.ndarray, nb: int) -> tuple:
    """매물대 — 봉마다 거래대금을 고가~저가 구간에 고르게 나눠 쌓는다. (구간 경계 nb+1개, 구간별 거래대금)."""
    ed = np.linspace(np.nanmin(lo), np.nanmax(hi), nb + 1)
    w = np.zeros(nb)
    for h, l, x in zip(hi, lo, v):
        if not (np.isfinite(h) and np.isfinite(l) and np.isfinite(x)):
            continue
        i0 = max(0, int(np.searchsorted(ed, l, "right")) - 1)
        i1 = min(nb - 1, int(np.searchsorted(ed, h, "right")) - 1)
        w[i0:i1 + 1] += x / (i1 - i0 + 1)
    return ed, w


def _burst_supply(df4h: pd.DataFrame | None, at, price: float) -> dict:
    """↩️ 🏆 매물대(12-07) — 알림 봉이 든 4h봉 **전까지**.
    poc30: 30일(180봉) 매물 중심(POC)이 지금가 대비 몇 % 위(음수면 아래) — 크게 간 ↩️는 −2~+2%, 안 오른 건 +17%.
    near30: 30일 매물 중 지금가~+20% 구간 비율 — 🌱 크게 간 건 15~20%, 안 오른 건 33%(🚀 바로 위 얇음).
    mid75: 75일(450봉) 매물 중 지금가 +20~50% 구간 비율 — 크게 간 건 10%, 안 오른 건 23%(🛣️ 길 비어있음).
    못 재면(4h 부족·거래대금 없음) None."""
    out = {"poc30": None, "near30": None, "mid75": None, "tgt1": None, "tgt2": None, "node1": None}
    if df4h is None or len(df4h) == 0 or "QuoteVolume" not in df4h or not price > 0:
        return out
    m = int(np.searchsorted(df4h.index, at, side="right")) - 1
    hi, lo, v = (df4h[k].to_numpy(float) for k in ("High", "Low", "QuoteVolume"))
    for key, nb, bins in (("poc30", 180, 80), ("mid75", 450, 100)):
        if m - nb < 0:
            continue
        ed, w = _vp_bins(hi[m - nb:m], lo[m - nb:m], v[m - nb:m], bins)
        if not w.sum() > 0:
            continue
        mid = (ed[:-1] + ed[1:]) / 2
        if key == "poc30":
            out[key] = float(mid[int(np.argmax(w))] / price - 1)
            out["near30"] = float(w[(mid > price) & (mid <= price * 1.2)].sum() / w.sum())
        else:
            out[key] = float(w[(mid > price * 1.2) & (mid <= price * 1.5)].sum() / w.sum())
    # 🎯 목표 매물대(12-07 요청) — 75일(없으면 30일 이상 있는 만큼) 매물 중 지금가 +5% 위:
    # 1차 = 가장 가까운 큰 마디(최대 마디의 절반 이상) · 2차 = 가장 큰 마디. 🌱 🚀 중앙 +29%·+59%(48h 도달 25%·11%) ·
    # ↩️ 🏆 +7%·+15%(43%·41%)
    a = max(0, m - 450)
    if m - a >= 180:
        ed, w = _vp_bins(hi[a:m], lo[a:m], v[a:m], 100)
        mid = (ed[:-1] + ed[1:]) / 2
        up = mid > price * 1.05
        if w.sum() > 0 and up.any():
            big = np.flatnonzero(up & (w >= 0.5 * w.max()))
            out["tgt1"] = float(mid[big[0]]) if len(big) else None
            out["tgt2"] = float(mid[up][int(np.argmax(w[up]))])
        near = np.flatnonzero((mid > price * 1.02) & (w >= 0.5 * w.max())) if w.sum() > 0 else []
        out["node1"] = float(mid[near[0]]) if len(near) else None
    return out


def _barrier(sup: dict, ob4: float | None, price: float) -> dict:
    """🎯 위 첫 장애물(12-07 요청) — 75일 큰 매물마디(+2% 위 · 최대 마디 절반+)와 안 뚫린 4h 하락 OB 중 가까운 것.
    두 달 검증: 멀수록 7일 최고가 커지고 붕괴가 준다(🌱 🚀 5% 안 +13%·붕괴 22% → 40%+ +42%·6%)."""
    cand = []
    if sup.get("node1") is not None:
        cand.append((float(sup["node1"]), "매물대"))
    if ob4 is not None:
        cand.append((price * (1 + ob4), "4h OB"))
    if not cand:
        return {"bar_px": None, "bar_pct": None, "bar_kind": None}
    px, kind = min(cand)
    return {"bar_px": px, "bar_pct": float(px / price - 1), "bar_kind": kind}


def _qv(df15: pd.DataFrame) -> np.ndarray:
    return (df15["QuoteVolume"] if "QuoteVolume" in df15 else df15["Volume"] * df15["Close"]).to_numpy(float)


def _daily_ma20_dist(df4h: pd.DataFrame | None, at, price: float) -> float | None:
    """일봉 20선 대비 지금가(12-07) — 오늘(UTC) 전까지 마감된 일봉 종가 19개(4h 프레임의 그날 마지막 종가) + 진행 중인
    오늘 = 지금가로 20선을 만든다(장 마감 종가를 미리 쓰지 않는다). 못 재면 None."""
    if df4h is None or len(df4h) == 0 or not price > 0:
        return None
    cl = df4h["Close"]
    past = cl[cl.index < pd.Timestamp(at).floor("1D")]
    daily = past.groupby(past.index.floor("1D")).last()
    if len(daily) < 19:
        return None
    return float(price / ((float(daily.iloc[-19:].sum()) + price) / 20) - 1)


def _bear_ob_above(df4h: pd.DataFrame | None, at, price: float, look: int = 450) -> float | None:
    """↩️ 🏆 위 4h 하락 오더블록(12-07) — 알림 봉이 든 4h봉 전까지 75일(450봉) 안, 양봉 뒤 3봉 안에 그 저가 아래로
    종가가 내려가고(2×ATR14 하락) 그 뒤 종가로 고가를 다시 넘지 않은(안 뚫린) 양봉 = 하락 OB. 지금가 +0.3% 위에 있는
    것 중 가장 가까운 OB 하단까지 거리. 없으면 None."""
    if df4h is None or len(df4h) == 0 or not price > 0:
        return None
    end = int(np.searchsorted(df4h.index, at, side="right")) - 1     # 알림 봉이 든 4h봉(진행 중일 수 있다)
    if end < 20:
        return None
    o, h, l, c = (df4h[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    tr = pd.Series(h - l).rolling(14).mean().to_numpy()
    best = None
    for i in range(max(14, end - look), end - 3):
        if not (c[i] > o[i] and l[i] > price * 1.003):
            continue
        nxt = slice(i + 1, i + 4)
        if not (c[nxt] < l[i]).any() or h[i] - np.nanmin(l[nxt]) < 2 * tr[i]:
            continue
        if (c[i + 1:end] > h[i]).any():                                 # 이미 뚫림(완화) — 닫힌 4h봉 종가로만 본다
            continue
        dist = float(l[i] / price - 1)
        best = dist if best is None else min(best, dist)
    return best


def _leg_poc_tap(df15: pd.DataFrame, w0i: int, ti: int, k: int) -> bool:
    """🎯 1파(w0i~ti) 15m 매물대(60칸)의 중심(POC)을 되돌림 저점(ti 뒤~k)이 +0.5% 안까지 내려왔나."""
    if k <= ti or ti <= w0i:
        return False
    hi, lo = (df15[x].to_numpy(float) for x in ("High", "Low"))
    ed, w = _vp_bins(hi[w0i:ti + 1], lo[w0i:ti + 1], _qv(df15)[w0i:ti + 1], 60)
    if not w.sum() > 0:
        return False
    poc = float((ed[int(np.argmax(w))] + ed[int(np.argmax(w)) + 1]) / 2)
    return bool(np.nanmin(lo[ti + 1:k + 1]) <= poc * 1.005)


def _box_hours(hi: np.ndarray, lo: np.ndarray, w0i: int, width: float = 0.15, cap: int = 2000) -> float:
    """🚀 1파 시작(W0) 전 박스 — W0에서 거꾸로 고가/저가 폭이 width(15%) 안에 머문 시간(h).
    🌱 크게 간 건 ~31h, 안 오른 건 50h, 붕괴는 62h(12-07)."""
    n = 0
    while w0i - n - 1 >= 0 and n < cap:
        a = w0i - n - 1
        if np.nanmax(hi[a:w0i + 1]) / np.nanmin(lo[a:w0i + 1]) - 1 > width:
            break
        n += 1
    return n / 4


def _poc7_vs_low(df15: pd.DataFrame, ti: int, k: int, bars: int = 672, bins: int = 120) -> float | None:
    """🚀 붕괴방지 — 최근 7일(15m 672봉+알림 봉) 매물 중심(POC)이 되돌림 저점 대비 몇 %. ±3% 안이면 박스 한가운데
    (붕괴 56% · 12-07)."""
    hi, lo = (df15[x].to_numpy(float) for x in ("High", "Low"))
    a = max(0, k - bars)
    ed, w = _vp_bins(hi[a:k + 1], lo[a:k + 1], _qv(df15)[a:k + 1], bins)
    if not w.sum() > 0:
        return None
    pb = float(np.nanmin(lo[ti + 1:k + 1])) if k > ti else float(lo[k])
    i = int(np.argmax(w))
    return float((ed[i] + ed[i + 1]) / 2 / pb - 1)


def _zones_all_broken(df15: pd.DataFrame, w0i: int, ti: int, k: int) -> bool:
    """🚀 붕괴방지 — 1파 안 수요 구역(상승 FVG · 장대양봉 앞 마지막 음봉 OB, W0 위) 중 되돌림이 닿은 것이 있고,
    닿은 것 모두를 종가로 뚫었나(12-07 · 롱 −1.5~−2.5%)."""
    o, hi, lo, c = (df15[x].to_numpy(float) for x in ("Open", "High", "Low", "Close"))
    w0 = lo[w0i]
    tr = pd.Series(hi - lo).rolling(14).mean().to_numpy()
    zs = [(i, hi[i - 2], lo[i]) for i in range(w0i + 2, ti + 1) if lo[i] > hi[i - 2]]
    for d in range(max(w0i, 14), ti + 1):
        if c[d] - o[d] >= 1.5 * tr[d]:
            js = [j for j in range(max(0, w0i - 8, d - 8), d) if c[j] < o[j]]
            if js:
                zs.append((d, lo[js[-1]], hi[js[-1]]))
    zs = [z for z in zs if z[1] > w0]
    pb = float(np.nanmin(lo[ti + 1:k + 1])) if k > ti else float(lo[k])
    tapped = [z for z in zs if pb <= z[2]]
    return bool(tapped) and all((c[z[0] + 1:k + 1] < z[1]).any() for z in tapped)


# ROCKET_POC7 0.03 → 0.09(12-07 요청 · 두 달 검증): 되돌림 저점이 7일 매물 중심에서 9%+ 떨어진 것만 —
# 🚀 86→64건 · 7일 손절 먼저 34→27%(10월 29→17 · 기존 36→30) · 롱(먼 목표·7일) +5.98→+6.44%(15일씩 4구간 모두 +)
ROCKET_MIN_SCORE, ROCKET_BOX_H, ROCKET_UP30, ROCKET_POC7 = 3, 36.0, 0.25, 0.09
WALL_UP30_STAR3 = 0.40     # 🧱 ⭐3은 위 매물 40%까지만(12-08 · 38일 ⭐3 & 25~40% 17건 +1.45% · 40%+ 27건 −2.30%)


def early_wall(d: dict, allow_broken: bool = False, allow_poc7: bool = False, allow_long_box: bool = False) -> bool:
    """🌱 🧱 매물벽(12-07 요청) — 박스 짧음 · 7일 매물중심 ±9% 밖 · OB·FVG 다 뚫림 아님인데 바로 위(+20% 안) 30일 매물이
    25% 넘게 깔린 자리 중 ⭐4+(위 매물 얼마든) 또는 ⭐3 & 위 매물 40% 이하(12-08 · 에덴). 🚀에선 빠지지만 표시를 달아 보낸다
    (뚫으면 크게 · 대부분은 막힌다). 38일: 57건(하루 ~1.5) · 48h 붕괴 49% · 7일 손절 먼저 64% · 평균 −4.5%."""
    box, up, poc7 = d.get("box_h"), d.get("up30"), d.get("poc7_low")
    sc = d.get("score") or 0
    return bool((sc >= ROCKET_MIN_SCORE + 1 or (sc >= ROCKET_MIN_SCORE and up is not None and up <= WALL_UP30_STAR3))
                and box is not None and (allow_long_box or box <= ROCKET_BOX_H)
                and up is not None and up > ROCKET_UP30
                and (allow_poc7 or not (poc7 is not None and abs(poc7) <= ROCKET_POC7))
                and (allow_broken or not d.get("zones_broken")))


def early_rocket(d: dict, allow_broken: bool = False, allow_poc7: bool = False,
                 allow_long_box: bool = False) -> bool:
    """🌱 🚀(12-07 요청) — ⭐3+ & 매물대(1파 전 박스 36h 이하 · 30일 매물 중 바로 위 +20% 안 25% 이하) &
    붕괴방지(7일 매물 중심이 되돌림 저점 ±9% 밖 · 1파 OB·FVG 다 뚫림 아님).
    🌱 1,518건(38일): 133건(하루 ~3.5) · 붕괴 25%(전체 46%) · C파 0.618 71% · 1:1 48% · 1.272 32% ·
    롱(1파 시작 손절·고점+5% 익절·48h) +2.22%(4등분 +4.2/+1.6/+2.5/+1.2) · +20% 간 종목 상당수 포함."""
    box, up, poc7 = d.get("box_h"), d.get("up30"), d.get("poc7_low")
    return bool((d.get("score") or 0) >= ROCKET_MIN_SCORE
                and box is not None and (allow_long_box or box <= ROCKET_BOX_H)
                and up is not None and up <= ROCKET_UP30
                and (allow_poc7 or not (poc7 is not None and abs(poc7) <= ROCKET_POC7))
                and (allow_broken or not d.get("zones_broken")))


def _zigzag(hi: np.ndarray, lo: np.ndarray, th: float, start: str) -> list:
    """퍼센트 지그재그 — 'H'(고점)에서 시작하면 하락 파동. [(i, price, 'H'|'L')] (마지막 극값 포함)."""
    mode = "down" if start == "H" else "up"
    pts = [(0, hi[0], "H")] if start == "H" else [(0, lo[0], "L")]
    ei, ep = (0, lo[0]) if start == "H" else (0, hi[0])
    for i in range(1, len(hi)):
        if mode == "down":
            if lo[i] < ep:
                ei, ep = i, lo[i]
            elif hi[i] >= ep * (1 + th):
                pts.append((ei, ep, "L")); mode = "up"; ei, ep = i, hi[i]
        else:
            if hi[i] > ep:
                ei, ep = i, hi[i]
            elif lo[i] <= ep * (1 - th):
                pts.append((ei, ep, "H")); mode = "down"; ei, ep = i, lo[i]
    pts.append((ei, ep, "L" if mode == "down" else "H"))
    return pts


def _wave_class(pts: list, s: int) -> str:
    """엘리어트 분류 — 단일 · ABC(B 23.6~100%, C가 A 극값 넘음) · 5파(2파<100% · 3파 최단 아님 · 4파 1파 영역
    안 겹침 · 5파 새 극값) · 기타 · 복합(다리 4개+). s=−1 하락, +1 상승."""
    p = [x[1] for x in pts]
    segs = len(p) - 1
    if segs <= 1:
        return "단일"
    if segs == 3:
        a, b = p[1] - p[0], p[2] - p[1]
        return "ABC" if (s * a > 0 and s * (p[3] - p[2]) > 0 and 0.236 <= -b / a < 1.0
                         and s * (p[3] - p[1]) > 0) else "기타"
    if segs == 5:
        w1, w2, w3, w5 = p[1] - p[0], p[2] - p[1], p[3] - p[2], p[5] - p[4]
        ok = (-w2 / w1 < 1.0 and abs(w3) >= min(abs(w1), abs(w5))
              and s * (p[4] - p[1]) > 0 and s * (p[5] - p[3]) > 0)
        return "5파" if ok else "기타"
    return "기타" if segs in (2, 4) else "복합"


def _prior_decline(hi: np.ndarray, lo: np.ndarray, w0i: int) -> str:
    """1파 직전 하락(7일 고점 → 1파 시작)을 엘리어트로 — 반등이 하락폭의 23.6% 이상이어야 한 다리."""
    a = max(0, w0i - 672)
    h0i = a + int(np.nanargmax(hi[a:w0i + 1]))
    if w0i - h0i < 8 or not hi[h0i] > lo[w0i]:
        return "짧음"
    dec = hi[h0i] / lo[w0i] - 1
    z = _zigzag(hi[h0i:w0i + 1], lo[h0i:w0i + 1], max(0.02, 0.236 * dec / (1 + 0.236 * dec)), "H")
    if z[-1][2] != "L":
        z = z[:-1]
    return _wave_class(z, -1)


def _crash_parts(df15: pd.DataFrame, w0i: int, ti: int, k: int) -> list:
    """🌱 붕괴 위험 중 15m로 재는 넷 — 알림 봉 거래대금 2.4배+ · 1봉 만에 되돌림 · 1파 5h(20봉) 이하 · 1파 전 7일 안
    +12% 펌핑. (일봉 20선 −7% 안은 일봉이 필요해 스캐너가 붙인다)"""
    c = df15["Close"].to_numpy(float)
    v = (df15["QuoteVolume"] if "QuoteVolume" in df15 else df15["Volume"] * df15["Close"]).to_numpy(float)
    parts = []
    base = np.nanmean(v[max(0, k - 96):k]) if k > 0 else np.nan
    if base > 0 and v[k] / base >= 2.4:
        parts.append("거래량폭발봉")
    if k - ti <= 1:
        parts.append("급락되돌림")
    if ti - w0i <= 20:
        parts.append("짧은1파")
    s7 = max(96, w0i - 672)
    rr = [c[i] / c[i - 96] - 1 for i in range(s7, w0i, 8)]
    if rr and max(rr) >= 0.12:
        parts.append("7일내펌핑")
    return parts


def early_trophy(d: dict) -> bool:
    """🌱 🏆 — ⭐2+ · 붕괴 위험 0~1 · 직전 하락 5파·복합 아님 · 1파 7%+ · 💧스윕.
    🌱 1,518건(30일 · 박스 위험 3+ 뺀 뒤): 55건(하루 ~1.8) 롱(1파 시작 손절·고점+5% 익절·48h) +1.10%(앞 +1.4/뒤 +0.8) ·
    붕괴 15%(전체 46%)."""
    return bool((d.get("score") or 0) >= 2 and len(d.get("crash_parts") or ()) <= 1
                and d.get("prior_decline") not in ("5파", "복합") and (d.get("wave1") or 0) >= 0.07 and d.get("sweep"))


EARLY_STAGE = "🌱돌파되돌림"
EARLY_LABEL = "15분 되돌림"    # 12-11 요청 이름 변경(📦 15분 박스권 돌파와 구분) · 12-07 요청 — 🟢상승초입 칸이 아니라 따로 칸('ABC B파 되돌림'에서 이름 변경 — ↩️ B파 표시와 헷갈림)


def _align_masks(mas: list, grace: int, cross_max: float) -> tuple:
    """(역배열, 막 풀린 역배열) — 역배열: mas[0] < mas[1] < … (NaN이면 False).
    막 풀린 역배열(12-08 · BB): 최근 grace봉 안에 역배열이었고, 맨 앞 선만 다음 선 위로 cross_max 이하로 올라섰으며
    나머지 순서(mas[1] < mas[2] < …)는 그대로. grace 0이면 없음."""
    n = len(mas[0])
    bear = np.ones(n, dtype=bool)
    for a, b in zip(mas, mas[1:]):
        bear &= a < b                            # NaN이면 False — 못 재는 봉은 안 낸다
    soft = np.zeros(n, dtype=bool)
    if grace and len(mas) >= 2:
        rest = np.ones(n, dtype=bool)
        for a, b in zip(mas[1:], mas[2:]):
            rest &= a < b
        recent = pd.Series(bear.astype(float)).rolling(int(grace) + 1, min_periods=1).max().to_numpy() > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            gap = mas[0] / mas[1] - 1
        soft = ~bear & recent & rest & (gap >= 0) & (gap <= cross_max)
    return bear, soft


def early_pullbacks(df15: pd.DataFrame, df4h: pd.DataFrame, symbol: str,
                    params: Params = Params()) -> list[SignalEvent]:
    """🌱 15m 장기선 돌파 초입 되돌림(12-06 · 1000XEC) — 15m early_align(120<240<480) 역배열인 채로 장기 수트
    (bear_st, 30×6)가 하락→상승 돌파한 뒤 early_bars(24h) 안, 1파의 early_pullback(23.6%) 이상 되돌린 상태에서
    1파 시작(돌파 봉까지 24h 최저)부터 누적 CVD가 양수인 첫 15m봉(마지막 grace_bars+1봉 안).
    1파 고점 = 1파 시작부터 지금까지 최고가 — 새 고점이 나오면 되돌림을 다시 센다. 1파 시작을 깨거나
    장기 수트가 다시 꺾이면 그 돌파는 끝. 돌파 하나에 한 번만 낸다."""
    if params.early_pullback is None:
        return []
    has_cvd = "TakerBuyQuote" in df15 and "QuoteVolume" in df15
    if params.early_cvd and not has_cvd:
        return []
    n = len(df15)
    p, m = int(params.bear_st[0]), float(params.bear_st[1])
    if n < max(params.early_align) + 2 or n < p + 98:
        return []
    d = supertrend_full(df15, p, m)["dir"].to_numpy()
    hi, lo, c = (df15[k].to_numpy(float) for k in ("High", "Low", "Close"))
    mas = [df15["Close"].rolling(int(w)).mean().to_numpy() for w in params.early_align]
    bear, soft = _align_masks(mas, params.early_align_grace, params.early_align_cross_max)
    if params.early_align_tag and len(mas) >= 3:
        tag = (mas[0] < mas[1]) & (mas[2] < mas[1]) & ~bear & ~soft   # NaN이면 False
    else:
        tag = np.zeros(n, dtype=bool)
    if has_cvd:
        qv = df15["QuoteVolume"].to_numpy(float)
        cum = np.nancumsum(2 * df15["TakerBuyQuote"].to_numpy(float) - qv)
    win, last = int(params.early_bars), n - 1 - params.grace_bars
    out = []
    for f in np.flatnonzero((d[1:] > 0) & (d[:-1] < 0)) + 1:
        if f < 96 or f + win < last:
            continue
        w0i = f - 96 + int(np.nanargmin(lo[f - 96:f + 1]))
        w0 = float(lo[w0i])
        ti = w0i + int(np.nanargmax(hi[w0i:f + 1]))
        top, inpb = float(hi[ti]), False
        for k in range(f + 1, min(n, f + win + 1)):
            if d[k] < 0 or lo[k] <= w0:
                break
            if hi[k] > top:
                top, ti, inpb = float(hi[k]), k, False
                continue
            leg = top - w0
            if leg / w0 >= params.early_leg_min and lo[k] <= top - params.early_pullback * leg:
                inpb = True
            if not inpb or not (bear[k] or soft[k] or tag[k]):
                continue
            cvd = float(cum[k] - (cum[w0i - 1] if w0i > 0 else 0.0)) if has_cvd else None
            if params.early_cvd:
                if params.early_cvd_min_ratio is None:
                    if not cvd > 0:
                        continue
                elif not cvd / max(float(np.nansum(qv[w0i:k + 1])), 1e-9) >= params.early_cvd_min_ratio:
                    continue
            if k >= last:
                dd = {"label": EARLY_LABEL, "interval": INTERVAL, "stage": EARLY_STAGE,
                      "flip_time": df15.index[f].isoformat(), "wave_start": w0, "wave_top": top,
                      "wave1": leg / w0, "retrace": float((top - lo[k]) / leg),
                      "flip_hours": float(k - f) / 4,
                      # 12-07 — 줄에는 이름·거래대금·1h·4h·24h 상승률만(요청). 24h는 티커 값이 있으면 그쪽
                      "ret_1h": float(c[k] / c[k - 4] - 1), "ret_4h": float(c[k] / c[k - 16] - 1),
                      "ret_24h": float(c[k] / c[k - 96] - 1),
                      "w0_time": df15.index[w0i].isoformat(), "top_time": df15.index[ti].isoformat(),
                      "align_soft": bool(soft[k]), "align_tag": bool(tag[k])}
                if params.early_score:
                    dd.update(h1_up=bool(_st1h_up(df15)[k]), overhead=_overhead(df15, k))
                if params.early_trophy_only:
                    dd.update(sweep=_sweep(lo, w0i, ti, k), prior_decline=_prior_decline(hi, lo, w0i),
                              crash_parts=_crash_parts(df15, w0i, ti, k))
                if params.early_rocket_only:
                    sup = _burst_supply(df4h, df15.index[k], float(c[k]))
                    dd.update(box_h=_box_hours(hi, lo, w0i), up30=sup["near30"], poc7_low=_poc7_vs_low(df15, ti, k),
                              zones_broken=_zones_all_broken(df15, w0i, ti, k), tgt1=sup["tgt1"], tgt2=sup["tgt2"],
                              alert_price=float(c[k]))
                    dd.update(_barrier(sup, _bear_ob_above(df4h, df15.index[k], float(c[k])), float(c[k])))
                if params.early_box_max is not None:
                    # 📦 박스 위험 재료 — 1파 시작 전 7일(672봉) 범위 · 1파 고점이 그 고점 대비 어디 · 1파 동안 CVD 비율
                    p0 = max(0, w0i - 672)
                    if w0i - p0 > 100:
                        ph, pl = float(np.nanmax(hi[p0:w0i])), float(np.nanmin(lo[p0:w0i]))
                        dd.update(range7d=ph / pl - 1, top_vs_7dhi=top / ph - 1)
                    if has_cvd:
                        lq = float(np.nansum(qv[w0i:ti + 1]))
                        if lq > 0:
                            dd["leg_cvd"] = float((cum[ti] - (cum[w0i - 1] if w0i > 0 else 0.0)) / lq)
                if cvd is not None:
                    dd.update(cvd_usd=cvd, cvd_ratio=float(cvd / np.nansum(qv[w0i:k + 1])))
                # 12-07(요청 · SEI) 💥 되돌림과 같은 규칙으로 직전 파동 대비 1파 길이 — 0.786배+면 ✅파동완성 표시만(안 거른다).
                # 24h 안 A·B(돌파 봉 전)가 있으면 1파는 C파, 길이는 B부터.
                up1h = _st1h_up(df15)
                ab = inner_ab(hi, lo, w0i, f, _st1h_line(df15), up1h)
                ext = (float((top - ab[1]) / (ab[0] - w0)) if ab is not None
                       else prior_ext(hi, lo, w0i, leg, start=_break_start(up1h, w0i)))
                dd.update(prior_ext=ext, done_1to1=_done_tag(ext))
                out.append(SignalEvent(symbol=symbol, signal=NAME, bar_time=df15.index[k],
                                       price=float(c[k]), detail=dd))
            break
    return out


def _overhead(df15: pd.DataFrame, k: int, bars: int = 672, up: float = 0.2, bins: int = 120) -> float | None:
    """매물대(볼륨 프로파일) — 최근 bars봉(7일) 가격대별 거래대금 중 지금 종가 위 +up(20%) 구간 비중(12-07).
    봉마다 거래대금을 고가~저가 구간에 고르게 나눠 쌓는다. 못 재면 None."""
    if k + 1 < bars:
        return None
    w = df15.iloc[k - bars + 1:k + 1]
    hi, lo = w["High"].to_numpy(float), w["Low"].to_numpy(float)
    v = (w["QuoteVolume"] if "QuoteVolume" in w else w["Volume"] * w["Close"]).to_numpy(float)
    a, b = np.nanmin(lo), np.nanmax(hi)
    if not b > a:
        return None
    edges = np.geomspace(a, b, bins + 1)
    vol = np.zeros(bins)
    li = np.clip(np.searchsorted(edges, lo, side="right") - 1, 0, bins - 1)
    hj = np.clip(np.searchsorted(edges, hi, side="right") - 1, 0, bins - 1)
    for x, y, q in zip(li, hj, v):
        if q == q:
            vol[x:y + 1] += q / (y - x + 1)
    mids = np.sqrt(edges[:-1] * edges[1:])
    c = float(df15["Close"].iloc[k])
    tot = vol.sum()
    return float(vol[(mids > c) & (mids <= c * (1 + up))].sum() / tot) if tot > 0 else None


# ⭐ 🅱️ 크게 움직일 점수(12-07) — 🅱️ 1,755건(퍼프 30일): 0점 48h +20% 0.7% · 3점 7.1% · 4점+ 14.4% · 5~6점 19~22%
# (앞/뒤 기간 같은 방향). 높을수록 −7% 먼저도 41%→49~53%로 같이 는다 — 방향이 아니라 '크게 움직일' 점수.
EARLY_SCORE_PARTS = (("1파", "wave1", lambda v: v >= 0.10),          # 1파 +10%+
                     ("OI", "oi_leg", lambda v: v >= 0.04),          # 1파 동안 OI(USD) +4%+(12-08 5→4% · 에덴 · 38일: 🚀 +1건)
                     ("4h", "ret_4h", lambda v: v >= 0.03),          # 알림 봉 4h +3%+
                     ("1h장기", "h1_up", lambda v: bool(v)),          # 1h 장기 수트 상승
                     ("매물", "overhead", lambda v: v <= 0.5),        # 위 +20% 매물이 7일 거래대금의 50% 이하
                     ("호가", "ask_thin", lambda v: v <= 0.4))        # +2% 매도 잔량 ≤ 1h 평균 대금 × 0.4


# 📦 박스 위험(12-07) — 🅱️ 1,755건에서 1파 크기를 통제하고도 '48h 1파 시작~1파 고점+5% 사이에 갇힘'이 앞/뒤 기간 모두
# 늘던 조건. 3개+ 237건: 돌파 13%(전체 26%) · 박스 39%(30%) · 붕괴 49%(43%) · 48h +20% 0.4%(5.4%) — 안 보낸다(요청).
EARLY_BOX_PARTS = (("호가두꺼움", "ask_thin", lambda v: v >= 0.8),          # +2% 매도 잔량 ≥ 1h 평균 대금 × 0.8
                   ("모멘텀없음", "ret_4h", lambda v: v <= 0.005),         # 알림 봉 4h +0.5% 이하
                   ("7일폭좁음", "range7d", lambda v: v <= 0.2),           # 1파 시작 전 7일 고저폭 20% 이하
                   ("천장근처", "top_vs_7dhi", lambda v: v >= -0.08),      # 1파 고점이 그 7일 고점의 −8% 안(박스 천장)
                   ("1파매수약함", "leg_cvd", lambda v: v <= 0.01))         # 1파 동안 CVD ÷ 대금 1% 이하


def early_box_risk(d: dict) -> dict:
    """🅱️ 줄 detail로 📦 박스 위험 개수 — 값이 없는 항목은 안 맞은 것으로 센다."""
    hit = [name for name, key, ok in EARLY_BOX_PARTS if d.get(key) is not None and ok(d[key])]
    return {"box_risk": len(hit), "box_parts": hit}


def early_score(d: dict) -> dict:
    """🅱️ 줄 detail로 ⭐ 점수 — 값이 없는 항목(OI·호가 못 받음)은 안 맞은 것으로 센다."""
    hit = [name for name, key, ok in EARLY_SCORE_PARTS if d.get(key) is not None and ok(d[key])]
    return {"score": len(hit), "score_parts": hit, "score_max": len(EARLY_SCORE_PARTS)}


CONFIRM_STAGE = "💥3파확정"
TYPE_BIG = "🎯2.618후보"
TYPE_ONE = "⚠️1배형"


def wave_type(v3_v2: float, prem24: float | None, w2_vs_1hst: float, retrace: float,
              turnover_24h: float | None, burst_x: float | None = None) -> str | None:
    """💥 뒤 3파 확정 판정(11-28 · 💥 2달 3파 확정 329건, 앞 60% 학습 / 뒤 40% 검증).

    3파 출발 거래량 = 2파 저점~확정 봉 평균 거래량 ÷ 1파 고점~2파 저점 평균 거래량.
    🎯2.618형: 3파 출발 거래량 1.1배+ 그리고 가점 2개+ — 2파 저점이 1h 장기선 +6% 안(돌파한 선 재테스트) ·
      되돌림 50%+ · 24h 대금 $5M 미만 · 24h 현선갭 ≥ 0 → 2.618배+ 35%(학습 38/검증 29, 전체 12%), 중앙 1.93배
    ⚠️1배형: 3파 출발 거래량 1.1배 미만 그리고 24h 현선갭 < 0 → 1.618배 미만 86%(88/82), 2.618배+ 6%.
      단 💥 폭증이 50배+면 빼다(그 경우 1배형 70% · 2.618배+ 15% — 포털 11-27 179배는 +130% 갔다).
    그 밖은 None(중간). 현선갭을 못 받으면(None) ⚠️는 안 매기고 🎯 가점에서만 뺀다."""
    if v3_v2 is None or np.isnan(v3_v2):
        return None
    if v3_v2 >= 1.1:
        pts = int(w2_vs_1hst < 0.06) + int(retrace >= 0.5)
        pts += int(turnover_24h is not None and turnover_24h < 5_000_000)
        pts += int(prem24 is not None and prem24 >= 0)
        return TYPE_BIG if pts >= 2 else None
    if prem24 is not None and prem24 < 0 and not (burst_x is not None and burst_x >= 50):
        return TYPE_ONE
    return None


def confirms(df15: pd.DataFrame, df4h: pd.DataFrame, symbol: str,
             params: Params = Params()) -> list[SignalEvent]:
    """3️⃣ 💥 뒤 3파 확정 — 1파 시작 = 💥 봉까지 24h 최저가, 1파 고점 = 💥 뒤 고점에서 1파의 23.6% 이상
    밀린 그 고점, 2파 저점 = 1파 고점을 다시 넘기 전 최저가(그 전에 1파 시작을 깨면 무효). 1파 고점을 넘는
    15m봉이 마지막 grace_bars+1봉 안이면 낸다. 목표가는 2파 저점 + 1파 길이 × 1·1.618·2.618."""
    if not (params.burst_enabled and params.burst_confirm):
        return []
    got = _burst_bars(df15, df4h, params)
    if got is None:
        return []
    _, new, mult, _ = got
    hi, lo, c = (df15[k].to_numpy(float) for k in ("High", "Low", "Close"))
    n = len(df15)
    out = []
    for t in np.flatnonzero(new):
        w0i = max(0, t - 96) + int(np.nanargmin(lo[max(0, t - 96):t + 1]))
        w0 = float(lo[w0i])
        ti = w0i + int(np.nanargmax(hi[w0i:t + 1]))   # 💥 전에 찍은 고점 포함(ACE 11-28)
        top, w1i = hi[ti], None
        for k in range(t + 1, min(n, t + 192)):
            if lo[k] <= w0:
                break
            # 23.6% 되돌림은 **그 봉 전까지의 고점**으로 본다 — 한 봉 안에서 고가·저가 순서를 모른다
            # (12-03 · 🏁 MARSCOIN과 같은 같은-봉 문제)
            if lo[k] <= top - 0.236 * (top - w0):
                w1i = ti
                break
            if hi[k] > top:
                top, ti = hi[k], k
        if w1i is None:
            continue
        w1 = hi[w1i]
        low, lowi, ov = np.inf, None, None
        for k in range(w1i + 1, min(n, w1i + 672)):
            if lo[k] <= w0:
                break
            if hi[k] > w1 and lowi is not None:
                ov = k                      # 확정 봉 저가는 2파 저점에 안 넣는다(같은 봉 순서 모름 · 12-03)
                break
            if lo[k] < low:
                low, lowi = lo[k], k
            if hi[k] > w1:
                ov = k
                break
        if ov is None or lowi is None or ov < n - 1 - params.grace_bars:
            continue
        leg = w1 - w0
        retr = (w1 - low) / leg
        w2h = (ov - w1i) / 4
        vol = df15["Volume"].to_numpy(float)
        v2 = vol[w1i + 1:lowi + 1].mean() if lowi > w1i else np.nan
        v3_v2 = float(vol[lowi:ov + 1].mean() / v2) if v2 and v2 > 0 else np.nan
        line1 = _st1h_line(df15)
        w2_1h = float(low / line1[lowi] - 1) if not np.isnan(line1[lowi]) else np.nan
        day = float(((df15["High"] + df15["Low"] + df15["Close"]) / 3 * df15["Volume"]).iloc[max(0, ov - 95):ov + 1].sum())
        d = {"label": LABEL, "interval": INTERVAL, "stage": CONFIRM_STAGE,
             "burst_time": df15.index[t].isoformat(), "wave_start": w0, "wave_top": float(w1),
             "w2_low": float(low), "retrace": float(retr), "w2_hours": float(w2h),
             "wave1": float(w1 / w0 - 1), "v3_v2": v3_v2, "w2_vs_1hst": w2_1h,
             "burst_vol_mult": float(mult.iloc[t]),
             "wave_type": wave_type(v3_v2, None, w2_1h, retr, day, float(mult.iloc[t])),
             "targets": [float(f"{low + k * leg:.4g}") for k in (1.0, 1.618, 2.618)]}
        d.update(prior_ext=prior_ext(hi, lo, w0i, leg, start=_break_start(_st1h_up(df15), w0i)))   # 표시는 안 한다(12-01) — 1파 고점 돌파로 완성 판정은 깨졌다
        out.append(SignalEvent(symbol=symbol, signal=NAME, bar_time=df15.index[ov],
                               price=float(c[ov]), detail=d))
    return out


def tracking(df15: pd.DataFrame, df4h: pd.DataFrame, symbol: str,
             params: Params = Params()):
    """지금도 조건 안이면 추적 줄용 이벤트 — 아니면 None.

    머문 시간은 **마지막으로 새로 들어온 봉**(_entries)부터 잰다 — rearm 안에
    잠깐 나갔다 들어온 건 같은 한 번으로 본다. 신규로 나가는 창(grace_bars)
    안에서 막 들어온 건은 돌려주지 않는다 — 같은 봉이 두 칸에 실리면 같은
    말을 두 번 한다.
    """
    st = _state(df15, df4h, params)
    if st is None or not st.ok.iloc[-1]:
        return None
    n = len(st)
    new = _entries(st.ok.to_numpy(bool), params.rearm_bars)
    start = int(np.flatnonzero(new).max())
    if start >= n - 1 - params.grace_bars:
        return None                     # 방금 들어왔다 — 신규 줄이 맡는다
    row = st.iloc[-1]
    d = _detail(row, params)
    d["last_price"] = float(row.close)
    d["in_bars"] = int(n - start)       # 새로 들어온 뒤 지난 15m 봉 수
    # 들어오기 전 rearm 창에 **판정할 수 없는 봉**이 있었으면 그보다 오래
    # 머물렀을 수 있다. 1,000봉 중 MA960이 서는 건 마지막 41봉(≈10시간)뿐이라,
    # 역배열 종목은 그 앞을 잴 수가 없어 무조건 '밖'으로 나온다. 밴드 조건은
    # 맞았는데 역배열을 못 잰 봉이 창 안에 있으면 표시를 `+`로 한다.
    lo = max(0, start - max(1, params.rearm_bars))
    unknown = (st.rest & ~st.bear_known).iloc[lo:start]
    d["in_capped"] = bool(start == 0 or unknown.any())
    return SignalEvent(symbol=symbol, signal=NAME, bar_time=st.index[start],
                       price=float(st.close.iloc[start]), detail=d)

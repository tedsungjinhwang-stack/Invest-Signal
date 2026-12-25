"""스캔 오케스트레이션 — 데이터 수집 → 시그널 검출 → 중복 필터 → 알림.

종료 코드: 0 = 정상. 1 = 한쪽 스캔 실패 또는 알림 발송 실패/미설정 —
GitHub Actions에서 런이 빨갛게 떠서 문제를 바로 알 수 있게 한다.
발송에 실패한 시그널은 상태에 기록하지 않으므로 다음 4h 스캔에서
(grace_bars 이내면) 다시 시도된다.
"""

import collections
import concurrent.futures
import dataclasses
import json
import re
import functools
import os
import threading
from datetime import datetime, timezone

import pandas as pd
import requests

from . import config as cfg_mod
from . import data_binance, data_community, data_etf, data_qp, indicators, notify
from .signals import (SignalEvent, box_breakout, choch_warn, vwap_top_short, daily_dip, fire2, leader_break, spike_bar, vwap_onset, wave_short,
                      wave3_onset,
                      whale_exit)
from . import sent_log
from .state import AlertState

TRACK_DAYS = 5                  # 추적 리스트 보유 기간 — 이 기간이 지나면 자동으로 빠진다
ONGOING_LOOKBACK_BARS = TRACK_DAYS * 6      # 4h봉 기준 조회 범위 (6봉 = 하루)
DAILY_BARS = 6                  # 4h봉 6개 = 24시간 — 추적 줄의 24h 수익률 역산 폭


CHOCH_EVICTS = {"pullback"}     # CHoCH 발생 시 리스트에서 걷어낼 셋업 (상승초입은 240선 재이탈로만 제거)

# 크립토 랭크 필터 적용 범위 — signal.<키>.crypto_rank_filter 설정별로 걸러낼
# 시그널 집합. 눌림목 칸은 진입 게이트를 공유하는 MSS 줄까지 함께 거르고,
# 상승초입·펌핑초기는 성격이 달라 각자 기준을 쓴다.
RANK_FILTER_SCOPE = {
    "pullback": frozenset({"pullback", "mss"}),
    "uptrend_onset": frozenset({"uptrend_onset"}),
    "pump_early": frozenset({"pump_early"}),
    "wave_setup": frozenset({"wave_setup"}),
}
RANK_FILTER_LABEL = {"pullback": "눌림목·MSS", "uptrend_onset": "상승초입",
                     "pump_early": "펌핑초기", "wave_setup": "파동"}


def _has_resist(detail: dict) -> bool:
    """↗️(1h·15m 단기선 터치·돌파)가 하나라도 붙었는지 — require_resist의 판정.

    두 키는 leader_break.resist_test / resist_test_15m이 채운다. 값이
    "터치"·"돌파" 문자열이거나, 해당 없으면 False, 판정 불가면 None이라
    셋을 한 번에 거르려면 진리값으로 보면 된다.
    """
    return bool(detail.get("resist_1h") or detail.get("resist_15m"))


def _with_fields(params, **kw):
    """dataclass에 실제로 있는 필드만 갈아 끼운다.

    시그널마다 아는 설정이 다르다 — 인트라바 같은 스캔 모드를 알아야 하는
    시그널에만 조용히 전달하고, 모르는 시그널은 그대로 둔다.
    """
    names = {f.name for f in dataclasses.fields(params)}
    use = {k: v for k, v in kw.items() if k in names}
    return dataclasses.replace(params, **use) if use else params


def _detect_all(frames: dict, detectors, log=print, show_choch=False) -> tuple[list, list]:
    """전 종목 시그널 검출 + '유지 중' 목록.

    하락전환(downtrend_reversal)은 눌림목 셋업 이후에 발생했으면 그 항목을
    유지 중 리스트에서 영구 제거하는 청소 역할을 한다(상승초입은 240선
    재이탈로만 제거). 크립토(show_choch=False)는 그 용도로만 쓰고 표시하지
    않지만, ETF·주식(show_choch=True)은 하락전환 칸에 알림·추적도 한다.
    각 이벤트에 현재 이평선 배열 상태(역배열→혼조→정배열 전환 추적)를 붙인다.
    """
    events, ongoing = [], []
    for sym, df in frames.items():
        sym_events, sym_ongoing = [], []
        choch_time = None               # 조회 범위 내 가장 최근 하락전환 시각
        for mod, params in detectors:
            wide = dataclasses.replace(params, grace_bars=ONGOING_LOOKBACK_BARS)
            past = mod.detect(df, sym, wide)
            latest = max(past, key=lambda e: e.bar_time) if past else None
            if mod.NAME == "downtrend_reversal":
                if latest is not None:
                    choch_time = latest.bar_time
                if not show_choch:
                    continue
            sym_events.extend(mod.detect(df, sym, params))
            # track=False면 추적(↳) 줄을 아예 안 만든다 — 터치·돌파가 난
            # 그 봉만 알리고 끝낸다. 위 wide 검출은 그대로 둔다: 하락전환
            # 청소(choch_time)가 그 결과를 쓰기 때문이다.
            if not getattr(params, "track", True):
                continue
            if latest is not None and mod.still_active(df, latest, params):
                # 추적 줄에 실릴 값 중 트리거 시점에 얼어붙으면 안 되는 것은
                # 시그널이 직접 다시 계산한다(선택 훅) — 파동의 추세선이 그렇다
                refresh = getattr(mod, "refresh_detail", None)
                if refresh is not None:
                    refresh(df, latest, params)
                sym_ongoing.append(latest)
        if choch_time is not None:      # CHoCH 이후에 만들어진 눌림목만 살아남는다
            sym_ongoing = [e for e in sym_ongoing
                           if e.signal not in CHOCH_EVICTS or e.bar_time > choch_time]
        if sym_events or sym_ongoing:
            align = indicators.alignment(df)
            if align:
                for e in sym_events + sym_ongoing:
                    e.detail["align"] = align
            if len(df):
                last = float(df["Close"].iloc[-1])
                # 추적 줄은 24h 수익률 순으로 정렬·표기한다. detect가 붙여 둔
                # 값은 **발생 봉에 얼어붙은 값**이라(사흘 전 셋업이면 사흘 전
                # 수익률) 마지막 봉 기준으로 다시 계산해 덮어쓴다.
                day = indicators.pct_over(df["Close"], DAILY_BARS)
                for e in sym_ongoing:       # 추적 리스트에 현재가(최근 4h 종가) 표시용
                    e.detail["last_price"] = last
                    e.detail["ret_24h"] = day
        events.extend(sym_events)
        ongoing.extend(sym_ongoing)
    return events, ongoing


def _crypto_rank_eligible(frames: dict, rcfg: dict) -> set:
    """랭크 필터 대상 종목 집합.

    24h 거래대금 상위 N위와 최근 상승률 상위권을 각각 구해 mode에 따라
    합집합(or, 기본) 또는 교집합(and)을 취하고, 24h 거래대금이
    min_turnover_usd 이상인 종목만 남긴다.

    두 축 모두 절대 종목 수(volume_top·gain_top) 또는 유니버스 대비 비율
    (volume_top_pct·gain_top_pct)로 크기를 정한다. **비율 쪽이 안전하다** —
    같은 코드가 퍼프(525종)와 현물 미러(370종) 양쪽에서 도는데, 절대값은
    유니버스가 바뀌면 실제로 자르는 지점이 같이 움직인다.
    mode=and는 "거래량도 상승률도 상위" = 그 시기의 주도주만 남기는 설정.
    """
    vol_top = int(rcfg.get("volume_top", 100))
    vol_top_pct = float(rcfg.get("volume_top_pct", 0) or 0)
    gain_top = int(rcfg.get("gain_top", 50))
    gain_top_pct = float(rcfg.get("gain_top_pct", 0) or 0)
    lookback = int(rcfg.get("gain_lookback_bars", 42))
    min_turnover = float(rcfg.get("min_turnover_usd", 0))
    require_both = str(rcfg.get("mode", "or")).lower() == "and"
    turnover, gain = {}, {}
    for sym, df in frames.items():
        if len(df) >= 6 and "Volume" in df.columns:
            turnover[sym] = float((df["Close"].iloc[-6:] * df["Volume"].iloc[-6:]).sum())
        if len(df) > lookback:
            base = float(df["Close"].iloc[-1 - lookback])
            if base > 0:
                gain[sym] = float(df["Close"].iloc[-1]) / base - 1
    if vol_top_pct > 0:
        vol_top = max(1, round(len(turnover) * vol_top_pct))
    if gain_top_pct > 0:
        gain_top = max(1, round(len(gain) * gain_top_pct))
    top_vol = set(sorted(turnover, key=turnover.get, reverse=True)[:vol_top])
    top_gain = set(sorted(gain, key=gain.get, reverse=True)[:gain_top])
    eligible = (top_vol & top_gain) if require_both else (top_vol | top_gain)
    if min_turnover > 0:
        eligible = {s for s in eligible if turnover.get(s, 0.0) >= min_turnover}
    return eligible


def _scan_leader_break(session, source: str, symbols: list, cfg: dict,
                       state=None, log=print, frames: dict | None = None,
                       ticker: dict | None = None,
                       intrabar: bool = False,
                       frames15: dict | None = None) -> tuple[list, list]:
    """크립토 모멘텀 눌림목/이탈 — 24h 상승률 상위 N종을 15m봉으로 따로 판정한다.

    나머지 시그널과 달리 4h 프레임을 쓰지 않는다: 대상 선정은 24hr 티커
    (전 종목 1회 요청)로 하고, 뽑힌 종목만 15m 캔들을 추가로 받는다.
    한 번 상위권에 들었던 종목은 순위에서 밀려도 watch_days 동안 계속
    본다(상태 파일의 leaders에 마지막 등재 시각을 기록).

    (신규 이탈, 유지 중, 보드)를 돌려준다. 유지 중은 감시 창 안의 전 종목이며
    60선 위로 복귀해도 빠지지 않는다 — 창이 끝날 때까지 상태만 갱신된다.
    보드는 알림 맨 위에 붙일 24h 상승률 상위 board_top종으로, 60선 이탈이나
    제외 조건과 무관하게 순위 그대로 싣는다.
    실패는 크립토 스캔 전체를 막지 않는다 — 이 시그널만 비운다.
    """
    s = (cfg.get("signal") or {}).get("leader_break") or {}
    if not s.get("enabled", True):
        if not s.get("board_only"):
            return [], [], []
        # 30분 스캔(12-02): ⚡ 판정은 끄고 24h 티커로 순위표만 — 캔들을 더 받지 않는다
        bp = leader_break.Params(top_n=int(s.get("top_n", 10)), board_top=int(s.get("board_top", 10)),
                                 min_turnover_usd=float(s.get("min_turnover_usd", 1_000_000)))
        if ticker is None:
            ticker = _crypto_ticker(session, source, log)
        if ticker is None:
            return [], [], []
        top = leader_break.leaders(ticker, set(symbols), bp)
        return [], [], [{"symbol": sym, "rank": i + 1, "gain_24h": t["change_pct"],
                         "price": t.get("last"), "turnover_24h": t.get("quote_volume")}
                        for i, (sym, t) in enumerate(top[:max(0, bp.board_top)])]
    params = leader_break.Params(
        top_n=int(s.get("top_n", 10)),
        board_top=int(s.get("board_top", 10)),
        ma=int(s.get("ma", 60)),
        grace_bars=int(s.get("grace_bars", 4)),
        min_turnover_usd=float(s.get("min_turnover_usd", 1_000_000)),
        watch_min_turnover_usd=(None if s.get("watch_min_turnover_usd") is None
                                else float(s["watch_min_turnover_usd"])),
        watch_days=int(s.get("watch_days", TRACK_DAYS)),
        max_watch=int(s.get("max_watch", 60)),
        track_break_only=bool(s.get("track_break_only", True)),
        exhausted_filter=bool(s.get("exhausted_filter", True)),
        require_aligned=bool(s.get("require_aligned", True)),
        allow_bearish=bool(s.get("allow_bearish", False)),
        allow_mixed=bool(s.get("allow_mixed", False)),
        require_resist=bool(s.get("require_resist", False)),
        band_enabled=bool(s.get("band_enabled", True)),
        band_mas=tuple(s.get("band_mas", (240, 480))),
        allow_short_history=bool(s.get("allow_short_history", False)),
        exhausted_mas=tuple(s.get("exhausted_mas", (120, 240, 480))),
        quiet_enabled=bool(s.get("quiet_enabled", True)),
        quiet_turnover_usd=float(s.get("quiet_turnover_usd", 6_000_000)),
        quiet_atr_pct=float(s.get("quiet_atr_pct", 0.073)),
        fib_enabled=bool(s.get("fib_enabled", True)),
        fib_min=float(s.get("fib_min", 0.618)),
        turn_enabled=bool(s.get("turn_enabled", True)),
        turn_bars=int(s.get("turn_bars", 3)),
        turn_touch=bool(s.get("turn_touch", True)),
        turn1h_enabled=bool(s.get("turn1h_enabled", True)),
        turn1h_bars=int(s.get("turn1h_bars", 3)),
        turn1h_require_bearish=bool(s.get("turn1h_require_bearish", True)),
        turn15m_enabled=bool(s.get("turn15m_enabled", True)),
        turn15m_bars=int(s.get("turn15m_bars", 8)),
        turn15m_require_bearish=bool(s.get("turn15m_require_bearish", False)),
        wave_mark_enabled=bool(s.get("wave_mark_enabled", True)),
        wave_mark_30m_bars=int(s.get("wave_mark_30m_bars", 48)),
        wave_mark_1h_bars=int(s.get("wave_mark_1h_bars", 24)),
        wave_mark_4h_bars=int(s.get("wave_mark_4h_bars", 6)),
        wave3_enabled=bool(s.get("wave3_enabled", True)),
        wave3_ma_4h=int(s.get("wave3_ma_4h", 480)),
        wave3_ma_1h=int(s.get("wave3_ma_1h", 20)),
        entry_mode=str(s.get("entry_mode", "wave")),
        entry_1h_bars=int(s.get("entry_1h_bars", 2)),
        entry_4h_bars=int(s.get("entry_4h_bars", 1)),
        entry_w3=bool(s.get("entry_w3", True)),
        entry_1h_fast=bool(s.get("entry_1h_fast", True)),
        entry_fast_touch_up=bool(s.get("entry_fast_touch_up", False)),
        entry_fast_touch_down=bool(s.get("entry_fast_touch_down", False)),
        entry_1h_slow_break=bool(s.get("entry_1h_slow_break", True)),
        entry_4h_fast=bool(s.get("entry_4h_fast", True)),
        entry_pullback=bool(s.get("entry_pullback", True)),
        entry_touch_align=tuple(s.get("entry_touch_align", (120, 240, 480))),
        entry_touch_above=int(s.get("entry_touch_above", 240)),
        entry_pullback_break=bool(s.get("entry_pullback_break", True)),
        entry_pullback_align=tuple(tuple(x) if isinstance(x, list) else x
                                   for x in s.get("entry_pullback_align",
                                                  ((240, 480, 960), (480, 960)))),
        entry_15m_bars=int(s.get("entry_15m_bars", 4)),
        entry_1h_slow=bool(s.get("entry_1h_slow", True)),
        entry_1h_slow_st=tuple(s.get("entry_1h_slow_st", (30, 6.0))),
        rearm_exempt=tuple(s.get("rearm_exempt", ("🧱1h장기선터치", "💔1h장기선이탈", "🎯눌림목타점2",
                                                  "🎯눌림목타점3", "🎯눌림목타점4", "📦2hFVG",
                                                  "🧲1h240선터치", "🎯월VWAP하단터치"))),
        entry_1h_ma240=bool(s.get("entry_1h_ma240", True)),
        entry_1h_ma_align=tuple(s.get("entry_1h_ma_align", (240, 480, 960))),
        entry_vwap_lower=bool(s.get("entry_vwap_lower", True)),
        entry_vwap_retest=bool(s.get("entry_vwap_retest", True)),
        entry_vwap_retest_days=float(s.get("entry_vwap_retest_days", 7)),
        entry_15m_slow_touch=bool(s.get("entry_15m_slow_touch", True)),
        entry_15m_slow_fvg=bool(s.get("entry_15m_slow_fvg", True)),
        fvg_tf=str(s.get("fvg_tf", "2h")),
        entry_vwap_upper=bool(s.get("entry_vwap_upper", True)),
        entry_vwap_anchor=str(s.get("entry_vwap_anchor", "M")),
        entry_vwap_mult=float(s.get("entry_vwap_mult", 1.0)),
        rearm_hours=int(s.get("rearm_hours", 24)),
        fire_enabled=bool(s.get("fire_enabled", True)),
        fire_low_bars=int(s.get("fire_low_bars", 18)),
        fire_from_low_max=float(s.get("fire_from_low_max", 0.10)),
        fire_ma_long=int(s.get("fire_ma_long", 480)),
        fire_ma_long_min=float(s.get("fire_ma_long_min", 0.40)),
        fire_ma_mid=int(s.get("fire_ma_mid", 120)),
        fire_ma_mid_max=float(s.get("fire_ma_mid_max", 0.20)),
        fire_trigger=bool(s.get("fire_trigger", True)),
        warn_enabled=bool(s.get("warn_enabled", True)),
    )
    if ticker is None:              # 호출 측이 미리 받아두지 않았을 때만 직접 조회
        ticker = _crypto_ticker(session, source, log)
    if ticker is None:
        log("[binance] 크립토 모멘텀 눌림목/이탈 건너뜀 — 24h 티커 없음")
        return [], [], []
    universe = set(symbols)
    top = leader_break.leaders(ticker, universe, params)
    if not top:
        log("[binance] 크립토 모멘텀 눌림목/이탈: 거래대금 하한을 넘는 종목 없음")
        return [], [], []
    recent = {}
    if state is not None:
        state.touch_leaders(sym for sym, _ in top)
        recent = state.recent_leaders(days=params.watch_days)
    watch = leader_break.watch_list(top, recent, universe, params, ticker)
    log("[binance] 크립토 모멘텀 눌림목/이탈 상위 — " + ", ".join(
        f"{sym}({t['change_pct'] * 100:+.0f}%)" for sym, t in top))
    carried = len(watch) - len(top)
    if carried:
        log(f"[binance] 크립토 모멘텀 눌림목/이탈 추적 유지 {carried}종 "
            f"(상위권 이탈 후 {params.watch_days}일 이내)")
    # 이월분이 빠지는 이유는 두 가지고 대응이 다르다 — 하한 미달은 종목
    # 문제(거래가 말라붙음), max_watch 초과는 설정 문제(창을 늘렸으면 상한도
    # 같이 올려야 한다). 뭉뚱그리면 어느 쪽인지 모르니 나눠 센다.
    watched = {w for w, _ in watch}
    stale = [sym for sym in recent if sym in universe and sym not in watched]
    thin = sum(1 for sym in stale
               if (ticker.get(sym) or {}).get("quote_volume", 0)
               < (params.watch_min_turnover_usd or params.min_turnover_usd))
    if stale:
        log(f"[binance] 크립토 모멘텀 눌림목/이탈 이월분 {len(stale)}종 제외 — "
            f"거래대금 하한 미달 {thin}종 · "
            f"max_watch={params.max_watch} 초과 {len(stale) - thin}종")

    trend_cache: dict[str, "pd.DataFrame | None"] = {}
    hour_cache: dict[str, "pd.DataFrame | None"] = {}
    wave3_cache: dict[str, "dict | None"] = {}
    wave3_fetched = 0           # 4h 1,000봉을 따로 받은 종목 수(로그용)

    def trend_frame(sym: str):
        """이 종목의 4h 프레임 — 🍃조용과 🔼단기전환이 쓴다.

        스캔이 이미 받아온 750봉이 있으면 그걸 쓰고, 없으면(인트라바에 4h
        대상 시그널이 없는 경우) 해당 종목만 따로 받아 캐시한다. 조회 실패는
        None — 어느 판정도 하지 않는다.

        폴백도 스캔 모드를 따라간다(`include_live=intrabar`) — 인트라바인데
        여기만 마감봉을 쓰면 🔼단기전환이 어느 경로로 왔느냐에 따라 최대
        4시간 늦게 붙는다.
        """
        if sym in trend_cache:
            return trend_cache[sym]
        df4 = (frames or {}).get(sym)
        if df4 is None or len(df4) < leader_break.TREND_LIMIT // 2:
            try:
                df4 = data_binance.klines(session, sym, source,
                                          leader_break.TREND_INTERVAL,
                                          limit=leader_break.TREND_LIMIT,
                                          include_live=intrabar)
            except Exception as e:              # noqa: BLE001
                log(f"[binance] {sym} 4h 수집 실패: {data_binance._safe(e)}")
                df4 = None
        trend_cache[sym] = df4
        return df4

    def hour_frame(sym: str):
        """이 종목의 1h 프레임 — 구조 판정(blocked·배열 표기)과 ↗️가 같이 쓴다.

        4h 프레임에서 못 만드는 데다 감시 대상 전 종목이 쓰므로 종목마다
        한 번만 받아 캐시한다. 조회 실패는 None.
        """
        if sym in hour_cache:
            return hour_cache[sym]
        try:
            df = data_binance.klines(session, sym, source,
                                     leader_break.ALIGN_INTERVAL,
                                     limit=leader_break.ALIGN_LIMIT,
                                     include_live=intrabar)
        except Exception as e:                  # noqa: BLE001
            log(f"[binance] {sym} 1h 수집 실패: {data_binance._safe(e)}")
            df = None
        hour_cache[sym] = df
        return df

    long_cache: dict[str, "pd.DataFrame | None"] = {}

    def long4h(sym: str):
        """4h 1,000봉 — MA960용(🔻하락 CHoCH). 스캔 4h(750봉)로는 안 서서 따로 받는다. 캐시."""
        nonlocal wave3_fetched
        if sym in long_cache:
            return long_cache[sym]
        try:
            df4l = data_binance.klines(session, sym, source,
                                       leader_break.TREND_INTERVAL,
                                       limit=leader_break.WAVE3_LIMIT,
                                       include_live=intrabar)
            wave3_fetched += 1
        except Exception as e:                  # noqa: BLE001
            log(f"[binance] {sym} 4h(3파) 수집 실패: {data_binance._safe(e)}")
            df4l = None
        long_cache[sym] = df4l
        return df4l

    def w3_frame(sym: str):
        """3파 판정용 4h — 스캔 4h(750봉)로 wave3_ma_4h(480)가 서면 그걸 쓰고, 아니면
        (예전 960 설정처럼) 1,000봉을 따로 받는다."""
        df4 = trend_frame(sym)
        if df4 is not None and len(df4) >= params.wave3_ma_4h + 2:
            return df4
        return long4h(sym)

    def wave3(sym: str) -> "dict | None":
        """3️⃣3파 눌림목 — 마감된 1h봉이 20선 아래인 종목만 4h 판정까지 간다.

        1h 조건을 먼저 보므로 4h를 보는 건 감시 종목 중 1h가 눌린 것뿐이다.
        조회 실패는 None(표시 안 함).
        """
        if sym in wave3_cache:
            return wave3_cache[sym]
        # **마감된 봉으로** 본다 — • 의 3파진입과 같은 기준이라야 🆕3파진입 줄에
        # 3️⃣ 표시가 안 붙는 어긋남이 없다(진행 중인 1h봉이 20선을 되찾은 경우).
        h1 = leader_break._closed(hour_frame(sym), 1, now)
        got = None
        if leader_break.below_1h_ma(h1, params) is not None:
            got = leader_break.third_wave(h1, leader_break._closed(w3_frame(sym), 4, now),
                                          params)
        wave3_cache[sym] = got
        return got

    def is_blocked(sym: str) -> bool:
        """1h 구조로 걸러낼 종목인지 — 정배열이 아니거나, 정배열인데 480선 아래.

        **조회 실패는 제외하지 않는다** — 네트워크 문제로 주도주가 통째로
        사라지면 안 되니, 판단 자체가 불가능한 경우만 통과로 둔다.
        """
        if not (params.require_aligned or params.exhausted_filter):
            return False
        df1 = hour_frame(sym)
        if df1 is None:
            return False
        # ②는 4h 장기 수퍼트렌드라 프레임이 하나 더 든다. 스캔이 받아둔
        # 것을 쓰므로 대개 추가 요청이 없다.
        df4 = trend_frame(sym) if params.exhausted_filter else None
        return leader_break.blocked(df1, params, df4)

    now = pd.Timestamp.now(tz="UTC")
    rank = {sym: i + 1 for i, (sym, _) in enumerate(top)}
    events, ongoing, spent = [], [], []
    # 🔻 하락 CHoCH 경고 — ⚡ 감시 종목의 5m 구조 붕괴(익절·청산 경고). 같은 루프에서 본다.
    cs = (cfg.get("signal") or {}).get("choch_warn") or {}
    cd = choch_warn.Params()
    cw = choch_warn.Params(enabled=bool(cs.get("enabled", False)),
                           interval=str(cs.get("interval", cd.interval)),
                           limit=int(cs.get("limit", cd.limit)),
                           pivot_bars=int(cs.get("pivot_bars", cd.pivot_bars)),
                           ma_long=int(cs.get("ma_long", cd.ma_long)),
                           grace_bars=int(cs.get("grace_bars", cd.grace_bars)),
                           rearm_hours=int(cs.get("rearm_hours", cd.rearm_hours)))
    cw_step = pd.Timedelta(minutes=choch_warn.bar_minutes(cw.interval))

    choch_cache: dict[str, "pd.DataFrame | None"] = {}

    def choch_frame(sym: str, df15):
        """CHoCH를 볼 봉 — 15m면 이미 받은 프레임, 아니면(5m) 이 종목만 따로 받는다. 캐시."""
        if cw.interval == "15m":
            return df15
        if sym not in choch_cache:
            try:
                choch_cache[sym] = data_binance.klines(session, sym, source, cw.interval,
                                                       limit=cw.limit, include_live=False)
            except Exception as e:              # noqa: BLE001
                log(f"[binance] {sym} {cw.interval} 수집 실패: {data_binance._safe(e)}")
                choch_cache[sym] = None
        return choch_cache[sym]

    # ⚡ 감시 종목은 15m을 1,000봉으로 — 🎯눌림목돌파타점이 MA960을 본다(전 종목은 짧게 받았다)
    if frames15:
        _deepen(session, source, frames15, [w for w, _ in watch],
                int((cfg.get("crypto") or {}).get("fetch_workers", 6)), log)
    choch_n, choch_rearmed, choch_below = 0, 0, 0
    muted = 0                   # require_resist로 걸러낸 신규·추적 줄 수
    rearmed = 0                 # rearm_hours 안에 이미 • 로 보낸 종목이라 ↳ 로 둔 수
    for sym, since in watch:
        if is_blocked(sym):
            spent.append(sym)
            continue
        # 급등봉이 전 종목 15m을 이미 받아 뒀으면 그대로 쓴다(같은 프레임이다).
        df = (frames15 or {}).get(sym)
        if df is None:
            try:
                df = data_binance.klines(session, sym, source, leader_break.INTERVAL,
                                         limit=leader_break.KLINE_LIMIT)
            except Exception as e:              # noqa: BLE001 — 종목별 실패는 건너뛴다
                log(f"[binance] {sym} 15m 수집 실패: {data_binance._safe(e)}")
                continue
        stat = ticker.get(sym) or {}
        # 📐 되돌림과 ↗️ 저항 테스트 — 구조 판정에서 이미 받아둔 1h 프레임을
        # 그대로 쓴다. 셋이 같은 프레임이라 종목당 1h 요청은 한 번뿐이다.
        fib = leader_break.retrace(hour_frame(sym), params)
        resist = leader_break.resist_test(hour_frame(sym), params)
        # 15m은 이탈 본판정용으로 방금 받은 프레임을 그대로 쓴다
        resist15 = leader_break.resist_test_15m(df, params)

        def annotate(detail: dict) -> dict:
            """순위·추적일·24h 지표를 신규/유지 양쪽에 같은 모양으로 붙인다."""
            detail["gain_24h"] = stat.get("change_pct")
            detail["turnover_24h"] = stat.get("quote_volume")
            if fib is not None:
                detail["fib"] = fib
            df4 = trend_frame(sym)
            # 🔼 단기전환·단기선터치 — 4h는 이미 받아 둔 프레임이라 추가 요청이 없다
            t = leader_break.turn_up(df4, params)
            if t:
                detail["turn_up"] = t
            # 🧱🔁🔓💥 단기·장기선 터치·돌파 — 1h·4h 둘 다. 1h는 구조 판정,
            # 4h는 스캔이 받아 둔 프레임이라 추가 요청이 없다.
            # 30m(10-10~)는 받아 둔 15m를 묶어 만든다 — 추가 요청이 없다
            for tf, frame, bars in (("30m", leader_break.to_30m(df) if params.wave_mark_30m_bars > 0
                                     else None, params.wave_mark_30m_bars),
                                    ("1h", hour_frame(sym), params.wave_mark_1h_bars),
                                    ("4h", df4, params.wave_mark_4h_bars)):
                if bars <= 0 or frame is None:
                    continue
                w = leader_break.wave_mark(frame, params, bars)
                if w:
                    detail[f"wave_mark_{tf}"] = w
            if resist:
                detail["resist_1h"] = resist
            if resist15:
                detail["resist_15m"] = resist15
            # 🔥 재떡상 조짐 — 마감된 4h봉 기준(분석과 같은 기준). ⚡ 칸 맨 위에 모인다.
            f = leader_break.fire_mark(leader_break._closed(df4, 4, now), params)
            if f:
                detail["fire"] = True
            # ⚠️ 급락 주의 — 지금 상위권이거나 4h 장기선(💥돌파·🧱터치)에 와 있다.
            # 실제 ⚡ 알림에서 이 줄들은 7일 안에 −15%를 먼저 맞은 비율이 60~68%(상위권)·
            # 39~54%(4h 장기선)로 나머지(19~37%)보다 확실히 높았다.
            if params.warn_enabled and (sym in rank or detail.get("wave_mark_4h")
                                        in (leader_break.WAVE_SLOW_BREAK,
                                            leader_break.WAVE_SLOW_TOUCH)):
                detail["warn"] = True
            # 3️⃣ 3파 눌림목 — 4h 480선 위 · 1h 20선 아래.
            w3 = wave3(sym)
            if w3:
                detail["wave3"] = w3
            # 🪜회복구간 — 4h 240선<480선인데 캔들이 그 사이. 표시만 한다.
            if leader_break.recovery_band(df4, params):
                detail["band"] = True
            # 거르지는 않고 '조용한 종목'만 표시 — 판단 불가면 키를 안 만든다
            q = leader_break.quiet(stat, df4, params)
            if q is not None:
                detail["quiet"] = q
            # 정배열(추세 안의 눌림)과 역배열(하락 중 반등)이 한 칸에 섞이므로
            # 어느 쪽인지 줄에 적는다 — notify가 align 키를 그대로 렌더한다.
            # **판정과 같은 1h 프레임을 쓴다** — 4h로 적으면 게이트를 통과한
            # 줄에 '역배열'이 찍히는 식으로 표기와 조건이 어긋난다.
            df1 = hour_frame(sym)
            if df1 is not None and len(df1):
                al = indicators.alignment(df1, tuple(params.exhausted_mas))
                if al:
                    detail["align"] = al
            if sym in rank:
                detail["rank"] = rank[sym]      # 지금도 상위권
            if since is not None:               # 상위권 밖 — 며칠째 감시 창에 있는지
                detail["watch_days"] = max(0, (now - pd.Timestamp(since)).days)
                # 지금 순위는 없지만 **감시 창에서 몇 위까지 갔었는지**는 안다.
                # 그게 없으면 '추적 2일차'만 보고 이 종목이 1위였는지 10위였는지
                # 알 수가 없어서, 같은 추적 줄이 다 똑같아 보인다.
                best = state.best_rank(sym) if state is not None else None
                if best:
                    detail["best_rank"] = best
            return detail

        # 🔻 하락 CHoCH — 마감 5m봉 구조 붕괴 + 4h 종가가 MA960 위(3파 전제). 24h에 한 번.
        # 24h 안에 이미 알린 종목은 5m를 받지도 않는다.
        if (cw.enabled and state is not None and cw.rearm_hours > 0
                and state.alerted_within(sym, choch_warn.NAME, cw.rearm_hours)):
            choch_rearmed += 1
            ces = []
        else:
            ces = choch_warn.detect(choch_frame(sym, df), sym, now, cw) if cw.enabled else []
        for ce in ces:
            gap = choch_warn.above_long_ma(long4h(sym), ce.bar_time + cw_step, cw)
            if gap is None:
                choch_below += 1
                break
            ce.detail.update({"ma_long_gap": gap, "ma_long": cw.ma_long,
                              "gain_24h": stat.get("change_pct"),
                              "turnover_24h": stat.get("quote_volume")})
            if sym in rank:
                ce.detail["rank"] = rank[sym]
            if since is not None:
                ce.detail["watch_days"] = max(0, (now - pd.Timestamp(since)).days)
                best = state.best_rank(sym) if state is not None else None
                if best:
                    ce.detail["best_rank"] = best
            events.append(ce)
            choch_n += 1
        if params.entry_mode == "15m":
            cands = leader_break.detect(df, sym, params)
        else:
            # • 신규 = 마감된 봉에서 새로 생긴 3파 진입 · 1h/4h 단기선 터치·돌파
            lng = w3_frame(sym) if leader_break.w3_candidate(hour_frame(sym), params, now) else None
            trig = leader_break.entry_triggers(hour_frame(sym), trend_frame(sym), lng,
                                               params, now, df)
            ev = leader_break.entry_event(sym, trig, df, params)
            cands = [ev] if ev is not None else []
        if (cands and state is not None and params.rearm_hours > 0
                and state.alerted_within(sym, leader_break.NAME, params.rearm_hours)):
            # 하루 안에 이미 알린 종목 — 아래 ↳ 추적 줄로만 남는다. 단 rearm_exempt 사건
            # (1h 장기선 터치·이탈, 10-13)은 하루 안이라도 또 낸다.
            keep = ([x for x in trig if x[0] in params.rearm_exempt]
                    if params.entry_mode != "15m" else [])
            ev = leader_break.entry_event(sym, keep, df, params) if keep else None
            cands = [ev] if ev is not None else []
            if not cands:
                rearmed += 1
        for ev in cands:
            annotate(ev.detail)
            if params.require_resist and not _has_resist(ev.detail):
                muted += 1
                continue        # 상태에 안 남긴다 — 다음 스캔에서 ↗️가 붙으면 나간다
            events.append(ev)
        # 유지 중 — 감시 창 안에서 **아직 ma선 아래인** 종목만 (track_break_only).
        # bar_time은 마지막 상위권 등재 시각이라 최신 등재 순으로 정렬된다.
        snap = leader_break.tracking(df, params)
        if snap is not None:
            detail = annotate(snap)
            if params.require_resist and not _has_resist(detail):
                muted += 1
            else:
                ongoing.append(SignalEvent(
                    symbol=sym, signal=leader_break.NAME,
                    bar_time=pd.Timestamp(since) if since is not None else now,
                    price=snap["last_price"], detail=detail))
    if cw.enabled and (choch_n or choch_rearmed or choch_below):
        log(f"[binance] 하락 CHoCH {choch_n}건 ({cw.interval} 피벗 {cw.pivot_bars} · 4h {cw.ma_long}선 위) · "
            f"{cw.rearm_hours}h 안 재알림 제외 {choch_rearmed} · {cw.ma_long}선 아래 제외 {choch_below}")
    if rearmed:
        log(f"[binance] 크립토 모멘텀 {params.rearm_hours}h 안에 이미 알린 {rearmed}종은 "
            f"↳ 로만 둠")
    if wave3_cache:
        n3 = sum(1 for v in wave3_cache.values() if v)
        log(f"[binance] 3파 눌림목 {n3}종 (감시 {len(wave3_cache)}종 중 1h {params.wave3_ma_1h}선 아래 · "
            f"4h {params.wave3_ma_4h}선 위)")
    if muted:
        log(f"[binance] 크립토 모멘텀 눌림목/이탈 ↗️ 없어 제외 {muted}줄 "
            f"(require_resist — 1h·15m 단기선을 건드린 줄만 남긴다)")
    if spent:
        why = []
        if params.require_aligned:
            ok = ["정배열"]
            if params.allow_mixed:
                ok.append("혼조")
            if params.allow_bearish:
                ok.append("역배열")
            why.append(f"1h {'·'.join(ok)} 아님")
        if params.exhausted_filter:
            why.append("정배열이나 4h 장기 수퍼트렌드 하락")
        log(f"[binance] 크립토 모멘텀 눌림목/이탈 제외 {len(spent)}/{len(watch)}종 "
            f"({' 또는 '.join(why)}): {', '.join(spent)}")
    # 알림 맨 위에 실을 순위표 — 조건(60선 이탈·제외 필터)과 무관하게 상위 그대로
    board = [{"symbol": sym, "rank": i + 1, "gain_24h": t["change_pct"],
              "price": t.get("last"), "turnover_24h": t.get("quote_volume")}
             for i, (sym, t) in enumerate(top[:max(0, params.board_top)])]
    return events, ongoing, board


SHORT15 = 200               # 전 종목 15m — 급등봉·하따봉·세력 이탈(직전 24h + 소급)에 넉넉하다
DEEP15 = 1000               # MA960·장기 수트를 보는 종목(급등봉 추적 · ⚡ 감시)


def _deepen(session, source: str, frames15: dict, symbols, workers: int, log=print) -> int:
    """frames15 중 DEEP15봉보다 짧게 받은 종목을 DEEP15봉으로 다시 받아 바꿔 넣는다. 받은 수."""
    # 진행 중 봉을 빼고 받으므로 SHORT15개를 요청하면 SHORT15−1개가 온다(10-14 버그: >= SHORT15로 봐서
    # 한 종목도 다시 안 받았다). 그보다 짧은 건 상장이 짧아 이미 전부인 종목이다.
    need = sorted(sym for sym in symbols if sym in frames15
                  and SHORT15 - 2 <= len(frames15[sym]) < DEEP15 - 2)
    if not need:
        return 0
    got = _fetch_15m(session, source, need, DEEP15, workers, log)
    frames15.update(got)
    log(f"[binance] 15m {DEEP15}봉 다시 받음 {len(got)}종 (급등봉 추적·⚡ 감시)")
    return len(got)


def _fetch_15m(session, source: str, symbols: list, limit: int,
               workers: int, log=print) -> dict:
    """전 종목 15m 캔들 병렬 수집 — 급등봉이 유니버스 전체를 봐야 해서 필요하다.

    ⚡는 감시 대상(상위 N + 이월분)만 보므로 종목마다 하나씩 받아도 됐지만,
    급등봉은 **아무 종목에서나 터진다.** 대신 받아 둔 프레임을 ⚡에 넘겨
    겹치는 종목은 다시 받지 않는다.

    개별 실패는 건너뛴다 — 한 종목 때문에 칸 전체를 비울 이유가 없다.
    """
    out, tls = {}, threading.local()

    def grab(sym):
        if getattr(tls, "s", None) is None:
            tls.s = requests.Session()
        try:
            return sym, data_binance.klines(tls.s, sym, source,
                                            spike_bar.INTERVAL, limit=limit)
        except Exception:                       # noqa: BLE001
            return sym, None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for sym, df in ex.map(grab, symbols):
            if df is not None and len(df):
                out[sym] = df
    if len(out) < len(symbols):
        log(f"[binance] 15m 수집 {len(out)}/{len(symbols)}종 "
            f"({len(symbols) - len(out)}종 실패 — 건너뜀)")
    return out


TRACK10_SIGNALS = ("spike_bar", "vwap_onset", "wave_setup")


def _scan_daily_dip(cfg: dict, source: str, state, spike_events: list, ticker: dict | None,
                    workers: int = 6, log=print) -> list:
    """📅 일봉 눌림(10-19~) — ⚡·🚀에 들었던 종목을 풀에 쌓아 두고(50일) 오늘 일봉 눌림을 본다.

    풀에 넣는 것: ⚡ 감시 종목(상태의 leaders — 상위권 등재 시각) · 🚀 급등봉(이번 스캔 + 10일 추적분).
    일봉은 풀 종목만 받는다(진행 중 오늘 봉 포함 · 캔들 캐시로 새 봉만).
    """
    s = (cfg.get("signal") or {}).get("daily_dip") or {}
    if not s.get("enabled", False) or state is None:
        return []
    d = daily_dip.Params()
    params = daily_dip.Params(
        enabled=True, pool_days=int(s.get("pool_days", d.pool_days)),
        bb_period=int(s.get("bb_period", d.bb_period)), bb_mult=float(s.get("bb_mult", d.bb_mult)),
        st_period=int(s.get("st_period", d.st_period)), st_mult=float(s.get("st_mult", d.st_mult)))
    seeded = state.seed_pool(params.pool_days)     # 처음 한 번 — 보낸 알림 기록으로 채운다
    if seeded:
        log(f"[binance] 📅 일봉 눌림 풀을 알림 기록으로 채움 — {seeded}종")
    for sym, t in state.recent_leaders(days=10).items():
        state.pool_add(sym, "⚡", t)
    for it in state.tracked(("spike_bar",), 10):
        state.pool_add(it["symbol"], "🚀", it["t"])
    for e in spike_events:
        if e.signal == "spike_bar" and not e.detail.get("stage"):
            state.pool_add(e.symbol, "🚀", e.bar_time.to_pydatetime())
    pool = state.pool(params.pool_days)
    if not pool:
        return []
    now = pd.Timestamp.now(tz="UTC")
    tls = threading.local()

    def grab(sym):
        if getattr(tls, "s", None) is None:
            tls.s = requests.Session()
        try:
            return sym, data_binance.klines(tls.s, sym, source, "1d", limit=params.kline_limit,
                                            include_live=True)
        except Exception:                       # noqa: BLE001 — 종목별 실패는 건너뛴다
            return sym, None

    out = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for sym, df in ex.map(grab, sorted(pool)):
            for ev in daily_dip.detect(df, sym, params):
                v = pool[sym]
                ev.detail["pool_kind"] = v.get("kind", "")
                ev.detail["pool_days"] = max(0, (now - pd.Timestamp(v.get("first", v["t"]))).days)
                stat = (ticker or {}).get(sym) or {}
                if stat.get("change_pct") is not None:
                    ev.detail["gain_24h"] = stat["change_pct"]
                if stat.get("quote_volume") is not None:
                    ev.detail["turnover_24h"] = stat["quote_volume"]
                out.append(ev)
    by = collections.Counter(e.detail["stage"] for e in out)
    log(f"[binance] 📅 일봉 눌림 {len(out)}건 (풀 {len(pool)}종 · {params.pool_days}일) — "
        + " · ".join(f"{k} {by.get(k, 0)}" for k in
                     (daily_dip.BB_LOWER, daily_dip.ST_TOUCH, daily_dip.ST_BREAK)))
    return out


def _spike_extra_params(cfg: dict):
    """급등봉 추적에서 ⚡ 사건을 볼 때 쓸 leader_break.Params — 그 사건들만 켠다(10-17)."""
    s = (cfg.get("signal") or {}).get("leader_break") or {}
    sp = (cfg.get("signal") or {}).get("spike_bar") or {}
    names = tuple(sp.get("extra_triggers", ()))
    d = leader_break.Params()
    p = leader_break.Params(
        entry_w3=False, entry_1h_fast=False, entry_4h_fast=False, fire_trigger=False,
        entry_pullback=False, entry_pullback_break=False,
        entry_vwap_upper="🎯눌림목타점2" in names,
        entry_vwap_lower="🎯월VWAP하단터치" in names,
        entry_vwap_retest="🎯눌림목타점4" in names,
        entry_vwap_retest_days=float(s.get("entry_vwap_retest_days", 7)),
        entry_15m_slow_touch="🎯눌림목타점3" in names,
        entry_1h_slow=bool({"🧱1h장기선터치", "💔1h장기선이탈"} & set(names)),
        entry_15m_slow_fvg=bool(s.get("entry_15m_slow_fvg", True)),
        fvg_tf=str(s.get("fvg_tf", "2h")),
        entry_pullback_st=tuple(s.get("entry_pullback_st", d.entry_pullback_st)),
        entry_1h_slow_st=tuple(s.get("entry_1h_slow_st", d.entry_1h_slow_st)),
        entry_vwap_anchor=str(s.get("entry_vwap_anchor", "M")),
        entry_vwap_mult=float(s.get("entry_vwap_mult", 1.0)),
        entry_15m_bars=int(sp.get("grace_bars", 4)),
        entry_1h_bars=int(s.get("entry_1h_bars", 2)))
    return p, names


def _track10(cfg: dict, state, events: list, ongoing: list, frames15: dict | None,
             ticker: dict | None, log=print, source: str | None = None,
             frames4h: dict | None = None) -> tuple[list, list]:
    """급등봉·상승초입·파동 10일 추적(10-06~, signal.track10).

    ① 이번 스캔에서 잡힌 이 시그널들의 이벤트를 상태(tracks)에 적는다 — 보냈든 30m만
       보기로 뺐든 **잡힌 순간**이다. 종목·시그널당 가장 최근 발생 하나만 남는다.
    ② 이 시그널들의 추적(↳) 줄을 저장분으로 다시 만든다 — 발생 뒤 days일 동안, 현재가와
       발생가 대비 %를 붙여서(조건이 풀려도 남는다). 받아 둔 15m 프레임 범위와 무관하다.
    ③ 🚀 저장된 급등봉마다 15m 장기선 터치(spike_bar.long_touch)를 본다 — • 로 나간다.
    상태가 없거나 꺼져 있으면 그대로 돌려준다.
    """
    s = (cfg.get("signal") or {}).get("track10") or {}
    if not s.get("enabled", False) or state is None:
        return events, ongoing
    sigs = tuple(s.get("signals", TRACK10_SIGNALS))
    # 꺼진 시그널은 추적 줄도 안 만든다(10-13: 상승초입을 껐는데 ↳가 계속 나갔다)
    scfg = cfg.get("signal") or {}
    sigs = tuple(x for x in sigs if (scfg.get(x) or {}).get("enabled", True))
    days = float(s.get("days", 10))
    # 시그널별 추적 기간(10-11: 상승초입은 하루) — 없으면 days
    days_by = {k: float(v) for k, v in (s.get("days_by") or {}).items()}
    now = pd.Timestamp.now(tz="UTC")
    for e in events:
        if e.signal in sigs and e.detail.get("stage") not in spike_bar.EVENT_STAGES:
            state.track(e)
    fresh = {(e.symbol, e.signal) for e in events}
    holds = [e for e in ongoing if e.signal not in sigs]
    sp = _spike_params(cfg)
    xp, xnames = _spike_extra_params(cfg)
    xsess = requests.Session() if (xnames and source) else None
    touches = []
    for it in state.tracked(sigs, max([days, *days_by.values()]), now=now.to_pydatetime()):
        sym, sig = it["symbol"], it["signal"]
        if now - pd.Timestamp(it["t"]) > pd.Timedelta(days=days_by.get(sig, days)):
            continue
        df = (frames15 or {}).get(sym)
        if df is None or not len(df) or not it.get("price"):
            continue
        t = pd.Timestamp(it["t"])
        d = dict(it["detail"])
        for k in ("intrabar", "fire2"):
            d.pop(k, None)              # 그때 상태가 아니라 지금 다시 잰다
        last = float(df["Close"].iloc[-1])
        stat = (ticker or {}).get(sym) or {}
        d.update({"last_price": last, "since": last / float(it["price"]) - 1,
                  "tracked": True, "track_days": max(0, (now - t).days)})
        if stat.get("change_pct") is not None:
            d["gain_24h"] = stat["change_pct"]
        if stat.get("quote_volume") is not None:
            d["turnover_24h"] = stat["quote_volume"]
        ev = SignalEvent(symbol=sym, signal=sig, bar_time=t, price=float(it["price"]), detail=d)
        if sig == "spike_bar":
            extra = []
            if xsess is not None:
                # ⚡와 같은 사건(10-17) — 1h·4h는 이 종목만 받는다(캐시가 있으면 새 봉만)
                try:
                    # 1h 1,000봉 — 🎯눌림목타점4가 이번 달 월 VWAP을 1h에서 잰다(달 첫날까지 닿아야 한다)
                    df1h = data_binance.klines(xsess, sym, source, "1h", limit=leader_break.ALIGN_LIMIT)
                    df4h = (frames4h or {}).get(sym)
                    if df4h is None or len(df4h) < 200:
                        df4h = data_binance.klines(xsess, sym, source, "4h", limit=600)
                    extra = spike_bar.extra_events(df, df1h, df4h, sym, ev, xp, xnames, now)
                except Exception as e:          # noqa: BLE001 — 종목별 실패는 건너뛴다
                    log(f"[track] {sym} 1h·4h 수집 실패: {data_binance._safe(e)}")
            for tev in (spike_bar.long_touch(df, sym, sp, spike=ev),
                        spike_bar.pullback_touch(df, sym, sp, spike=ev),
                        spike_bar.pullback_break(df, sym, sp, spike=ev), *extra):
                if tev is not None:
                    for k in ("gain_24h", "turnover_24h"):
                        if k in d:
                            tev.detail[k] = d[k]
                    # 거래대금 하한(11-25~ 급등봉 $5M과 따로 track_min_turnover_usd $20M) — 지금 24h 거래대금이 모자라면 안 낸다
                    tfloor = (sp.track_min_turnover_usd if sp.track_min_turnover_usd is not None
                              else sp.min_turnover_usd)
                    if d.get("turnover_24h") is not None and d["turnover_24h"] < tfloor:
                        continue
                    touches.append(tev)
        if (sym, sig) not in fresh:
            holds.append(ev)
    n_by = collections.Counter(e.signal for e in holds if e.signal in sigs)
    log(f"[track] {days:g}일 추적 — " + " · ".join(f"{k} {n_by.get(k, 0)}" for k in sigs)
        + f" · 🧱15m 장기선 터치 {sum(e.detail.get('stage') == spike_bar.TOUCH for e in touches)}건"
        + f" · 🎯15m 눌림목타점 {sum(e.detail.get('stage') == spike_bar.PULLBACK for e in touches)}건"
        + f" · 🎯15m 눌림목돌파타점 "
          f"{sum(e.detail.get('stage') == spike_bar.PULLBACK_BREAK for e in touches)}건"
        + "".join(f" · {nm} {sum(e.detail.get('stage') == st for e in touches)}건"
                  for nm, st in spike_bar.EXTRA_STAGES.items() if nm in xnames))
    if xsess is not None:
        xsess.close()
    return events + touches, holds


def _mark_fire2(cfg: dict, source: str, items: list, frames15: dict | None,
                workers: int = 6, log=print) -> None:
    """🔥 줄(파동·상승초입·⚡) 중 선물 수급 조건까지 맞는 줄에 detail["fire2"]를 단다.

    🔥 줄의 종목만 따로 받는다 — 파동·상승초입은 인덱스 15m 100봉(퍼프 15m은 받아 둔
    프레임), ⚡는 OI 5m 60개. 선물 소스가 아니면 아무것도 안 한다(값이 없다).
    """
    s = (cfg.get("signal") or {}).get("fire2") or {}
    if not s.get("enabled", False) or source != "fapi":
        return
    d = fire2.Params()
    params = fire2.Params(
        enabled=True,
        onset_gap_mean24_max=float(s.get("onset_gap_mean24_max", d.onset_gap_mean24_max)),
        leader_oi4_max=float(s.get("leader_oi4_max", d.leader_oi4_max)),
        wave_gap_now_max=float(s.get("wave_gap_now_max", d.wave_gap_now_max)))
    hot = [e for e in items if e.detail.get("fire")
           and e.signal in ("vwap_onset", "wave_setup", "leader_break")]
    if not hot:
        return
    need_gap = sorted({e.symbol for e in hot if e.signal != "leader_break"})
    need_oi = sorted({e.symbol for e in hot if e.signal == "leader_break"})
    now = pd.Timestamp.now(tz="UTC")
    tls = threading.local()

    def grab(job):
        kind, sym = job
        if getattr(tls, "s", None) is None:
            tls.s = requests.Session()
        try:
            if kind == "oi":
                return job, fire2.oi_change(data_binance.open_interest_hist(
                    tls.s, sym, source, fire2.OI_PERIOD, limit=60), now)
            px = (frames15 or {}).get(sym)
            if px is None or len(px) < fire2.DAY_BARS:
                px = data_binance.klines(tls.s, sym, source, fire2.GAP_INTERVAL,
                                         limit=fire2.DAY_BARS + 4)
            idx = data_binance.index_klines(tls.s, sym, source, fire2.GAP_INTERVAL,
                                            limit=fire2.DAY_BARS + 4)
            return job, fire2.gap_stats(px, idx, now)
        except Exception:                       # noqa: BLE001 — 표시 하나 때문에 스캔이 죽으면 안 된다
            return job, None

    jobs = [("gap", sym) for sym in need_gap] + [("oi", sym) for sym in need_oi]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        got = dict(ex.map(grab, jobs))
    n = 0
    for e in hot:
        gaps = got.get(("gap", e.symbol))
        oi4 = got.get(("oi", e.symbol))
        if gaps:
            e.detail.update({k: v for k, v in gaps.items()})
        if oi4 is not None:
            e.detail["oi_4h"] = oi4
        if fire2.mark(e.signal, gaps, oi4, params):
            e.detail["fire2"] = True
            n += 1
    log(f"[binance] 🔥🔥 {n}/{len(hot)}줄 (상승초입 24h 평균 현선갭 ≤ "
        f"{params.onset_gap_mean24_max:+.1%} · ⚡ OI 4h ≤ {params.leader_oi4_max:+.1%} · "
        f"파동 지금 현선갭 ≤ {params.wave_gap_now_max:+.1%})")


def _scan_wave3(cfg: dict, source: str, symbols: list, ticker: dict | None,
                workers: int, log=print) -> list:
    """3️⃣ 3파 초입(1h) — 전 종목 1h를 받아(캐시로 이어 받기) 신호 봉을 찾는다."""
    s = (cfg.get("signal") or {}).get("wave3_onset") or {}
    if not s.get("enabled", False) or not symbols:
        return []
    d = wave3_onset.Params()
    params = wave3_onset.Params(
        ma=tuple(s.get("ma", d.ma)), window=int(s.get("window", d.window)),
        pre_low_bars=int(s.get("pre_low_bars", d.pre_low_bars)),
        vwap_anchor=str(s.get("vwap_anchor", d.vwap_anchor)),
        vwap_away=float(s.get("vwap_away", d.vwap_away)),
        vwap_near=float(s.get("vwap_near", d.vwap_near)),
        vol_mult=float(s.get("vol_mult", d.vol_mult)), vol_ma=int(s.get("vol_ma", d.vol_ma)),
        grace_bars=int(s.get("grace_bars", d.grace_bars)),
        min_turnover_usd=float(s.get("min_turnover_usd", d.min_turnover_usd)),
        confirm_enabled=bool(s.get("confirm_enabled", d.confirm_enabled)),
        confirm_lookback=int(s.get("confirm_lookback", d.confirm_lookback)))
    tls = threading.local()

    def grab(sym):
        if getattr(tls, "s", None) is None:
            tls.s = requests.Session()
        try:
            return sym, data_binance.klines(tls.s, sym, source, wave3_onset.INTERVAL,
                                            limit=wave3_onset.KLINE_LIMIT)
        except Exception:                       # noqa: BLE001
            return sym, None

    out, thin, got = [], 0, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for sym, df in ex.map(grab, symbols):
            if df is None or not len(df):
                continue
            got += 1
            for ev in wave3_onset.detect(df, sym, params) + wave3_onset.confirmations(df, sym, params):
                stat = (ticker or {}).get(sym) or {}
                turn = stat.get("quote_volume")
                if turn is not None and turn < params.min_turnover_usd:
                    thin += 1
                    continue
                if turn is not None:
                    ev.detail["turnover_24h"] = turn
                if stat.get("change_pct") is not None:
                    ev.detail["gain_24h"] = stat["change_pct"]
                out.append(ev)
    nconf = sum(e.signal == wave3_onset.CONFIRM_NAME for e in out)
    log(f"[binance] 3️⃣ 3파초입 {len(out) - nconf}건 · 3파확정 {nconf}건 (1h {got}종"
        + (f" · 거래대금 하한 미달 {thin}건 제외" if thin else "") + ")")
    return out


def _scan_whale_exit(cfg: dict, source: str, frames15: dict, ticker: dict | None,
                     state=None, workers: int = 6, log=print) -> list:
    """🚨 세력 이탈 — 전 종목 현선갭(퍼프 15m ÷ 인덱스 15m). 선물 소스에서만.

    퍼프 15m은 급등봉·상승초입이 받아 둔 프레임을 그대로 쓰고, 인덱스 15m만 종목마다
    gap_bars+2봉씩 더 받는다(가중치 1). 24h 안에 이미 알린 종목은 받지도 않는다.
    """
    s = (cfg.get("signal") or {}).get("whale_exit") or {}
    if not s.get("enabled", False) or source != "fapi" or not frames15:
        return []
    d = whale_exit.Params()
    params = whale_exit.Params(
        enabled=True,
        gap_min=float(s.get("gap_min", d.gap_min)),
        gap_pump_min=float(s.get("gap_pump_min", d.gap_pump_min)),
        pump_min=float(s.get("pump_min", d.pump_min)),
        gap_bars=int(s.get("gap_bars", d.gap_bars)),
        rearm_hours=int(s.get("rearm_hours", d.rearm_hours)))
    syms = [sym for sym in frames15
            if not (state is not None and params.rearm_hours > 0
                    and state.alerted_within(sym, whale_exit.NAME, params.rearm_hours))]
    now = pd.Timestamp.now(tz="UTC")
    tls = threading.local()

    def grab(sym):
        if getattr(tls, "s", None) is None:
            tls.s = requests.Session()
        try:
            return sym, data_binance.index_klines(tls.s, sym, source, whale_exit.INTERVAL,
                                                  limit=params.gap_bars + 2)
        except Exception:                       # noqa: BLE001 — 종목별 실패는 건너뛴다
            return sym, None

    events, failed = [], 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for sym, idx in ex.map(grab, syms):
            if idx is None:
                failed += 1
                continue
            ev = whale_exit.detect(frames15[sym], idx, sym, now, params)
            if ev is None:
                continue
            stat = (ticker or {}).get(sym) or {}
            if stat.get("change_pct") is not None:
                ev.detail["gain_24h"] = stat["change_pct"]
            if stat.get("quote_volume") is not None:
                ev.detail["turnover_24h"] = stat["quote_volume"]
            events.append(ev)
    log(f"[binance] 세력 이탈 {len(events)}건 — 현선갭 ≥{params.gap_min:.0%} 또는 "
        f"(≥{params.gap_pump_min:.0%} + 24h {params.pump_min:+.0%}) · {len(syms)}종 확인"
        + (f" · 24h 안 재알림 제외 {len(frames15) - len(syms)}종" if len(syms) < len(frames15) else "")
        + (f" · 인덱스 수집 실패 {failed}종" if failed else ""))
    return events


def _scan_spike(cfg: dict, frames15: dict, ticker: dict | None,
                log=print) -> tuple[list, list]:
    """🚀급등봉 — 15m 장대양봉 하나를 잡는다. 추적 없이 그 봉만 알린다.

    거래대금 하한은 여기서 건다(캔들엔 그 값이 없다). 티커를 못 받았으면
    하한을 못 걸지만 **그렇다고 칸을 비우지는 않는다** — 조건 ①②③이 이미
    까다로워서, 유동성 필터가 빠져도 잡음이 쏟아지지는 않는다.
    """
    s = (cfg.get("signal") or {}).get("spike_bar") or {}
    big_cfg = (cfg.get("signal") or {}).get("big_bar") or {}
    if not s.get("enabled", False) and not big_cfg.get("enabled", False):
        return [], []
    params = _spike_params(cfg)
    track10 = bool(((cfg.get("signal") or {}).get("track10") or {}).get("enabled", False))
    events, ongoing, thin = [], [], 0

    big_floor = float(big_cfg.get("min_turnover_usd", params.min_turnover_usd))

    def stamp(ev) -> bool:
        """티커 값을 붙이고 거래대금 하한을 건다. 통과하면 True."""
        stat = (ticker or {}).get(ev.symbol) or {}
        turn = stat.get("quote_volume")
        floor = big_floor if ev.signal == spike_bar.BIG_NAME else params.min_turnover_usd
        if turn is not None and turn < floor:
            return False
        if turn is not None:
            ev.detail["turnover_24h"] = turn
        g = stat.get("change_pct")
        if g is not None:
            ev.detail["gain_24h"] = g
        return True

    touches = 0
    bs = (cfg.get("signal") or {}).get("big_bar") or {}
    big_on, big_rise = bool(bs.get("enabled", False)), float(bs.get("min_rise", 0.25))
    bigs = 0
    for sym, df in frames15.items():
        if big_on:
            for ev in spike_bar.big_bars(df, sym, big_rise, params.grace_bars):
                if stamp(ev):
                    events.append(ev)
                    bigs += 1
        if not s.get("enabled", False):
            continue
        for ev in spike_bar.detect(df, sym, params):
            if stamp(ev):
                events.append(ev)
            else:
                thin += 1
        if track10:
            continue            # 추적 줄·🧱 장기선 터치는 10일 추적(_track10)이 저장분으로 만든다
        # 🧱 급등 뒤 15m 장기선 터치 — 상승 장기 수트로 내려와 닿고 종가는 지킴(• 로 알린다)
        tev = spike_bar.long_touch(df, sym, params)
        if tev is not None and stamp(tev):
            events.append(tev)
            touches += 1
        # 발화 뒤 추적 기간은 추적 줄로 남긴다 — 터진 종목이 값을 지키는지가
        # 급등봉 자체만큼 중요하다.
        old_ev = spike_bar.recent(df, sym, params)
        if old_ev is not None and stamp(old_ev):
            ongoing.append(old_ev)
    if big_on:
        log(f"[binance] 🧨 하따봉 {bigs}건 (15m 고가가 시가 +{big_rise:.0%} 이상)")
    if events or ongoing or thin:
        log(f"[binance] 급등봉 {len(events) - touches - bigs}건 · 15m 장기선 터치 {touches}건 · 추적 {len(ongoing)}건"
            + (f" · 거래대금 하한 미달 {thin}건 제외" if thin else "")
            + f" (몸통 {params.body:.0%} · 거래량 {params.vol_mult:.0f}배 · "
              f"종가위치 {params.close_pos} · 추적 {params.track_bars}봉)")
    return events, ongoing


def _spike_params(cfg: dict) -> "spike_bar.Params":
    s = (cfg.get("signal") or {}).get("spike_bar") or {}
    return spike_bar.Params(
        body=float(s.get("body", 0.08)),
        vol_mult=float(s.get("vol_mult", 10.0)),
        vol_ma=int(s.get("vol_ma", 96)),
        close_pos=float(s.get("close_pos", 0.7)),
        min_turnover_usd=float(s.get("min_turnover_usd", 1_000_000)),
        track_min_turnover_usd=(None if s.get("track_min_turnover_usd") is None
                                else float(s["track_min_turnover_usd"])),
        grace_bars=int(s.get("grace_bars", 4)),
        track_bars=int(s.get("track_bars", 288)),
        touch_enabled=bool(s.get("touch_enabled", True)),
        touch_period=int(s.get("touch_period", 30)),
        touch_mult=float(s.get("touch_mult", 6.0)),
        pullback_break_enabled=bool(s.get("pullback_break_enabled", True)),
        pullback_break_align=tuple(tuple(x) if isinstance(x, list) else x
                                   for x in s.get("pullback_break_align",
                                                  ((240, 480, 960), (480, 960)))),
        pullback_enabled=bool(s.get("pullback_enabled", True)),
        pullback_align=tuple(s.get("pullback_align", (120, 240, 480))),
        pullback_above=int(s.get("pullback_above", 240)),
    )


def _scan_box_breakout(cfg: dict, frames15: dict, frames4h: dict | None, ticker: dict | None, log=print) -> list:
    """📦 15분 박스권 돌파(12-11) — 24h+ 좁은 박스(10% 폭) 위로 거래량 5배+ 봉이 마감 · 15m 120<240 · 480<240."""
    s = (cfg.get("signal") or {}).get("box_breakout") or {}
    if not s.get("enabled", False) or not frames15:
        return []
    p = box_breakout.Params(
        box_max_width=float(s.get("box_max_width", 0.12)),
        band=float(s.get("band", 0.10)),
        min_box_bars=int(s.get("min_box_bars", 96)),
        vol_mult=float(s.get("vol_mult", 5.0)),
        grace_bars=int(s.get("grace_bars", 4)),
        min_turnover_usd=float(s.get("min_turnover_usd", 1_000_000)),
        long_st=(tuple(s["long_st"]) if s.get("long_st") else None) if "long_st" in s else (30, 6.0),
    )
    out, thin = [], 0
    for sym, df in frames15.items():
        for ev in box_breakout.detect(df, (frames4h or {}).get(sym), sym, p):
            stat = (ticker or {}).get(sym) or {}
            turn = stat.get("quote_volume")
            if turn is not None and turn < p.min_turnover_usd:
                thin += 1
                continue
            if turn is not None:
                ev.detail["turnover_24h"] = turn
            if stat.get("change_pct") is not None:
                ev.detail["gain_24h"] = stat["change_pct"]
            out.append(ev)
    if out or thin:
        log(f"[binance] 📦 15분 박스권 돌파 {len(out)}건 (⭐ {sum(bool(e.detail.get('star')) for e in out)}건)"
            + (f" · 거래대금 하한 미달 {thin}건 제외" if thin else ""))
    return out


def _vwap_top_params(s: dict) -> vwap_top_short.Params:
    mp = s.get("min_pump")
    return vwap_top_short.Params(
        top_n=int(s.get("top_n", 5)),
        top_days=float(s.get("top_days", 3)),
        top_min_turnover_usd=float(s.get("top_min_turnover_usd", 8_000_000)),
        star_pump=float(s.get("star_pump", 1.2)),
        st=tuple(s.get("st", (22, 3.0))),
        arm_bars=int(s.get("arm_bars", 24)),
        min_pump=None if mp is None else float(mp),
        grace_bars=int(s.get("grace_bars", 4)),
        min_turnover_usd=float(s.get("min_turnover_usd", 1_500_000)),
    )


def _vwap_top_events(watch: dict, frames15: dict, p, ticker: dict | None, state=None, log=print) -> list:
    """감시 목록 코인만 판정 — 전체 스캔과 watch(5분 확인)가 같이 쓴다. 같은 추세선 터치에서 이미 보낸 게 있으면
    (진행 중 봉으로 먼저 보냈는데 봉이 끝나며 자리가 바뀐 경우) 다시 안 낸다."""
    out, thin = [], 0
    for sym, top in watch.items():
        for ev in vwap_top_short.detect(frames15.get(sym), sym, p):
            arm = pd.Timestamp(ev.detail["arm_time"])
            if state is not None and state.is_new(ev.dedup_key) and any(
                    pd.Timestamp(b) > arm for b in state.alert_bars(sym, vwap_top_short.NAME)):
                continue
            ev.detail.update(top_rank=top["rank"], top_gain=top["gain"], top_now=top["now"], top_last=top["last"])
            stat = (ticker or {}).get(sym) or {}
            turn = stat.get("quote_volume")
            if turn is not None and turn < p.min_turnover_usd:
                thin += 1
                continue
            if turn is not None:
                ev.detail["turnover_24h"] = turn
            if stat.get("change_pct") is not None:
                ev.detail["gain_24h"] = stat["change_pct"]
            out.append(ev)
    out.sort(key=lambda e: not e.detail["star"])                # ⭐ 먼저
    if out or thin:
        log(f"[binance] 📉 세션VWAP 상단 숏 {len(out)}건(⭐ {sum(e.detail['star'] for e in out)} · 감시 {len(watch)}종)"
            + (f" · 거래대금 하한 미달 {thin}건 제외" if thin else ""))
    return out


def _scan_vwap_top_short(cfg: dict, frames15: dict, ticker: dict | None, log=print, state=None,
                         source: str | None = None) -> list:
    """📉 세션VWAP 상단 숏(12-25 · SKYAI) — 모멘텀 감시 목록(최근 3일 안에 24h 상승률 TOP5였던 코인)이 1h 단기 수트(22×3)
    상승선을 건드린(터치·하방 돌파) 뒤 24h 안에 반등해 세션 VWAP 상단(+1σ)에 처음 닿은 순간. ⭐ = 10일 저점 대비 +120%.
    감시 목록은 state.vwap_watch에 얹어 run이 파일로 남긴다(5분마다 도는 run_watch가 읽는다)."""
    s = (cfg.get("signal") or {}).get("vwap_top_short") or {}
    if not s.get("enabled", False) or not frames15:
        return []
    p = _vwap_top_params(s)
    watch = {k: {**v, "last": v["last"].isoformat()} for k, v in vwap_top_short.top_watch(frames15, p).items()}
    if state is not None:                                       # wait = 상단 터치만 남은 코인 — watch는 이것만 본다
        for k, v in watch.items():
            v["wait"] = vwap_top_short.waiting(frames15[k], p)
        state.vwap_watch = {"ts": datetime.now(timezone.utc).isoformat(), "source": source, "watch": watch}
    return _vwap_top_events(watch, frames15, p, ticker, state, log)


def _scan_wave_short(cfg: dict, frames15: dict, ticker: dict | None, log=print, source: str | None = None) -> list:
    """📉 파동끝 숏(12-07) — C파 시작→첫 고점 뒤 0.382 근처 되돌림 · 다시 올라 역피보 1.13에 닿은 봉(하락 다이버)."""
    s = (cfg.get("signal") or {}).get("wave_short") or {}
    if not s.get("enabled", False) or not frames15:
        return []
    p = wave_short.Params(
        min_wave=float(s.get("min_wave", 0.2)),
        retr_min=float(s.get("retr_min", 0.33)),
        retr_max=float(s.get("retr_max", 0.45)),
        need_div=bool(s.get("need_div", True)),
        grace_bars=int(s.get("grace_bars", 4)),
        min_turnover_usd=float(s.get("min_turnover_usd", 1_500_000)),
        need_oi_div=bool(s.get("need_oi_div", False)),
    )
    out, thin, oi_cut = [], 0, 0
    oi_sess = requests.Session() if p.need_oi_div else None
    for sym, df in frames15.items():
        for ev in wave_short.detect(df, sym, p):
            stat = (ticker or {}).get(sym) or {}
            turn = stat.get("quote_volume")
            if turn is not None and turn < p.min_turnover_usd:
                thin += 1
                continue
            if p.need_oi_div:
                # 12-12(요청) RSI 다이버 + OI 다이버(1.13 때 OI < 첫 고점 때 OI) — 못 재거나 아니면 뺀다
                od = None
                try:
                    oi = data_binance.open_interest_hist(oi_sess, sym, source, period="15m",
                                                         limit=200, value=True) if source else None
                    od = wave_short.oi_divergence(oi, ev.detail["top_time"], ev.bar_time)
                except Exception:                       # noqa: BLE001
                    od = None
                if not (od and od["oi_div"]):
                    oi_cut += 1
                    continue
                ev.detail.update(od)
            if turn is not None:
                ev.detail["turnover_24h"] = turn
            if stat.get("change_pct") is not None:
                ev.detail["gain_24h"] = stat["change_pct"]
            out.append(ev)
    if out or thin or oi_cut:
        log(f"[binance] 📉 파동끝 숏 {len(out)}건" + (f" · 거래대금 하한 미달 {thin}건 제외" if thin else "")
            + (f" · OI 다이버 아님 {oi_cut}건 제외" if oi_cut else "")
            + f" (파동 +{p.min_wave:.0%}↑ · 되돌림 {p.retr_min:g}~{p.retr_max:g} · 역피보 1.13 · "
            + ("하락 다이버" if p.need_div else "다이버 안 봄") + ")")
    return out


def _early_daily_ma20(sess, sym: str, source: str | None, d: dict) -> None:
    """🌱 붕괴 위험 중 '일봉 20선 바로 아래(−7% 안)' — 일봉 25개(진행 중 봉 포함)를 받아 지금 종가로 잰다(12-07)."""
    try:
        dl = data_binance.klines(sess, sym, source, "1d", 25, True) if source else None
        if dl is not None and len(dl) >= 15:
            dist = float(dl["Close"].iloc[-1] / dl["Close"].tail(20).mean() - 1)
            d["d_ma20d"] = dist
            if dist >= -0.07:
                d["crash_parts"] = list(d.get("crash_parts") or ()) + ["일봉20선"]
    except Exception:                       # noqa: BLE001
        pass


def _early_score_inputs(sess, sym: str, source: str | None, d: dict) -> None:
    """🅱️ ⭐ 점수 재료 중 네트워크로 받는 둘(12-07) — 알림 나갈 종목만 받는다.
    oi_leg: 1파 시작 → 1파 고점 OI(USD 가치, 15m 스냅샷) 변화 · ask_thin: +2% 매도 잔량 ÷ (24h 대금 ÷ 24).
    못 받으면 키를 안 넣는다(그 항목은 안 맞은 것으로 센다)."""
    try:
        oi = data_binance.open_interest_hist(sess, sym, source, period="15m", limit=200, value=True) if source else None
        if oi is not None and len(oi):
            a = oi.asof(pd.Timestamp(d["w0_time"]))
            b = oi.asof(pd.Timestamp(d["top_time"]))
            if a == a and b == b and a > 0:
                d["oi_leg"] = float(b / a - 1)
    except Exception:                       # noqa: BLE001
        pass
    try:
        depth = data_binance.ask_depth_usd(sess, sym, source) if source else None
        turn = d.get("turnover_24h")
        if depth is not None and turn:
            d["ask_thin"] = float(depth / (float(turn) / 24))
    except Exception:                       # noqa: BLE001
        pass


def _scan_vwap_onset(cfg: dict, frames15: dict, frames4h: dict,
                     ticker: dict | None, log=print, source: str | None = None) -> tuple[list, list]:
    """🟢상승초입 — 15m 역배열 또는 정배열 · 종가가 월 VWAP 상단밴드 근처 ·
    24h 플러스.

    프레임이 둘이다: ①배열은 15m, ②밴드는 4h. 둘 다 스캔이 이미 받아 둔
    것이라 추가 요청이 없다(모듈 설명 참고). 4h 프레임이 없으면(인트라바인데
    4h 시그널이 하나도 안 도는 경우) 그냥 건너뛴다 — 이 칸만 비면 된다.
    """
    s = (cfg.get("signal") or {}).get("vwap_onset") or {}
    if not s.get("enabled", False):
        return [], []
    if not frames4h:
        log("[binance] 상승초입 건너뜀 — 4h 프레임이 없다(밴드를 못 낸다)")
        return [], []
    params = vwap_onset.Params(
        bear_mode=str(s.get("bear_mode", "band")),
        bear_lower_ma=int(s.get("bear_lower_ma", 240)),
        bear_upper=s.get("bear_upper", "band"),
        bear_st_tf=str(s.get("bear_st_tf", "15m")),
        bear_st_up=bool(s.get("bear_st_up", True)),
        bear_st=tuple(s.get("bear_st", (30, 6.0))),
        bear_st_flip_bars=int(s.get("bear_st_flip_bars", 96)),
        bear_align=tuple(s.get("bear_align", (240, 480, 960))),
        bull_align=tuple(s.get("bull_align", (120, 240, 480))),
        bull_enabled=bool(s.get("bull_enabled", True)),
        band_anchor=str(s.get("band_anchor", "M")),
        band_mult=float(s.get("band_mult", 1.0)),
        near_pct=float(s.get("near_pct", 0.02)),
        near_enabled=bool(s.get("near_enabled", True)),
        band_gap=bool(s.get("band_gap", True)),
        fire_enabled=bool(s.get("fire_enabled", True)),
        fire_ma1h20_min=float(s.get("fire_ma1h20_min", 0.04)),
        fire_from_low_max=float(s.get("fire_from_low_max", 0.25)),
        upper_above_ma=(None if s.get("upper_above_ma", 960) is None
                        else int(s.get("upper_above_ma", 960))),
        min_ret_24h=(None if s.get("min_ret_24h", 0.0) is None
                     else float(s.get("min_ret_24h", 0.0))),
        rearm_bars=int(s.get("rearm_bars", 96)),
        grace_bars=int(s.get("grace_bars", 4)),
        min_turnover_usd=float(s.get("min_turnover_usd", 1_000_000)),
        track_bars=int(s.get("track_bars", 96)),
        burst_enabled=bool(s.get("burst_enabled", False)),
        burst_vol_mult=float(s.get("burst_vol_mult", 10.0)),
        burst_min_bar_usd=float(s.get("burst_min_bar_usd", 500_000)),
        burst_min_turnover_usd=float(s.get("burst_min_turnover_usd", 5_000_000)),
        burst_rearm_bars=int(s.get("burst_rearm_bars", 96)),
        burst_need_1h_st=bool(s.get("burst_need_1h_st", False)),
        burst_pullback=(None if s.get("burst_pullback") is None else float(s["burst_pullback"])),
        burst_pullback_bars=int(s.get("burst_pullback_bars", 96)),
        burst_abc_min=(None if s.get("burst_abc_min") is None else float(s["burst_abc_min"])),
        month_start_quarter_days=int(s.get("month_start_quarter_days", 0)),
        burst_reach=bool(s.get("burst_reach", False)),
        burst_1h_touch_ok=bool(s.get("burst_1h_touch_ok", False)),
        burst_score=bool(s.get("burst_score", False)),
        burst_hold_min=(None if s.get("burst_hold_min") is None else float(s["burst_hold_min"])),
        burst_confirm=bool(s.get("burst_confirm", False)),
        early_pullback=(None if s.get("early_pullback") is None else float(s["early_pullback"])),
        early_bars=int(s.get("early_bars", 96)),
        early_leg_min=float(s.get("early_leg_min", 0.05)),
        early_align=tuple(s.get("early_align", (120, 240, 480))),
        early_align_grace=int(s.get("early_align_grace", 0)),
        early_align_cross_max=float(s.get("early_align_cross_max", 0.03)),
        early_align_tag=bool(s.get("early_align_tag", False)),
        early_tag_poc7=bool(s.get("early_tag_poc7", False)),
        early_long_box=bool(s.get("early_long_box", False)),
        early_cvd_min_ratio=(None if s.get("early_cvd_min_ratio") is None else float(s["early_cvd_min_ratio"])),
        early_cvd=bool(s.get("early_cvd", True)),
        early_score=bool(s.get("early_score", False)),
        early_box_max=(None if s.get("early_box_max") is None else int(s["early_box_max"])),
        burst_trophy_only=bool(s.get("burst_trophy_only", False)),
        burst_trophy_poc30=(float(s["burst_trophy_poc30"]) if s.get("burst_trophy_poc30") is not None else None),
        burst_road_mid=float(s.get("burst_road_mid", 0.15)),
        burst_trophy_ob4=(float(s["burst_trophy_ob4"]) if s.get("burst_trophy_ob4") is not None else None),
        burst_trophy_trend=bool(s.get("burst_trophy_trend", False)),
        burst_trophy_brk_only=bool(s.get("burst_trophy_brk_only", False)),
        burst_warn=bool(s.get("burst_warn", False)),
        early_rocket_only=bool(s.get("early_rocket_only", False)),
        early_wall=bool(s.get("early_wall", False)),
        early_zones_warn=bool(s.get("early_zones_warn", False)),
        early_trophy_only=bool(s.get("early_trophy_only", False)),
    )
    events, ongoing, thin, falling = [], [], 0, 0
    burst_n = early_n = early_box = early_cut = 0
    prem_sess = requests.Session()
    pull_floor = float(s.get("pullback_min_turnover_usd") or 0)
    warn_floor = float(s.get("pullback_warn_min_turnover_usd") or 0)   # 12-08 ⚠️ ↩️(🏆 아님)은 따로
    early_floor = float(s.get("early_min_turnover_usd") or 0)
    early_min_score = int(s.get("early_min_score") or 0)

    def stamp(ev) -> bool:
        nonlocal thin, falling
        stat = (ticker or {}).get(ev.symbol) or {}
        turn = stat.get("quote_volume")
        stage = ev.detail.get("stage")
        floor = (params.burst_min_turnover_usd
                 if stage in (vwap_onset.BURST_STAGE, vwap_onset.PULLBACK_STAGE,
                              vwap_onset.CONFIRM_STAGE, vwap_onset.REACH_STAGE)
                 else params.min_turnover_usd)
        if stage == vwap_onset.PULLBACK_STAGE:
            floor = max(floor, warn_floor if ev.detail.get("warn_parts") and not ev.detail.get("trophy")
                        else pull_floor)        # 12-06 — ↩️되돌림만 24h $8M+(요청) · 12-08 ⚠️는 $2M+
        if stage == vwap_onset.EARLY_STAGE:
            floor = early_floor                 # 12-06 — 🌱 돌파 초입 되돌림은 💥와 무관, 하한 따로
        if turn is not None and turn < floor:
            thin += 1
            return False
        g = stat.get("change_pct")
        # ③ 24h 하한을 **스캔 시점 티커 값으로 한 번 더** 본다. 판정은 15m
        # 96봉 전 대비로 했는데, 줄에 찍히는 24h는 티커 값이다 — 둘이 어긋나
        # '24h -0.3%'가 찍힌 줄이 나가면 필터가 안 먹은 것처럼 읽힌다.
        if (g is not None and params.min_ret_24h is not None
                and g < params.min_ret_24h):
            falling += 1
            return False
        if turn is not None:
            ev.detail["turnover_24h"] = turn
        if g is not None:
            ev.detail["gain_24h"] = g
        return True

    for sym, df15 in frames15.items():
        df4 = frames4h.get(sym)
        if df4 is None:
            continue
        # 일반 진입(자리에 새로 들어온 봉, 24h $20M+)은 끌 수 있다(11-28 — 💥 흐름만 받기). 추적 줄도 같이 끈다.
        entry_on = bool(s.get("entry_alert", True))
        got = vwap_onset.detect(df15, df4, sym, params) if entry_on else []
        for ev in got:
            if stamp(ev):
                events.append(ev)
        # 💥 자체 알림은 끌 수 있다(11-28 — 되돌림·3파 확정만 받기). 판정은 되돌림·확정이 내부에서 다시 한다.
        for ev in (vwap_onset.bursts(df15, df4, sym, params) if s.get("burst_alert", True) else ()):
            if stamp(ev):
                events.append(ev)
                burst_n += 1
        for ev in vwap_onset.confirms(df15, df4, sym, params):
            if stamp(ev):
                # 판정엔 24h 현선갭·티커 24h 대금이 든다 — 확정 알림이 나갈 때만 그 종목 것을 받는다(11-28)
                d = ev.detail
                try:
                    d["prem24"] = data_binance.premium_mean(prem_sess, sym, source) if source else None
                except Exception:                       # noqa: BLE001
                    d["prem24"] = None
                d["wave_type"] = vwap_onset.wave_type(d.get("v3_v2"), d.get("prem24"), d.get("w2_vs_1hst", float("nan")),
                                                      d["retrace"], d.get("turnover_24h"), d.get("burst_vol_mult"))
                events.append(ev)
                burst_n += 1
        for ev in vwap_onset.pullbacks(df15, df4, sym, params):
            if stamp(ev):
                events.append(ev)
                burst_n += 1
        for ev in vwap_onset.reaches(df15, df4, sym, params):
            if stamp(ev):
                events.append(ev)
                burst_n += 1
        for ev in vwap_onset.early_pullbacks(df15, df4, sym, params):
            if stamp(ev):
                if params.early_score or params.early_box_max is not None:
                    _early_score_inputs(prem_sess, sym, source, ev.detail)
                if params.early_score:
                    ev.detail.update(vwap_onset.early_score(ev.detail))
                    if ev.detail["score"] < early_min_score:
                        continue
                if params.early_box_max is not None:
                    ev.detail.update(vwap_onset.early_box_risk(ev.detail))
                    if ev.detail["box_risk"] >= params.early_box_max:
                        early_box += 1          # 12-07 📦 박스 위험 3개+ 는 안 보낸다(요청)
                        continue
                if params.early_trophy_only:
                    _early_daily_ma20(prem_sess, sym, source, ev.detail)
                    ev.detail["trophy"] = vwap_onset.early_trophy(ev.detail)
                    if not ev.detail["trophy"]:
                        early_cut += 1          # 12-07 🏆만 받기(요청)
                        continue
                if params.early_rocket_only:
                    ab = params.early_zones_warn          # 12-08 OB·FVG 다 뚫림은 ⚠️ 표시만(요청 · BB)
                    ap = bool(params.early_tag_poc7 and ev.detail.get("align_tag"))
                    lb = params.early_long_box                     # 12-15 LSK — 1파 전 박스 길어도(⚠️ 표시)
                    ev.detail["rocket"] = vwap_onset.early_rocket(ev.detail, ab, ap, lb)
                    # 🧱 매물벽(12-07) — 위 매물만 두꺼운 ⭐4+는 표시 달고 보낸다
                    ev.detail["wall"] = bool(params.early_wall and not ev.detail["rocket"]
                                             and vwap_onset.early_wall(ev.detail, ab, ap, lb))
                    if not (ev.detail["rocket"] or ev.detail["wall"]):
                        early_cut += 1          # 12-07 🚀만 받기(요청) — ⭐3+ · 매물대 · 붕괴방지
                        continue
                events.append(ev)
                early_n += 1
        if entry_on and not got:
            held = vwap_onset.tracking(df15, df4, sym, params)
            if held is not None and stamp(held):
                ongoing.append(held)
    if events or ongoing or thin or falling or early_box or early_cut:
        log(f"[binance] 상승초입 {len(events) - burst_n - early_n}건 · 💥(폭증·되돌림·3파확정·1:1도달) {burst_n}건"
            f" · 🌱15분 되돌림 {early_n}건" + (f"(📦박스 위험 {early_box}건 제외)" if early_box else "")
            + (f"({'🚀' if params.early_rocket_only else '🏆'} 아님 {early_cut}건 제외)" if early_cut else "")
            + f" · 추적 {len(ongoing)}건"
            + (f" · 거래대금 하한 미달 {thin}건 제외" if thin else "")
            + (f" · 24h 하락 {falling}건 제외" if falling else "")
            + (f" (15m {params.bear_lower_ma}선<종가<"
               + ("월상단" if params.bear_upper == "band" else f"{params.bear_upper}선")
               + (f"·{params.bear_st_tf} 장기 수트 {params.bear_st_flip_bars}봉 안 상승 전환"
                  if params.bear_st_up else "")
               + (" 또는 " if params.bull_enabled else " · ")
               if params.bear_mode == "band" else
               f" (15m {'<'.join(str(x) for x in params.bear_align)} 역배열"
               + (" 또는 " if params.bull_enabled else " · "))
            + (f"{'>'.join(str(x) for x in params.bull_align)} 정배열 · "
               if params.bull_enabled else "")
            + (f"종가가 {params.band_anchor} 상단 ±{params.near_pct:.0%}"
               if params.near_enabled or params.bull_enabled
               else (f"{params.band_anchor} 상단 > {params.upper_above_ma}선" if params.upper_above_ma
                     else "월상단 > 960선 조건 끔"))
              + (f" · 24h {params.min_ret_24h:+.0%} 이상"
                 if params.min_ret_24h is not None else "") + ")")
    return events, ongoing


def _crypto_ticker(session, source: str, log=print) -> dict | None:
    """24hr 티커 — 실패하면 None. 호출 측이 그 시그널만 비우거나 캔들로 대체한다."""
    try:
        return data_binance.ticker_24h(session, source)
    except Exception as e:                      # noqa: BLE001
        log(f"[binance] 24h 티커 조회 실패({data_binance._safe(e)})")
        return None


def _fill_turnover(items: list, ticker: dict | None) -> None:
    """줄에 실을 24h 거래대금을 티커에서 붙인다.

    캔들에는 이 값이 없다 — 24hr 티커만 준다. ⚡는 대상 선정 단계에서 이미
    받아 두지만(annotate), 파동처럼 4h 프레임으로 도는 시그널은 여기서 붙여야
    한다. 신규·추적 양쪽에 건다.
    """
    if not ticker:
        return
    for e in items:
        v = (ticker.get(e.symbol) or {}).get("quote_volume")
        if v is not None:
            e.detail.setdefault("turnover_24h", v)


def _fill_daily_return(items: list, ticker: dict | None) -> None:
    """추적 줄의 24h 수익률을 티커 값으로 덮어쓴다.

    캔들 역산(ret_24h)은 마지막 봉 기준이라 마감 스캔에서 최대 4시간 묵지만
    티커는 호출 시점 롤링이다. 같은 종목이 ⚡ 칸과 🟢 칸에 동시에 뜰 때
    24h 숫자가 서로 달라 보이는 것도 이 통일로 사라진다.
    """
    if not ticker:
        return
    for e in items:
        g = (ticker.get(e.symbol) or {}).get("change_pct")
        if g is not None:
            e.detail["gain_24h"] = g


def _filter_ranked(items: list, eligible: set, signals: frozenset) -> list:
    """대상 시그널은 랭크 필터 통과 종목만 남긴다 (나머지 시그널은 그대로)."""
    return [e for e in items if e.signal not in signals or e.symbol in eligible]


def _fill_hourly_return(events: list, hourly: dict, signals=("uptrend_onset",)) -> None:
    """4h봉으로는 못 구하는 ret_1h를 1h 프레임에서 채운다(제자리 수정).

    이벤트 봉 시각 기준이 아니라 **1h 프레임의 마지막 봉** 기준이다 —
    발생 봉이 최대 grace_bars만큼 지났을 수 있고, 알림을 받는 시점의
    '지금 1시간 수익률'이 보기에 더 쓸모 있다.
    """
    for e in events:
        if e.signal not in signals:
            continue
        df = hourly.get(e.symbol)
        if df is None or "Close" not in df:
            continue
        e.detail["ret_1h"] = indicators.pct_over(df["Close"], 1)


def _crypto_hourly(session, source: str, symbols, log=print) -> dict:
    """알림 대상 종목만 1h 캔들을 받아 온다.

    전 종목이 아니라 실제로 발화한 몇 종뿐이라 요청량이 미미하다.
    실패해도 수익률 한 줄이 빠질 뿐이므로 조용히 건너뛴다.
    """
    out = {}
    for sym in symbols:
        try:
            out[sym] = data_binance.klines(session, sym, source, "1h", limit=3)
        except Exception as exc:                       # noqa: BLE001
            log(f"[binance] {sym} 1h 수익률 조회 실패 — 생략 ({exc})")
    return out


def scan_crypto(cfg: dict, detectors, log=print, intrabar: bool = False,
                state=None) -> tuple[list, list, list]:
    """intrabar=True: 진행 중인 4h봉을 포함해 인트라바 판정이 안전한
    시그널(INTRABAR_OK)만 돌린다 — 그 외는 마감 스캔에서만."""
    c = cfg.get("crypto") or {}
    if not c.get("enabled", True):
        return [], [], []
    scfg = cfg.get("signal") or {}
    # crypto_enabled: false인 시그널은 크립토에서 빼고 ETF·주식에서만 본다
    skipped = [m.NAME for m, _ in detectors
               if not (scfg.get(m.NAME) or {}).get("crypto_enabled", True)]
    if skipped:
        detectors = [(m, p) for m, p in detectors if m.NAME not in skipped]
        log(f"[binance] 크립토 제외 시그널: {', '.join(skipped)}")
    if intrabar:
        # 인트라바를 아는 시그널에는 진행 중인 봉을 쓰라고 알려 준다
        # (파동의 일봉 변형은 오늘을 포함해야 그날 안에 터치를 잡는다)
        detectors = [(m, _with_fields(p, include_live_day=True))
                     for m, p in detectors if getattr(m, "INTRABAR_OK", False)]
    exclude = set(c.get("exclude") or [])
    limit = int(c.get("kline_limit", 750))
    workers = int(c.get("fetch_workers", 6))
    requested = c.get("source", "auto")
    with requests.Session() as s:
        source, symbols = data_binance.resolve_source(s, requested, exclude, log)
        log(f"[binance] {source} · USDT {len(symbols)}종 스캔 시작 (워커 {workers}"
            + (" · 인트라바" if intrabar else "") + ")")
        frames = {}
        # 4h 프레임은 4h 시그널 말고도 🟢상승초입(월 VWAP 밴드)이 쓴다 — 4h 시그널이 다 꺼져도
        # 받아야 한다(11-26: 파동을 끈 10-21 뒤로 크립토 4h 시그널이 없어 상승초입이 통째로 건너뛰어졌다)
        if detectors or (scfg.get("vwap_onset") or {}).get("enabled", False):
            frames = data_binance.fetch_all(s, symbols, source, limit=limit, log=log,
                                            workers=workers, include_live=intrabar)
        # 24hr 티커는 두 군데서 쓴다 — 크립토 모멘텀의 상위권 선정과, 모든
        # 추적 줄의 24h 수익률. 한 번만 받아 양쪽에 넘긴다.
        ticker = _crypto_ticker(s, source, log)
        # 🚀급등봉 — 유니버스 전체의 15m이 필요하다. 받아 둔 프레임은 ⚡에도
        # 넘겨 겹치는 종목을 다시 받지 않게 한다.
        # 전 종목은 짧게(SHORT15) 받고, MA960·장기 수트를 보는 종목만 길게(DEEP15) 다시 받는다
        # (10-13 최적화 — 판정 결과는 같다). 급등봉·하따봉·세력 이탈은 마지막 몇 봉과 직전
        # 24h(96봉)만 본다. 1,000봉이 필요한 건 급등봉 10일 추적 종목(🧱·🎯)과 ⚡ 감시 종목뿐이다.
        frames15, need15 = {}, 0
        track10_on = bool((scfg.get("track10") or {}).get("enabled", False))
        if (scfg.get("spike_bar") or {}).get("enabled", False):
            need15 = max(need15, SHORT15 if track10_on else spike_bar.KLINE_LIMIT)
        if (scfg.get("big_bar") or {}).get("enabled", False):
            need15 = max(need15, SHORT15)                   # 🧨 하따봉 — 거래량 평균(96봉)까지
        if (scfg.get("vwap_top_short") or {}).get("enabled", False):
            need15 = max(need15, vwap_top_short.KLINE_LIMIT)   # 📉 10일 저점까지(12-25)
        if (scfg.get("vwap_onset") or {}).get("enabled", False):
            # 상승초입은 MA960을 봐야 해서 훨씬 길다 — 둘 중 긴 쪽에 맞춰
            # 한 번만 받는다(요청 수는 그대로, 페이로드만 커진다).
            need15 = max(need15, vwap_onset.KLINE_LIMIT)
        if (scfg.get("whale_exit") or {}).get("enabled", False) and source == "fapi":
            need15 = max(need15, whale_exit.DAY_BARS + 20)    # 24h 전 종가까지
        if need15:
            frames15 = _fetch_15m(s, source, symbols, need15, workers, log)
        spike_events, spike_ongoing = _scan_spike(cfg, frames15, ticker, log)
        spike_events += _scan_whale_exit(cfg, source, frames15, ticker, state, workers, log)
        # 급등봉 10일 추적 종목(이번에 새로 잡힌 것 포함)은 1,000봉으로 다시 받는다 — 🧱·🎯 판정용
        if track10_on and state is not None and need15 and need15 < DEEP15:
            days = float((scfg.get("track10") or {}).get("days", 10))
            deep = {it["symbol"] for it in state.tracked(("spike_bar",), days)}
            deep |= {e.symbol for e in spike_events if e.signal == "spike_bar"}
            _deepen(s, source, frames15, deep, workers, log)
        vo_events, vo_ongoing = _scan_vwap_onset(cfg, frames15, frames, ticker, log, source)
        # 15m 판정이라 마감·인트라바 양쪽에서 매번 돈다. 4h 프레임은 제외 조건
        # (정배열 + 480선 아래) 판정에만 쓰고, 없으면 대상 종목만 따로 받는다.
        leader_events, leader_ongoing, board = _scan_leader_break(
            s, source, symbols, cfg, state, log, frames, ticker,
            intrabar=intrabar, frames15=frames15)
        leader_events = (spike_events + vo_events + leader_events
                         + _scan_wave_short(cfg, frames15, ticker, log, source)
                         + _scan_vwap_top_short(cfg, frames15, ticker, log, state, source)
                         + _scan_box_breakout(cfg, frames15, frames, ticker, log)
                         + _scan_wave3(cfg, source, symbols, ticker, workers, log)
                         + _scan_daily_dip(cfg, source, state, spike_events, ticker, workers, log))
        leader_ongoing = spike_ongoing + vo_ongoing + leader_ongoing
        if not detectors:           # 인트라바인데 4h 대상 시그널이 없을 때
            leader_events, leader_ongoing = _track10(cfg, state, leader_events, leader_ongoing,
                                                     frames15, ticker, log, source, frames)
            _mark_fire2(cfg, source, leader_events + leader_ongoing, frames15, workers, log)
            return leader_events, leader_ongoing, board
    events, ongoing = _detect_all(frames, detectors, log)
    _fill_daily_return(ongoing, ticker)     # 추적 줄 정렬·표기용 24h 수익률
    _fill_turnover(events, ticker)          # 파동 줄의 거래대금 — 캔들엔 없다
    _fill_turnover(ongoing, ticker)
    if intrabar:
        # 진행 중인 봉에서 잡힌 이벤트는 '미확정' 표시 — 마감 때 되돌릴 수 있음.
        # 봉 주기가 시그널마다 다르므로(파동의 일봉 변형) 각자 주기로 자른다.
        now = pd.Timestamp.now(tz="UTC")
        for e in events:
            freq = "1D" if e.detail.get("interval") == "1d" else "4h"
            if e.bar_time == now.floor(freq):
                e.detail["intrabar"] = True
        # 추적 목록도 그대로 싣는다. 판정이 진행봉 기준이라 4h봉 안에서
        # 들락날락할 수 있지만, 조건이 깨진 항목을 마감까지 최대 4시간
        # 남겨 두는 쪽이 더 나쁘다 — 수퍼트렌드가 꺾인 상승초입이 그렇다.

    # 크립토 전용 랭크 필터 — 주도주(거래대금·상승률 상위)만 남긴다.
    # 눌림목 칸(눌림목+MSS 줄)과 상승초입이 각자 기준을 갖는다 —
    # 상승초입은 3파 전 초입이라 기준을 낮게 잡는다.
    for key, signals in RANK_FILTER_SCOPE.items():
        rcfg = (scfg.get(key) or {}).get("crypto_rank_filter") or {}
        if not rcfg.get("enabled", True):
            continue
        if not any(e.signal in signals for e in events + ongoing):
            continue        # 해당 시그널이 크립토에서 아예 안 도는 경우
        eligible = _crypto_rank_eligible(frames, rcfg)
        before = sum(1 for e in events if e.signal in signals)
        events = _filter_ranked(events, eligible, signals)
        ongoing = _filter_ranked(ongoing, eligible, signals)
        after = sum(1 for e in events if e.signal in signals)
        log(f"[binance] {RANK_FILTER_LABEL[key]} 랭크 필터: "
            f"대상 {len(eligible)}종 — 신규 {before}→{after}건")

    # 상승초입 줄에 붙일 1h 수익률 — 랭크 필터를 통과한 종목만 따로 받는다
    need_1h = sorted({e.symbol for e in events if e.signal == "uptrend_onset"})
    if need_1h:
        with requests.Session() as s2:
            _fill_hourly_return(events, _crypto_hourly(s2, source, need_1h, log))

    _mark_band(events, ongoing, frames, cfg)
    _mark_wave_lines(events, ongoing, cfg, source, log, intrabar)

    # 크립토 모멘텀 눌림목/이탈은 자체 선정(24h 상승률 상위)이라 위 랭크 필터를 타지 않는다
    events.extend(leader_events)
    ongoing.extend(leader_ongoing)
    events, ongoing = _track10(cfg, state, events, ongoing, frames15, ticker, log, source, frames)
    _mark_fire2(cfg, source, events + ongoing, frames15, workers, log)
    log(f"[binance] 시그널 {len(events)}건 · 유지 중 {len(ongoing)}건")
    return events, ongoing, board


def _scan_community(cfg: dict, log=print) -> dict:
    """📣 커뮤니티 언급 — **커뮤니티마다 한 덩어리**로 모아 온다.

    **거르지 않고 표시만 한다.** 실패해도 빈 dict를 돌려줘 스캔을 안 세운다 —
    부가 정보라 이것 때문에 시그널 알림이 통째로 막히면 안 된다. 한 소스가
    죽어도 나머지는 그대로 나간다.

    커뮤니티를 합치지 않고 나눠 싣는 이유는, **같은 티커라도 어디서 불리느냐가
    다른 뜻이기 때문이다** — 차트 마이너의 BTC와 r/wallstreetbets의 BTC는 같은
    말이 아니다. 그래서 숫자도 소스마다 뜻이 다르고(증가폭 / 글 수 / 강세·약세),
    줄 문자열을 여기서 만들어 넘긴다. notify는 그대로 잇기만 한다.
    """
    c = (cfg.get("signal") or {}).get("community") or {}
    if not c.get("enabled", False):
        return {}
    top_n = int(c.get("top_n", 5))
    floor = int(c.get("min_mentions", 3))
    n_quotes = int(c.get("quotes", 3))
    width = int(c.get("quote_width", 70))
    aliases = c.get("aliases") or {}
    blocks, unmatched = [], collections.Counter()

    with requests.Session() as s:
        perps = _community_universe(cfg, log)
        for src in c.get("sources") or ():
            if not src.get("enabled", True):
                continue
            label = src.get("label") or src.get("sub") or src.get("gallery") or "?"
            try:
                block, un = _community_block(
                    s, src, perps, aliases, top_n, floor, n_quotes, width,
                    bool(c.get("translate", True)), log)
            except Exception as e:               # noqa: BLE001 — 소스 하나가 전체를 막지 않는다
                log(f"[community] {label} 수집 실패: {type(e).__name__} {e}")
                continue
            if block:
                blocks.append(block)
            unmatched.update(un)

    out: dict = {}
    if blocks:
        out["sources"] = blocks
        # ❓는 소스별로 쪼개지 않고 **하나로 합친다** — 사전은 어차피 전역이고,
        # 갤러리마다 따로 실으면 자리만 먹고 후보는 흩어진다.
        show = int(c.get("show_unmatched", 8))
        out["unmatched"] = [(w, n) for w, n in unmatched.most_common(show)
                            if n >= max(2, floor - 1)]
        log(f"[community] {len(blocks)}개 커뮤니티 · "
            f"인용 {sum(len(b['quotes']) for b in blocks)}줄 · "
            f"미매칭 후보 {len(out['unmatched'])}개")
    return out


def _community_block(s, src: dict, perps: set, aliases: dict, top_n: int,
                     floor: int, n_quotes: int, width: int,
                     translate: bool = False, log=print):
    """커뮤니티 한 곳 → (표시 덩어리, 미매칭 후보 Counter).

    덩어리는 `{emoji, label, note, rows, quotes}`이고 rows는 **이미 포맷된
    문자열**이다. 소스마다 숫자의 뜻이 달라서(24h 증가폭 / 글 수 / 강세·약세)
    한 모양으로 억지로 맞추면 오히려 읽는 사람이 헷갈린다.
    """
    kind = src.get("kind")
    top_n = int(src.get("top_n", top_n))         # 소스마다 따로 줄 수 있다
    n_quotes = int(src.get("quotes", n_quotes))
    # 해외 소스만 번역한다. 디시는 이미 한국어고, 켜 봐야 요청만 는다.
    translate = bool(src.get("translate", translate and kind != "dc"))
    emoji = src.get("emoji", "•")
    label = src.get("label") or src.get("sub") or src.get("gallery") or "?"
    unmatched = collections.Counter()

    if kind == "reddit":
        # 숫자는 ApeWisdom(레딧 티커 집계), 인용문은 서브레딧 RSS에서 온다.
        # **24시간 전 대비 증가** 순이다 — 절대 언급 수로 세우면 BTC·SPY처럼
        # 늘 1·2위인 상수가 자리를 다 먹어서 새로 뜨는 게 안 보인다.
        rows = data_community.apewisdom(s, src.get("filter") or src["sub"], log=log)
        if src.get("universe_only") and perps:
            # ApeWisdom의 티커 추출이 느슨해 NEW·SHA·FTX처럼 글에 쓰인 보통
            # 단어가 올라온다. 크립토는 못 사는 티커면 버려도 손해가 없다.
            rows = [r for r in rows if r["ticker"] in perps]
        rows = [r for r in rows if r["mentions"] >= floor]
        rows.sort(key=lambda r: (r["mentions"] - r["prev"], r["mentions"]), reverse=True)
        rows = rows[:top_n]
        if not rows:
            return None, unmatched
        titles = data_community.reddit_titles(
            s, src["sub"], sort=src.get("sort", "top"), log=log)
        quotes = data_community.pick_quotes(
            titles, [r["ticker"] for r in rows], perps, aliases, n_quotes, width)
        return {
            "emoji": emoji, "label": label,
            "note": "24h 증가순" + (" · 번역" if translate and quotes else ""),
            "rows": [_mention_delta(r) for r in rows],
            "quotes": _translated(s, quotes, translate, log),
        }, unmatched

    if kind == "stocktwits":
        # 여기만 **글쓴이가 직접 단 강세·약세 꼬리표**가 있다. 우리가 문장을
        # 해석해 추측하는 게 아니라 본인이 붙인 것이라, 이 칸에서 '어떤
        # 의견인가'를 숫자로 말할 수 있는 유일한 자리다.
        syms = data_community.stocktwits_trending(s, log=log)
        if src.get("universe_only") and perps:
            syms = [t for t in syms if t in perps]
        syms = syms[:min(top_n, int(src.get("streams", 3)))]
        rows, quotes, used = [], [], set()
        for sym in syms:
            msgs = data_community.stocktwits_stream(s, sym, log=log)
            if not msgs:
                continue
            up = sum(1 for k, _ in msgs if k == "Bullish")
            down = sum(1 for k, _ in msgs if k == "Bearish")
            rows.append(f"{sym} 🟢{up}·🔴{down}" if up or down else f"{sym} 의견없음")
            for kind_, body in msgs:
                # 같은 글이 종목 여러 개에 동시에 걸린다(한 사람이 티커를
                # 줄줄이 달아 뿌리는 글). 그대로 두면 인용 세 줄이 같은 말이다.
                key = body.lower()
                if kind_ and len(body) >= 12 and key not in used:
                    used.add(key)
                    quotes.append(f"{sym} {'🟢' if kind_ == 'Bullish' else '🔴'} "
                                  + data_community.clip(body, width))
                    break
        if not rows:
            return None, unmatched
        quotes = quotes[:n_quotes]
        return {"emoji": emoji, "label": label,
                "note": "트렌딩" + (" · 번역" if translate and quotes else ""),
                "rows": rows,
                "quotes": _translated(s, quotes, translate, log)}, unmatched

    if kind == "dc":
        titles = data_community.dc_titles(
            s, src["gallery"], pages=int(src.get("pages", 3)),
            minor=bool(src.get("minor", True)), log=log)
        if not titles:
            return None, unmatched
        hits, unmatched = data_community.count_mentions(titles, perps, aliases)
        # 1회짜리는 싣지 않는다 — 국내는 오탐이 섞이는 자리라, 한 번 나온
        # 티커는 근거가 너무 얇다(레딧 쪽 min_mentions와 같은 취지).
        cut = max(2, floor - 1)
        top = [(t, n) for t, n in hits.most_common(top_n) if n >= cut]
        return {
            "emoji": emoji, "label": label, "note": f"{len(titles)}글",
            "rows": [f"{t} {n}회" for t, n in top],
            "quotes": data_community.pick_quotes(
                titles, [t for t, _ in top], perps, aliases, n_quotes, width),
        }, unmatched

    log(f"[community] 모르는 소스 종류: {kind!r}")
    return None, unmatched


def _translated(s, quotes: list[str], on: bool, log) -> list[str]:
    """인용문을 한국어로 — **머리의 티커·이모지는 떼고 본문만** 번역한다.

    안 떼면 `ORCL 🟢 raised TP`가 통째로 번역기에 들어가 티커가 뭉개진다.
    """
    if not on or not quotes:
        return quotes
    heads, bodies = [], []
    for q in quotes:
        m = re.match(r"^([A-Z0-9]{1,10}(?: [🟢🔴])? )(.+)$", q)
        heads.append(m.group(1) if m else "")
        bodies.append(m.group(2) if m else q)
    return [h + b for h, b in zip(heads, data_community.translate(s, bodies, log))]


def _mention_delta(r: dict) -> str:
    """`MU 59회 +37` — 직전 24h가 0이면 `신규`."""
    if not r.get("prev"):
        return f"{r['ticker']} {r['mentions']}회 신규"
    return f"{r['ticker']} {r['mentions']}회 {r['mentions'] - r['prev']:+d}"


@functools.lru_cache(maxsize=1)
def _perp_bases(source: str, exclude: tuple, log_off: bool) -> frozenset:
    """USDT 퍼프 심볼에서 USDT를 뗀 집합 — 한 스캔에 한 번만 받는다."""
    with requests.Session() as s:
        _, syms = data_binance.resolve_source(
            s, source, set(exclude), lambda *a, **k: None)
    return frozenset(x[:-4] for x in syms if x.endswith("USDT"))


def _community_universe(cfg: dict, log=print) -> set[str]:
    """국내 제목에서 찾아볼 티커 집합 — 퍼프 심볼에서 USDT를 뗀 것.

    조회에 실패하면 빈 집합이라 별명 사전만으로 매칭한다(조용한 열화).
    """
    c = cfg.get("crypto") or {}
    try:
        return set(_perp_bases(c.get("source", "auto"),
                               tuple(sorted(c.get("exclude") or [])), True))
    except Exception as e:                      # noqa: BLE001
        log(f"[community] 심볼 목록 조회 실패({data_binance._safe(e)}) — 별명 사전만 쓴다")
        return set()


def _mark_band(events: list, ongoing: list, frames: dict, cfg: dict) -> None:
    """🪜회복구간을 파동 줄에도 붙인다 — ⚡와 **같은 판정·같은 마크**다.

    4h 240·480선만 보므로 스캔이 이미 받아 둔 프레임으로 끝난다(추가 요청
    없음). ⚡ 쪽은 _scan_leader_break의 annotate가 따로 붙인다.

    **성적 갈림은 ⚡에서만 쟀다.** 거기선 1h 배열과 짝지어 72%/53%로
    갈렸는데(leader_break.recovery_band), 파동 줄은 배열 태그를 싣지 않고
    국면 자체가 달라서 그 수치가 그대로 옮겨 간다고 볼 근거가 없다.
    파동에서는 '4h 구조상 지금 어디쯤인지'를 알려 주는 표시로만 둔다.
    """
    p = (cfg.get("signal") or {}).get("leader_break") or {}
    params = leader_break.Params(
        band_enabled=bool(p.get("band_enabled", True)),
        band_mas=tuple(p.get("band_mas", (240, 480))),
    )
    if not params.band_enabled:
        return
    cache: dict[str, bool] = {}
    for e in events + ongoing:
        if e.signal != "wave_setup":
            continue
        if e.symbol not in cache:
            cache[e.symbol] = bool(
                leader_break.recovery_band(frames.get(e.symbol), params))
        if cache[e.symbol]:
            e.detail["band"] = True


def _mark_wave_lines(events: list, ongoing: list, cfg: dict, source: str,
                     log=print, intrabar: bool = False) -> None:
    """🌊 줄에 ↗️1h·↗️15m 단기선 터치·돌파를 붙인다 — ⚡와 같은 표시.

    파동은 하락 구조 안의 반등을 잡는데, 그 반등이 실제로 살아나는지는 더
    잘은 눈금에서 먼저 보인다. ⚡가 쓰는 판정을 그대로 쓰되 프레임만 파동
    줄에 얹는 것이라, 두 칸의 같은 표시가 같은 뜻이 된다.

    파동은 4h 프레임만 받으므로 1h·15m은 여기서 따로 받는다 — 랭크 필터를
    통과한 줄의 종목만이라 요청이 그 수만큼만 는다. 실패는 표시를 안 붙이고
    넘어간다(표시용이라 스캔을 세울 이유가 없다).
    """
    p = (cfg.get("signal") or {}).get("leader_break") or {}
    params = leader_break.Params(
        turn1h_enabled=bool(p.get("turn1h_enabled", True)),
        turn1h_bars=int(p.get("turn1h_bars", 24)),
        turn1h_require_bearish=bool(p.get("turn1h_require_bearish", False)),
        turn15m_enabled=bool(p.get("turn15m_enabled", True)),
        turn15m_bars=int(p.get("turn15m_bars", 8)),
        turn15m_require_bearish=bool(p.get("turn15m_require_bearish", False)),
    )
    if not (params.turn1h_enabled or params.turn15m_enabled):
        return
    rows = [e for e in events + ongoing if e.signal == "wave_setup"]
    syms = sorted({e.symbol for e in rows})
    if not syms:
        return
    marks: dict[str, dict] = {}
    with requests.Session() as s:
        for sym in syms:
            got = {}
            for key, fn, on, interval, limit in (
                    ("resist_1h", leader_break.resist_test, params.turn1h_enabled,
                     leader_break.ALIGN_INTERVAL, leader_break.ALIGN_LIMIT),
                    ("resist_15m", leader_break.resist_test_15m,
                     params.turn15m_enabled, leader_break.INTERVAL,
                     leader_break.KLINE_LIMIT)):
                if not on:
                    continue
                try:
                    df = data_binance.klines(s, sym, source, interval, limit=limit,
                                             include_live=intrabar)
                except Exception as e:      # noqa: BLE001 — 표시용이라 실패는 무시
                    log(f"[binance] {sym} {interval} 수집 실패: "
                        f"{data_binance._safe(e)}")
                    continue
                v = fn(df, params)
                if v:
                    got[key] = v
            if got:
                marks[sym] = got
    for e in rows:
        e.detail.update(marks.get(e.symbol, {}))


def _load_stock_tickers(cfg: dict, log=print) -> list[dict]:
    """주식 감시 목록 — 기본은 퀀트포트폴리오 최신 리포트에서 동적 로드.

    QP_GITHUB_TOKEN이 없거나 조회/파싱에 실패하면 config의 정적 목록 사용.
    """
    s = cfg.get("stocks") or {}
    if not s.get("enabled", True):
        return []
    static = s.get("tickers") or []
    if s.get("source", "quant_portfolio") != "quant_portfolio":
        return static
    token = os.environ.get("QP_GITHUB_TOKEN") or None   # 퍼블릭 레포면 토큰 없이도 OK
    try:
        dyn = data_qp.parse_report(data_qp.fetch_report(token))
        if dyn:
            log(f"[stocks] 퀀트포트폴리오 최신 리포트에서 {len(dyn)}종 로드")
            return dyn
        log("[stocks] 리포트 파싱 결과 0종 — 정적 목록 사용")
    except Exception as e:                          # noqa: BLE001 — 동적 로드 실패는 폴백으로
        hint = "" if token else " (프라이빗 레포면 QP_GITHUB_TOKEN 필요)"
        log(f"[stocks] 리포트 로드 실패({e}){hint} — 정적 목록 사용")
    return static


def _load_theme_etfs(cfg: dict, log=print) -> list[dict]:
    """퀀트포트폴리오 'ETF 모멘텀 TOP10(테마포착)' 보유 ETF — 매 스캔 동적 로드.

    조회 실패는 스캔을 막지 않는다(테마 ETF만 빠진 채 진행).
    """
    e = cfg.get("etf") or {}
    if not e.get("theme_from_qp", True):
        return []
    token = os.environ.get("QP_GITHUB_TOKEN") or None
    try:
        etfs = data_qp.theme_etfs(token)
        if etfs:
            log(f"[etf] 퀀트포트폴리오 테마포착 TOP10에서 {len(etfs)}종 로드")
        return etfs
    except Exception as e:                          # noqa: BLE001 — 동적 로드 실패는 건너뜀
        log(f"[etf] 테마 ETF 로드 실패({e}) — 정적 목록만 사용")
        return []


def scan_yfinance(cfg: dict, detectors, log=print) -> tuple[list, list, dict, dict]:
    """레버리지 ETF + 테마 ETF + 퀀트포트폴리오 주식을 한 번에 수집·검출."""
    tickers, groups = [], {}
    e = cfg.get("etf") or {}
    if e.get("enabled", True):
        for t in e.get("tickers") or []:
            tickers.append(t)
            groups[t["code"]] = "etf"
        for t in _load_theme_etfs(cfg, log):
            if t["code"] not in groups:
                tickers.append(t)
                groups[t["code"]] = "etf"
    for t in _load_stock_tickers(cfg, log):
        if t["code"] not in groups:
            tickers.append(t)
            groups[t["code"]] = "stock"
    if not tickers:
        return [], [], {}, {}
    data_etf.fill_missing_kr_names(tickers, log)    # 리포트가 이름을 빠뜨린 국장 종목 보충
    names = {t["code"]: t.get("name", "") for t in tickers}
    log(f"[yfinance] ETF·주식 {len(tickers)}종 스캔 시작")
    frames, hourly = data_etf.fetch_all(tickers, log=log)
    dets = [(m, p) for m, p in detectors
            if not getattr(m, "CRYPTO_ONLY", False)]   # 크립토 전용 시그널 제외
    events, ongoing = _detect_all(frames, dets, log, show_choch=True)
    _fill_hourly_return(events, hourly)   # 원본이 1h봉이라 따로 받을 필요가 없다
    log(f"[yfinance] 시그널 {len(events)}건 · 유지 중 {len(ongoing)}건")
    return events, ongoing, names, groups


def _collapse(events: list) -> list:
    """(종목, 시그널)별로 가장 최신 봉의 이벤트만 남긴다."""
    best = {}
    for e in events:
        k = (e.symbol, e.signal)
        if k not in best or e.bar_time > best[k].bar_time:
            best[k] = e
    return list(best.values())


def _vwap_watch_path(state_path: str) -> str:
    return os.path.join(os.path.dirname(state_path) or ".", "vwap_watch.json")


def _save_vwap_watch(state_path: str, data: dict) -> None:
    path = _vwap_watch_path(state_path)
    with open(f"{path}.tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, sort_keys=True)
    os.replace(f"{path}.tmp", path)


WATCH_MAX_AGE_H = 3             # 감시 목록이 이보다 오래됐으면(전체 스캔이 멈춤) watch도 쉰다


def run_watch(config_path: str, state_path: str, dry_run: bool = False, log=print, now=None) -> int:
    """가벼운 확인(12-25 요청: "터치하면 바로") — 전체 스캔 사이 5분마다, 감시 목록 코인만 **진행 중인 15m봉까지** 받아
    📉 세션VWAP 상단 숏을 판정하고 새로 닿은 것만 보낸다. 목록은 마지막 전체 스캔이 남긴 state/vwap_watch.json."""
    cfg = cfg_mod.load(config_path)
    s = (cfg.get("signal") or {}).get("vwap_top_short") or {}
    now = now or datetime.now(timezone.utc)
    try:
        with open(_vwap_watch_path(state_path), encoding="utf-8") as f:
            data = json.load(f)
        age_h = (now - datetime.fromisoformat(data["ts"])).total_seconds() / 3600
    except (OSError, ValueError, KeyError, TypeError):
        data, age_h = {}, 1e9
    watch, source = data.get("watch") or {}, data.get("source")
    if not s.get("enabled", False) or not watch or not source or age_h > WATCH_MAX_AGE_H:
        log(f"[watch] 건너뜀 — 감시 {len(watch)}종 · 목록 나이 {min(age_h, 9999):.1f}h")
        return 0
    p = _vwap_top_params(s)
    # 데이터 아끼기(12-25 요청): 단기선을 건드려 놓고 상단 터치만 남은 코인만 · 세션 첫 2시간은 신호가 없으니 안 받는다
    # · 연결 재사용 · 전 종목 티커는 보낼 게 있을 때만. 한 번에 ~0.05MB(전체 스캔 ~1.8MB)
    todo = [k for k, v in watch.items() if v.get("wait", True)]
    if now.hour < p.min_session_bars or not todo:
        log(f"[watch] 볼 코인 없음 — 감시 {len(watch)}종 중 대기 {len(todo)}종" + (" · 세션 초반" if todo else ""))
        return 0
    state, tls = AlertState(state_path), threading.local()

    def grab(sym):
        if not hasattr(tls, "s"):
            tls.s = requests.Session()
        try:
            return sym, data_binance.klines(tls.s, sym, source, "15m", limit=vwap_top_short.KLINE_LIMIT, include_live=True)
        except Exception as e:                  # noqa: BLE001 — 한 종목 실패가 나머지를 막지 않게
            return sym, data_binance._safe(e)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        got = dict(ex.map(grab, todo))
    frames = {k: v for k, v in got.items() if isinstance(v, pd.DataFrame) and len(v)}
    if not frames:
        log(f"[watch] 캔들을 하나도 못 받음: {next(iter(got.values()))}")
        return 1
    fresh = lambda es: [e for e in es if state.is_new(e.dedup_key)]     # noqa: E731
    sub = {k: watch[k] for k in frames}
    evs = fresh(_vwap_top_events(sub, frames, p, None, state, lambda *a: None))
    log(f"[watch] 감시 {len(watch)}종 중 대기 {len(todo)}종 확인 · 새 자리 {len(evs)}건")
    if not evs:
        return 0
    with requests.Session() as x:
        ticker = _crypto_ticker(x, source, log)
    if ticker:                                  # 🔥 지금 순위 — TOP5는 감시 목록 안에 있으니 목록끼리 다시 매긴다
        order = sorted((k for k in watch if (ticker.get(k) or {}).get("quote_volume", 0) >= p.top_min_turnover_usd),
                       key=lambda k: -ticker[k]["change_pct"])
        for k, v in watch.items():
            v["now"] = order.index(k) + 1 if k in order[:p.top_n] else None
        evs = fresh(_vwap_top_events({e.symbol: watch[e.symbol] for e in evs}, frames, p, ticker, state, log))
        if not evs:
            return 0
    msg = notify.format_events(evs, [], {}, title="📉 <b>세션VWAP 상단 숏</b>")
    if dry_run:
        log("[dry-run] 발송 생략 — 메시지 미리보기:")
        log(msg)
        return 0
    if not notify.send_telegram(msg, log=log):
        log("[telegram] 발송 실패/미설정 — 상태를 저장하지 않음(다음 확인에서 재시도)")
        return 1
    for e in evs:
        state.mark(e.dedup_key)
    state.save()
    sent_log.append(sent_log.default_path(state_path), msg, mode="watch", counts={"crypto": len(evs)}, log=log)
    return 0


ONSET_ONLY_KEEP = {"vwap_onset", "fire2", "wave_short", "box_breakout", "vwap_top_short"}


def _onset_only_cfg(cfg: dict) -> dict:
    """30분 스캔용(11-28) — 🟢상승초입(💥 되돌림·3파 확정)만 남기고 나머지 시그널·순위표·커뮤니티는 끈다."""
    import copy
    c = copy.deepcopy(cfg)
    for k, v in (c.get("signal") or {}).items():
        if isinstance(v, dict) and k not in ONSET_ONLY_KEEP:
            v["enabled"] = False
    lb = (c.get("signal") or {}).get("leader_break")
    if isinstance(lb, dict):
        lb["board_only"] = True             # 12-02 — 30분 스캔에도 📈 순위표는 보낸다(티커만)
    return c


def run(config_path: str, state_path: str, only: str | None = None,
        dry_run: bool = False, intrabar: bool = False, log=print, onset_only: bool = False) -> int:
    cfg = cfg_mod.load(config_path)
    if onset_only:
        cfg = _onset_only_cfg(cfg)
        intrabar = True
        log("[run] 상승초입 전용 스캔(30분) — 다른 시그널·순위표·커뮤니티 끔")
    # 시장별로 파라미터가 갈리는 시그널이 있어 목록을 따로 만든다
    crypto_detectors = cfg_mod.detectors(cfg, crypto=True)
    yf_detectors = cfg_mod.detectors(cfg)
    state = AlertState(state_path)
    errors = []
    if intrabar:
        only = "crypto"                     # 인트라바는 크립토 전용

    crypto_events, crypto_ongoing, crypto_board = [], [], []
    yf_events, yf_ongoing, yf_names, yf_groups = [], [], {}, {}
    if only in (None, "crypto"):
        try:
            crypto_events, crypto_ongoing, crypto_board = scan_crypto(
                cfg, crypto_detectors, log, intrabar=intrabar, state=state)
        except Exception as e:                      # noqa: BLE001 — 한쪽 실패가 다른 쪽을 막지 않게
            errors.append(f"crypto: {e}")
            log(f"[binance] 크립토 스캔 실패: {e}")
    if only in (None, "etf"):
        try:
            yf_events, yf_ongoing, yf_names, yf_groups = scan_yfinance(cfg, yf_detectors, log)
        except Exception as e:                      # noqa: BLE001
            errors.append(f"etf: {e}")
            log(f"[etf] ETF·주식 스캔 실패: {e}")

    # 커뮤니티 칸은 **마감 스캔(4시간마다)에서만** 모은다. 사람 얘기는 한 시간
    # 만에 바뀌지 않는데 인트라바까지 긁으면 요청만 네 배가 되고, 알림에도
    # 같은 줄이 네 번 실린다.
    community = {}
    if not intrabar:
        try:
            community = _scan_community(cfg, log)
        except Exception as e:                      # noqa: BLE001 — 부가 정보다
            log(f"[community] 수집 실패: {e}")

    # 주도주 상위권 등재 이력은 알림 유무와 무관하게 매 스캔 남긴다 —
    # 알림이 나갈 때만 저장하면 조용한 스캔에서 추적 창이 끊긴다.
    if not dry_run:
        state.save()
        if getattr(state, "vwap_watch", None):
            _save_vwap_watch(state_path, state.vwap_watch)

    def grp(ev):
        return yf_groups.get(ev.symbol, "etf")

    fresh_crypto = [e for e in crypto_events if state.is_new(e.dedup_key)]
    fresh_yf = [e for e in yf_events if state.is_new(e.dedup_key)]
    skipped = (len(crypto_events) - len(fresh_crypto)) + (len(yf_events) - len(fresh_yf))
    if skipped:
        log(f"[state] 이미 알림 보낸 {skipped}건 제외")
    # 🔥만 보기(notify.fire_only) — 파동·상승초입·⚡의 🔥 줄과 항상 싣는 칸
    # (notify.always_show — 🚀급등봉·🔻하락 CHoCH)만 알린다.
    # ⚡ 24h 상승률 TOP(board_top=5) 순위표는 그대로 싣는다.
    # 뺀 줄은 상태에 안 남긴다: ⚡ 24h 재알림 금지가 🔥 없는 진입에 소모되면 그 뒤
    # 🔥가 붙은 진입이 하루 동안 막힌다. 대신 요약을 sent_log에 남겨 나중에 🔥 줄과
    # 성적을 비교할 수 있게 한다.
    hidden, title = [], None
    ncfg = cfg.get("notify") or {}
    fire_mode = bool(ncfg.get("fire_only", False))
    always = tuple(ncfg.get("always_show", notify.ALWAYS_SIGNALS))
    if fire_mode:
        keep = notify.fire_only(fresh_crypto, always)
        kept = {id(e) for e in keep}
        hidden = [e for e in _collapse(fresh_crypto + fresh_yf) if id(e) not in kept]
        fresh_crypto, fresh_yf = keep, []
        crypto_ongoing = notify.fire_only(crypto_ongoing, always)
        yf_ongoing, community = [], {}
        if hidden:
            log(f"[notify] 🔥만 보기 — 🔥·{' · '.join(always)} 아닌 새 줄 {len(hidden)}건 알림에서 뺌")
    # 추적 줄(↳) 빼기(notify.hide_holds, 10-11 요청: "상승초입 막 다 온다") — 시그널 이름 또는
    # `시그널:stage`. 10일 추적(상태)은 그대로 — 🧱·🎯 같은 • 알림은 계속 난다.
    hide = tuple(ncfg.get("hide_holds") or ())
    if hide:
        n0 = len(crypto_ongoing)
        crypto_ongoing = [e for e in crypto_ongoing if notify._always_key(e, hide) is None]
        if n0 != len(crypto_ongoing):
            log(f"[notify] 추적 줄 {n0 - len(crypto_ongoing)}건 뺌 ({' · '.join(hide)})")
    # ⚡ 감시 종목은 이 사건만(notify.leader_only_triggers, 10-11 요청: "눌림목타점만, 너무 많아서").
    # ⚡ 새 줄은 그 사건이 있는 것만, ⚡ 추적 줄은 뺀다. 24h 순위표(TOP 5)는 싣는다(10-12 요청).
    only = tuple((cfg.get("notify") or {}).get("leader_only_triggers") or ())
    if only:
        def _hit(e):
            return any(t in only for t in (e.detail.get("triggers") or ()))
        drop = [e for e in fresh_crypto if e.signal == "leader_break" and not _hit(e)]
        if drop:
            dropped = {id(e) for e in drop}
            hidden += [e for e in _collapse(drop) if id(e) not in {id(h) for h in hidden}]
            fresh_crypto = [e for e in fresh_crypto if id(e) not in dropped]
        crypto_ongoing = [e for e in crypto_ongoing if e.signal != "leader_break"]
        if drop:
            log(f"[notify] ⚡ {'·'.join(only)}만 — 그 밖의 ⚡ 새 줄 {len(drop)}건 알림에서 뺌")
    # 같은 종목·같은 시그널이 grace 소급으로 두 봉에서 잡히면 최신 봉만 표시
    # (상태에는 둘 다 기록해 다음 실행에서 재등장하지 않게 한다)
    show_crypto = _collapse(fresh_crypto)
    show_etf = [e for e in _collapse(fresh_yf) if grp(e) == "etf"]
    show_stock = [e for e in _collapse(fresh_yf) if grp(e) == "stock"]

    if not fresh_crypto and not fresh_yf:
        log("새 시그널 없음")
        if hidden and not dry_run:
            sent_log.append(sent_log.default_path(state_path), "", mode="hidden",
                            hidden=sent_log.hidden_rows(hidden), log=log)
        # 시그널이 없어도 커뮤니티 칸은 4시간마다 보낸다 — 그게 이 칸을 만든
        # 이유다. 유지 중 목록까지 딸려 나가면 조용한 스캔이 긴 알림으로
        # 바뀌므로, 여기서는 **커뮤니티 칸만** 따로 만들어 보낸다.
        # 24h 상승률 순위표는 새 시그널이 없어도 매번 보낸다(notify.board_always, 10-13 요청)
        # 30분 스캔(11-28~)에서는 순위표만 나가는 메시지는 정시 실행(:00~:29)에만 — 30분마다 오면 시끄럽다
        board_now = pd.Timestamp.now(tz="UTC").minute < int(ncfg.get("board_minute_before", 60))
        if ncfg.get("board_close_only", False):     # 12-25(요청) 순위표만 나가는 메시지는 4시간 마감 스캔에서만
            board_now = not intrabar
        if crypto_board and ncfg.get("board_always", False) and board_now:
            msg = notify.format_events([], [], {}, crypto_board=crypto_board, community=community,
                                       title="📈 <b>24h 상승률 TOP</b>")
            if dry_run:
                log("[dry-run] 발송 생략 — 순위표 미리보기:")
                log(msg)
            elif notify.send_telegram(msg, log=log):
                sent_log.append(sent_log.default_path(state_path), msg,
                                mode="board", counts={})
        elif community:
            msg = notify.format_events([], [], {}, community=community)
            if dry_run:
                log("[dry-run] 발송 생략 — 커뮤니티 칸 미리보기:")
                log(msg)
            elif notify.send_telegram(msg, log=log):
                sent_log.append(sent_log.default_path(state_path), msg,
                                mode="community", counts={})
        return 1 if errors else 0

    # '유지 중' 목록 — 이번에 새로 알리는 (종목, 시그널)은 신규 섹션에 있으므로 제외
    fresh_keys = {(e.symbol, e.signal) for e in fresh_crypto + fresh_yf}
    hold_crypto = [e for e in crypto_ongoing if (e.symbol, e.signal) not in fresh_keys]
    hold_yf = [e for e in yf_ongoing if (e.symbol, e.signal) not in fresh_keys]
    hold_etf = [e for e in hold_yf if grp(e) == "etf"]
    hold_stock = [e for e in hold_yf if grp(e) == "stock"]

    if fire_mode:
        title = notify.fire_only_title(show_crypto + hold_crypto, always)
    msg = notify.format_events(show_crypto, show_etf, yf_names, hold_crypto, hold_etf,
                               events_stocks=show_stock, ongoing_stocks=hold_stock,
                               crypto_board=crypto_board, community=community,
                               title=title)
    if dry_run:
        log("[dry-run] 발송 생략 — 메시지 미리보기:")
        log(msg)
        return 1 if errors else 0

    sent = notify.send_telegram(msg, log=log)
    if sent:
        # 발송이 확인된 경우에만 기록 — 실패/미설정 시그널은 다음 스캔에서 재시도
        for ev in fresh_crypto + fresh_yf:
            state.mark(ev.dedup_key)
        state.save()
        # 보낸 메시지 원문도 남긴다 — 상태 파일엔 종목·시그널·봉시각만 남아서
        # 나중에 "그때 알림이 뭐라고 왔었지"를 되짚을 수가 없다. 30일 경과분은
        # append 안에서 자동으로 정리된다.
        sent_log.append(
            sent_log.default_path(state_path), msg,
            mode="intrabar" if intrabar else "close",
            counts={"crypto": len(show_crypto), "etf": len(show_etf),
                    "stock": len(show_stock),
                    "hold": len(hold_crypto) + len(hold_yf)},
            log=log, hidden=sent_log.hidden_rows(hidden))
    else:
        errors.append("telegram: 발송 실패 또는 토큰/챗ID 미설정 — 상태 미저장, 다음 스캔에서 재시도")
        log("[telegram] 발송 실패/미설정 — 상태를 저장하지 않음(다음 4h 스캔에서 재시도)")
    return 1 if errors else 0

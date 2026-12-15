"""상승초입(15m 역배열 또는 정배열 · 종가 월 VWAP 상단밴드 근처 · 24h 플러스) 테스트."""

import numpy as np
import pandas as pd

from invest_signal import notify
from invest_signal.signals import vwap_onset as vo
from invest_signal.signals.vwap_onset import Params as _Params
from invest_signal.signals.vwap_onset import detect as _detect
from invest_signal.signals.vwap_onset import tracking as _tracking

# 아래 픽스처는 400 → 100 하락 끝이라 15m MA960(≈250)이 월 상단선(≈140)보다 위다 — 10-10에
# 넣은 '상단선 > MA960' 조건을 끄고 나머지 규칙을 본다. 그 조건은 따로 테스트한다.


def Params(**kw):
    kw.setdefault("upper_above_ma", None)
    kw.setdefault("bear_mode", "align")        # 아래 픽스처는 예전 240<480<960 역배열 기준
    return _Params(**kw)


def detect(df15, df4h, symbol, params=None):
    return _detect(df15, df4h, symbol, params or Params())


def tracking(df15, df4h, symbol, params=None):
    return _tracking(df15, df4h, symbol, params or Params())


def _f15(closes, start="2026-09-05"):
    """15m 프레임 — 달 중순에 두어 월 앵커 밴드가 충분히 쌓인 뒤를 본다."""
    idx = pd.date_range(start, periods=len(closes), freq="15min", tz="UTC")
    c = pd.Series(closes, index=idx, dtype=float)
    return pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999,
                         "Close": c, "Volume": 1000.0}, index=idx)


def _f4h(center=130.0, swing=10.0, earlier=None):
    """center ± swing를 번갈아 찍는 4h 프레임(7월 1일부터 ≈4달).

    값이 둘뿐이고 거래량이 같으니 월 VWAP은 center, σ는 swing — 월 상단밴드가
    **center + swing**(기본 140)이다. earlier를 주면 해당 월 이전 달들은 그
    값으로 채운다(분기 밴드를 월 밴드와 따로 놀게 할 때).
    """
    idx = pd.date_range("2026-07-01", periods=700, freq="4h", tz="UTC")
    alt = np.where(np.arange(len(idx)) % 2 == 0, center - swing, center + swing)
    if earlier is not None:
        alt = np.where(idx.month < earlier[0], earlier[1], alt)
    price = pd.Series(alt, index=idx, dtype=float)
    return pd.DataFrame({"Open": price, "High": price, "Low": price,
                         "Close": price, "Volume": 1000.0}, index=idx)


def _upper(df15, df4h):
    """15m 마지막 봉이 보는 월 상단밴드."""
    return float(vo._band_on_15m(df15, df4h, "M", 1.0).upper.iloc[-1])


def _bear(n=1100, rise=150, start="2026-09-05"):
    """MA240 < MA480 < MA960 — 400에서 100까지 내려왔다가 105로 살짝 반등.

    끝이 밴드(≈140)보다 한참 아래라 그대로는 ②가 안 선다. 꼬리를 밴드
    근처로 덮어 쓰면 24h(96봉 전 ≈102 대비)가 플러스가 되어 ③도 선다.
    반등이 작아 긴 선들의 역배열은 그대로다.
    """
    return _f15(np.concatenate([np.linspace(400.0, 100.0, n - rise),
                                np.linspace(100.0, 105.0, rise)]), start)


def _bull(n=1100):
    """MA120 > MA240 > MA480 — 20에서 60으로 오른다(밴드보다 한참 아래).

    꼬리를 밴드 근처로 **올리면** 짧은 선이 더 올라가 정배열이 유지된다.
    """
    return _f15(np.linspace(20.0, 60.0, n))


def _tail(df, value, tail=1):
    df = df.copy()
    df.iloc[-tail:, df.columns.get_loc("Close")] = value
    return df


def _stack(df, periods):
    c = df["Close"]
    return [c.rolling(k).mean().iloc[-1] for k in periods]


def test_fixture_band():
    assert abs(_upper(_bear(), _f4h()) - 140.0) < 0.5


def test_bearish_near_the_month_band_fires():
    df4h = _f4h()
    up = _upper(_bear(), df4h)
    got = detect(_tail(_bear(), up), df4h, "XUSDT")
    assert len(got) == 1
    d = got[0].detail
    assert d["label"] == "상승초입"
    assert d["trend"] == "역배열"
    assert d["near_band"] == "M" and abs(d["band_dist"]) < 1e-9
    assert d["ret_24h"] > 0 and d["ret_7d"] is not None


def test_bullish_near_the_month_band_fires():
    """정배열도 **또는**으로 통과한다."""
    df4h = _f4h()
    up = _upper(_bull(), df4h)
    df15 = _tail(_bull(), up * 1.01)
    a, b, c = _stack(df15, (120, 240, 480))
    assert a > b > c
    got = detect(df15, df4h, "XUSDT")
    assert len(got) == 1
    d = got[0].detail
    assert d["trend"] == "정배열"
    assert detect(df15, df4h, "XUSDT", Params(bull_enabled=False)) == []   # 10-11 — 역배열 자리만
    assert 0 < d["band_dist"] <= 0.02


def test_far_from_the_band_does_not_fire():
    df4h = _f4h()
    up = _upper(_bear(), df4h)
    assert detect(_tail(_bear(), up * 1.05), df4h, "XUSDT") == []
    assert detect(_tail(_bear(), up * 0.95), df4h, "XUSDT") == []
    assert detect(_bear(), df4h, "XUSDT") == []


def test_tolerance_is_configurable():
    df4h = _f4h()
    up = _upper(_bear(), df4h)
    df15 = _tail(_bear(), up * 1.03)
    assert detect(df15, df4h, "XUSDT") == []
    assert len(detect(df15, df4h, "XUSDT", Params(near_pct=0.04))) == 1


def test_quarter_band_no_longer_matters():
    """'월 상단 > 분기 상단' 조건은 뺐다 — 분기 상단이 더 높아도 알린다."""
    df4h = _f4h(earlier=(9, 300.0))       # 7·8월이 훨씬 높아 분기 상단 > 월 상단
    q = float(vo.anchored_vwap_bands(df4h, "Q", 1.0)[2].loc[:"2026-09-16"].iloc[-1])
    up = _upper(_bear(), df4h)
    assert q > up
    assert len(detect(_tail(_bear(), up), df4h, "XUSDT")) == 1


def test_first_month_of_quarter_still_fires():
    """10월 — 월과 분기가 같은 날 시작해도 월 상단만 보니 알림이 나온다."""
    df4h = _f4h()
    df15 = _bear(start="2026-10-08")
    up = _upper(df15, df4h)
    assert len(detect(_tail(df15, up), df4h, "XUSDT")) == 1


def test_month_start_guard_skips_band_hugging_vwap():
    """월초처럼 상단밴드가 VWAP에 붙어 있으면(±2% 구간이 VWAP을 품음) 안 본다."""
    tight = _f4h(swing=1.0)               # 상단 131 · VWAP 130
    up = _upper(_bear(), tight)
    df15 = _tail(_bear(), up)
    assert detect(df15, tight, "XUSDT") == []
    assert len(detect(df15, tight, "XUSDT", Params(band_gap=False))) == 1


def test_mixed_alignment_does_not_fire():
    """역배열도 정배열도 아니면(혼조) 밴드 근처여도 안 알린다."""
    df4h = _f4h()
    up = _upper(_bear(), df4h)
    arr = np.concatenate([np.linspace(50.0, 300.0, 1000),
                          np.linspace(300.0, up, 100)])
    df15 = _f15(arr)
    s120, s240, s480, s960 = _stack(df15, (120, 240, 480, 960))
    assert not (s120 > s240 > s480)
    assert not (s240 < s480 < s960)
    p = Params(min_ret_24h=None)            # 끝이 내려오는 모양이라 ③은 뺀다
    assert detect(df15, df4h, "XUSDT", p) == []
    assert tracking(df15, df4h, "XUSDT", p) is None


def test_only_the_entry_bar_fires():
    """상태 조건이라 매 스캔 다시 알리면 같은 말을 반복한다 — 진입 봉만."""
    df4h = _f4h()
    up = _upper(_bear(), df4h)
    df15 = _tail(_bear(), up, tail=3)
    got = detect(df15, df4h, "XUSDT")
    assert len(got) == 1 and got[0].bar_time == df15.index[-3]


def test_reentry_within_rearm_window_is_tracked_not_realerted():
    """±2% 경계에서 깜빡이는 종목 — 24h 안에 다시 들어오면 새로 안 알린다."""
    df4h = _f4h()
    up = _upper(_bear(), df4h)
    df15 = _bear()
    col = df15.columns.get_loc("Close")
    df15.iloc[-30:-20, col] = up         # 들어왔다가
    df15.iloc[-3:, col] = up             # 나갔다(원래 값 ≈105) 다시 들어옴
    assert detect(df15, df4h, "XUSDT") == []
    held = tracking(df15, df4h, "XUSDT")
    assert held is not None
    assert held.detail["in_bars"] == 30          # 처음 들어온 봉부터 잰다
    assert held.detail["in_capped"] is False

    # rearm을 끄면(1봉) 다시 들어온 봉이 새 알림이 된다
    got = detect(df15, df4h, "XUSDT", Params(rearm_bars=1))
    assert len(got) == 1 and got[0].bar_time == df15.index[-3]


def test_tracking_holds_while_inside_but_not_right_after_entry():
    """방금 들어온 건은 신규 줄이 맡는다 — 같은 봉이 두 칸에 실리면 안 된다."""
    df4h = _f4h()
    up = _upper(_bear(), df4h)
    assert tracking(_tail(_bear(), up, tail=2), df4h, "XUSDT") is None

    held = tracking(_tail(_bear(), up, tail=20), df4h, "XUSDT")
    assert held is not None
    assert held.detail["in_bars"] == 20
    assert held.detail["in_capped"] is False
    assert held.detail["last_price"] == up


def test_bearish_dwell_is_capped_at_ma960_warmup():
    """1,000봉이면 MA960은 마지막 41봉만 선다 — 그 앞은 역배열을 못 잰다."""
    df4h = _f4h()
    up = _upper(_bear(1000), df4h)
    held = tracking(_tail(_bear(1000), up, tail=60), df4h, "XUSDT")
    assert held is not None
    assert held.detail["trend"] == "역배열"
    assert held.detail["in_bars"] == 41
    assert held.detail["in_capped"] is True
    assert notify._dwell_tag(held.detail) == "10h+째"


def test_falling_into_the_band_does_not_fire():
    """③ 24h 동안 밀려 내려와 밴드에 걸린 종목은 '초입'이 아니다."""
    df4h = _f4h()
    up = _upper(_bear(), df4h)
    df15 = _tail(_bear(), up)
    df15.iloc[-97, df15.columns.get_loc("Close")] = up * 1.08   # 24h 전엔 더 위
    assert detect(df15, df4h, "XUSDT") == []
    got = detect(df15, df4h, "XUSDT", Params(min_ret_24h=-0.10))
    assert len(got) == 1 and got[0].detail["ret_24h"] < 0
    assert len(detect(df15, df4h, "XUSDT", Params(min_ret_24h=None))) == 1


def test_scanner_drops_lines_whose_ticker_24h_is_negative():
    """판정은 15m 96봉 기준이라도, 줄에 찍힐 티커 24h가 마이너스면 뺀다."""
    from invest_signal import scanner
    df4h = _f4h()
    up = _upper(_bear(), df4h)
    df15 = _tail(_bear(), up)
    cfg = {"signal": {"vwap_onset": {"enabled": True, "upper_above_ma": None,
                                     "bear_mode": "align"}}}
    rising = {"XUSDT": {"quote_volume": 5e6, "change_pct": 0.03}}
    falling = {"XUSDT": {"quote_volume": 5e6, "change_pct": -0.004}}
    logs = []
    ev, _ = scanner._scan_vwap_onset(cfg, {"XUSDT": df15}, {"XUSDT": df4h},
                                     rising, logs.append)
    assert len(ev) == 1 and ev[0].detail["gain_24h"] == 0.03
    ev, _ = scanner._scan_vwap_onset(cfg, {"XUSDT": df15}, {"XUSDT": df4h},
                                     falling, logs.append)
    assert ev == []
    assert "24h 하락 1건 제외" in logs[-1]


def test_short_history_is_skipped():
    """정배열(MA480)조차 안 서면 판정 자체가 불가능하다."""
    df4h = _f4h()
    up = _upper(_bull(400), df4h)
    assert detect(_tail(_bull(400), up), df4h, "XUSDT") == []


def test_missing_4h_frame_is_skipped():
    assert detect(_tail(_bear(), 140.0), None, "XUSDT") == []


def test_band_is_carried_onto_15m_bars():
    """4h 밴드를 15m 인덱스에 계단식으로 얹는다 — 4시간에 한 번 갱신된다."""
    df15, df4h = _bear(), _f4h()
    band = vo._band_on_15m(df15, df4h, "M", 1.0)
    assert band is not None and not band.upper.isna().all()
    assert band.index.equals(df15.index)
    assert (band.upper >= band.vwap).all()


def test_line_shows_alignment_and_band_distance():
    d = {"trend": "정배열", "near_band": "M", "band_dist": -0.008}
    assert notify._band_tags(d) == ["↑정배열", "월상단 -0.8%"]
    d = {"trend": "역배열", "near_band": "M", "band_dist": 0.011}
    assert notify._band_tags(d) == ["↓역배열", "월상단 +1.1%"]
    assert notify._band_tags({}) == []


def test_dwell_tag():
    assert notify._dwell_tag({"in_bars": 16}) == "4h째"
    assert notify._dwell_tag({"in_bars": 144}) == "1.5일째"
    assert notify._dwell_tag({"in_bars": 41, "in_capped": True}) == "10h+째"


def test_fire_needs_1h_ignition_and_not_extended():
    """🔥 1h MA20 대비 +4% 이상 · 7일 저점 대비 +25% 이내."""
    from types import SimpleNamespace as NS
    assert vo.fire(NS(ma1h20=0.05, from_7d_low=0.10)) is True
    assert vo.fire(NS(ma1h20=0.03, from_7d_low=0.10)) is False
    assert vo.fire(NS(ma1h20=0.05, from_7d_low=0.40)) is False      # 이미 달린 종목
    assert vo.fire(NS(ma1h20=float("nan"), from_7d_low=0.1)) is None
    assert vo.fire(NS(ma1h20=0.05, from_7d_low=0.1), Params(fire_enabled=False)) is None


def test_detail_carries_fire_flag():
    df4h = _f4h()
    up = _upper(_bear(), df4h)
    got = detect(_tail(_bear(), up), df4h, "XUSDT")
    assert len(got) == 1 and "fire" in got[0].detail


def test_upper_band_must_be_above_ma960():
    """10-10 — 월 VWAP 상단선이 15m MA960 위여야 한다. 하락 끝(MA960 ≈ 250 > 상단 140)은 안 뜬다."""
    df4h = _f4h()
    up = _upper(_bear(), df4h)
    df15 = _tail(_bear(), up)
    assert _stack(df15, (960,))[0] > up
    assert len(detect(df15, df4h, "XUSDT")) == 1                         # 조건 끄면 뜬다
    assert _detect(df15, df4h, "XUSDT", _Params(bear_mode="align")) == []  # 960 — 안 뜬다
    # 정배열(20 → 60, MA960 ≈ 40)은 상단선(≈140)이 MA960 위라 그대로 뜬다
    bull = _tail(_bull(), _upper(_bull(), df4h) * 1.01)
    assert len(_detect(bull, df4h, "XUSDT", _Params(bear_mode="align"))) == 1


def test_bear_band_close_between_240_and_upper_with_long_st_flip():
    """10-11 최종 — 역배열 쪽: 15m MA240 < 종가 < 월 VWAP 상단선 + 15m 장기 수트(30×6) 최근 상승 전환
    (30m로도 볼 수 있다)."""
    from invest_signal.indicators import supertrend_full
    c = np.r_[np.linspace(300.0, 100.0, 900), np.linspace(100.0, 120.0, 200)]
    df15 = _f15(c)
    upper = pd.Series(125.0, index=df15.index)
    ma240 = df15.Close.rolling(240).mean().iloc[-1]
    assert ma240 < df15.Close.iloc[-1] < 125.0
    f30 = df15.resample("30min").agg({"Open": "first", "High": "max", "Low": "min",
                                      "Close": "last", "Volume": "sum"})
    d = supertrend_full(f30, 30, 6.0)["dir"].to_numpy()
    flips = [i for i in range(1, len(d)) if d[i] > 0 and d[i - 1] < 0]
    assert d[-1] > 0 and flips
    age = len(d) - 1 - flips[-1]
    P30 = dict(bear_st_tf="30m")
    ok, known = vo._between(df15, _Params(bear_st_flip_bars=age + 1, **P30), upper)
    assert ok.iloc[-1] and known.iloc[-1]
    assert not vo._between(df15, _Params(bear_st_flip_bars=max(1, age - 1), **P30), upper)[0].iloc[-1]
    # 기본은 15m 장기 수트(10-11 최종)
    d15 = supertrend_full(df15, 30, 6.0)["dir"].to_numpy()
    f15 = [i for i in range(1, len(d15)) if d15[i] > 0 and d15[i - 1] < 0]
    age15 = len(d15) - 1 - f15[-1]
    assert _Params().bear_st_tf == "15m"
    assert vo._between(df15, _Params(bear_st_flip_bars=age15 + 1), upper)[0].iloc[-1]
    assert not vo._between(df15, _Params(bear_st_flip_bars=max(1, age15 - 1)), upper)[0].iloc[-1]
    # 종가가 상단선 위면 사이가 아니다
    assert not vo._between(df15, _Params(bear_st_flip_bars=0),
                           pd.Series(110.0, index=df15.index))[0].iloc[-1]
    # 상단선 대신 MA960(예전 설정)도 그대로 된다
    assert vo._between(df15, _Params(bear_st_flip_bars=0, bear_upper=960))[0].iloc[-1] == bool(
        ma240 < df15.Close.iloc[-1] < df15.Close.rolling(960).mean().iloc[-1])


def test_near_disabled_lets_bear_band_rows_far_below_upper(monkeypatch):
    """10-11 — near_enabled false면 역배열 자리(240 < 종가 < 월상단)는 상단 ±2%를 안 본다."""
    c = np.r_[np.linspace(300.0, 100.0, 900), np.linspace(100.0, 120.0, 200)]
    df15 = _f15(c)
    band = pd.DataFrame({"upper": 150.0, "vwap": 100.0}, index=df15.index)   # 종가 120 = 상단 −20%
    monkeypatch.setattr(vo, "_band_on_15m", lambda *a: band)
    yes = pd.Series(True, index=df15.index)
    monkeypatch.setattr(vo, "_between", lambda *a: (yes, yes))
    df4h = _f4h()
    p = _Params(upper_above_ma=None, min_ret_24h=None)
    assert not vo._state(df15, df4h, p).ok.iloc[-1]
    assert vo._state(df15, df4h, _Params(upper_above_ma=None, min_ret_24h=None,
                                         near_enabled=False, bull_enabled=False)).ok.iloc[-1]


# ── 💥 거래량 폭증(11-25) ─────────────────────────────────────────

def _burst_frame(n=300, spikes=(), price=1.0):
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    v = np.full(n, 1_000.0)
    for t in spikes:
        v[t] = 20_000.0                       # 20배 · 봉 대금 ≈ $20k
    return pd.DataFrame({"Open": price, "High": price, "Low": price, "Close": price,
                         "Volume": v}, index=idx)


def _fake_state(df, ok):
    return pd.DataFrame({"close": df["Close"], "ok": ok, "bear": ok, "dist": -0.1,
                         "upper": 1.1, "ret_24h": 0.0, "ret_7d": 0.0,
                         "ma1h20": 0.0, "from_7d_low": 0.0}, index=df.index)


def _bp(**kw):
    base = dict(burst_enabled=True, burst_vol_mult=10.0, burst_min_bar_usd=10_000,
                burst_min_turnover_usd=0)
    base.update(kw)
    return vo.Params(**base)


def test_burst_fires_inside_onset_zone(monkeypatch):
    df = _burst_frame(spikes=(298,))
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    got = vo.bursts(df, df, "XUSDT", _bp())
    assert [e.bar_time for e in got] == [df.index[298]]
    e = got[0]
    assert e.detail["stage"] == vo.BURST_STAGE and e.detail["burst_vol_mult"] >= 19
    assert e.dedup_key.endswith("|거래량폭증")
    assert "💥폭증 20배" in " ".join(notify._band_tags(e.detail))


def test_burst_needs_zone_bar_usd_and_enabled(monkeypatch):
    df = _burst_frame(spikes=(298,))
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, False))
    assert vo.bursts(df, df, "XUSDT", _bp()) == []
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    assert vo.bursts(df, df, "XUSDT", _bp(burst_min_bar_usd=50_000)) == []
    assert vo.bursts(df, df, "XUSDT", _bp(burst_enabled=False)) == []


def test_burst_rearm_blocks_repeat_within_a_day(monkeypatch):
    df = _burst_frame(spikes=(250, 298))      # 48봉(12h) 간격 — 두 번째는 안 나간다
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    assert vo.bursts(df, df, "XUSDT", _bp()) == []
    assert len(vo.bursts(df, df, "XUSDT", _bp(burst_rearm_bars=24))) == 1


def test_burst_blocked_by_day_turnover_does_not_eat_rearm(monkeypatch):
    # 250봉 폭증은 24h 대금 하한에 걸리고(그땐 대금이 얇다) 298봉 폭증은 넘는다 — 298봉이 나가야 한다
    df = _burst_frame(spikes=(250, 298))
    df.iloc[251:298, df.columns.get_loc("Volume")] = 3_000.0     # 그 사이 대금이 차오른다
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    df.iloc[298, df.columns.get_loc("Volume")] = 60_000.0          # 직전 평균(≈2.5k)의 20배 넘게
    got = vo.bursts(df, df, "XUSDT", _bp(burst_min_turnover_usd=150_000))
    assert [e.bar_time for e in got] == [df.index[298]]


def test_onset_grade_good_and_weak():
    n = 1000
    idx = pd.date_range("2026-11-01", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 100.0)
    v = np.full(n, 1000.0)
    flat = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": v}, index=idx)
    assert vo.grade(flat, n - 1) == vo.WEAK          # 거래량 그대로 · 24h 고저폭 0.2%
    hot = flat.copy()
    hot.iloc[-96:, hot.columns.get_loc("Volume")] = 3000.0   # 24h 대금 ↑(7일 평균의 1.32배+)
    hot.iloc[-3, hot.columns.get_loc("Volume")] = 40000.0    # 최근 4h 안 거래량 7배+
    assert vo.grade(hot, n - 1) == vo.GOOD
    assert vo.grade(flat, 100) is None                # 이력 부족


def test_burst_grade_b_rule():
    n = 1000
    idx = pd.date_range("2026-11-01", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 100.0)
    v = np.full(n, 1000.0)
    df = pd.DataFrame({"Open": c, "High": c * 1.05, "Low": c * 0.95, "Close": c, "Volume": v}, index=idx)
    df.iloc[-96:, df.columns.get_loc("Volume")] = 2000.0      # 24h 대금 = 7일 평균의 ~2배
    assert vo.burst_grade(df, n - 1, -0.10) == vo.GOOD
    assert vo.burst_grade(df, n - 1, -0.01) is None          # 월상단에 너무 붙음
    df.iloc[-96:, df.columns.get_loc("Volume")] = 1100.0      # 대금 급증 아님
    assert vo.burst_grade(df, n - 1, -0.10) is None


def test_good_grade_sorts_first_weak_last():
    from invest_signal.signals import SignalEvent
    t = pd.Timestamp("2026-11-27", tz="UTC")
    mk = lambda s, dist, g: SignalEvent(symbol=s, signal="vwap_onset", bar_time=t, price=1.0,
                                        detail={"label": "상승초입", "ma960_dist": dist, "grade": g})
    evs = [mk("AUSDT", -0.02, None), mk("BUSDT", 0.03, vo.GOOD), mk("CUSDT", 0.01, vo.WEAK), mk("DUSDT", 0.02, None)]
    got = [e.symbol for e in sorted(evs, key=notify._new_order)]
    assert got[0] == "BUSDT" and got[-1] == "CUSDT"


def test_burst_needs_1h_long_st_up(monkeypatch):
    df = _burst_frame(spikes=(298,))
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    monkeypatch.setattr(vo, "_st1h_up", lambda d: np.zeros(len(d), bool))
    assert vo.bursts(df, df, "XUSDT", _bp(burst_need_1h_st=True)) == []
    monkeypatch.setattr(vo, "_st1h_up", lambda d: np.ones(len(d), bool))
    assert len(vo.bursts(df, df, "XUSDT", _bp(burst_need_1h_st=True))) == 1


def test_blocked_burst_does_not_eat_rearm_for_1h_filter(monkeypatch):
    df = _burst_frame(spikes=(250, 298))
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    up = np.zeros(len(df), bool); up[290:] = True          # 250봉 폭증 땐 1h 장기 수트 하락 → 298봉에서 나간다
    monkeypatch.setattr(vo, "_st1h_up", lambda d: up)
    got = vo.bursts(df, df, "XUSDT", _bp(burst_need_1h_st=True))
    assert [e.bar_time for e in got] == [df.index[298]]


def test_pullback_alert_on_first_382_retrace(monkeypatch):
    n = 300
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 100.0)
    v = np.full(n, 1000.0)
    c[290] = 106.0; v[290] = 20000.0          # 💥
    c[291:293] = [110.0, 110.0]                # 1파 고점 110(1파 시작 ≈ 99.9)
    c[293:] = 105.0                            # 1파의 ~49% 되돌림
    df = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": v}, index=idx)
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    p = _bp(burst_pullback=0.382, grace_bars=4)
    assert vo.pullbacks(df.iloc[:292], df, "XUSDT", p) == []            # 아직 안 내려옴
    ev = vo.pullbacks(df.iloc[:294], df, "XUSDT", p)
    assert len(ev) == 1 and ev[0].bar_time == idx[293]
    d = ev[0].detail
    assert d["stage"] == vo.PULLBACK_STAGE and 0.38 <= d["retrace"] < 0.6 and set(d["levels"]) == {"38.2", "50", "61.8", "78.6"}
    assert vo.pullbacks(df.iloc[:299], df, "XUSDT", p) == []            # 지나간 건 안 낸다
    line = " ".join(notify._band_tags(d))
    assert "↩️💥되돌림" in line and "무효" not in line and "61.8%" not in line   # 11-30 — 자리·무효선 안 적음
    assert "💥폭증 20배" in line                                          # 12-01 — 폭증 배수 표시
    assert vo.pullbacks(df.iloc[:294], df, "XUSDT", _bp(burst_pullback=None)) == []


def test_wave_type_rules():
    # 3파 출발 거래량 ↑ + 가점 2개(1h 장기선 근처 · 되돌림 50%+) → 🎯
    assert vo.wave_type(1.3, None, 0.03, 0.6, 20e6) == vo.TYPE_BIG
    assert vo.wave_type(1.3, -0.001, 0.10, 0.3, 3e6) is None          # 가점 1개(대금)뿐
    assert vo.wave_type(1.3, 0.0002, 0.10, 0.3, 3e6) == vo.TYPE_BIG    # 대금 + 현선갭
    # 거래량 ↓ + 현선갭 − → ⚠️
    assert vo.wave_type(0.8, -0.0005, 0.03, 0.7, 3e6) == vo.TYPE_ONE
    assert vo.wave_type(0.8, 0.0005, 0.03, 0.7, 3e6) is None
    assert vo.wave_type(0.8, None, 0.03, 0.7, 3e6) is None             # 현선갭 모르면 ⚠️ 안 매김
    assert vo.wave_type(float("nan"), None, 0.0, 0.5, 1e6) is None
    assert vo.wave_type(0.8, -0.0005, 0.2, 0.1, 50e6, 179.0) is None    # 포털 11-27 — 폭증 50배+면 ⚠️ 안 매김

def test_confirm_alert_after_burst(monkeypatch):
    n = 320
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 100.0)
    v = np.full(n, 1000.0)
    c[290] = 106.0; v[290] = 20000.0                     # 💥
    c[291:293] = [110.0, 110.0]                          # 1파 고점 ≈ 110.1
    c[293:300] = 103.5                                    # 2파 — 1파의 ~66% 되돌림
    c[300:] = 112.0                                       # 1파 고점 돌파 → 3파 확정(300봉)
    df = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": v}, index=idx)
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    p = _bp(burst_confirm=True, grace_bars=4)
    assert vo.confirms(df.iloc[:300], df, "XUSDT", p) == []
    ev = vo.confirms(df.iloc[:301], df, "XUSDT", p)
    assert len(ev) == 1 and ev[0].bar_time == idx[300]
    d = ev[0].detail
    assert d["stage"] == vo.CONFIRM_STAGE and "wave_type" in d and "v3_v2" in d and len(d["targets"]) == 3
    d["wave_type"] = vo.TYPE_BIG
    line = " ".join(notify._band_tags(d))
    assert "🎯2.618후보" in line and "3️⃣3파확정" in line and "목표 1배" in line
    assert vo.confirms(df.iloc[:301], df, "XUSDT", _bp(burst_confirm=False)) == []


def test_prior_ext_1to1_done():
    # 직전 파동 A=100 → B=110, 2파 저점 W0=105(되돌림 50%), 💥 1파 +10 → 1:1 완성(1.0배)
    lo = np.full(400, 104.0); hi = np.full(400, 106.0)
    lo[50] = 100.0; hi[150] = 110.0; lo[300] = 105.0
    lo[301:] = 105.5
    ext = vo.prior_ext(hi, lo, 300, 10.0)
    assert abs(ext - 1.0) < 1e-9 and vo._done_tag(ext) == vo.DONE_1TO1
    assert vo._done_tag(vo.prior_ext(hi, lo, 300, 17.0)) == vo.DONE_1TO1  # 1.7배까지 완성
    assert vo._done_tag(vo.prior_ext(hi, lo, 300, 20.0)) == vo.DONE_OVER  # 2배 — 숏도 금지(TAG형)
    assert vo._done_tag(vo.prior_ext(hi, lo, 300, 8.0)) == vo.DONE_1TO1  # 0.8배 — 0.786+ 완성(12-05)
    assert vo._done_tag(vo.prior_ext(hi, lo, 300, 7.0)) is None            # 0.7배 — 아직 미완성
    lo2 = lo.copy(); lo2[300] = 99.0                                       # W0가 A 아래면 새 시작
    assert vo.prior_ext(hi, lo2, 300, 10.0) is None
    hi3 = hi.copy(); hi3[150] = 104.0                                      # 직전 파동 +5% 미만
    assert vo.prior_ext(hi3, lo, 300, 10.0) is None
    lo4 = np.full(500, 104.0); hi4 = np.full(500, 106.0)                    # 직전 고점이 2일(192봉) 넘게 앞
    lo4[50] = 100.0; hi4[100] = 110.0; lo4[300] = 105.0; lo4[301:] = 105.5
    assert vo.prior_ext(hi4, lo4, 300, 10.0) is None                       # SWARMS 11-30
    lo5 = lo.copy(); lo5[300] = 101.0                                      # 2파 되돌림 90% > 78.6%
    assert vo.prior_ext(hi, lo5, 300, 10.0) is None


def test_done_1to1_line():
    from invest_signal import notify
    d = {"stage": "💥되돌림", "retrace": 0.46, "wave_start": 0.001345, "wave_top": 0.001484,
         "levels": {"38.2": 0.00143}, "prior_ext": 0.93, "done_1to1": vo.DONE_1TO1}
    tags = notify._band_tags(d)
    assert any("✅파동완성(직전파동 0.93배)" in t for t in tags)
    assert not any("무효" in t or "38.2%" in t for t in tags)            # 진입 자리는 안 적는다


def test_abc_tag_line_and_order():
    from invest_signal import notify
    from invest_signal.signals import SignalEvent
    d = {"stage": "💥되돌림", "retrace": 0.4, "wave_start": 1.0, "wave_top": 1.2,
         "levels": {"38.2": 1.12}, "abc": True, "fast1h_dist": 0.052}
    tags = notify._band_tags(d)
    assert tags[0] == "🔤ABC파동 예상(1h단기선 +5.2%)"
    assert not any("무효" in t for t in tags)                   # 11-30 — 자리·무효선 안 적음
    mk = lambda det: SignalEvent(symbol="X", signal="vwap_onset", bar_time=pd.Timestamp("2026-11-29", tz="UTC"),
                                 price=1.0, detail=det)
    assert notify._grade_first(mk({"abc": True})) < notify._grade_first(mk({"grade": "🎯2.618후보"}))



def test_pullback_abc_flag(monkeypatch):
    n = 300
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 100.0); v = np.full(n, 1000.0)
    c[290] = 106.0; v[290] = 20000.0
    c[291:293] = [110.0, 110.0]; c[293:] = 105.0
    df = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": v}, index=idx)
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    p = _bp(burst_pullback=0.382, grace_bars=4, burst_abc_min=0.04)
    monkeypatch.setattr(vo, "_fast1h", lambda d: (np.full(len(d), 100.0), np.ones(len(d))))   # 선 100 · 상승
    d = vo.pullbacks(df.iloc[:294], df, "XUSDT", p)[0].detail
    assert d["abc"] and abs(d["fast1h_dist"] - 0.05) < 1e-9                    # 105/100 = +5%
    monkeypatch.setattr(vo, "_fast1h", lambda d: (np.full(len(d), 102.0), np.ones(len(d))))   # +2.9%
    assert not vo.pullbacks(df.iloc[:294], df, "XUSDT", p)[0].detail["abc"]
    monkeypatch.setattr(vo, "_fast1h", lambda d: (np.full(len(d), 100.0), -np.ones(len(d))))  # 수트 하락
    assert not vo.pullbacks(df.iloc[:294], df, "XUSDT", p)[0].detail["abc"]


def test_buy_hold_ratio_and_line():
    from invest_signal import notify
    n = 10
    df = pd.DataFrame({"QuoteVolume": np.full(n, 100.0),
                       "TakerBuyQuote": [50, 50, 50, 50, 50, 49, 49, 49, 49, 49]},
                      index=pd.date_range("2026-11-30", periods=n, freq="15min", tz="UTC"))
    d = vo._buy_hold(df, 0, 4, 9, -0.02)
    assert abs(d["taker_w1"] - 0.5) < 1e-9 and abs(d["taker_pb"] - 0.49) < 1e-9 and d["buy_hold"]
    assert not vo._buy_hold(df, 0, 4, 9, 0.0)["buy_hold"]                  # −1%p < 0
    assert vo._buy_hold(df.drop(columns="TakerBuyQuote"), 0, 4, 9, -0.02) == {}
    df.iloc[2, 1] = np.nan
    assert vo._buy_hold(df, 0, 4, 9, -0.02) == {}                          # 옛 캐시 봉(NaN)이면 판정 안 함
    line = notify._band_tags({"stage": "💥되돌림", "retrace": 0.4, "wave_start": 1.0, "wave_top": 1.2,
                              "levels": {}, "buy_hold": True, "taker_w1": 0.492, "taker_pb": 0.486})
    assert line[0] == "💪매수유지(매수 48.6% · 1파 대비 -0.6%p)"


def test_confirm_line_has_no_done_tag():
    from invest_signal import notify
    d = {"stage": "💥3파확정", "wave_type": "🎯2.618후보", "burst_time": "2026-12-01T05:30:00+00:00",
         "wave_start": 2.419, "wave_top": 2.86, "wave1": 0.18, "retrace": 0.27, "w2_hours": 0.5,
         "targets": [3.184, 3.457, 3.898], "w2_low": 2.743, "prior_ext": 1.92, "done_1to1": vo.DONE_OVER}
    line = " ".join(notify._band_tags(d))
    assert "🎯2.618후보" in line and "파동완성" not in line                  # FOLKS 12-01


def test_reach_1to1(monkeypatch):
    # 직전 파동 100→110, 2파 105, 💥 뒤 1파가 105→115(1:1) 닿는 봉에서 🏁
    n = 400
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 104.0); v = np.full(n, 1000.0)
    c[220] = 100.0; c[260] = 110.0; c[300:] = 105.0
    c[392] = 108.0; v[392] = 20000.0                 # 💥
    c[393:396] = [111.0, 113.0, 115.5]               # 395번 봉에서 1:1(115) 넘음
    c[396:] = 115.0
    df = pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c, "Volume": v}, index=idx)
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    monkeypatch.setattr(vo, "_st1h_up", lambda d: np.ones(len(d), bool))   # 1h 장기 수트 계속 상승(깨짐 없음)
    p = _bp(burst_reach=True, grace_bars=4)
    assert vo.reaches(df.iloc[:395], df, "XUSDT", p) == []                  # 아직 1:1 전
    ev = vo.reaches(df.iloc[:396], df, "XUSDT", p)
    assert len(ev) == 1 and ev[0].bar_time == idx[395] and ev[0].detail["stage"] == vo.REACH_STAGE
    from invest_signal import notify
    assert "🏁파동 1:1 도달" in " ".join(notify._band_tags(ev[0].detail))
    assert vo.reaches(df.iloc[:396], df, "XUSDT", _bp(burst_reach=False)) == []


def test_break_start_limits_prior():
    # 1h 장기 수트가 깨진 뒤 저점부터 센다 — 깨지기 전 더 낮은 저점(A=95)은 안 쓴다
    lo = np.full(400, 104.0); hi = np.full(400, 106.0)
    lo[30] = 95.0; lo[120] = 100.0; hi[200] = 110.0; lo[300] = 105.0; lo[301:] = 105.5
    up = np.ones(400, bool); up[60:80] = False                          # 60번 봉에서 하락 전환
    assert vo._break_start(up, 300) == 60
    e_old = vo.prior_ext(hi, lo, 300, 10.0)                               # A=95 → 15
    e_new = vo.prior_ext(hi, lo, 300, 10.0, start=vo._break_start(up, 300))   # A=100 → 10
    assert e_old is None or abs(e_old - 10 / 15) < 1e-9
    assert abs(e_new - 1.0) < 1e-9


def test_h1_keeps_live_hour():
    # 진행 중 1h봉(15m 2개)은 남기고, 가운데 빠진 1h봉은 버린다(12-02 · BARD)
    idx = pd.date_range("2026-12-02 03:00", periods=10, freq="15min", tz="UTC")
    df = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": np.arange(10.0), "Volume": 1.0}, index=idx)
    h = vo._h1(df)
    assert list(h.index.strftime("%H:%M")) == ["03:00", "04:00", "05:00"] and h["Close"].iloc[-1] == 9.0
    h2 = vo._h1(df.drop(idx[5]))                                             # 04:00봉이 3개뿐 → 버림
    assert list(h2.index.strftime("%H:%M")) == ["03:00", "05:00"]


def test_wave_pos_tags():
    from invest_signal import notify
    base = {"stage": "💥되돌림", "retrace": 0.4, "wave_start": 1.0, "wave_top": 1.2, "levels": {}}
    assert notify._band_tags(base | {"wave_pos": "B"})[0] == "🅱️B파 되돌림 예상"
    assert notify._band_tags(base | {"wave_pos": "C", "prior_ext": 0.6})[0] == "⚠️C파 진행 예상(직전파동 0.60배)"
    t = notify._band_tags(base | {"wave_pos": None, "prior_ext": 1.1, "done_1to1": vo.DONE_1TO1})
    assert not any("B파" in x or "C파 진행" in x for x in t)


def test_pullback_score_line_and_order():
    from invest_signal import notify
    from invest_signal.signals import SignalEvent
    d = {"stage": "💥되돌림", "retrace": 0.42, "wave_start": 1.0, "wave_top": 1.2, "levels": {}, "wave_pos": "B",
         "score": 3, "score_parts": ["RSI", "ABC", "매수유지"], "rsi1h": 71.2, "fast1h_dist": 0.055,
         "abc": True, "buy_hold": True, "taker_w1": 0.5, "taker_pb": 0.49}
    tags = notify._band_tags(d)
    assert tags[:2] == ["🅱️B파 되돌림 예상", "⭐3파 기대 3/4(RSI1h 71 · ABC +5.5% · 매수유지)"]
    assert not any("🔤" in t or "💪" in t for t in tags)                    # 점수 안으로 합쳤다
    mk = lambda det: SignalEvent(symbol="X", signal="vwap_onset", bar_time=pd.Timestamp("2026-12-03", tz="UTC"),
                                 price=1.0, detail=det)
    assert notify._grade_first(mk({"score": 4})) < notify._grade_first(mk({"score": 2})) < notify._grade_first(mk({"score": 0}))


def test_pullback_score_parts(monkeypatch):
    n = 300
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    df = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": np.full(n, 1.15), "Volume": 1.0}, index=idx)
    monkeypatch.setattr(vo, "_rsi1h", lambda d: np.full(len(d), 70.0))
    got = vo._pullback_score(df, 299, {"abc": True, "buy_hold": False}, 1.2, 0.2, vo.Params())
    assert got["score"] == 3 and got["score_parts"] == ["RSI", "ABC", "꼬리회복"] and abs(got["close_retr"] - 0.25) < 1e-9


def test_reach_ignores_burst_bar_wick(monkeypatch):
    # 💥 봉 자신의 아래꼬리가 38.2% 아래여도 되돌림으로 치지 않는다(12-03 · MARSCOIN)
    n = 400
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 104.0); v = np.full(n, 1000.0)
    c[220] = 100.0; c[260] = 110.0; c[300:] = 105.0
    c[392] = 108.0; v[392] = 20000.0
    c[393:396] = [111.0, 113.0, 115.5]; c[396:] = 115.0
    hi = c.copy(); lo = c.copy(); lo[392] = 105.2               # 💥 봉이 아래로 길게(시작 근처까지) 찍음
    df = pd.DataFrame({"Open": c, "High": hi, "Low": lo, "Close": c, "Volume": v}, index=idx)
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    monkeypatch.setattr(vo, "_st1h_up", lambda d: np.ones(len(d), bool))
    ev = vo.reaches(df.iloc[:396], df, "XUSDT", _bp(burst_reach=True, grace_bars=4))
    assert len(ev) == 1 and ev[0].bar_time == idx[395]


def test_prior_ext_uses_true_w2():
    # B 뒤 24h 밖에서 85%까지 빠졌다가 올라온 W0 — 실제 2파 되돌림이 78.6%를 넘어 A·B는 깨진 것(12-03)
    lo = np.full(400, 104.0); hi = np.full(400, 106.0)
    lo[50] = 100.0; hi[150] = 110.0; lo[200] = 101.5; lo[300] = 105.0; lo[301:] = 105.5
    assert vo.prior_ext(hi, lo, 300, 10.0) is None
    lo[200] = 104.0
    assert abs(vo.prior_ext(hi, lo, 300, 10.0) - 1.0) < 1e-9


def test_inner_ab_needs_downtrend_touch():
    # W0 100 → A 200(하락 1h 장기선 150 돌파) → B 162(38%) → 💥 — A·B 인정(12-05 · TAKE)
    n = 60
    hi = np.full(n, 110.0); lo = np.full(n, 105.0)
    lo[5] = 100.0; hi[10] = 200.0; lo[11:] = 170.0; lo[20] = 162.0; hi[11:] = 175.0
    line = np.full(n, 150.0); up = np.zeros(n, bool)
    assert vo.inner_ab(hi, lo, 5, 50, line, up) == (200.0, 162.0)
    up[:] = True                                                            # 1h 장기 수트가 이미 상승 — 1파 안 흔들림
    assert vo.inner_ab(hi, lo, 5, 50, line, up) is None
    up[:] = False; lo[11:] = 190.0; lo[20] = 185.0                          # 되돌림 15% — 얕다
    assert vo.inner_ab(hi, lo, 5, 50, line, up) is None


def test_burst_1h_touch_ok(monkeypatch):
    n = 300
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 100.0); v = np.full(n, 1000.0); c[290] = 106.0; v[290] = 20000.0
    df = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": v}, index=idx)
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    monkeypatch.setattr(vo, "_st1h_up", lambda d: np.zeros(len(d), bool))          # 1h 장기 수트 하락
    monkeypatch.setattr(vo, "_st1h_line", lambda d: np.full(len(d), 105.0))        # 선 105 — 💥 봉 고가 106.1이 닿음
    p = _bp(burst_need_1h_st=True)
    assert not vo._burst_bars(df, df, p)[1][290]
    assert vo._burst_bars(df, df, _bp(burst_need_1h_st=True, burst_1h_touch_ok=True))[1][290]


def _early_frame(tb_leg=700.0, n=995):
    """🌱 픽스처 — 2.0→1.0 하락(120<240<480 역배열) · 횡보 · 980~989 상승(1파 고점 ≈1.122) · 992에 ~30% 되돌림."""
    c = np.r_[np.linspace(2.0, 1.0, 900), np.full(80, 1.0), np.linspace(1.01, 1.12, 10), np.full(n - 990, 1.105)]
    hi, lo = c * 1.002, c * 0.998
    hi[990:] = 1.11
    lo[990:] = 1.10
    lo[992] = 1.085
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    qv = np.full(n, 1000.0)
    tb = np.full(n, 500.0)
    tb[980:990] = tb_leg                       # 1파 동안 시장가 매수 우위면 CVD 양수
    return pd.DataFrame({"Open": c, "High": hi, "Low": lo, "Close": c, "Volume": 1.0,
                         "QuoteVolume": qv, "TakerBuyQuote": tb}, index=idx)


def _fake_st(flip):
    def st(df, p, m):
        d = np.where(np.arange(len(df)) >= flip, 1.0, -1.0)
        return pd.DataFrame({"dir": d, "line": np.nan}, index=df.index)
    return st


def _ep(**kw):
    kw.setdefault("early_pullback", 0.236)
    kw.setdefault("grace_bars", 4)
    return _Params(**kw)


def test_early_pullback_after_long_st_flip_with_positive_cvd(monkeypatch):
    monkeypatch.setattr(vo, "supertrend_full", _fake_st(985))
    df = _early_frame()
    ev = vo.early_pullbacks(df, None, "XUSDT", _ep())
    assert len(ev) == 1 and ev[0].bar_time == df.index[992]
    d = ev[0].detail
    assert d["stage"] == vo.EARLY_STAGE and 0.236 <= d["retrace"] < 0.35 and d["cvd_usd"] > 0
    assert d["flip_hours"] == 7 / 4 and d["ret_4h"] == df.Close.iloc[992] / df.Close.iloc[976] - 1
    assert notify._band_tags(d) == [] and d["label"] == vo.EARLY_LABEL     # 12-07 — 되돌림%·1파·CVD 안 적음
    d.update(turnover_24h=14e6, gain_24h=0.052)
    full = notify._event_line(ev[0], "u", "X", "crypto")
    assert full.endswith("<b>1.105</b> · 1h -0.3% · 4h +10% · 24h +5.2% · $14M")
    # 🟢상승초입 칸이 아니라 따로 '🌱 15분 돌파 되돌림' 칸 · 🔥만 보기 머리도 그 이름
    always = ("vwap_onset",)
    msg = notify.format_events(ev, [], {}, title=notify.fire_only_title(ev, always))
    assert msg.startswith("🌱 <b>15분 되돌림</b> · ") and "\n🌱 <b>15분 되돌림</b>\n" in msg
    assert "상승초입" not in msg
    assert vo.early_pullbacks(df.iloc[:992], None, "XUSDT", _ep()) == []        # 아직 23.6%까지 안 내려옴
    assert vo.early_pullbacks(_early_frame(n=1005), None, "XUSDT", _ep()) == []  # 지나간 건 안 낸다
    assert vo.early_pullbacks(df, None, "XUSDT", _ep(early_pullback=None)) == []


def test_early_pullback_needs_positive_cvd_and_bear_alignment(monkeypatch):
    monkeypatch.setattr(vo, "supertrend_full", _fake_st(985))
    assert vo.early_pullbacks(_early_frame(tb_leg=300.0), None, "XUSDT", _ep()) == []          # CVD 음수
    assert len(vo.early_pullbacks(_early_frame(tb_leg=300.0), None, "XUSDT", _ep(early_cvd=False))) == 1
    assert vo.early_pullbacks(_early_frame(), None, "XUSDT", _ep(early_align=(480, 240, 120))) == []  # 역배열 아님
    assert vo.early_pullbacks(_early_frame(), None, "XUSDT", _ep(early_leg_min=0.2)) == []       # 1파 12%뿐
    no_cvd = _early_frame().drop(columns=["TakerBuyQuote"])
    assert vo.early_pullbacks(no_cvd, None, "XUSDT", _ep()) == []                                # CVD 못 재면 안 낸다


def test_early_pullback_stale_flip_or_broken_trend(monkeypatch):
    monkeypatch.setattr(vo, "supertrend_full", _fake_st(880))     # 돌파가 24h보다 오래 전
    assert vo.early_pullbacks(_early_frame(), None, "XUSDT", _ep()) == []
    def broke(df, p, m):                                           # 되돌림 전에 장기 수트가 다시 꺾임
        d = np.where(np.arange(len(df)) >= 985, 1.0, -1.0)
        d[991] = -1.0
        return pd.DataFrame({"dir": d, "line": np.nan}, index=df.index)
    monkeypatch.setattr(vo, "supertrend_full", broke)
    ev = vo.early_pullbacks(_early_frame(), None, "XUSDT", _ep())
    assert ev == []


def test_early_pullback_marks_done_wave(monkeypatch):
    monkeypatch.setattr(vo, "supertrend_full", _fake_st(985))
    monkeypatch.setattr(vo, "inner_ab", lambda *a, **k: None)
    monkeypatch.setattr(vo, "prior_ext", lambda *a, **k: 0.9)
    d = vo.early_pullbacks(_early_frame(), None, "XUSDT", _ep())[0].detail
    assert d["done_1to1"] == vo.DONE_1TO1 and d["prior_ext"] == 0.9
    line = " · ".join(notify._band_tags(d))
    assert line == "✅파동완성(직전파동 0.90배)"
    monkeypatch.setattr(vo, "prior_ext", lambda *a, **k: 0.5)
    d = vo.early_pullbacks(_early_frame(), None, "XUSDT", _ep())[0].detail
    assert d["done_1to1"] is None and "✅" not in " · ".join(notify._band_tags(d))


def test_early_score_parts_and_line(monkeypatch):
    monkeypatch.setattr(vo, "supertrend_full", _fake_st(985))
    ev = vo.early_pullbacks(_early_frame(), None, "XUSDT", _ep(early_score=True))[0]
    d = ev.detail
    assert d["top_time"] == _early_frame().index[989].isoformat() and "overhead" in d and "h1_up" in d
    d.update(wave1=0.12, oi_leg=0.08, ret_4h=0.01, h1_up=False, overhead=0.3, ask_thin=0.2)
    d.update(vo.early_score(d))
    assert d["score"] == 4 and d["score_parts"] == ["1파", "OI", "매물", "호가"] and d["score_max"] == 6
    assert notify._band_tags(d) == ["⭐4/6(1파·OI·매물·호가)"]
    d2 = {"wave1": 0.05}
    assert vo.early_score(d2)["score"] == 0                    # 못 받은 항목은 안 맞은 것으로


def test_overhead_share_above_price():
    idx = pd.date_range("2026-11-01", periods=700, freq="15min", tz="UTC")
    c = np.r_[np.full(350, 1.15), np.full(350, 1.0)]           # 앞 절반은 +15% 위에서 거래
    df = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": 1.0,
                       "QuoteVolume": 100.0}, index=idx)
    v = vo._overhead(df, 699)
    # 7일(672봉) 중 위쪽 322봉 + 지금가(1.0) 봉의 고가 쪽 절반 칸 — 백테스트와 같은 계산(≈0.74)
    assert 0.7 < v < 0.78
    assert vo._overhead(df, 600) is None                      # 7일이 안 차면 못 잰다


def test_early_box_risk_parts(monkeypatch):
    monkeypatch.setattr(vo, "supertrend_full", _fake_st(985))
    d = vo.early_pullbacks(_early_frame(), None, "XUSDT", _ep(early_box_max=3))[0].detail
    # 픽스처: 2.0→1.0 하락 뒤라 1파 시작 전 7일 폭이 넓고 1파 고점(≈1.12)은 7일 고점보다 한참 아래 · 1파 동안 매수 우위
    assert d["range7d"] > 0.2 and d["top_vs_7dhi"] < -0.08 and d["leg_cvd"] > 0.01
    d.update(ask_thin=1.2, ret_4h=0.0)
    r = vo.early_box_risk(d)
    assert r == {"box_risk": 2, "box_parts": ["호가두꺼움", "모멘텀없음"]}
    d.update(range7d=0.15, top_vs_7dhi=-0.03, leg_cvd=-0.02)
    assert vo.early_box_risk(d)["box_risk"] == 5
    assert vo.early_box_risk({})["box_risk"] == 0                 # 못 잰 항목은 안 맞은 것으로
    assert "range7d" not in vo.early_pullbacks(_early_frame(), None, "XUSDT", _ep())[0].detail   # 끄면 안 잰다


def test_wave_class_elliott_rules():
    assert vo._wave_class([(0, 10, "H"), (5, 8, "L")], -1) == "단일"
    assert vo._wave_class([(0, 10, "H"), (3, 8, "L"), (5, 9, "H"), (8, 7, "L")], -1) == "ABC"     # B 50% · C가 A 아래
    assert vo._wave_class([(0, 10, "H"), (3, 8, "L"), (5, 10.5, "H"), (8, 7, "L")], -1) == "기타"  # B가 100% 넘음
    five = [(0, 10, "H"), (2, 9, "L"), (3, 9.5, "H"), (6, 7, "L"), (7, 7.8, "H"), (9, 6.5, "L")]
    assert vo._wave_class(five, -1) == "5파"
    overlap = [(0, 10, "H"), (2, 9, "L"), (3, 9.5, "H"), (6, 7, "L"), (7, 9.2, "H"), (9, 6.5, "L")]
    assert vo._wave_class(overlap, -1) == "기타"                     # 4파가 1파 영역(9 위)으로
    assert vo._wave_class([(i, 10 - i * (0.5 if i % 2 else -0.2), "x") for i in range(8)], -1) == "복합"


def test_sweep_spring_and_trophy_dict():
    lo = np.array([1.0, 1.02, 1.04, 1.06, 1.08, 1.10, 1.07, 1.11, 1.13, 1.15, 1.14, 1.06])
    # 1파(0~9) 안 스윙 저점 1.07(6) — 되돌림(10~11)이 1.06으로 깼다
    assert vo._sweep(lo, 0, 9, 11) and not vo._sweep(lo, 0, 9, 10)
    lo2 = np.r_[np.full(300, 1.0), [0.985], np.full(5, 1.02)]
    c2 = lo2 + 0.01
    assert vo._spring(lo2, c2, 300)                                   # 박스 하단 1.0을 1.5% 깼다가 되찾음
    lo3 = lo2.copy(); lo3[300] = 0.95
    assert not vo._spring(lo3, c2, 300)                               # 3% 넘게 깨면 스프링 아님
    d = {"score": 2, "crash_parts": ["짧은1파"], "prior_decline": "ABC", "wave1": 0.08, "sweep": True}
    assert vo.early_trophy(d)
    for k, v in (("score", 1), ("crash_parts", ["a", "b"]), ("prior_decline", "5파"), ("wave1", 0.06), ("sweep", False)):
        assert not vo.early_trophy({**d, k: v})


def test_pullback_trophy_only_drops_non_trophy(monkeypatch):
    n = 300
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 100.0); v = np.full(n, 1000.0)
    c[290] = 106.0; v[290] = 20000.0
    c[291:293] = [110.0, 110.0]; c[293:] = 105.0
    df = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": v}, index=idx)
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    ev = vo.pullbacks(df.iloc[:294], df, "XUSDT", _bp(burst_pullback=0.382, grace_bars=4))
    assert len(ev) == 1 and ev[0].detail["trophy"] is False and ev[0].detail["sos"] is False
    assert vo.pullbacks(df.iloc[:294], df, "XUSDT", _bp(burst_pullback=0.382, grace_bars=4, burst_trophy_only=True)) == []
    d = dict(ev[0].detail, trophy=True, sos=True, sweep=True, spring=False)
    assert "🏆(SOS·스윕)" in " · ".join(notify._band_tags(d))


def test_burst_supply_poc30_and_road():
    n = 500
    idx = pd.date_range("2026-08-01", periods=n, freq="4h", tz="UTC")
    c = np.full(n, 1.0); qv = np.full(n, 1000.0)
    c[:200] = 1.35; qv[:200] = 50.0          # 오래된(75일 안) 매물 +35% 자리 — 얇게
    c[200:] = 1.0                            # 최근 30일 매물 중심 = 1.0
    df4 = pd.DataFrame({"High": c * 1.005, "Low": c * 0.995, "QuoteVolume": qv}, index=idx)
    at = idx[-1] + pd.Timedelta(minutes=15)
    r = vo._burst_supply(df4, at, 1.0)
    assert abs(r["poc30"]) < 0.01                                   # 30일 매물 중심 = 지금가
    assert 0 < r["mid75"] < 0.15                                    # +20~50% 매물 얇음 → 🛣️
    df4.loc[idx[50:200], "QuoteVolume"] = 5000.0                    # 그 자리 매물 두꺼움
    assert vo._burst_supply(df4, at, 1.0)["mid75"] > 0.15
    assert vo._burst_supply(df4, at, 0.8)["poc30"] > 0.2            # 지금가가 매물 중심 아래
    assert vo._burst_supply(df4.iloc[:100], at, 1.0) == {"poc30": None, "near30": None, "mid75": None,
                                                         "tgt1": None, "tgt2": None, "node1": None}  # 4h 부족
    assert vo._burst_supply(None, at, 1.0)["poc30"] is None


def test_pullback_trophy_poc30_gate_and_tags(monkeypatch):
    n = 300
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 100.0); v = np.full(n, 1000.0)
    c[290] = 106.0; v[290] = 20000.0
    c[291:293] = [110.0, 110.0]; c[293:] = 105.0
    df = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": v}, index=idx)
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    for k in ("_sweep", "_sos"):
        monkeypatch.setattr(vo, k, lambda *a: True)
    calls = []
    def sup(df4, at, px):
        calls.append(at)
        return dict(supply)
    monkeypatch.setattr(vo, "_burst_supply", sup)
    p = _bp(burst_pullback=0.382, grace_bars=4)
    supply = {"poc30": 0.02, "mid75": 0.10}
    ev = vo.pullbacks(df.iloc[:294], df, "XUSDT", p)
    assert ev[0].detail["trophy"] is True and not calls                  # 끄면(None) 안 잰다
    p2 = _bp(burst_pullback=0.382, grace_bars=4, burst_trophy_poc30=0.05)
    d = vo.pullbacks(df.iloc[:294], df, "XUSDT", p2)[0].detail
    assert d["trophy"] and d["road"] and d["poc30"] == 0.02
    tags = " · ".join(notify._band_tags(d))
    assert "🏆(SOS·스윕·위 4h OB 없음)" in tags and "🛣️길 비어있음(+20~50% 매물 10%)" in tags
    supply = {"poc30": 0.02, "mid75": 0.30}
    d = vo.pullbacks(df.iloc[:294], df, "XUSDT", p2)[0].detail
    assert d["trophy"] and not d["road"]
    supply = {"poc30": 0.12, "mid75": 0.10}                             # 매물 중심이 +12% 위 → 🏆 아님
    d = vo.pullbacks(df.iloc[:294], df, "XUSDT", p2)[0].detail
    assert not d["trophy"] and not d["road"]
    assert vo.pullbacks(df.iloc[:294], df, "XUSDT", _bp(burst_pullback=0.382, grace_bars=4, burst_trophy_poc30=0.05,
                                                        burst_trophy_only=True)) == []
    supply = {"poc30": None, "mid75": None}                             # 못 재면 🏆 아님
    assert not vo.pullbacks(df.iloc[:294], df, "XUSDT", p2)[0].detail["trophy"]


def test_rocket_helpers():
    hi = np.r_[np.full(50, 1.30), np.full(40, 1.10), [1.0]] * 1.0
    lo = np.r_[np.full(50, 1.20), np.full(40, 1.00), [0.98]]
    assert vo._box_hours(hi, lo, 90) == 10.0          # W0 앞 40봉(10h)만 15% 폭 안
    n = 120
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    o = np.full(n, 1.0); c = np.full(n, 1.0); h = np.full(n, 1.01); l = np.full(n, 0.99); qv = np.full(n, 100.0)
    # 1파 W0=60 → 고점 80: 70에 장대양봉(앞 69 음봉 = OB 1.03~1.05)
    for i in range(61, 81):
        c[i] = o[i] = 1.0 + (i - 60) * 0.01; h[i] = c[i] + 0.005; l[i] = c[i] - 0.005
    o[69], c[69], h[69], l[69] = 1.05, 1.04, 1.05, 1.03
    o[70], c[70], h[70], l[70] = 1.04, 1.12, 1.12, 1.04
    qv[61:81] = 1000.0; qv[65] = 9000.0                 # 1파 매물 중심 ≈ 1.05
    df = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "QuoteVolume": qv}, index=idx)
    df.iloc[81:, :4] = 1.08; df.loc[df.index[81:], "QuoteVolume"] = 100.0
    assert not vo._zones_all_broken(df, 60, 80, 90)     # 되돌림이 OB까지 안 내려옴
    assert not vo._leg_poc_tap(df, 60, 80, 90)
    df.loc[df.index[85], ["Low", "Close"]] = [0.995, 0.998]  # W0(0.99) 위 · 1파 OB·FVG 모두 종가로 뚫음 · 매물중심 닿음
    assert vo._zones_all_broken(df, 60, 80, 90) and vo._leg_poc_tap(df, 60, 80, 90)
    assert abs(vo._poc7_vs_low(df, 80, 90) - (1.05 / 0.995 - 1)) < 0.01  # 7일 매물 중심 1.05(65봉) · 되돌림 저점 0.995
    d = {"score": 3, "box_h": 20.0, "up30": 0.2, "poc7_low": 0.12, "zones_broken": False}
    assert vo.early_rocket(d)
    for k, v in (("score", 2), ("box_h", 40.0), ("box_h", None), ("up30", 0.3), ("up30", None), ("poc7_low", -0.02),
                 ("poc7_low", 0.05), ("poc7_low", -0.09),                 # 7일 매물 중심 ±9% 안이면 아님(12-07)
                 ("zones_broken", True)):
        assert not vo.early_rocket({**d, k: v})
    assert vo.early_rocket({**d, "poc7_low": None})       # 7일 매물 못 재면 막지 않는다


def test_burst_supply_targets_and_tags():
    n = 500
    idx = pd.date_range("2026-08-01", periods=n, freq="4h", tz="UTC")
    c = np.full(n, 1.0); qv = np.full(n, 1000.0)
    qv[:] = 500.0
    c[:100] = 1.6; qv[:100] = 3000.0                     # 멀리 큰 마디 +60%(가장 큼)
    c[100:200] = 1.25; qv[100:200] = 2000.0              # 가까운 큰 마디 +25%(최대의 절반 이상)
    df4 = pd.DataFrame({"High": c + 0.005, "Low": c - 0.005, "QuoteVolume": qv}, index=idx)
    r = vo._burst_supply(df4, idx[-1] + pd.Timedelta(minutes=15), 1.0)
    assert abs(r["tgt1"] - 1.25) < 0.02 and abs(r["tgt2"] - 1.6) < 0.02
    assert abs(r["node1"] - 1.25) < 0.02
    bar = vo._barrier(r, 0.15, 1.0)                                    # 4h OB +15%가 매물대 +25%보다 가깝다
    assert bar["bar_kind"] == "4h OB" and abs(bar["bar_pct"] - 0.15) < 1e-9
    assert vo._barrier(r, None, 1.0)["bar_kind"] == "매물대"
    assert vo._barrier({}, None, 1.0) == {"bar_px": None, "bar_pct": None, "bar_kind": None}
    d = {"stage": vo.EARLY_STAGE, "rocket": True, "box_h": 20.0, "up30": 0.12, "alert_price": 1.0,
         "wave_top": 1.02, "wave_start": 0.9, **r, **bar}
    tags = " · ".join(notify._band_tags(d))
    # 🌱 🚀: C파(1.071)보다 먼 장애물(4h OB 1.15)이 목표 · 7일
    assert "🚀(박스 20h · 위 +20% 매물 12%)" in tags
    assert "🎯목표 1.15(+15% · 4h OB · 7일) · 2차 1.596(+60% · 최대 매물대) · 손절 0.9(-10.0%)" in tags
    base = {"alert_price": 1.0, "wave_top": 1.02, "wave_start": 0.95}
    assert notify._target_tag({**base, "bar_kind": None, "bar_px": None}, far=True).startswith(
        "🎯목표 1.071(+7.1% · C파 · 7일) · 위 75일 매물대·4h OB 없음(비어 있음)")
    assert notify._target_tag({"alert_price": 1.0}) is None             # 안 쟀으면 표시 안 함
    assert "2차" not in notify._target_tag({**base, "bar_kind": "매물대", "bar_px": 1.25, "tgt2": 1.251}, far=True)
    b = {"stage": "💥되돌림", "trophy": True, "sweep": True, "retrace": 0.4, "poc30": 0.01, "road": True, "mid75": 0.1,
         "leg_poc_tap": True, "alert_price": 1.0, "tgt2": 1.15, "bar_px": 1.07, "bar_pct": 0.07, "bar_kind": "매물대",
         "wave_top": 1.1, "wave_start": 0.9}
    tb = " · ".join(notify._band_tags(b))
    # ↩️: 목표는 C파(1.155) · 48h — 장애물(1.07)은 참고로만
    assert "🛣️길 비어있음" in tb and "⚓1파 매물중심까지 되돌림" in tb
    assert "🎯목표 1.155(+16% · C파 · 48h) · 위 첫 장애물 1.07(+7.0% · 매물대) · 손절 0.9(-10.0%)" in tb


def test_bear_ob_above_and_trophy_ob4_gate(monkeypatch):
    n = 60
    idx = pd.date_range("2026-10-01", periods=n, freq="4h", tz="UTC")
    o = np.full(n, 1.0); c = np.full(n, 1.0); h = np.full(n, 1.01); l = np.full(n, 0.99)
    o[30], c[30], h[30], l[30] = 1.08, 1.10, 1.11, 1.07      # 양봉 → 다음 봉 2×ATR 하락 = 하락 OB(1.07~1.11)
    o[31], c[31], h[31], l[31] = 1.06, 1.00, 1.06, 0.98
    df4 = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c}, index=idx)
    at = idx[-1] + pd.Timedelta(minutes=15)
    assert abs(vo._bear_ob_above(df4, at, 1.0) - 0.07) < 1e-9
    assert vo._bear_ob_above(df4, at, 1.08) is None                    # 지금가가 OB 하단 위
    df4.loc[idx[40], "Close"] = 1.12                                   # 종가로 OB 고가를 넘음 → 완화
    assert vo._bear_ob_above(df4, at, 1.0) is None
    assert vo._bear_ob_above(None, at, 1.0) is None

    n = 300
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 100.0); v = np.full(n, 1000.0)
    c[290] = 106.0; v[290] = 20000.0
    c[291:293] = [110.0, 110.0]; c[293:] = 105.0
    df = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": v}, index=idx)
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    for k in ("_sweep", "_sos"):
        monkeypatch.setattr(vo, k, lambda *a: True)
    monkeypatch.setattr(vo, "_burst_supply", lambda *a: {"poc30": 0.3, "near30": None, "mid75": 0.1, "tgt1": None, "tgt2": None})
    ob = {"v": 0.03}
    monkeypatch.setattr(vo, "_bear_ob_above", lambda *a: ob["v"])
    p = _bp(burst_pullback=0.382, grace_bars=4, burst_trophy_ob4=0.05)
    d = vo.pullbacks(df.iloc[:294], df, "XUSDT", p)[0].detail
    assert not d["trophy"] and d["ob4_above"] == 0.03                  # +3%에 4h OB → 🏆 아님(30일 매물중심은 안 봄)
    ob["v"] = 0.08
    d = vo.pullbacks(df.iloc[:294], df, "XUSDT", p)[0].detail
    assert d["trophy"] and d["road"]
    assert "🏆(SOS·스윕·위 4h OB +8.0%)" in " · ".join(notify._band_tags(d))
    ob["v"] = None
    assert vo.pullbacks(df.iloc[:294], df, "XUSDT", p)[0].detail["trophy"]


def test_daily_ma20_dist_and_trophy_trend_gate(monkeypatch):
    idx = pd.date_range("2026-10-01", periods=30 * 6, freq="4h", tz="UTC")
    c = np.r_[np.full(20 * 6, 1.0), np.full(10 * 6, 2.0)]
    df4 = pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c}, index=idx)
    at = pd.Timestamp("2026-10-30 13:15", tz="UTC")
    # 10-30 전 마감 일봉 19개 = 10-11~10-29: 1.0 × 10 + 2.0 × 9 = 28 → 20선 (28 + 지금가 2) / 20 = 1.5
    assert abs(vo._daily_ma20_dist(df4, at, 2.0) - (2.0 / 1.5 - 1)) < 1e-9
    df4.loc[df4.index >= pd.Timestamp("2026-10-30", tz="UTC"), "Close"] = 99.0      # 오늘 마감 종가는 안 쓴다
    assert abs(vo._daily_ma20_dist(df4, at, 2.0) - (2.0 / 1.5 - 1)) < 1e-9
    assert vo._daily_ma20_dist(df4.iloc[:60], at, 2.0) is None                        # 일봉 19개 부족

    n = 300
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 100.0); v = np.full(n, 1000.0)
    c[290] = 106.0; v[290] = 20000.0
    c[291:293] = [110.0, 110.0]; c[293:] = 105.0
    df = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": v}, index=idx)
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    for k in ("_sweep", "_sos"):
        monkeypatch.setattr(vo, k, lambda *a: True)
    monkeypatch.setattr(vo, "_bear_ob_above", lambda *a: None)
    ma = {"v": -0.05}
    monkeypatch.setattr(vo, "_daily_ma20_dist", lambda *a: ma["v"])
    p = _bp(burst_pullback=0.382, grace_bars=4, burst_trophy_ob4=0.05, burst_trophy_trend=True)
    d = vo.pullbacks(df.iloc[:294], df, "XUSDT", p)[0].detail
    assert d["brk7d"] is True and d["trophy"]                           # 1파(110)가 그 전 7일 고점(100.1) 돌파
    df2 = df.copy(); df2.iloc[100, df2.columns.get_loc("High")] = 200.0  # 7일 안에 더 높은 고점
    d = vo.pullbacks(df2.iloc[:294], df2, "XUSDT", p)[0].detail
    assert d["brk7d"] is False and not d["trophy"]                     # 돌파 아님 · 20선 아래 → 🏆 아님
    ma["v"] = 0.04
    d = vo.pullbacks(df2.iloc[:294], df2, "XUSDT", p)[0].detail
    assert d["trophy"] and "일봉20선 +4.0%" in " · ".join(notify._band_tags(d))


def test_trophy_breakout_required_and_star(monkeypatch):
    n = 300
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 100.0); v = np.full(n, 1000.0)
    c[290] = 106.0; v[290] = 20000.0
    c[291:293] = [110.0, 110.0]; c[293:] = 105.0
    df = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": v}, index=idx)
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    for k in ("_sweep", "_sos"):
        monkeypatch.setattr(vo, k, lambda *a: True)
    monkeypatch.setattr(vo, "_bear_ob_above", lambda *a: None)
    ma = {"v": 0.04}
    monkeypatch.setattr(vo, "_daily_ma20_dist", lambda *a: ma["v"])
    p = _bp(burst_pullback=0.382, grace_bars=4, burst_trophy_ob4=0.05, burst_trophy_trend=True, burst_trophy_brk_only=True)
    d = vo.pullbacks(df.iloc[:294], df, "XUSDT", p)[0].detail
    assert d["trophy"] and d["brk7d"] and d["star20"]                    # 돌파 & 20선 위 → 🌟
    tags = " · ".join(notify._band_tags(d))
    assert "🏆(SOS·스윕·7일고점 돌파·위 4h OB 없음) · 🌟일봉20선 위(+4.0%)" in tags
    ma["v"] = -0.05
    d = vo.pullbacks(df.iloc[:294], df, "XUSDT", p)[0].detail
    assert d["trophy"] and not d["star20"]                             # 돌파만 → 🏆 · 🌟 없음
    df2 = df.copy(); df2.iloc[100, df2.columns.get_loc("High")] = 200.0  # 7일 안 더 높은 고점 = 돌파 아님
    ma["v"] = 0.04
    assert not vo.pullbacks(df2.iloc[:294], df2, "XUSDT", p)[0].detail["trophy"]   # 20선 위여도 돌파 없으면 🏆 아님


def test_early_wall_and_tag():
    d = {"score": 4, "box_h": 20.0, "up30": 0.66, "poc7_low": 0.12, "zones_broken": False}
    assert vo.early_wall(d) and not vo.early_rocket(d)
    for k, v in (("score", 3), ("up30", 0.2), ("box_h", 40.0), ("poc7_low", 0.05), ("zones_broken", True)):
        assert not vo.early_wall({**d, k: v})
    assert vo.early_wall({**d, "score": 3, "up30": 0.35})          # ⭐3은 위 매물 40%까지(12-08 · 에덴)
    assert not vo.early_wall({**d, "score": 2, "up30": 0.35})
    tags = " · ".join(notify._band_tags({"stage": vo.EARLY_STAGE, "wall": True, "up30": 0.66, "score": 4}))
    assert "🧱매물벽(위 +20% 매물 66% · 뚫으면 크게 · 손절 많음)" in tags and "🚀" not in tags


def test_align_masks_soft_cross():
    n = 10
    m120 = np.array([1.00, 1.00, 1.00, 1.01, 1.02, 1.05, 1.00, 1.00, 1.00, 1.00])
    m240 = np.full(n, 1.0) + np.r_[[0.01] * 3, [0.0] * 7]
    m480 = np.full(n, 1.2)
    bear, soft = vo._align_masks([m120, m240, m480], 4, 0.03)
    assert bear[:3].all() and not bear[3:6].any()
    assert soft[3] and soft[4]                     # 120이 240 위로 +1·+2% — 최근 4봉 안 역배열
    assert not soft[5]                             # +5%는 막 넘은 게 아니다
    b0, s0 = vo._align_masks([m120, m240, m480], 0, 0.03)
    assert (b0 == bear).all() and not s0.any()     # 끄면 예전 그대로
    _, s2 = vo._align_masks([m120, m240, np.full(n, 0.9)], 4, 0.03)
    assert not s2.any()                            # 240<480이 깨지면 아님


def test_cvd_negative_and_soft_align_tags():
    d = {"stage": vo.EARLY_STAGE, "rocket": True, "box_h": 20.0, "up30": 0.12, "cvd_usd": -53_000.0, "align_soft": True}
    tags = " · ".join(notify._band_tags(d))
    assert "⚠️매도우위(CVD −$53K)" in tags and "↗️120선이 240선 막 돌파" in tags
    tags = " · ".join(notify._band_tags({**d, "cvd_usd": 12_000.0, "align_soft": False}))
    assert "⚠️" not in tags and "↗️" not in tags


def test_zones_broken_allowed_with_warning():
    d = {"score": 3, "box_h": 20.0, "up30": 0.2, "poc7_low": 0.12, "zones_broken": True}
    assert not vo.early_rocket(d) and vo.early_rocket(d, allow_broken=True)
    assert vo.early_wall({**d, "score": 4, "up30": 0.6}, allow_broken=True)
    tags = " · ".join(notify._band_tags({"stage": vo.EARLY_STAGE, "rocket": True, "box_h": 20.0, "up30": 0.2, "zones_broken": True}))
    assert "⚠️OB·FVG 다 뚫림(붕괴 위험 큼)" in tags


def test_burst_warn_sends_non_trophy_with_marks(monkeypatch):
    n = 300
    idx = pd.date_range("2026-11-20", periods=n, freq="15min", tz="UTC")
    c = np.full(n, 100.0); v = np.full(n, 1000.0)
    c[290] = 106.0; v[290] = 20000.0
    c[291:293] = [110.0, 110.0]; c[293:] = 105.0
    df = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": v}, index=idx)
    df.iloc[100, df.columns.get_loc("High")] = 200.0                    # 7일 안 더 높은 고점 = 돌파 아님
    monkeypatch.setattr(vo, "_state", lambda a, b, p: _fake_state(df, True))
    monkeypatch.setattr(vo, "_sos", lambda *a: True)
    monkeypatch.setattr(vo, "_sweep", lambda *a: False)
    monkeypatch.setattr(vo, "_spring", lambda *a: False)
    ob = {"v": None}
    monkeypatch.setattr(vo, "_bear_ob_above", lambda *a: ob["v"])
    monkeypatch.setattr(vo, "_daily_ma20_dist", lambda *a: -0.05)
    p = _bp(burst_pullback=0.382, grace_bars=4, burst_trophy_ob4=0.05, burst_trophy_trend=True,
            burst_trophy_brk_only=True, burst_trophy_only=True)
    assert vo.pullbacks(df.iloc[:294], df, "XUSDT", p) == []                       # 끄면 예전처럼 안 보냄
    pw = _bp(burst_pullback=0.382, grace_bars=4, burst_trophy_ob4=0.05, burst_trophy_trend=True,
             burst_trophy_brk_only=True, burst_trophy_only=True, burst_warn=True)
    d = vo.pullbacks(df.iloc[:294], df, "XUSDT", pw)[0].detail
    assert not d["trophy"] and d["warn_parts"] == ["스윕·스프링 없음", "7일고점 못 넘음"]
    tags = " · ".join(notify._band_tags(d))
    assert tags.startswith("⚠️🏆 아님(스윕·스프링 없음 · 7일고점 못 넘음)(SOS·위 4h OB 없음)") and "🎯목표" in tags
    ob["v"] = 0.03                                                                 # 위 4h OB +3% → 그래도 안 보냄
    assert vo.pullbacks(df.iloc[:294], df, "XUSDT", pw) == []


def test_align_tag_shape_allowed_with_warning():
    """12-12(BIO) — 120<240 · 480<240 모양도 🌱 후보로 인정하고 ⚠️ 표시."""
    d = {"stage": vo.EARLY_STAGE, "rocket": True, "box_h": 20.0, "up30": 0.12, "align_tag": True}
    tags = " · ".join(notify._band_tags(d))
    assert "⚠️480선이 240선 아래(완전 역배열 아님)" in tags
    assert "480선" not in " · ".join(notify._band_tags({**d, "align_tag": False}))


def test_tag_shape_poc7_relaxed_with_warning():
    """12-12(BIO) — 120<240 · 480<240 모양일 때만 7일 매물 중심 근처도 🚀로 보내고 ⚠️ 표시."""
    d = {"score": 3, "box_h": 20.0, "up30": 0.2, "poc7_low": 0.001, "zones_broken": False}
    assert not vo.early_rocket(d) and vo.early_rocket(d, False, True)
    w = {**d, "up30": 0.38}
    assert not vo.early_wall(w) and vo.early_wall(w, False, True)
    tags = " · ".join(notify._band_tags({"stage": vo.EARLY_STAGE, "rocket": True, "align_tag": True, **d}))
    assert "⚠️7일 매물 중심 근처(+0% · 붕괴 위험)" in tags


def test_long_box_relaxed_with_warning():
    """12-15(LSK) — 1파 전 박스가 36h 넘어도 보내고 ⚠️ 표시."""
    d = {"score": 5, "box_h": 210.0, "up30": 0.35, "poc7_low": 0.15, "zones_broken": False}
    assert not vo.early_wall(d) and vo.early_wall(d, False, False, True)
    r = {**d, "up30": 0.2}
    assert not vo.early_rocket(r) and vo.early_rocket(r, False, False, True)
    tags = " · ".join(notify._band_tags({"stage": vo.EARLY_STAGE, "wall": True, **d}))
    assert "⚠️1파 전 박스 210h(길면 붕괴 많음)" in tags
    assert "⚠️1파 전 박스" not in " · ".join(notify._band_tags({"stage": vo.EARLY_STAGE, "wall": True, **d, "box_h": 20.0}))

"""🌱 15분 되돌림."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from invest_signal import notify
from invest_signal.signals import early_pullback as ep


def _tags(d):
    """수익률·거래대금 같은 공통 꼬리를 뺀 🌱 태그."""
    d = {k: v for k, v in d.items() if not k.startswith(("ret_1h", "ret_4h", "ret_24h", "gain_", "turnover"))}
    return notify._early_tags(SimpleNamespace(detail=d))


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


def test_prior_ext_1to1_done():
    # 직전 파동 A=100 → B=110, 2파 저점 W0=105(되돌림 50%), 💥 1파 +10 → 1:1 완성(1.0배)
    lo = np.full(400, 104.0); hi = np.full(400, 106.0)
    lo[50] = 100.0; hi[150] = 110.0; lo[300] = 105.0
    lo[301:] = 105.5
    ext = ep.prior_ext(hi, lo, 300, 10.0)
    assert abs(ext - 1.0) < 1e-9 and ep._done_tag(ext) == ep.DONE_1TO1
    assert ep._done_tag(ep.prior_ext(hi, lo, 300, 17.0)) == ep.DONE_1TO1  # 1.7배까지 완성
    assert ep._done_tag(ep.prior_ext(hi, lo, 300, 20.0)) == ep.DONE_OVER  # 2배 — 숏도 금지(TAG형)
    assert ep._done_tag(ep.prior_ext(hi, lo, 300, 8.0)) == ep.DONE_1TO1  # 0.8배 — 0.786+ 완성(12-05)
    assert ep._done_tag(ep.prior_ext(hi, lo, 300, 7.0)) is None            # 0.7배 — 아직 미완성
    lo2 = lo.copy(); lo2[300] = 99.0                                       # W0가 A 아래면 새 시작
    assert ep.prior_ext(hi, lo2, 300, 10.0) is None
    hi3 = hi.copy(); hi3[150] = 104.0                                      # 직전 파동 +5% 미만
    assert ep.prior_ext(hi3, lo, 300, 10.0) is None
    lo4 = np.full(500, 104.0); hi4 = np.full(500, 106.0)                    # 직전 고점이 2일(192봉) 넘게 앞
    lo4[50] = 100.0; hi4[100] = 110.0; lo4[300] = 105.0; lo4[301:] = 105.5
    assert ep.prior_ext(hi4, lo4, 300, 10.0) is None                       # SWARMS 11-30
    lo5 = lo.copy(); lo5[300] = 101.0                                      # 2파 되돌림 90% > 78.6%
    assert ep.prior_ext(hi, lo5, 300, 10.0) is None


def test_break_start_limits_prior():
    # 1h 장기 수트가 깨진 뒤 저점부터 센다 — 깨지기 전 더 낮은 저점(A=95)은 안 쓴다
    lo = np.full(400, 104.0); hi = np.full(400, 106.0)
    lo[30] = 95.0; lo[120] = 100.0; hi[200] = 110.0; lo[300] = 105.0; lo[301:] = 105.5
    up = np.ones(400, bool); up[60:80] = False                          # 60번 봉에서 하락 전환
    assert ep._break_start(up, 300) == 60
    e_old = ep.prior_ext(hi, lo, 300, 10.0)                               # A=95 → 15
    e_new = ep.prior_ext(hi, lo, 300, 10.0, start=ep._break_start(up, 300))   # A=100 → 10
    assert e_old is None or abs(e_old - 10 / 15) < 1e-9
    assert abs(e_new - 1.0) < 1e-9


def test_h1_keeps_live_hour():
    # 진행 중 1h봉(15m 2개)은 남기고, 가운데 빠진 1h봉은 버린다(12-02 · BARD)
    idx = pd.date_range("2026-12-02 03:00", periods=10, freq="15min", tz="UTC")
    df = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": np.arange(10.0), "Volume": 1.0}, index=idx)
    h = ep._h1(df)
    assert list(h.index.strftime("%H:%M")) == ["03:00", "04:00", "05:00"] and h["Close"].iloc[-1] == 9.0
    h2 = ep._h1(df.drop(idx[5]))                                             # 04:00봉이 3개뿐 → 버림
    assert list(h2.index.strftime("%H:%M")) == ["03:00", "05:00"]


def test_prior_ext_uses_true_w2():
    # B 뒤 24h 밖에서 85%까지 빠졌다가 올라온 W0 — 실제 2파 되돌림이 78.6%를 넘어 A·B는 깨진 것(12-03)
    lo = np.full(400, 104.0); hi = np.full(400, 106.0)
    lo[50] = 100.0; hi[150] = 110.0; lo[200] = 101.5; lo[300] = 105.0; lo[301:] = 105.5
    assert ep.prior_ext(hi, lo, 300, 10.0) is None
    lo[200] = 104.0
    assert abs(ep.prior_ext(hi, lo, 300, 10.0) - 1.0) < 1e-9


def test_inner_ab_needs_downtrend_touch():
    # W0 100 → A 200(하락 1h 장기선 150 돌파) → B 162(38%) → 💥 — A·B 인정(12-05 · TAKE)
    n = 60
    hi = np.full(n, 110.0); lo = np.full(n, 105.0)
    lo[5] = 100.0; hi[10] = 200.0; lo[11:] = 170.0; lo[20] = 162.0; hi[11:] = 175.0
    line = np.full(n, 150.0); up = np.zeros(n, bool)
    assert ep.inner_ab(hi, lo, 5, 50, line, up) == (200.0, 162.0)
    up[:] = True                                                            # 1h 장기 수트가 이미 상승 — 1파 안 흔들림
    assert ep.inner_ab(hi, lo, 5, 50, line, up) is None
    up[:] = False; lo[11:] = 190.0; lo[20] = 185.0                          # 되돌림 15% — 얕다
    assert ep.inner_ab(hi, lo, 5, 50, line, up) is None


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
    return ep.Params(**kw)


def test_early_pullback_after_long_st_flip_with_positive_cvd(monkeypatch):
    monkeypatch.setattr(ep, "supertrend_full", _fake_st(985))
    df = _early_frame()
    ev = ep.early_pullbacks(df, None, "XUSDT", _ep())
    assert len(ev) == 1 and ev[0].bar_time == df.index[992]
    d = ev[0].detail
    assert d["stage"] == ep.STAGE and 0.236 <= d["retrace"] < 0.35 and d["cvd_usd"] > 0
    assert d["flip_hours"] == 7 / 4 and d["ret_4h"] == df.Close.iloc[992] / df.Close.iloc[976] - 1
    assert _tags(d) == [] and d["label"] == ep.LABEL     # 12-07 — 되돌림%·1파·CVD 안 적음
    d.update(turnover_24h=14e6, gain_24h=0.052)
    assert notify.event_line(ev[0]).endswith("<b>1.105</b> · 1h -0.3% · 4h +10% · 24h +5.2% · $14M")
    assert notify.format_events(ev).startswith("🌱 <b>15분 되돌림</b> · ")
    assert ep.early_pullbacks(df.iloc[:992], None, "XUSDT", _ep()) == []        # 아직 23.6%까지 안 내려옴
    assert ep.early_pullbacks(_early_frame(n=1005), None, "XUSDT", _ep()) == []  # 지나간 건 안 낸다
    assert ep.early_pullbacks(df, None, "XUSDT", _ep(early_pullback=None)) == []


def test_early_pullback_needs_positive_cvd_and_bear_alignment(monkeypatch):
    monkeypatch.setattr(ep, "supertrend_full", _fake_st(985))
    assert ep.early_pullbacks(_early_frame(tb_leg=300.0), None, "XUSDT", _ep()) == []          # CVD 음수
    assert len(ep.early_pullbacks(_early_frame(tb_leg=300.0), None, "XUSDT", _ep(early_cvd=False))) == 1
    assert ep.early_pullbacks(_early_frame(), None, "XUSDT", _ep(early_align=(480, 240, 120))) == []  # 역배열 아님
    assert ep.early_pullbacks(_early_frame(), None, "XUSDT", _ep(early_leg_min=0.2)) == []       # 1파 12%뿐
    no_cvd = _early_frame().drop(columns=["TakerBuyQuote"])
    assert ep.early_pullbacks(no_cvd, None, "XUSDT", _ep()) == []                                # CVD 못 재면 안 낸다


def test_early_pullback_stale_flip_or_broken_trend(monkeypatch):
    monkeypatch.setattr(ep, "supertrend_full", _fake_st(880))     # 돌파가 24h보다 오래 전
    assert ep.early_pullbacks(_early_frame(), None, "XUSDT", _ep()) == []
    def broke(df, p, m):                                           # 되돌림 전에 장기 수트가 다시 꺾임
        d = np.where(np.arange(len(df)) >= 985, 1.0, -1.0)
        d[991] = -1.0
        return pd.DataFrame({"dir": d, "line": np.nan}, index=df.index)
    monkeypatch.setattr(ep, "supertrend_full", broke)
    ev = ep.early_pullbacks(_early_frame(), None, "XUSDT", _ep())
    assert ev == []


def test_early_pullback_marks_done_wave(monkeypatch):
    monkeypatch.setattr(ep, "supertrend_full", _fake_st(985))
    monkeypatch.setattr(ep, "inner_ab", lambda *a, **k: None)
    monkeypatch.setattr(ep, "prior_ext", lambda *a, **k: 0.9)
    d = ep.early_pullbacks(_early_frame(), None, "XUSDT", _ep())[0].detail
    assert d["done_1to1"] == ep.DONE_1TO1 and d["prior_ext"] == 0.9
    line = " · ".join(_tags(d))
    assert line == "✅파동완성(직전파동 0.90배)"
    monkeypatch.setattr(ep, "prior_ext", lambda *a, **k: 0.5)
    d = ep.early_pullbacks(_early_frame(), None, "XUSDT", _ep())[0].detail
    assert d["done_1to1"] is None and "✅" not in " · ".join(_tags(d))


def test_early_score_parts_and_line(monkeypatch):
    monkeypatch.setattr(ep, "supertrend_full", _fake_st(985))
    ev = ep.early_pullbacks(_early_frame(), None, "XUSDT", _ep())[0]
    d = ev.detail
    assert d["top_time"] == _early_frame().index[989].isoformat() and "overhead" in d and "h1_up" in d
    d.update(wave1=0.12, oi_leg=0.08, ret_4h=0.01, h1_up=False, overhead=0.3, ask_thin=0.2)
    d.update(ep.early_score(d))
    assert d["score"] == 4 and d["score_parts"] == ["1파", "OI", "매물", "호가"] and d["score_max"] == 6
    assert _tags(d) == ["⭐4/6(1파·OI·매물·호가)"]
    d2 = {"wave1": 0.05}
    assert ep.early_score(d2)["score"] == 0                    # 못 받은 항목은 안 맞은 것으로


def test_overhead_share_above_price():
    idx = pd.date_range("2026-11-01", periods=700, freq="15min", tz="UTC")
    c = np.r_[np.full(350, 1.15), np.full(350, 1.0)]           # 앞 절반은 +15% 위에서 거래
    df = pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.999, "Close": c, "Volume": 1.0,
                       "QuoteVolume": 100.0}, index=idx)
    v = ep._overhead(df, 699)
    # 7일(672봉) 중 위쪽 322봉 + 지금가(1.0) 봉의 고가 쪽 절반 칸 — 백테스트와 같은 계산(≈0.74)
    assert 0.7 < v < 0.78
    assert ep._overhead(df, 600) is None                      # 7일이 안 차면 못 잰다


def test_early_box_risk_parts(monkeypatch):
    monkeypatch.setattr(ep, "supertrend_full", _fake_st(985))
    d = ep.early_pullbacks(_early_frame(), None, "XUSDT", _ep(early_box_max=3))[0].detail
    # 픽스처: 2.0→1.0 하락 뒤라 1파 시작 전 7일 폭이 넓고 1파 고점(≈1.12)은 7일 고점보다 한참 아래 · 1파 동안 매수 우위
    assert d["range7d"] > 0.2 and d["top_vs_7dhi"] < -0.08 and d["leg_cvd"] > 0.01
    d.update(ask_thin=1.2, ret_4h=0.0)
    r = ep.early_box_risk(d)
    assert r == {"box_risk": 2, "box_parts": ["호가두꺼움", "모멘텀없음"]}
    d.update(range7d=0.15, top_vs_7dhi=-0.03, leg_cvd=-0.02)
    assert ep.early_box_risk(d)["box_risk"] == 5
    assert ep.early_box_risk({})["box_risk"] == 0                 # 못 잰 항목은 안 맞은 것으로
    assert "range7d" not in ep.early_pullbacks(_early_frame(), None, "XUSDT", _ep())[0].detail   # 끄면 안 잰다


def test_rocket_helpers():
    hi = np.r_[np.full(50, 1.30), np.full(40, 1.10), [1.0]] * 1.0
    lo = np.r_[np.full(50, 1.20), np.full(40, 1.00), [0.98]]
    assert ep._box_hours(hi, lo, 90) == 10.0          # W0 앞 40봉(10h)만 15% 폭 안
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
    assert not ep._zones_all_broken(df, 60, 80, 90)     # 되돌림이 OB까지 안 내려옴
    df.loc[df.index[85], ["Low", "Close"]] = [0.995, 0.998]  # W0(0.99) 위 · 1파 OB·FVG 모두 종가로 뚫음 · 매물중심 닿음
    assert ep._zones_all_broken(df, 60, 80, 90)
    assert abs(ep._poc7_vs_low(df, 80, 90) - (1.05 / 0.995 - 1)) < 0.01  # 7일 매물 중심 1.05(65봉) · 되돌림 저점 0.995
    d = {"score": 3, "box_h": 20.0, "up30": 0.2, "poc7_low": 0.12, "zones_broken": False}
    assert ep.early_rocket(d)
    for k, v in (("score", 2), ("box_h", 40.0), ("box_h", None), ("up30", 0.3), ("up30", None), ("poc7_low", -0.02),
                 ("poc7_low", 0.05), ("poc7_low", -0.09),                 # 7일 매물 중심 ±9% 안이면 아님(12-07)
                 ("zones_broken", True)):
        assert not ep.early_rocket({**d, k: v})
    assert ep.early_rocket({**d, "poc7_low": None})       # 7일 매물 못 재면 막지 않는다


def test_burst_supply_targets_and_tags():
    n = 500
    idx = pd.date_range("2026-08-01", periods=n, freq="4h", tz="UTC")
    c = np.full(n, 1.0); qv = np.full(n, 1000.0)
    qv[:] = 500.0
    c[:100] = 1.6; qv[:100] = 3000.0                     # 멀리 큰 마디 +60%(가장 큼)
    c[100:200] = 1.25; qv[100:200] = 2000.0              # 가까운 큰 마디 +25%(최대의 절반 이상)
    df4 = pd.DataFrame({"High": c + 0.005, "Low": c - 0.005, "QuoteVolume": qv}, index=idx)
    r = ep._burst_supply(df4, idx[-1] + pd.Timedelta(minutes=15), 1.0)
    assert abs(r["tgt1"] - 1.25) < 0.02 and abs(r["tgt2"] - 1.6) < 0.02
    assert abs(r["node1"] - 1.25) < 0.02
    bar = ep._barrier(r, 0.15, 1.0)                                    # 4h OB +15%가 매물대 +25%보다 가깝다
    assert bar["bar_kind"] == "4h OB" and abs(bar["bar_pct"] - 0.15) < 1e-9
    assert ep._barrier(r, None, 1.0)["bar_kind"] == "매물대"
    assert ep._barrier({}, None, 1.0) == {"bar_px": None, "bar_pct": None, "bar_kind": None}
    d = {"stage": ep.STAGE, "rocket": True, "box_h": 20.0, "up30": 0.12, "alert_price": 1.0,
         "wave_top": 1.02, "wave_start": 0.9, **r, **bar}
    tags = " · ".join(_tags(d))
    # 🌱 🚀: C파(1.071)보다 먼 장애물(4h OB 1.15)이 목표 · 7일
    assert "🚀(박스 20h · 위 +20% 매물 12%)" in tags
    assert "🎯목표 1.15(+15% · 4h OB · 7일) · 2차 1.596(+60% · 최대 매물대) · 손절 0.9(-10.0%)" in tags
    base = {"alert_price": 1.0, "wave_top": 1.02, "wave_start": 0.95}
    assert notify._target_tag({**base, "bar_kind": None, "bar_px": None}).startswith(
        "🎯목표 1.071(+7.1% · C파 · 7일) · 위 75일 매물대·4h OB 없음(비어 있음)")
    assert notify._target_tag({"alert_price": 1.0}) is None             # 안 쟀으면 표시 안 함
    assert "2차" not in notify._target_tag({**base, "bar_kind": "매물대", "bar_px": 1.25, "tgt2": 1.251})


def test_early_wall_and_tag():
    d = {"score": 4, "box_h": 20.0, "up30": 0.66, "poc7_low": 0.12, "zones_broken": False}
    assert ep.early_wall(d) and not ep.early_rocket(d)
    for k, v in (("score", 3), ("up30", 0.2), ("box_h", 40.0), ("poc7_low", 0.05), ("zones_broken", True)):
        assert not ep.early_wall({**d, k: v})
    assert ep.early_wall({**d, "score": 3, "up30": 0.35})          # ⭐3은 위 매물 40%까지(12-08 · 에덴)
    assert not ep.early_wall({**d, "score": 2, "up30": 0.35})
    tags = " · ".join(_tags({"stage": ep.STAGE, "wall": True, "up30": 0.66, "score": 4}))
    assert "🧱매물벽(위 +20% 매물 66% · 뚫으면 크게 · 손절 많음)" in tags and "🚀" not in tags


def test_align_masks_soft_cross():
    n = 10
    m120 = np.array([1.00, 1.00, 1.00, 1.01, 1.02, 1.05, 1.00, 1.00, 1.00, 1.00])
    m240 = np.full(n, 1.0) + np.r_[[0.01] * 3, [0.0] * 7]
    m480 = np.full(n, 1.2)
    bear, soft = ep._align_masks([m120, m240, m480], 4, 0.03)
    assert bear[:3].all() and not bear[3:6].any()
    assert soft[3] and soft[4]                     # 120이 240 위로 +1·+2% — 최근 4봉 안 역배열
    assert not soft[5]                             # +5%는 막 넘은 게 아니다
    b0, s0 = ep._align_masks([m120, m240, m480], 0, 0.03)
    assert (b0 == bear).all() and not s0.any()     # 끄면 예전 그대로
    _, s2 = ep._align_masks([m120, m240, np.full(n, 0.9)], 4, 0.03)
    assert not s2.any()                            # 240<480이 깨지면 아님


def test_cvd_negative_and_soft_align_tags():
    d = {"stage": ep.STAGE, "rocket": True, "box_h": 20.0, "up30": 0.12, "cvd_usd": -53_000.0, "align_soft": True}
    tags = " · ".join(_tags(d))
    assert "⚠️매도우위(CVD −$53K)" in tags and "↗️120선이 240선 막 돌파" in tags
    tags = " · ".join(_tags({**d, "cvd_usd": 12_000.0, "align_soft": False}))
    assert "⚠️" not in tags and "↗️" not in tags


def test_zones_broken_allowed_with_warning():
    d = {"score": 3, "box_h": 20.0, "up30": 0.2, "poc7_low": 0.12, "zones_broken": True}
    assert not ep.early_rocket(d) and ep.early_rocket(d, allow_broken=True)
    assert ep.early_wall({**d, "score": 4, "up30": 0.6}, allow_broken=True)
    tags = " · ".join(_tags({"stage": ep.STAGE, "rocket": True, "box_h": 20.0, "up30": 0.2, "zones_broken": True}))
    assert "⚠️OB·FVG 다 뚫림(붕괴 위험 큼)" in tags


def test_align_tag_shape_allowed_with_warning():
    """12-12(BIO) — 120<240 · 480<240 모양도 🌱 후보로 인정하고 ⚠️ 표시."""
    d = {"stage": ep.STAGE, "rocket": True, "box_h": 20.0, "up30": 0.12, "align_tag": True}
    tags = " · ".join(_tags(d))
    assert "⚠️480선이 240선 아래(완전 역배열 아님)" in tags
    assert "480선" not in " · ".join(_tags({**d, "align_tag": False}))


def test_tag_shape_poc7_relaxed_with_warning():
    """12-12(BIO) — 120<240 · 480<240 모양일 때만 7일 매물 중심 근처도 🚀로 보내고 ⚠️ 표시."""
    d = {"score": 3, "box_h": 20.0, "up30": 0.2, "poc7_low": 0.001, "zones_broken": False}
    assert not ep.early_rocket(d) and ep.early_rocket(d, False, True)
    w = {**d, "up30": 0.38}
    assert not ep.early_wall(w) and ep.early_wall(w, False, True)
    tags = " · ".join(_tags({"stage": ep.STAGE, "rocket": True, "align_tag": True, **d}))
    assert "⚠️7일 매물 중심 근처(+0% · 붕괴 위험)" in tags


def test_long_box_relaxed_with_warning():
    """12-15(LSK) — 1파 전 박스가 36h 넘어도 보내고 ⚠️ 표시."""
    d = {"score": 5, "box_h": 210.0, "up30": 0.35, "poc7_low": 0.15, "zones_broken": False}
    assert not ep.early_wall(d) and ep.early_wall(d, False, False, True)
    r = {**d, "up30": 0.2}
    assert not ep.early_rocket(r) and ep.early_rocket(r, False, False, True)
    tags = " · ".join(_tags({"stage": ep.STAGE, "wall": True, **d}))
    assert "⚠️1파 전 박스 210h(길면 붕괴 많음)" in tags
    assert "⚠️1파 전 박스" not in " · ".join(_tags({"stage": ep.STAGE, "wall": True, **d, "box_h": 20.0}))

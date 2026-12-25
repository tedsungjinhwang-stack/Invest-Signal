"""🔥만 보기(notify.fire_only) — 🔥 줄과 🔻하락 CHoCH만 텔레그램에 싣는다."""

import json

import pandas as pd

from invest_signal import notify, scanner, sent_log
from invest_signal.signals import SignalEvent
from invest_signal.state import AlertState

T = pd.Timestamp("2026-09-30T04:00:00Z")


def _ev(sym, signal, fire=False, **detail):
    d = {"label": {"wave_setup": "파동", "vwap_onset": "상승초입",
                   "leader_break": notify.LEADER_LABEL, "choch_warn": "하락 CHoCH",
                   "spike_bar": "급등봉"}[signal], **detail}
    if fire:
        d["fire"] = True
    return SignalEvent(symbol=sym, signal=signal, bar_time=T, price=1.0, detail=d)


def test_fire_only_keeps_fire_rows_and_choch():
    evs = [_ev("AUSDT", "wave_setup", fire=True), _ev("BUSDT", "wave_setup"),
           _ev("CUSDT", "vwap_onset", fire=True), _ev("DUSDT", "leader_break"),
           _ev("EUSDT", "leader_break", triggers=["🔥진입", "1h단기선돌파"]),
           _ev("FUSDT", "choch_warn"), _ev("GUSDT", "spike_bar", fire=True)]
    got = [e.symbol for e in notify.fire_only(evs)]
    assert got == ["AUSDT", "CUSDT", "EUSDT", "FUSDT", "GUSDT"]      # 🚀급등봉은 항상
    assert [e.symbol for e in notify.fire_only(evs, ("choch_warn",))] == \
        ["AUSDT", "CUSDT", "EUSDT", "FUSDT"]


def test_wave_hold_line_shows_fire():
    e = _ev("AUSDT", "wave_setup", fire=True, stage="ABC", last_price=1.0)
    out = notify.format_events([], [], {}, [e])
    line = [ln for ln in out.splitlines() if ln.startswith("↳ A ")][0]
    assert "🔥" in line


def test_hidden_rows_roundtrip(tmp_path):
    p = str(tmp_path / "sent_log.jsonl")
    rows = sent_log.hidden_rows([_ev("BUSDT", "wave_setup", stage="ABC"),
                                 _ev("DUSDT", "leader_break", triggers=["1h단기선돌파"],
                                     rank=3)])
    sent_log.append(p, "", mode="hidden", hidden=rows)
    got = json.loads(open(p, encoding="utf-8").read())
    assert got["mode"] == "hidden"
    assert got["hidden"][0] == {"symbol": "BUSDT", "signal": "wave_setup",
                                "bar_time": T.isoformat(), "price": 1.0,
                                "label": "파동", "stage": "ABC"}
    assert got["hidden"][1]["triggers"] == ["1h단기선돌파"] and got["hidden"][1]["rank"] == 3


def _run(monkeypatch, tmp_path, crypto, ongoing, fire_only=True):
    cfg = {"notify": {"fire_only": fire_only}}
    monkeypatch.setattr(scanner.cfg_mod, "load", lambda p: cfg)
    monkeypatch.setattr(scanner, "scan_crypto",
                        lambda *a, **k: (crypto, ongoing, [{"symbol": "ZUSDT", "rank": 1,
                                                            "gain_24h": 0.5}]))
    etf = SignalEvent(symbol="SOXL", signal="pullback", bar_time=T, price=1.0,
                      detail={"label": "눌림목"})
    monkeypatch.setattr(scanner, "scan_yfinance", lambda *a, **k: ([etf], [], {}, {}))
    monkeypatch.setattr(scanner, "_scan_community", lambda *a, **k: {"x": 1})
    monkeypatch.setattr(notify, "_community_lines", lambda c: ["📣 커뮤니티"] if c else [])
    sent = []
    monkeypatch.setattr(notify, "send_telegram", lambda msg, log=print: sent.append(msg) or True)
    state_path = str(tmp_path / "state" / "alerts_state.json")
    scanner.run("x.yaml", state_path, log=lambda *a: None)
    return sent, AlertState(state_path), sent_log.default_path(state_path)


def test_run_sends_only_fire_and_choch(monkeypatch, tmp_path):
    fire_w = _ev("AUSDT", "wave_setup", fire=True)
    plain_w = _ev("BUSDT", "wave_setup")
    choch = _ev("FUSDT", "choch_warn", broken_low=1.1, from_high=-0.05)
    hold_fire = _ev("HUSDT", "leader_break", fire=True, last_price=1.0, watch_days=2)
    hold_plain = _ev("IUSDT", "leader_break", last_price=1.0, watch_days=2)
    sent, state, log_path = _run(monkeypatch, tmp_path, [fire_w, plain_w, choch],
                                 [hold_fire, hold_plain])
    assert len(sent) == 1
    msg = sent[0]
    assert ">A<" in msg and ">F<" in msg and "\n↳ H " in msg
    assert ">B<" not in msg and "\n↳ I " not in msg and "SOXL" not in msg
    assert "📣" not in msg and "4h 시그널" not in msg
    assert msg.startswith("🔥 <b>떡상조짐</b> · 🔻 <b>하락 CHoCH</b> · ")
    assert "24h 상승률 TOP" in msg and ">Z<" in msg      # 5위까지 순위표는 그대로
    # 뺀 줄은 상태에 안 남는다 — 🔥가 나중에 붙으면 그때 나가야 한다
    assert not state.is_new(fire_w.dedup_key) and not state.is_new(choch.dedup_key)
    assert state.is_new(plain_w.dedup_key)
    row = json.loads(open(log_path, encoding="utf-8").read().splitlines()[-1])
    assert {h["symbol"] for h in row["hidden"]} == {"BUSDT", "SOXL"}


def test_run_sends_nothing_when_no_fire(monkeypatch, tmp_path):
    sent, state, log_path = _run(monkeypatch, tmp_path, [_ev("BUSDT", "wave_setup")], [])
    assert sent == []
    row = json.loads(open(log_path, encoding="utf-8").read().splitlines()[-1])
    assert row["mode"] == "hidden" and row["hidden"][0]["symbol"] == "BUSDT"


def test_run_fire_only_off_sends_everything(monkeypatch, tmp_path):
    sent, _, _ = _run(monkeypatch, tmp_path, [_ev("BUSDT", "wave_setup")], [],
                      fire_only=False)
    msg = sent[0] if len(sent) == 1 else ""
    assert ">B<" in msg and "SOXL" in msg and "📣" in msg and "24h 상승률 TOP" in msg


def test_fire_only_title_names_what_is_inside():
    fire = _ev("AUSDT", "wave_setup", fire=True)
    choch = _ev("FUSDT", "choch_warn")
    assert notify.fire_only_title([fire]) == "🔥 <b>떡상조짐</b>"
    assert notify.fire_only_title([choch]) == "🔻 <b>하락 CHoCH</b>"
    assert notify.fire_only_title([choch, fire]) == "🔥 <b>떡상조짐</b> · 🔻 <b>하락 CHoCH</b>"
    spike = _ev("GUSDT", "spike_bar")
    assert notify.fire_only_title([choch, spike, fire]) == \
        "🔥 <b>떡상조짐</b> · 🚀 <b>급등봉</b> · 🔻 <b>하락 CHoCH</b>"
    assert notify.fire_only_title([spike], ("choch_warn",)) == "🔥 <b>떡상조짐</b>"


def test_run_sends_spike_bar_without_fire(monkeypatch, tmp_path):
    """🚀급등봉은 🔥 없이도 나간다 — 새 줄(•)·추적 줄(↳) 모두."""
    spike = _ev("SUSDT", "spike_bar", body=0.09, vol_mult=12.0)
    spike_hold = _ev("TUSDT", "spike_bar", body=0.08, vol_mult=9.0, since=0.03,
                     last_price=1.0)
    plain_w = _ev("BUSDT", "wave_setup")
    sent, state, _ = _run(monkeypatch, tmp_path, [spike, plain_w], [spike_hold])
    msg = sent[0] if len(sent) == 1 else ""
    assert msg.startswith("🚀 <b>급등봉</b> · ")
    assert ">S<" in msg and "몸통 +9.0%" in msg and "\n↳ T " in msg
    assert ">B<" not in msg
    assert not state.is_new(spike.dedup_key)


def test_daily_wave_lines_pass_without_fire():
    """🌊 일봉 단기·장기 추세선 줄은 🔥 없이도 나간다(10-04). 4h 파동은 여전히 🔥만."""
    d1 = SignalEvent(symbol="DUSDT", signal="wave_setup", bar_time=T, price=1.0,
                     detail={"label": "파동", "stage": "일봉ABC", "interval": "1d",
                             "touched": "단기선", "kind": "돌파"})
    d2 = SignalEvent(symbol="EUSDT", signal="wave_setup", bar_time=T, price=1.0,
                     detail={"label": "파동", "stage": "일봉장기선돌파", "interval": "1d"})
    h4 = SignalEvent(symbol="FUSDT", signal="wave_setup", bar_time=T, price=1.0,
                     detail={"label": "파동", "stage": "ABC", "interval": "4h",
                             "touched": "단기선", "kind": "돌파"})
    assert [e.symbol for e in notify.fire_only([d1, d2, h4])] == ["DUSDT", "EUSDT"]
    assert notify.fire_only([d1], ("spike_bar",)) == []                   # 설정에서 빼면 안 나간다
    assert notify.fire_only_title([d1, d2]) == "🌊 <b>일봉 파동</b>"


def test_pullback_trigger_passes_fire_only_without_fire():
    e = _ev("PUSDT", "leader_break", triggers=["🎯눌림목타점"])
    plain = _ev("QUSDT", "leader_break", triggers=["4h단기선터치"])
    always = ("spike_bar", "leader_break:🎯눌림목타점")
    assert [x.symbol for x in notify.fire_only([e, plain], always)] == ["PUSDT"]
    assert notify.fire_only_title([e], always) == "🎯 <b>눌림목 타점</b>"


def test_leader_only_triggers_keeps_just_pullback_rows(monkeypatch, tmp_path):
    """10-11 — ⚡는 🎯눌림목타점 새 줄만. ⚡ 추적 줄은 빼고 다른 칸은 그대로. 순위표는 싣는다(10-12)."""
    pb = _ev("PUSDT", "leader_break", triggers=["🎯눌림목타점", "3파진입"])
    fire_lb = _ev("FUSDT", "leader_break", fire=True, triggers=["4h단기선터치"])
    wave = _ev("WUSDT", "wave_setup", fire=True)
    hold = _ev("HUSDT", "leader_break", fire=True, last_price=1.0, watch_days=2)
    cfg = {"notify": {"fire_only": True, "leader_only_triggers": ["🎯눌림목타점"],
                      "always_show": ["leader_break:🎯눌림목타점"]}}
    monkeypatch.setattr(scanner.cfg_mod, "load", lambda p: cfg)
    monkeypatch.setattr(scanner, "scan_crypto",
                        lambda *a, **k: ([pb, fire_lb, wave], [hold],
                                         [{"symbol": "ZUSDT", "rank": 1, "gain_24h": 0.5}]))
    monkeypatch.setattr(scanner, "scan_yfinance", lambda *a, **k: ([], [], {}, {}))
    monkeypatch.setattr(scanner, "_scan_community", lambda *a, **k: {})
    sent = []
    monkeypatch.setattr(notify, "send_telegram", lambda msg, log=print: sent.append(msg) or True)
    state_path = str(tmp_path / "state" / "alerts_state.json")
    scanner.run("x.yaml", state_path, log=lambda *x: None)
    msg = sent[0]
    assert ">P<" in msg and ">W<" in msg
    assert ">F<" not in msg and "↳ H " not in msg
    assert "24h 상승률 TOP" in msg and ">Z<" in msg
    st = AlertState(state_path)
    assert not st.is_new(pb.dedup_key) and st.is_new(fire_lb.dedup_key)


def test_onset_in_always_show_passes_without_fire():
    """10-11 — 🟢상승초입은 🔥 없이도 싣고 🔥는 표시만."""
    plain = _ev("OUSDT", "vwap_onset")
    fire = _ev("PUSDT", "vwap_onset", fire=True)
    always = ("spike_bar", "vwap_onset")
    assert [e.symbol for e in notify.fire_only([plain, fire], always)] == ["OUSDT", "PUSDT"]
    assert notify.fire_only_title([plain], always) == "🟢 <b>상승초입</b>"
    assert notify.fire_only_title([plain, fire], always) == "🔥 <b>떡상조짐</b> · 🟢 <b>상승초입</b>"


def test_hide_holds_drops_tracked_lines_only(monkeypatch, tmp_path):
    """10-11 — notify.hide_holds 칸은 • 새 줄만 싣고 ↳ 추적 줄은 뺀다."""
    new = _ev("NUSDT", "vwap_onset")
    hold = _ev("HUSDT", "vwap_onset", last_price=1.0)
    w4 = _ev("WUSDT", "wave_setup", fire=True, stage="ABC", last_price=1.0)
    wd = _ev("DUSDT", "wave_setup", stage="일봉ABC", interval="1d", last_price=1.0)
    sp = _ev("SUSDT", "spike_bar", body=0.09, vol_mult=12.0, since=0.01, last_price=1.0)
    cfg = {"notify": {"fire_only": True,
                      "always_show": ["spike_bar", "vwap_onset", "wave_setup:일봉ABC"],
                      "hide_holds": ["vwap_onset", "wave_setup:ABC"]}}
    monkeypatch.setattr(scanner.cfg_mod, "load", lambda p: cfg)
    monkeypatch.setattr(scanner, "scan_crypto", lambda *a, **k: ([new], [hold, w4, wd, sp], []))
    monkeypatch.setattr(scanner, "scan_yfinance", lambda *a, **k: ([], [], {}, {}))
    monkeypatch.setattr(scanner, "_scan_community", lambda *a, **k: {})
    sent = []
    monkeypatch.setattr(notify, "send_telegram", lambda msg, log=print: sent.append(msg) or True)
    scanner.run("x.yaml", str(tmp_path / "state" / "alerts_state.json"), log=lambda *x: None)
    msg = sent[0]
    assert ">N<" in msg and "↳ D " in msg and "↳ S " in msg
    assert "↳ H " not in msg and "↳ W " not in msg



def test_board_sent_alone_when_no_signal(monkeypatch, tmp_path):
    """10-13 — board_always면 새 시그널이 없어도 순위표만 보낸다."""
    cfg = {"notify": {"fire_only": True, "board_always": True}}
    monkeypatch.setattr(scanner.cfg_mod, "load", lambda p: cfg)
    monkeypatch.setattr(scanner, "scan_crypto",
                        lambda *a, **k: ([], [], [{"symbol": "ZUSDT", "rank": 1, "gain_24h": 0.5}]))
    monkeypatch.setattr(scanner, "scan_yfinance", lambda *a, **k: ([], [], {}, {}))
    monkeypatch.setattr(scanner, "_scan_community", lambda *a, **k: {})
    sent = []
    monkeypatch.setattr(notify, "send_telegram", lambda msg, log=print: sent.append(msg) or True)
    scanner.run("x.yaml", str(tmp_path / "state" / "alerts_state.json"), log=lambda *x: None)
    assert len(sent) == 1 and "24h 상승률 TOP" in sent[0] and ">Z<" in sent[0]


def test_trigger_labels_carry_short_description():
    """11-06 — ⚡ 줄의 🎯 이름 옆에 한 줄 설명."""
    e = _ev("PUSDT", "leader_break", triggers=["🎯눌림목타점4", "🧲1h240선터치"])
    line = [ln for ln in notify.format_events([e], [], {}).splitlines() if ">P<" in ln][0]
    assert "🆕🎯눌림목타점4(1h 월VWAP상단 돌파 후 VWAP 터치)·🧲1h240선터치" in line



def test_board_only_on_the_hour_with_30min_scans(monkeypatch, tmp_path):
    """11-28 — 30분 스캔: board_minute_before=30이면 :30 이후 실행에선 순위표만 나가는 메시지를 안 보낸다."""
    import pandas as pd
    cfg = {"notify": {"fire_only": True, "board_always": True, "board_minute_before": 30}}
    monkeypatch.setattr(scanner.cfg_mod, "load", lambda p: cfg)
    monkeypatch.setattr(scanner, "scan_crypto",
                        lambda *a, **k: ([], [], [{"symbol": "ZUSDT", "rank": 1, "gain_24h": 0.5}]))
    monkeypatch.setattr(scanner, "scan_yfinance", lambda *a, **k: ([], [], {}, {}))
    monkeypatch.setattr(scanner, "_scan_community", lambda *a, **k: {})
    sent = []
    monkeypatch.setattr(notify, "send_telegram", lambda msg, log=print: sent.append(msg) or True)
    real = pd.Timestamp.now
    for minute, want in ((5, 1), (35, 0)):
        sent.clear()
        monkeypatch.setattr(pd.Timestamp, "now",
                            classmethod(lambda cls, tz=None, m=minute: real(tz="UTC").replace(minute=m)))
        scanner.run("x.yaml", str(tmp_path / f"s{minute}" / "alerts_state.json"), log=lambda *x: None)
        assert len(sent) == want


def test_onset_only_cfg_keeps_only_vwap_onset():
    cfg = {"signal": {"vwap_onset": {"enabled": True}, "leader_break": {"enabled": True},
                      "whale_exit": {"enabled": True}, "fire2": {"enabled": True}},
           "notify": {"board_always": True}}
    c = scanner._onset_only_cfg(cfg)
    assert c["signal"]["vwap_onset"]["enabled"] and c["signal"]["fire2"]["enabled"]
    assert not c["signal"]["leader_break"]["enabled"] and not c["signal"]["whale_exit"]["enabled"]
    assert c["notify"]["board_always"] is True                 # 12-02 — 30분 스캔에도 순위표
    assert c["signal"]["leader_break"]["board_only"]           # ⚡ 판정 없이 티커로 순위표만
    assert cfg["signal"]["leader_break"]["enabled"] and "board_only" not in cfg["signal"]["leader_break"]   # 원본은 그대로


def test_leader_board_only_uses_ticker():
    cfg = {"signal": {"leader_break": {"enabled": False, "board_only": True, "top_n": 5, "board_top": 5,
                                       "min_turnover_usd": 8e6}}}
    tick = {f"S{i}USDT": {"change_pct": i / 100, "quote_volume": 1e7, "last": 1.0} for i in range(10)}
    tick["THINUSDT"] = {"change_pct": 9.0, "quote_volume": 1e5, "last": 1.0}
    ev, hold, board = scanner._scan_leader_break(None, "fapi", list(tick), cfg, ticker=tick)
    assert ev == [] and hold == [] and [b["symbol"] for b in board] == ["S9USDT", "S8USDT", "S7USDT", "S6USDT", "S5USDT"]


def test_leader_1h_fast_passes_filters():
    # 11-29 ⚡는 1h단기선 돌파·터치 + 🎯눌림목타점3만 — config의 always_show·leader_only_triggers 통과
    import yaml
    from invest_signal import notify
    from invest_signal.signals import SignalEvent
    cfg = yaml.safe_load(open("config.yaml"))
    always = tuple(cfg["notify"]["always_show"]); only = cfg["notify"]["leader_only_triggers"]
    for trig in ("1h단기선돌파", "1h단기선터치"):
        e = SignalEvent(symbol="XUSDT", signal="leader_break", bar_time=pd.Timestamp("2026-11-29", tz="UTC"),
                        price=1.0, detail={"triggers": [trig]})
        assert notify.fire_only([e], always) == [e] and trig in only
    e = SignalEvent(symbol="XUSDT", signal="leader_break", bar_time=pd.Timestamp("2026-11-29", tz="UTC"),
                    price=1.0, detail={"triggers": ["🧲1h240선터치"]})
    assert notify.fire_only([e], always) == []
    for trig in ("🎯눌림목타점3", "🧱1h장기선터치"):                         # 12-01 끔
        e = SignalEvent(symbol="XUSDT", signal="leader_break", bar_time=pd.Timestamp("2026-11-29", tz="UTC"),
                        price=1.0, detail={"triggers": [trig]})
        assert notify.fire_only([e], always) == [] and trig not in only


def test_fast_touch_down_only():
    import numpy as np
    from invest_signal.signals import leader_break as lb
    n = 80
    idx = pd.date_range("2026-11-01", periods=n, freq="1h", tz="UTC")
    c = np.r_[np.linspace(100, 80, 50), np.linspace(80, 95, 30)]
    df = pd.DataFrame({"Open": c, "High": c * 1.02, "Low": c * 0.98, "Close": c, "Volume": 1.0}, index=idx)
    from invest_signal.indicators import supertrend_full
    d = supertrend_full(df, 22, 3.0)["dir"].to_numpy()
    for t, kind in lb._fast_events(df, lb.Params(entry_fast_touch_down=True), n):
        assert kind == "돌파" or d[t] < 0                 # 터치는 하락 수트일 때만


def test_watch_floor_separate():
    from invest_signal.signals import leader_break as lb
    tick = {"A": {"quote_volume": 30e6}, "B": {"quote_volume": 8.5e6}, "C": {"quote_volume": 5e6}}
    p = lb.Params(min_turnover_usd=20e6, watch_min_turnover_usd=8e6, max_watch=10)
    got = lb.watch_list([("A", tick["A"])], {"B": "2026-11-26", "C": "2026-11-26"}, {"A", "B", "C"}, p, tick)
    assert [s for s, _ in got] == ["A", "B"]                                  # MANTRA형 $8.5M 이월분은 남는다
    p2 = lb.Params(min_turnover_usd=20e6, max_watch=10)
    assert [s for s, _ in lb.watch_list([("A", tick["A"])], {"B": "x"}, {"A", "B"}, p2, tick)] == ["A"]


def test_pullback_only_turnover_floor(monkeypatch):
    # 12-06 — ↩️되돌림만 24h $8M+, 3파 확정은 $2M+ 그대로
    from invest_signal.signals import vwap_onset as vo
    idx = pd.date_range("2026-12-06", periods=5, freq="15min", tz="UTC")
    df = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 1.0}, index=idx)
    mk = lambda stage: SignalEvent(symbol="XUSDT", signal="vwap_onset", bar_time=idx[-1], price=1.0, detail={"stage": stage, "retrace": 0.5})
    monkeypatch.setattr(vo, "detect", lambda *a, **k: [])
    monkeypatch.setattr(vo, "confirms", lambda *a, **k: [mk(vo.CONFIRM_STAGE)])
    monkeypatch.setattr(vo, "pullbacks", lambda *a, **k: [mk(vo.PULLBACK_STAGE)])
    monkeypatch.setattr(vo, "reaches", lambda *a, **k: [])
    monkeypatch.setattr(scanner.data_binance, "premium_mean", lambda *a, **k: None)
    cfg = {"signal": {"vwap_onset": {"enabled": True, "entry_alert": False, "burst_alert": False,
                                     "burst_min_turnover_usd": 2e6, "pullback_min_turnover_usd": 8e6}}}
    tick = {"XUSDT": {"quote_volume": 6.4e6, "change_pct": 0.01}}
    ev, _ = scanner._scan_vwap_onset(cfg, {"XUSDT": df}, {"XUSDT": df}, tick, log=lambda *a: None)
    assert [e.detail["stage"] for e in ev] == [vo.CONFIRM_STAGE]
    tick["XUSDT"]["quote_volume"] = 9e6
    ev, _ = scanner._scan_vwap_onset(cfg, {"XUSDT": df}, {"XUSDT": df}, tick, log=lambda *a: None)
    assert sorted(e.detail["stage"] for e in ev) == sorted([vo.CONFIRM_STAGE, vo.PULLBACK_STAGE])


def test_board_message_only_on_four_hour_scan(monkeypatch, tmp_path):
    """12-25 — board_close_only: 순위표만 나가는 메시지는 4시간 마감 스캔에서만. 매시·30분 스캔에선 안 보낸다."""
    cfg = {"notify": {"fire_only": True, "board_always": True, "board_minute_before": 60, "board_close_only": True}}
    monkeypatch.setattr(scanner.cfg_mod, "load", lambda p: cfg)
    monkeypatch.setattr(scanner, "scan_crypto",
                        lambda *a, **k: ([], [], [{"symbol": "ZUSDT", "rank": 1, "gain_24h": 0.5}]))
    monkeypatch.setattr(scanner, "scan_yfinance", lambda *a, **k: ([], [], {}, {}))
    monkeypatch.setattr(scanner, "_scan_community", lambda *a, **k: {})
    sent = []
    monkeypatch.setattr(notify, "send_telegram", lambda msg, log=print: sent.append(msg) or True)
    st = str(tmp_path / "alerts_state.json")
    scanner.run("x.yaml", st, intrabar=True, log=lambda *x: None)
    scanner.run("x.yaml", st, onset_only=True, log=lambda *x: None)
    assert sent == []
    scanner.run("x.yaml", st, log=lambda *x: None)
    assert len(sent) == 1 and "24h 상승률 TOP" in sent[0]

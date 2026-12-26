"""스캐너 흐름 — 설정 · 모드 · 중복 방지 · 발송."""

import json
import re

import numpy as np
import pandas as pd
import pytest
import yaml

from invest_signal import data_binance, notify, scanner
from invest_signal.signals import (SignalEvent, box_breakout, early_pullback, leader_break, mom_pullback,
                                   vwap_top_short, wave_short, whale_exit)

MODULES = {m.NAME: m for m in (box_breakout, early_pullback, leader_break, mom_pullback, vwap_top_short, wave_short, whale_exit)}


def _ev(sym="XUSDT", sig="whale_exit", hour=1):
    return SignalEvent(sym, sig, pd.Timestamp(f"2026-12-26 {hour:02d}:00", tz="UTC"), 1.0, {"gap": 0.1})


def test_config_has_every_signal_and_only_known_keys():
    """config.yaml의 오타·지운 설정이 조용히 무시되지 않게."""
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    assert set(cfg["signal"]) == set(MODULES) == set(notify.SECTIONS)
    extra = {"enabled"}
    for name, s in cfg["signal"].items():
        fields = set(MODULES[name].Params.__dataclass_fields__) | extra | ({"min_turnover_usd"} if name == "early_pullback" else set())
        assert set(s) <= fields, (name, set(s) - fields)
        assert s["enabled"] is True
        assert scanner._params(MODULES[name].Params, s)
    p = scanner._params(early_pullback.Params, cfg["signal"]["early_pullback"])
    assert p.early_pullback == 0.2 and p.early_cvd is False and p.early_wall and p.early_long_box and p.early_box_max == 3


def test_collapse_keeps_latest_per_symbol_signal():
    got = scanner._collapse([_ev(hour=1), _ev(hour=3), _ev("YUSDT", hour=2)])
    assert sorted((e.symbol, e.bar_time.hour) for e in got) == [("XUSDT", 3), ("YUSDT", 2)]


def test_stamp_turnover_floor():
    e = _ev()
    assert not scanner._stamp(e, {"XUSDT": {"quote_volume": 1e6, "change_pct": 0.1}}, 2e6)
    assert scanner._stamp(e, {"XUSDT": {"quote_volume": 3e6, "change_pct": 0.1}}, 2e6) and e.detail["gain_24h"] == 0.1
    assert scanner._stamp(_ev(), None, 2e6)                                  # 티커가 없으면 막지 않는다


@pytest.fixture
def env(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(open("config.yaml", encoding="utf-8").read())
    box = {"events": [], "board": [{"symbol": "AUSDT", "rank": 1, "gain_24h": 0.3, "price": 1.0}], "sent": [], "ok": True, "modes": []}

    def scan(c, state, mode, log):
        box["modes"].append(mode)
        return list(box["events"]), box["board"]

    monkeypatch.setattr(scanner, "scan", scan)
    monkeypatch.setattr(notify, "send_telegram", lambda m, log=print: box["sent"].append(m) or box["ok"])
    box["run"] = lambda mode="intrabar", **k: scanner.run(str(cfg), str(tmp_path / "alerts_state.json"), mode=mode, log=lambda *a: None, **k)
    box["dir"] = tmp_path
    return box


def test_board_message_only_on_four_hour_scan(env):
    assert env["run"]("intrabar") == env["run"]("onset") == 0 and env["sent"] == []
    env["run"]("close")
    assert len(env["sent"]) == 1 and env["sent"][0].startswith("📈")


def test_new_signal_sent_once_with_board(env):
    env["events"] = [_ev()]
    env["run"]("onset")
    env["run"]("intrabar")
    assert len(env["sent"]) == 1 and "세력 이탈" in env["sent"][0] and "24h 상승률 TOP" in env["sent"][0]
    log = [json.loads(x) for x in (env["dir"] / "sent_log.jsonl").read_text().splitlines()]
    assert [x["mode"] for x in log] == ["onset"]


def test_failed_send_is_retried_and_dry_run_saves_nothing(env):
    env["events"], env["ok"] = [_ev()], False
    assert env["run"]() == 1
    env["ok"] = True
    assert env["run"](dry_run=True) == 0 and len(env["sent"]) == 1
    assert env["run"]() == 0 and len(env["sent"]) == 2


def test_scan_failure_returns_error(env, monkeypatch):
    monkeypatch.setattr(scanner, "scan", lambda *a: (_ for _ in ()).throw(RuntimeError("x")))
    assert env["run"]("close") == 1 and env["sent"] == []


def test_full_scan_wiring(tmp_path, monkeypatch):
    """가짜 거래소로 scan 전체를 돌린다 — onset은 1h·인덱스 요청이 없고 순위표는 나온다."""
    n = 1000
    end = pd.Timestamp.now(tz="UTC").floor("15min")

    def frame(freq, k, seed):
        freq = freq.replace("15m", "15min")
        c = 1 + 0.01 * np.cumsum(np.random.default_rng(seed).normal(size=k)) / 10
        o = np.r_[c[0], c[:-1]]
        return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.002, "Low": np.minimum(o, c) * 0.998, "Close": c, "Volume": 1e6,
                             "QuoteVolume": 1e6, "TakerBuyQuote": 5e5}, index=pd.date_range(end=end - pd.Timedelta(freq), periods=k, freq=freq))

    syms, asked = ["AUSDT", "BUSDT", "CUSDT"], []
    monkeypatch.setattr(data_binance, "resolve_source", lambda *a: ("fapi", syms))
    monkeypatch.setattr(data_binance, "fetch_all", lambda s, y, src, **k: {x: frame("4h", 750, i) for i, x in enumerate(y)})
    monkeypatch.setattr(data_binance, "ticker_24h", lambda *a: {x: {"change_pct": 0.1 * i, "quote_volume": 2e7, "last": 1.0} for i, x in enumerate(syms)})
    monkeypatch.setattr(data_binance, "klines", lambda s, y, src, iv, limit=0, include_live=False: asked.append(iv) or frame(iv, min(limit, n), 7))
    monkeypatch.setattr(data_binance, "index_klines", lambda s, y, src, iv, limit=0: asked.append("index") or frame(iv, limit, 7) * 1.2)
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    st = scanner.AlertState(str(tmp_path / "s.json"))
    ev, board = scanner.scan(cfg, st, "onset", log=lambda *a: None)
    assert set(asked) == {"15m"} and [b["symbol"] for b in board] == ["CUSDT", "BUSDT", "AUSDT"]
    assert st.vwap_watch["source"] == "fapi" and all("wait" in v for v in st.vwap_watch["watch"].values())
    ev, board = scanner.scan(cfg, st, "intrabar", log=lambda *a: None)
    assert {"1h", "index"} <= set(asked) and {e.symbol for e in ev if e.signal == "whale_exit"} == set(syms)
    assert set(st.recent_leaders()) == set(syms)
    assert not re.search(r"\bNone\b|\bnan\b", notify.format_events(ev, board))

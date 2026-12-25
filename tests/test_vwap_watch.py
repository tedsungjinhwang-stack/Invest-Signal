"""5분마다 가벼운 확인(12-25) — 감시 목록만 · 진행 중 봉으로 바로 · 중복 없이."""

import importlib.util
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from invest_signal import data_binance, notify, scanner
from invest_signal.signals import vwap_top_short as vt
from invest_signal.state import AlertState
from test_vwap_top_short import _first, _frame

_spec = importlib.util.spec_from_file_location("pick_mode", "scripts/pick_mode.py")
pm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pm)


def _t(h, m):
    return datetime(2026, 12, 25, h, m, tzinfo=timezone.utc)


def test_pick_mode_five_minute_cron():
    last, got = None, []
    for i in range(0, 24 * 60, 5):                                         # 크론 5분마다 · 전체 스캔은 2분 뒤 끝난다
        now = _t(i // 60, i % 60)
        m = pm.pick(now, last)
        got.append((now, m))
        if m != "watch":
            last = now + timedelta(minutes=2)
    full = [(t, m) for t, m in got if m != "watch"]
    assert len(full) == 48 and all(t.minute in (0, 30) for t, _ in full)
    assert [t.hour for t, m in full if m == "close"] == [0, 4, 8, 12, 16, 20]
    assert all((m == "onset") == (t.minute == 30) for t, m in full)


def test_pick_mode_old_cron_and_delays():
    assert pm.pick(_t(9, 0), _t(8, 32)) == "intrabar" and pm.pick(_t(9, 31), _t(9, 2)) == "onset"
    assert pm.pick(_t(12, 9), _t(11, 33)) == "close"                       # 정각 실행이 밀려도 전체로
    assert pm.pick(_t(9, 5), None) == "intrabar"                           # 기록이 없으면 전체
    assert pm.pick(_t(9, 32), _t(9, 31)) == "watch"                        # 방금 전체가 끝났으면 다시 안 돈다


NOON = _t(12, 0)                          # 세션 초반(00~02 UTC)이 아닌 시각


@pytest.fixture
def env(tmp_path, monkeypatch):
    df = _frame()
    x = _first(df)
    df = df.iloc[:x["pos"] + 1].assign(QuoteVolume=1e6)
    sent = []
    monkeypatch.setattr(data_binance, "klines", lambda s, sym, *a, include_live=False, **k: df if include_live else None)
    monkeypatch.setattr(data_binance, "ticker_24h", lambda *a: {
        "XUSDT": {"quote_volume": 5e7, "change_pct": 0.4}, "YUSDT": {"quote_volume": 5e7, "change_pct": 0.1}})
    monkeypatch.setattr(notify, "send_telegram", lambda m, log=print: sent.append(m) or True)
    cfg, st = tmp_path / "config.yaml", tmp_path / "alerts_state.json"
    cfg.write_text("signal:\n  vwap_top_short:\n    enabled: true\n")
    top = {"rank": 1, "gain": 0.5, "now": None, "last": (x["bar"] - pd.Timedelta(hours=5)).isoformat()}
    scanner._save_vwap_watch(str(st), {"ts": NOON.isoformat(), "source": "fapi", "watch": {"XUSDT": top}})
    return str(cfg), str(st), sent, x


def test_watch_sends_once(env):
    cfg, st, sent, x = env
    assert scanner.run_watch(cfg, st, log=lambda *a: None, now=NOON) == 0
    assert len(sent) == 1 and "세션VWAP 상단" in sent[0] and "🔥지금 상승률 1위" in sent[0]
    assert scanner.run_watch(cfg, st, log=lambda *a: None, now=NOON) == 0 and len(sent) == 1      # 같은 자리는 한 번만
    assert json.loads((open(st.replace("alerts_state.json", "sent_log.jsonl")).readlines())[-1])["mode"] == "watch"


def test_same_trend_touch_not_sent_again_at_other_bar(env):
    """진행 중 봉으로 먼저 보낸 뒤 자리가 다음 봉으로 바뀌어도 같은 추세선 터치면 다시 안 보낸다."""
    cfg, st, sent, x = env
    s = AlertState(st)
    s.mark(f"XUSDT|{vt.NAME}|{(x['arm'] + pd.Timedelta(hours=1)).isoformat()}|{vt.STAGE}")
    s.save()
    assert scanner.run_watch(cfg, st, log=lambda *a: None, now=NOON) == 0 and sent == []
    s = AlertState(st)
    s._alerts = {f"XUSDT|{vt.NAME}|{x['arm'].isoformat()}|{vt.STAGE}": datetime.now(timezone.utc).isoformat()}
    s.save()                                                               # 그 전 추세선 터치 때 보낸 것이면 새로 낸다
    assert scanner.run_watch(cfg, st, log=lambda *a: None, now=NOON) == 0 and len(sent) == 1


def test_watch_only_fetches_waiting_coins(env, monkeypatch):
    """상단 터치만 남은 코인만 받고, 보낼 게 없으면 전 종목 티커도 안 받는다. 세션 첫 2시간은 아무것도 안 받는다."""
    cfg, st, sent, x = env
    full = _frame().assign(QuoteVolume=1e6)
    before = full.iloc[:x["pos"]]                                          # 닿기 직전
    assert vt.waiting(before) and not vt.waiting(full.iloc[:x["pos"] + 1])
    calls = []
    monkeypatch.setattr(data_binance, "klines", lambda s, sym, *a, **k: calls.append(sym) or before)
    monkeypatch.setattr(data_binance, "ticker_24h", lambda *a: calls.append("티커") or {})
    d = json.load(open(scanner._vwap_watch_path(st)))
    d["watch"] = {"XUSDT": {**d["watch"]["XUSDT"], "wait": True}, "ZUSDT": {**d["watch"]["XUSDT"], "wait": False}}
    d["ts"] = _t(8, 0).isoformat()
    scanner._save_vwap_watch(st, d)
    assert scanner.run_watch(cfg, st, log=lambda *a: None, now=_t(8, 5)) == 0
    assert calls == ["XUSDT"] and sent == []
    d["ts"] = _t(1, 0).isoformat()
    scanner._save_vwap_watch(st, d)
    assert scanner.run_watch(cfg, st, log=lambda *a: None, now=_t(1, 5)) == 0 and calls == ["XUSDT"]


def test_watch_skips_without_fresh_list_and_retries_on_send_failure(env, monkeypatch):
    cfg, st, sent, _ = env
    later = NOON + timedelta(hours=5)
    assert scanner.run_watch(cfg, st, log=lambda *a: None, now=later) == 0 and sent == []
    monkeypatch.setattr(notify, "send_telegram", lambda m, log=print: False)
    assert scanner.run_watch(cfg, st, log=lambda *a: None, now=NOON) == 1
    monkeypatch.setattr(notify, "send_telegram", lambda m, log=print: sent.append(m) or True)
    assert scanner.run_watch(cfg, st, log=lambda *a: None, now=NOON) == 0 and len(sent) == 1

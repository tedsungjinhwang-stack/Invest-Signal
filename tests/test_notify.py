"""메시지 모양 — 머리 · 칸 순서 · 순위표 · 나눠 보내기."""

import pandas as pd

from invest_signal import notify
from invest_signal.notify import split_chunks
from invest_signal.signals import SignalEvent

BOARD = [{"symbol": "AUSDT", "rank": 1, "gain_24h": 0.26, "price": 0.010128}, {"symbol": "BUSDT", "rank": 2, "gain_24h": 0.1, "price": None}]


def _whale(sym, gap=-0.07):
    return SignalEvent(sym, "whale_exit", pd.Timestamp("2026-12-26 02:45", tz="UTC"), 0.0047, {"gap": gap, "pump_24h": 0.31, "turnover_24h": 3e7})


def _leader(sym, turn):
    return SignalEvent(sym, "leader_break", pd.Timestamp("2026-12-26 02:00", tz="UTC"), 1.0,
                       {"triggers": ["1h단기선돌파"], "turnover_24h": turn, "gain_24h": 0.2})


def test_board_only_message():
    msg = notify.format_events([], BOARD)
    assert msg.startswith("📈 <b>24h 상승률 TOP</b> · ") and msg.count("24h 상승률 TOP") == 1
    assert '1. <a href="https://www.binance.com/en/futures/AUSDT">A</a>  0.010128 · +26%' in msg and "2. " in msg


def test_sections_in_fixed_order_with_board_last():
    msg = notify.format_events([_whale("WUSDT"), _leader("SMALLUSDT", 1e7), _leader("BIGUSDT", 9e7)], BOARD)
    assert msg.startswith("⚡ <b>모멘텀 1h 단기선</b> · 🚨 <b>세력 이탈</b> · ")
    assert msg.index("BIG<") < msg.index("SMALL<") < msg.index(">W<") < msg.index("24h 상승률 TOP")   # ⚡는 거래대금 순
    assert "현선갭 -7.0%(선물&lt;현물)" in msg                             # HTML 이스케이프(안 하면 통째로 400)
    assert "24h 상승률 TOP" not in notify.format_events([_whale("WUSDT")])


def test_every_signal_has_section_and_tags():
    assert set(notify.SECTIONS) == set(notify.TAGS)


def test_split_chunks_preserves_content():
    text = "\n".join(f"line {i} " + "x" * 80 for i in range(200))
    chunks = split_chunks(text, size=1000)
    assert all(len(c) <= 1000 for c in chunks)
    assert "\n".join(chunks) == text

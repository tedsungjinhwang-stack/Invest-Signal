"""상태(중복 방지 · ⚡ 등재 이력)."""

import json
from datetime import datetime, timedelta, timezone

import pandas as pd

from invest_signal.signals import SignalEvent
from invest_signal.state import AlertState


def _event(symbol):
    return SignalEvent(symbol=symbol, signal="box_breakout", bar_time=pd.Timestamp("2026-07-21 04:00", tz="UTC"), price=123.45)


def test_state_dedup_roundtrip(tmp_path):
    p = str(tmp_path / "state.json")
    st = AlertState(p)
    key = _event("BTCUSDT").dedup_key
    assert st.is_new(key)
    st.mark(key)
    st.save()
    st2 = AlertState(p)
    assert not st2.is_new(key)


def test_state_prunes_old_entries(tmp_path):
    p = str(tmp_path / "state.json")
    st = AlertState(p)
    old = datetime.now(timezone.utc) - timedelta(days=40)
    st.mark("OLD|sig|t", when=old)
    st.mark("NEW|sig|t")
    st.save()
    st2 = AlertState(p)
    assert st2.is_new("OLD|sig|t")
    assert not st2.is_new("NEW|sig|t")


def test_state_survives_corrupt_file(tmp_path):
    p = tmp_path / "state.json"
    p.write_text("{broken json", encoding="utf-8")
    st = AlertState(str(p))
    assert st.is_new("ANY")


def test_leaders_persist_and_expire_after_watch_window(tmp_path):
    """상위권 등재 이력은 저장되고, 창을 벗어나면 prune에서 사라진다."""
    from datetime import datetime, timedelta, timezone

    from invest_signal.state import AlertState

    p = tmp_path / "s.json"
    # save()의 prune은 실제 시계로 돈다 — 고정 날짜를 쓰면 그 날짜가 과거가
    # 되는 순간 등재분이 통째로 잘려 테스트가 시한폭탄이 된다.
    now = datetime.now(timezone.utc)
    st = AlertState(str(p))
    st.touch_leaders(["AUSDT", "BUSDT"], when=now - timedelta(days=1))
    st.touch_leaders(["MIDUSDT"], when=now - timedelta(days=9))     # watch_days 10 안
    st.touch_leaders(["OLDUSDT"], when=now - timedelta(days=11))
    st.save()

    reloaded = AlertState(str(p))          # 파일에서 다시 읽어도 남아 있어야 한다
    recent = reloaded.recent_leaders(days=7, now=now)
    assert set(recent) == {"AUSDT", "BUSDT"}    # 9일 전 등재분은 창 밖
    assert recent["AUSDT"] == now - timedelta(days=1)
    assert "MIDUSDT" in reloaded.recent_leaders(days=10, now=now)    # 10-06: 5일 → 10일
    # save()의 prune이 창 밖 항목을 파일에서도 지운다
    assert "OLDUSDT" not in json.loads(p.read_text(encoding="utf-8"))["leaders"]


def test_leaders_absent_in_legacy_state_file(tmp_path):
    """leaders 키가 없던 기존 상태 파일도 그대로 읽힌다."""
    from invest_signal.state import AlertState

    p = tmp_path / "s.json"
    p.write_text(json.dumps({"alerts": {"X|pullback|2026-01-01T00:00:00+00:00": "2026-01-01T00:00:00+00:00"}}),
                 encoding="utf-8")
    st = AlertState(str(p))
    assert st.recent_leaders() == {}
    assert not st.is_new("X|pullback|2026-01-01T00:00:00+00:00")


def test_best_rank_survives_falling_out_of_the_top():
    """감시 창 안에서 **몇 위까지 갔었는지**를 기억한다.

    어제 1위였다가 오늘 9위로 밀렸으면 1위를 남긴다 — 창을 벗어나면
    prune이 항목째 지우므로 다음에 다시 들 때 새로 센다.
    """
    import tempfile, os
    from datetime import datetime, timedelta, timezone
    from invest_signal.state import AlertState

    with tempfile.TemporaryDirectory() as tmp:
        st = AlertState(os.path.join(tmp, "s.json"))
        now = datetime.now(timezone.utc)
        st.touch_leaders(["AUSDT", "BUSDT", "CUSDT"], when=now - timedelta(days=1))
        assert st.best_rank("AUSDT") == 1 and st.best_rank("CUSDT") == 3
        # 오늘은 A가 3위로 밀렸다 — 최고는 1위 그대로
        st.touch_leaders(["XUSDT", "YUSDT", "AUSDT"], when=now)
        assert st.best_rank("AUSDT") == 1
        assert st.best_rank("XUSDT") == 1
        st.save()
        assert AlertState(os.path.join(tmp, "s.json")).best_rank("AUSDT") == 1


def test_old_state_file_without_ranks_still_loads():
    """상태 파일은 레포에 커밋돼 있어서 배포 순간에 옛 모양이 그대로 들어온다."""
    import json, os, tempfile
    from datetime import datetime, timezone
    from invest_signal.state import AlertState

    now = datetime.now(timezone.utc)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "s.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"alerts": {}, "leaders": {"AUSDT": now.isoformat()}}, f)
        st = AlertState(p)
        assert set(st.recent_leaders(days=5, now=now)) == {"AUSDT"}
        assert st.best_rank("AUSDT") is None      # 옛 기록엔 순위가 없다


def test_alert_bars_returns_bar_times_of_one_signal(tmp_path):
    s = AlertState(str(tmp_path / "a.json"))
    s.mark("XUSDT|vwap_top_short|2026-12-21T04:00:00+00:00|VWAP상단")
    s.mark("XUSDT|box_breakout|2026-12-21T05:00:00+00:00|x")
    assert s.alert_bars("XUSDT", "vwap_top_short") == [datetime(2026, 12, 21, 4, tzinfo=timezone.utc)]


def test_old_file_with_removed_sections_loads_and_drops_them(tmp_path):
    p = tmp_path / "a.json"
    p.write_text(json.dumps({"alerts": {"X|y|z": datetime.now(timezone.utc).isoformat()}, "leaders": {}, "tracks": {"a": {}}, "pool": {"b": {}}}))
    s = AlertState(str(p))
    assert not s.is_new("X|y|z")
    s.save()
    assert set(json.loads(p.read_text())) == {"alerts", "leaders"}

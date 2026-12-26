"""전 종목(바이낸스 USDT 무기한) 스캔 → 신호 판정 → 텔레그램.

모드(워크플로가 고른다 — scripts/pick_mode.py)
  close     4h봉이 막 닫힌 시각 — 전체 + 📈 순위표만이라도 보낸다
  intrabar  나머지 정시 — 전체
  onset     매시 30분 — ⚡·🚨 빼고(1h봉 마감·인덱스 요청이 정시에만 뜻이 있다)
  watch     그 사이 5분마다 — 📉세션VWAP 상단 숏만, 상단 터치만 남은 코인으로(run_watch)
"""

import concurrent.futures
import json
import os
import threading
from datetime import datetime, timezone

import pandas as pd
import requests

from . import config as cfg_mod
from . import data_binance, notify, sent_log
from .signals import (box_breakout, early_pullback, leader_break, mom_pullback, vwap_top_short,
                      wave_short, whale_exit)
from .state import AlertState

HOURLY_ONLY = ("leader_break", "whale_exit")     # 정시에만 보는 신호
WATCH_MAX_AGE_H = 3             # 감시 목록이 이보다 오래됐으면(전체 스캔이 멈춤) watch도 쉰다


def _scfg(cfg: dict, name: str) -> dict:
    """config.yaml의 signal.<name> — 꺼져 있거나 없으면 빈 dict."""
    s = (cfg.get("signal") or {}).get(name) or {}
    return s if s.get("enabled", False) else {}


def _params(cls, s: dict):
    """설정값 → Params. 이름이 같은 것만 옮기고 목록은 튜플로(없는 건 기본값)."""
    fields = cls.__dataclass_fields__
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in s.items() if k in fields})


def _stamp(ev, ticker: dict | None, floor: float) -> bool:
    """24h 거래대금·상승률을 붙인다. 거래대금이 하한보다 작으면 False(티커가 없으면 통과)."""
    stat = (ticker or {}).get(ev.symbol) or {}
    turn, gain = stat.get("quote_volume"), stat.get("change_pct")
    if turn is not None:
        if turn < floor:
            return False
        ev.detail["turnover_24h"] = turn
    if gain is not None:
        ev.detail["gain_24h"] = gain
    return True


def _crypto_ticker(session, source: str, log=print) -> dict | None:
    """24hr 티커 — 실패하면 None."""
    try:
        return data_binance.ticker_24h(session, source)
    except Exception as e:                      # noqa: BLE001
        log(f"[binance] 24h 티커 조회 실패({data_binance._safe(e)})")
        return None


def _fetch_15m(session, source: str, symbols: list, limit: int,
               workers: int, log=print) -> dict:
    """전 종목 15m 캔들 병렬 수집. 개별 실패는 건너뛴다 — 한 종목 때문에 칸 전체를 비울 이유가 없다."""
    out, tls = {}, threading.local()

    def grab(sym):
        if getattr(tls, "s", None) is None:
            tls.s = requests.Session()
        try:
            return sym, data_binance.klines(tls.s, sym, source,
                                            "15m", limit=limit)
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


def _scan_simple(name: str, module, cfg: dict, frames15: dict, frames4h: dict | None, ticker: dict | None,
                 log=print) -> list:
    """15m(+4h) 프레임만으로 판정하는 신호 — 📦 박스권 돌파 · 📉 파동끝 숏 · 🚀 모멘텀 눌림목."""
    s = _scfg(cfg, name)
    if not s:
        return []
    p, out, thin = _params(module.Params, s), [], 0
    need4h = name != "wave_short"
    for sym, df in frames15.items():
        for ev in (module.detect(df, (frames4h or {}).get(sym), sym, p) if need4h else module.detect(df, sym, p)):
            if _stamp(ev, ticker, p.min_turnover_usd):
                out.append(ev)
            else:
                thin += 1
    if out or thin:
        log(f"[scan] {' '.join(notify.SECTIONS[name])} {len(out)}건" + (f" · 거래대금 하한 미달 {thin}건 제외" if thin else ""))
    return out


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


def _scan_early(cfg: dict, frames15: dict, frames4h: dict, ticker: dict | None, log=print,
                source: str | None = None) -> list:
    """🌱 15분 되돌림 — 장기선 돌파 뒤 첫 눌림 중 🚀(⭐3+ · 매물 얇음 · 붕괴방지) 또는 🧱(바로 위 매물벽)만."""
    s = _scfg(cfg, "early_pullback")
    if not s:
        return []
    p, floor = _params(early_pullback.Params, s), float(s.get("min_turnover_usd", 1_000_000))
    out, thin, box, cut, sess = [], 0, 0, 0, requests.Session()
    for sym, df15 in frames15.items():
        df4 = frames4h.get(sym)
        if df4 is None:
            continue
        for ev in early_pullback.early_pullbacks(df15, df4, sym, p):
            if not _stamp(ev, ticker, floor):
                thin += 1
                continue
            d = ev.detail
            _early_score_inputs(sess, sym, source, d)
            d.update(early_pullback.early_score(d))
            d.update(early_pullback.early_box_risk(d))
            if p.early_box_max is not None and d["box_risk"] >= p.early_box_max:
                box += 1                        # 12-07 박스 위험 3개+ 는 안 보낸다(요청)
                continue
            ok = (p.early_zones_warn, bool(p.early_tag_poc7 and d.get("align_tag")), p.early_long_box)
            d["rocket"] = early_pullback.early_rocket(d, *ok)
            d["wall"] = bool(p.early_wall and not d["rocket"] and early_pullback.early_wall(d, *ok))
            if d["rocket"] or d["wall"]:
                out.append(ev)
            else:
                cut += 1
    if out or thin or box or cut:
        log(f"[scan] 🌱 15분 되돌림 {len(out)}건 · 박스 위험 {box}건 · 🚀·🧱 아님 {cut}건 · 거래대금 하한 미달 {thin}건 제외")
    return out


def _scan_whale_exit(cfg: dict, source: str, frames15: dict, ticker: dict | None,
                     state=None, workers: int = 6, log=print) -> list:
    """🚨 세력 이탈 — 전 종목 현선갭(퍼프 15m ÷ 인덱스 15m). 선물 소스에서만.

    퍼프 15m은 받아 둔 프레임을 그대로 쓰고, 인덱스 15m만 종목마다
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


def _scan_leader(session, source: str, symbols: list, cfg: dict, frames15: dict, ticker: dict | None, state,
                 log=print, triggers: bool = True) -> tuple[list, list]:
    """(⚡ 새 줄, 📈 순위표). triggers=False면 순위표만 — 1h 캔들을 받지 않는다."""
    s = _scfg(cfg, "leader_break")
    if not s or ticker is None:
        return [], []
    p, universe = _params(leader_break.Params, s), set(symbols)
    top = leader_break.leaders(ticker, universe, p)
    board = [{"symbol": sym, "rank": i + 1, "gain_24h": t["change_pct"], "price": t.get("last")}
             for i, (sym, t) in enumerate(top)]
    if not triggers:
        return [], board
    state.touch_leaders(sym for sym, _ in top)
    now, rank = pd.Timestamp.now(tz="UTC"), {b["symbol"]: b["rank"] for b in board}
    watch = leader_break.watch_list(top, state.recent_leaders(days=p.watch_days), universe, p, ticker)
    out, rearmed = [], 0
    for sym, since in watch:
        if p.rearm_hours > 0 and state.alerted_within(sym, leader_break.NAME, p.rearm_hours):
            rearmed += 1
            continue
        df15 = frames15.get(sym)
        if df15 is None or not len(df15):
            continue
        try:
            h1 = data_binance.klines(session, sym, source, "1h", limit=leader_break.ALIGN_LIMIT, include_live=True)
        except Exception as e:                  # noqa: BLE001 — 종목별 실패는 건너뛴다
            log(f"[binance] {sym} 1h 수집 실패: {data_binance._safe(e)}")
            continue
        ev = leader_break.detect(h1, df15, sym, now, p)
        if ev is None:
            continue
        _stamp(ev, ticker, 0)
        if sym in rank:
            ev.detail["rank"] = rank[sym]
        if since is not None:
            ev.detail.update(watch_days=max(0, (now - pd.Timestamp(since)).days), best_rank=state.best_rank(sym))
        out.append(ev)
    log(f"[scan] ⚡ 모멘텀 {len(out)}건 — 감시 {len(watch)}종 · {p.rearm_hours}h 안에 이미 알림 {rearmed}종 · 상위 "
        + ", ".join(f"{b['symbol']}({b['gain_24h']:+.0%})" for b in board))
    return out, board


def _vwap_top_params(s: dict) -> vwap_top_short.Params:
    return _params(vwap_top_short.Params, s)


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
    s = _scfg(cfg, "vwap_top_short")
    if not s or not frames15:
        return []
    p = _vwap_top_params(s)
    watch = {k: {**v, "last": v["last"].isoformat()} for k, v in vwap_top_short.top_watch(frames15, p).items()}
    if state is not None:                                       # wait = 상단 터치만 남은 코인 — watch는 이것만 본다
        for k, v in watch.items():
            v["wait"] = vwap_top_short.waiting(frames15[k], p)
        state.vwap_watch = {"ts": datetime.now(timezone.utc).isoformat(), "source": source, "watch": watch}
    return _vwap_top_events(watch, frames15, p, ticker, state, log)


def scan(cfg: dict, state: AlertState, mode: str = "intrabar", log=print) -> tuple[list, list]:
    """(신호 목록, 순위표) — 전 종목 15m 1,000봉과 4h 750봉을 받아 모든 신호를 본다."""
    c = cfg.get("crypto") or {}
    workers = int(c.get("fetch_workers", 6))
    with requests.Session() as s:
        source, symbols = data_binance.resolve_source(s, c.get("source", "auto"), set(c.get("exclude") or []), log)
        log(f"[scan] {source} · USDT {len(symbols)}종 · 모드 {mode}")
        frames4h = data_binance.fetch_all(s, symbols, source, limit=int(c.get("kline_limit", 750)), log=log,
                                          workers=workers, include_live=mode != "close")
        ticker = _crypto_ticker(s, source, log)
        frames15 = _fetch_15m(s, source, symbols, early_pullback.KLINE_LIMIT, workers, log)
        hourly = mode != "onset"
        leader, board = _scan_leader(s, source, symbols, cfg, frames15, ticker, state, log, triggers=hourly)
        events = _scan_early(cfg, frames15, frames4h, ticker, log, source)
        for name, module in (("mom_pullback", mom_pullback), ("box_breakout", box_breakout), ("wave_short", wave_short)):
            events += _scan_simple(name, module, cfg, frames15, frames4h, ticker, log)
        events += leader + _scan_vwap_top_short(cfg, frames15, ticker, log, state, source)
        if hourly:
            events += _scan_whale_exit(cfg, source, frames15, ticker, state, workers, log)
    log(f"[scan] 신호 {len(events)}건")
    return events, board


def _collapse(events: list) -> list:
    """같은 종목·같은 시그널이 소급 판정으로 두 봉에서 잡히면 최신 봉만."""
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
    return _deliver(evs, [], state, state_path, "watch", dry_run, log)


def _deliver(events: list, board: list, state: AlertState, state_path: str, mode: str, dry_run: bool, log=print) -> int:
    """메시지를 보내고, 보낸 것이 확인됐을 때만 상태에 적는다(실패하면 다음 스캔에서 다시 시도)."""
    msg = notify.format_events(_collapse(events), board)
    if dry_run:
        log("[dry-run] 발송 생략 — 메시지 미리보기:")
        log(msg)
        return 0
    if not notify.send_telegram(msg, log=log):
        log("[telegram] 발송 실패/미설정 — 상태를 저장하지 않음(다음 스캔에서 재시도)")
        return 1
    for e in events:
        state.mark(e.dedup_key)
    state.save()
    sent_log.append(sent_log.default_path(state_path), msg, mode=mode if events else "board",
                    counts={"crypto": len(events)} if events else {}, log=log)
    return 0


def run(config_path: str, state_path: str, mode: str = "intrabar", dry_run: bool = False, log=print) -> int:
    """전체 스캔 한 번. 새 신호가 없으면 순위표만 — 그것도 4시간 마감 스캔에서만(12-25 요청)."""
    cfg, state = cfg_mod.load(config_path), AlertState(state_path)
    try:
        events, board = scan(cfg, state, mode, log)
    except Exception as e:                      # noqa: BLE001
        log(f"[scan] 실패: {data_binance._safe(e)}")
        return 1
    if not dry_run:                             # ⚡ 등재 이력 · 감시 목록은 알림이 없어도 매번 남긴다
        state.save()
        if getattr(state, "vwap_watch", None):
            _save_vwap_watch(state_path, state.vwap_watch)
    fresh = [e for e in events if state.is_new(e.dedup_key)]
    if len(fresh) < len(events):
        log(f"[state] 이미 알림 보낸 {len(events) - len(fresh)}건 제외")
    if fresh or (board and mode == "close"):
        return _deliver(fresh, board, state, state_path, mode, dry_run, log)
    log("새 시그널 없음")
    return 0

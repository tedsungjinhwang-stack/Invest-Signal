"""텔레그램 알림 발송 및 메시지 포맷."""

import html
import os
import re
import time
from zoneinfo import ZoneInfo

import pandas as pd
import requests

KST = ZoneInfo("Asia/Seoul")
CHUNK = 3800             # 텔레그램 한도(4096)에 여유를 둔 분할 기준
DIVIDER = "─" * 16
BOARD_TITLE = "📈 <b>24h 상승률 TOP</b>"
ALIGN_TAG = {"정배열": "↑정배열", "혼조": "↔혼조"}
# 칸 순서와 머리 — 시그널 이름(NAME) → (이모지, 칸 이름)
SECTIONS = {
    "early_pullback": ("🌱", "15분 되돌림"),
    "mom_pullback": ("🚀", "모멘텀 눌림목"),
    "box_breakout": ("📦", "15분 박스권 돌파"),
    "leader_break": ("⚡", "모멘텀 1h 단기선"),
    "vwap_top_short": ("📉", "세션VWAP 상단 숏"),
    "wave_short": ("📉", "파동끝 숏"),
    "whale_exit": ("🚨", "세력 이탈"),
}


def _fmt_price(v: float) -> str:
    """가격 자릿수 — 코인(0.0001달러대)부터 ETF(수백달러)까지 커버."""
    if v >= 1000:
        return f"{v:,.1f}"
    if v >= 1:
        return f"{v:,.3f}".rstrip("0").rstrip(".")
    return f"{v:.6g}"


def _kst(ts) -> str:
    t = pd.Timestamp(ts)
    if t.tz is None:
        t = t.tz_localize("UTC")
    return t.tz_convert(KST).strftime("%m-%d %H:%M")


def chart_url(symbol: str) -> str:
    return f"https://www.binance.com/en/futures/{symbol}"


def _short_symbol(symbol: str) -> str:
    return symbol[:-4] if symbol.endswith("USDT") else symbol


def _pct(x: float) -> str:
    """수익률 표기 — 10% 미만은 소수 첫째 자리까지, 그 이상은 정수."""
    v = x * 100
    return f"{v:+.1f}%" if abs(v) < 10 else f"{v:+.0f}%"


def _turnover_tag(d: dict) -> str:
    """24h 거래대금 — `$8.4M` 꼴. 모르면 빈 문자열."""
    v = d.get("turnover_24h")
    if not v:
        return ""
    v = float(v)
    if v >= 1e9:
        return f"${v / 1e9:.1f}B"
    if v >= 1e6:
        return f"${v / 1e6:.0f}M" if v >= 1e7 else f"${v / 1e6:.1f}M"
    return f"${v / 1e3:.0f}K"


def _day_turn(d: dict) -> list[str]:
    """줄 끝 공통 — 24h 상승률 · 24h 거래대금(있는 것만)."""
    day, tv = d.get("gain_24h"), _turnover_tag(d)
    return ([f"24h {_pct(day)}"] if day is not None else []) + ([tv] if tv else [])


def _short_returns(d: dict) -> list[str]:
    return [f"{k} {_pct(d[key])}" for k, key in (("1h", "ret_1h"), ("4h", "ret_4h")) if d.get(key) is not None]


def _target_tag(d: dict) -> str | None:
    """🎯 목표가·손절가(12-07 요청) — 목표 = C파(1파 고점 +5%)와 위 첫 장애물 중 먼 쪽 · 7일(두 달 +2.1 → +6.0%).
    위 첫 장애물 = 75일 큰 매물마디·안 뚫린 4h 하락 OB 중 가까운 것. 2차 = 75일 가장 큰 매물마디. 손절 = 1파 시작."""
    px, top, w0 = d.get("alert_price"), d.get("wave_top"), d.get("wave_start")
    if not px or "bar_kind" not in d or not top:
        return None
    ctg, bar = float(top) * 1.05, d.get("bar_px")
    if bar is not None and bar > ctg:
        t, why = bar, d["bar_kind"]
    else:
        t, why = ctg, "C파"
    parts = [f"🎯목표 {_fmt_price(t)}({_pct(t / px - 1)} · {why} · 7일)"]
    if bar is None:
        parts.append("위 75일 매물대·4h OB 없음(비어 있음)")
    elif bar != t:
        parts.append(f"위 첫 장애물 {_fmt_price(bar)}({_pct(bar / px - 1)} · {d['bar_kind']})")
    t2 = d.get("tgt2")
    if t2 is not None and t2 > max(t, bar or 0) * 1.01:
        parts.append(f"2차 {_fmt_price(t2)}({_pct(t2 / px - 1)} · 최대 매물대)")
    if w0:
        parts.append(f"손절 {_fmt_price(w0)}({_pct(w0 / px - 1)})")
    return " · ".join(parts)


def _early_tags(e) -> list[str]:
    """🌱 15분 되돌림."""
    d, tags = e.detail, []
    if d.get("rocket"):
        # 🚀(12-07) — ⭐3+ · 1파 전 박스 짧음 · 바로 위(+20%) 매물 얇음 · 7일 매물 중심과 9%+ 떨어짐 · 1파 OB·FVG 안 다 뚫림
        tags.append(f"🚀(박스 {d['box_h']:.0f}h · 위 +20% 매물 {d['up30'] * 100:.0f}%)")
        tg = _target_tag(d)
        if tg:
            tags.append(tg)
    if (d.get("rocket") or d.get("wall")) and d.get("cvd_usd") is not None and d["cvd_usd"] <= 0:
        # ⚠️(12-08) — 1파 시작부터 시장가 매도 우위. CVD 조건을 빼며 표시로 남김(두 달: 붕괴 27% · +3.3%로 약함)
        v = float(d["cvd_usd"])
        tags.append(f"⚠️매도우위(CVD −${abs(v) / 1e6:.1f}M)" if abs(v) >= 1e6 else f"⚠️매도우위(CVD −${abs(v) / 1e3:.0f}K)")
    if d.get("zones_broken") and (d.get("rocket") or d.get("wall")):
        # ⚠️(12-08 · BB) — 되돌림이 1파 OB·FVG를 종가로 다 뚫음. 두 달 12건: 48h 붕괴 58% · −5.2%
        tags.append("⚠️OB·FVG 다 뚫림(붕괴 위험 큼)")
    if d.get("align_soft") and (d.get("rocket") or d.get("wall")):
        tags.append("↗️120선이 240선 막 돌파")
    if (d.get("rocket") or d.get("wall")) and (d.get("box_h") or 0) > 36:
        # ⚠️(12-15 · LSK) 1파 전 박스가 36h 넘게 김 — 두 달: 붕괴 ~40% · 7일 평균 ~−1.9%(72h+는 붕괴 66%)
        tags.append(f"⚠️1파 전 박스 {d['box_h']:.0f}h(길면 붕괴 많음)")
    if d.get("align_tag") and (d.get("rocket") or d.get("wall")):
        # ⚠️(12-12 · BIO) 120<240이지만 480이 240 아래 — 두 달 42건: 붕괴 33% · 7일 평균 −0.5%(완전 역배열 +1.3%)
        tags.append("⚠️480선이 240선 아래(완전 역배열 아님)")
        p7 = d.get("poc7_low")
        if p7 is not None and abs(p7) <= 0.09:
            # ⚠️(12-12 · BIO) 되돌림 바닥이 7일 매물 중심 ±9% 안 — 이 모양에서만 보냄. 두 달 104건 붕괴 35% · +0.4%
            tags.append(f"⚠️7일 매물 중심 근처({p7 * 100:+.0f}% · 붕괴 위험)")
    if d.get("wall"):
        # 🧱(12-07 · 제타) — 🚀 조건 중 위 매물만 두꺼움. 뚫으면 크게 가지만 38일 35건 중 7일 손절 먼저 81% · 평균 −8.4%
        tags.append(f"🧱매물벽(위 +20% 매물 {d['up30'] * 100:.0f}% · 뚫으면 크게 · 손절 많음)")
        tg = _target_tag(d)
        if tg:
            tags.append(tg)
    if d.get("score") is not None:
        # ⭐ 크게 움직일 점수(12-07) — 1파+10%·OI+5%·4h+3%·1h장기선 상승·위 매물 적음·호가 얇음 중 몇 개
        parts = d.get("score_parts") or ()
        tags.append(f"⭐{d['score']}/{d.get('score_max', 6)}" + (f"({'·'.join(parts)})" if parts else ""))
    if d.get("done_1to1"):
        tags.append(f"{d['done_1to1']}(직전파동 {d['prior_ext']:.2f}배)")
    if d.get("gain_24h") is None and d.get("ret_24h") is not None:
        d = {**d, "gain_24h": d["ret_24h"]}
    return tags + _short_returns(d) + _day_turn(d)


def _mom_tags(e) -> list[str]:
    """🚀 모멘텀 눌림목(12-26 · CATI) — 파동 · 되돌림 · 세션 상단(지금 가격 대비) · 목표·손절."""
    d, px = e.detail, e.price
    return [f"파동 {_pct(d['leg'])}({_fmt_price(d['leg_start'])}→{_fmt_price(d['peak'])})",
            f"되돌림 {d['retrace'] * 100:.0f}%({_fmt_price(d['pull_low'])})",
            f"세션VWAP 상단 {_fmt_price(d['vwap_top'])} 다시 터치(지금 {_pct(px / d['vwap_top'] - 1)})",
            f"월VWAP 상단 {_pct(px / d['month_top'] - 1)} 위" if px >= d["month_top"] else f"월VWAP 상단 {_fmt_price(d['month_top'])}",
            f"🎯목표 {_fmt_price(d['target'])}({_pct(d['target'] / px - 1)} · 직전 고점 +5%) · "
            f"손절 {_fmt_price(d['stop'])}({_pct(d['stop'] / px - 1)} · 눌림 저점)"] + _day_turn(d)


def _wave_short_tags(e) -> list[str]:
    d, tags = e.detail, []
    # 📉 파동끝 숏(12-07) — 1~3파(C파 시작→첫 고점) · 4파 되돌림(0.382) · 5파 역피보 자리 · RSI 다이버
    tags.append(f"1~3파 {_pct(d['wave'])} · 4파 되돌림 {d['retrace']:.3f}")
    lv = d.get("levels") or {}
    tags.append(" · ".join(f"{k} {_fmt_price(v)}" for k, v in lv.items()))
    if d.get("rsi_top") is not None:
        tags.append(f"RSI {d['rsi_top']:.0f}→{d['rsi_now']:.0f}" + (" 하락다이버" if d.get("div") else ""))
    return tags + _day_turn(d)


def _vwap_top_tags(e) -> list[str]:
    d, tags = e.detail, []
    # 📉 세션VWAP 상단 숏(12-25 · SKYAI) — 펌핑 · 1h 단기선 터치/하방돌파 시각 · 상단(지금 가격 대비) · 손절·목표 · 직전 고점
    arm, bar = (pd.Timestamp(x).tz_convert("Asia/Seoul") for x in (d["arm_time"], e.bar_time))
    at = f"{arm:%H}시" if arm.date() == bar.date() else f"{arm:%m-%d %H}시"
    if d.get("star"):
        tags.append(f"⭐10일 {_pct(d['pump'])} 펌핑")
    if d.get("top_now"):
        tags.append(f"🔥지금 상승률 {d['top_now']}위")
    elif d.get("top_last"):
        ago = (e.bar_time - pd.Timestamp(d["top_last"])).total_seconds() / 3600
        tags.append(f"👀상승률 {d['top_rank']}위였던 코인({max(0, ago):.0f}시간 전까지 TOP5 · 그때 {_pct(d['top_gain'])})")
    tags.append(f"1h 단기선 {'하방돌파' if d['arm_kind'] == '돌파' else '터치'}({at})")
    tags.append(f"세션VWAP 상단 {_fmt_price(d['vwap_top'])} 터치(지금 {_pct(e.price / d['vwap_top'] - 1)})")
    tags.append(f"🎯목표 {_fmt_price(e.price * 0.85)}(-15%) · 손절 {_fmt_price(e.price * 1.10)}(+10%) · "
                f"직전 고점 {_fmt_price(d['peak'])}({_pct(d['peak'] / e.price - 1)})")
    return tags + _day_turn(d)


def _box_tags(e) -> list[str]:
    d, tags = e.detail, []
    # 📦 15분 박스권 돌파(12-11) — 박스(길이·폭) · 돌파 봉(박스 상단 대비 · 거래량) · 눌림 진입(박스 상단) · 손절(박스 중간) · 목표(상단+박스 높이 ×2)
    if d.get("star"):
        tags.append("⭐고가 마감·30일 고점 " + _pct(d["below_30d"]))
    if d.get("qcross"):
        # 🔷(12-11 · TAG) 돌파 봉이 분기 VWAP까지 위로 뚫음 — 두 달 33건 48h 최고 중앙 +7.5% · 단 박스 하단 붕괴 55%
        tags.append(f"🔷분기VWAP {_fmt_price(d['qvwap'])} 돌파")
    tags.append(f"박스 {d['box_hours']:.0f}h · 폭 {d['box_width'] * 100:.1f}% · 상단 {_fmt_price(d['box_high'])} 대비 {_pct(d['breakout'])}")
    tags.append(f"거래량 {d['vol_mult']:.0f}배")
    if d.get("entry") is None:   # 예전 상태값 호환
        tags.append(f"🎯목표 {_fmt_price(d['target'])}({_pct(d['target'] / e.price - 1)} · 박스높이×2 · 48h) · "
                    f"손절 {_fmt_price(d['stop'])}({_pct(d['stop'] / e.price - 1)})")
    else:
        # 12-11 눌림 진입 — 박스 상단 +3% 먼저 간 뒤 2h 안 상단까지 눌리면 진입(그 뒤 눌림은 패스) · ⭐는 바로 진입
        if d.get("star"):
            ent = e.price
            tags.append("⭐바로 진입 유리(잘 안 눌림)")
        else:
            ent = d["entry"]
            first = "" if e.price >= d["entry_run"] else f"{_fmt_price(d['entry_run'])}(+3%) 먼저 찍고 "
            tags.append(f"눌림 진입 {_fmt_price(ent)}(박스 상단 · {first}{d['entry_hours']}h 안에 오면 · 늦은 눌림은 패스)")
        tags.append(f"🎯목표 {_fmt_price(d['target'])}({_pct(d['target'] / ent - 1)} · 박스높이×2 · 48h) · "
                    f"손절 {_fmt_price(d['stop'])}({_pct(d['stop'] / ent - 1)} · 박스 중간)")
    return tags + _day_turn(d)


def _whale_tags(e) -> list[str]:
    d, tags = e.detail, []
    # 🚨 세력 이탈 — 익절·청산 경고. 현선갭(퍼프 ÷ 인덱스)이 언제 얼마나 벌어졌는지와
    # 그 봉의 24h 상승률. 숏 신호가 아니다(절반은 그 전에 +20% 더 쏨).
    # 텔레그램 HTML 모드라 '<'·'>'를 그대로 쓰면 태그로 읽혀 메시지 전체가 400으로 거절된다(10-22)
    side = "선물&lt;현물" if d["gap"] < 0 else "선물&gt;현물"
    tags.append(f"🕒{_kst(e.bar_time)} {d.get('interval', '15m')}봉")
    tags.append(f"현선갭 {_pct(d['gap'])}({side})")
    if d.get("pump_24h") is not None:
        tags.append(f"그때 24h {_pct(d['pump_24h'])}")
    tv = _turnover_tag(d)
    if tv:
        tags.append(tv)
    return tags


def _rank_tag(d: dict) -> str:
    """⚡ 순위 — 지금 순위, 아니면 `추적 N일차 · 최고 M위`(감시 창 안에서 찍은 최고 순위)."""
    if d.get("rank"):
        return f"{d['rank']}위"
    if d.get("watch_days") is None:
        return ""
    tag = f"추적 {d['watch_days']}일차"
    return f"{tag} · 최고 {d['best_rank']}위" if d.get("best_rank") else tag


def _leader_tags(e) -> list[str]:
    """⚡ 모멘텀 — 🆕 사건 · 순위 · 수익률 · 15m 20선 위/아래 · 1h 배열. ⚠️ = 지금 TOP5(급락이 잦다)."""
    d = e.detail
    tags = ["⚠️"] if d.get("rank") else []
    early = d.get("align") == "역배열"               # 역배열은 앞쪽 🌱상승초기로, 나머지 배열은 맨 뒤에
    tags += ["🆕" + "·".join(d["triggers"]), "🌱상승초기" if early else "", _rank_tag(d)] + _short_returns(d) + _day_turn(d)
    if d.get("above_ma") is not None:
        tags.append(f"{d['ma_period']}선 위" if d["above_ma"] else f"🔻{d['ma_period']}선 아래")
    return [x for x in tags + ["" if early else ALIGN_TAG.get(d.get("align"), "")] if x]


TAGS = {"early_pullback": _early_tags, "mom_pullback": _mom_tags, "box_breakout": _box_tags, "leader_break": _leader_tags,
        "vwap_top_short": _vwap_top_tags, "wave_short": _wave_short_tags, "whale_exit": _whale_tags}


def event_line(e) -> str:
    """신호 한 줄 — `• 심볼  가격 · 태그 · 태그`."""
    return (f"• <a href=\"{chart_url(e.symbol)}\">{_short_symbol(e.symbol)}</a>  <b>{_fmt_price(e.price)}</b> · "
            + " · ".join(TAGS[e.signal](e)))


def _order(e):
    """칸 안 순서 — ⭐ 표시 · ⭐ 점수(🌱) 높은 것 먼저, ⚡는 거래대금, 나머지는 24h 상승률 순."""
    d = e.detail
    gain = d.get("gain_24h") if d.get("gain_24h") is not None else d.get("ret_24h")
    key = d.get("turnover_24h") if e.signal == "leader_break" else gain
    return (not d.get("star"), -(d.get("score") or 0), key is None, -(key or 0), e.symbol)


def _board_lines(board: list) -> list[str]:
    """24h 상승률 순위표 — `1. 심볼  가격 · +26%`."""
    out = []
    for b in board:
        price, gain = b.get("price"), b.get("gain_24h")
        out.append(f"{b['rank']}. <a href=\"{chart_url(b['symbol'])}\">{_short_symbol(b['symbol'])}</a>"
                   + (f"  {_fmt_price(price)}" if price else "") + (f" · {gain * 100:+.0f}%" if gain is not None else ""))
    return out


def format_events(events: list, board: list = ()) -> str:
    """텔레그램 메시지 — 머리(실린 신호들) · 신호별 칸 · 맨 아래 📈 순위표. 신호가 없으면 순위표만."""
    present = [k for k in SECTIONS if any(e.signal == k for e in events)]
    head = " · ".join(f"{SECTIONS[k][0]} <b>{SECTIONS[k][1]}</b>" for k in present) or BOARD_TITLE
    lines = [f"{head} · {pd.Timestamp.now(tz=KST):%m-%d %H:%M} KST"]
    for k in present:
        lines += ["", DIVIDER, f"{SECTIONS[k][0]} <b>{SECTIONS[k][1]}</b>", ""]
        lines += [event_line(e) for e in sorted((e for e in events if e.signal == k), key=_order)]
    if board:
        lines += (["", DIVIDER, BOARD_TITLE] if present else []) + [""] + _board_lines(board)
    return "\n".join(lines)


def split_chunks(text: str, size: int = CHUNK) -> list[str]:
    """텔레그램 길이 제한에 맞춰 줄 단위로 분할."""
    if len(text) <= size:
        return [text]
    chunks, cur = [], ""
    for line in text.split("\n"):
        if cur and len(cur) + 1 + len(line) > size:
            chunks.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        chunks.append(cur)
    return chunks


def _plain_text(chunk: str) -> str:
    """HTML 태그를 벗기고 엔티티를 되돌린다 — 파싱 실패 때 그냥 글자로 다시 보낼 때 쓴다."""
    return html.unescape(re.sub(r"</?(?:b|i|u|s|code|pre|a)(?:\s[^>]*)?>", "", chunk))


def _post_chunk(token: str, chat: str, chunk: str, log) -> bool:
    """청크 1개 발송 — 429는 retry_after만큼 쉬고 최대 3회 재시도.

    HTML 파싱 오류(400 "can't parse entities")면 태그를 벗겨 **일반 글자로 한 번 더** 보낸다(10-22) —
    문구 하나 때문에 그 시간 알림 전체가 빠지고 다음 스캔에서도 같은 이유로 계속 실패하던 것.
    """
    plain = False
    for attempt in range(4):
        body = {"chat_id": chat, "text": _plain_text(chunk) if plain else chunk,
                "disable_web_page_preview": True}
        if not plain:
            body["parse_mode"] = "HTML"
        try:
            rsp = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                                json=body, timeout=15)
        except requests.RequestException as e:
            log(f"[telegram] 예외(시도 {attempt + 1}): {e}")
            time.sleep(2 * (attempt + 1))
            continue
        if rsp.status_code == 200:
            return True
        if rsp.status_code == 429:
            try:
                wait = int(rsp.json().get("parameters", {}).get("retry_after", 5))
            except Exception:   # noqa: BLE001
                wait = 5
            time.sleep(min(wait, 60))
            continue
        if rsp.status_code == 400 and not plain and "parse entities" in rsp.text:
            log(f"[telegram] HTML 파싱 실패 — 일반 글자로 다시 보냄: {rsp.text[:160]}")
            plain = True
            continue
        log(f"[telegram] 실패 {rsp.status_code}: {rsp.text[:200]}")
        return False
    return False


def send_telegram(text: str, log=print) -> bool:
    """TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID 환경변수로 발송. 전체 성공 여부 반환.

    미설정이면 메시지를 로그로만 출력하고 False — 호출 측이 상태를 저장하지
    않아 다음 스캔에서 재시도된다.
    """
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    chat = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        log("[telegram] 토큰/챗ID 없음 — 발송 불가(메시지는 아래 로그로 출력)")
        log(text)
        return False
    ok = True
    for i, chunk in enumerate(split_chunks(text)):
        if i:
            time.sleep(1.1)     # 텔레그램 초당 1건 제한 회피
        ok = _post_chunk(token, chat, chunk, log) and ok
    return ok

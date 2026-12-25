"""텔레그램 알림 발송 및 메시지 포맷."""

import html
import os
import time
from zoneinfo import ZoneInfo

import pandas as pd
import requests

KST = ZoneInfo("Asia/Seoul")
TG_LIMIT = 4096          # 텔레그램 메시지 최대 길이
CHUNK = 3800             # 여유를 둔 분할 기준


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


def chart_url(symbol: str, kind: str, market: str = "US") -> str:
    if kind == "crypto":
        return f"https://www.binance.com/en/futures/{symbol}"
    if market == "KR":
        return f"https://www.tradingview.com/symbols/KRX-{symbol}/"
    return f"https://www.tradingview.com/symbols/{symbol}/"


SIGNAL_EMOJI = {"하따봉": "🧨", "급등봉": "🚀", "일봉 눌림": "📅", "상승초입": "🟢", "15분 되돌림": "🌱", "15분 박스권 돌파": "📦", "파동끝 숏": "📉", "세션VWAP 상단 숏": "📉", "3파초입": "3️⃣", "3파확정": "3️⃣", "눌림목": "🔵", "펌핑초기": "🌱",
                "파동": "🌊", "크립토 모멘텀 눌림목/이탈": "⚡", "세력 이탈": "🚨",
                "하락 CHoCH": "🔻", "하락전환": "🔻"}
# 🚀급등봉이 맨 위다 — 방금 터진 봉이라 시의성이 제일 짧다. 나머지는
# 자리(셋업)라 한두 시간 늦게 읽어도 뜻이 안 변하지만 이건 변한다.
SIGNAL_ORDER = ["하따봉", "급등봉", "일봉 눌림", "상승초입", "15분 되돌림", "15분 박스권 돌파", "파동끝 숏", "세션VWAP 상단 숏", "3파초입", "3파확정", "눌림목", "펌핑초기", "파동",
                "크립토 모멘텀 눌림목/이탈", "세력 이탈", "하락 CHoCH", "하락전환"]
PULLBACK_STAGES = ("타점", "대기")   # 그 외 stage는 시그널별로 따로 표기한다
DISPLAY_GROUP = {"MSS": "눌림목", "풀백": "눌림목"}   # MSS는 눌림목 칸에 태그로 표시
MARKET_EMOJI = {"크립토": "🪙", "ETF": "📊", "주식": "🏛"}
DIVIDER = "─" * 16


def _short_symbol(symbol: str, kind: str, name: str) -> str:
    """표시용 심볼 — 크립토는 USDT 접미사 제거, 미국은 티커+이름 병기,
    한국(숫자 코드)은 코드 대신 종목명만."""
    if kind == "crypto":
        return symbol[:-4] if symbol.endswith("USDT") else symbol
    if symbol[:1].isdigit() and name:
        return name
    return f"{symbol} {name}".strip()


def _age_days(bar_time) -> int:
    t = pd.Timestamp(bar_time)
    if t.tz is None:
        t = t.tz_localize("UTC")
    return max(0, (pd.Timestamp.now(tz="UTC") - t).days)


def _pct(x: float) -> str:
    """수익률 표기 — 10% 미만은 소수 첫째 자리까지, 그 이상은 정수."""
    v = x * 100
    return f"{v:+.1f}%" if abs(v) < 10 else f"{v:+.0f}%"


# 신규 줄에 구간별 수익률을 붙일 시그널. 어떤 구간이 나오는지는 시그널이
# 채워 준 키에 달렸다 — 파동만 4h·24h·7d 셋을 다 준다.
RETURN_SIGNALS = {"uptrend_onset", "leader_break", "wave_setup", "vwap_onset"}


def _daily_gain(d: dict) -> float | None:
    """24h 수익률 — 바이낸스 티커 값 우선, 없으면 캔들 역산."""
    g = d.get("gain_24h")
    return d.get("ret_24h") if g is None else g


# 파동 칸 안에서 이 순서로 묶는다 — 일봉 ⓐ·ⓓ(10-04~)는 4h 것 바로 뒤
WAVE_VARIANTS = ("ABC", "장기선돌파", "일봉ABC", "일봉장기선돌파", "되돌림", "임펄스")
WAVE_SLOW_BREAK = "장기선돌파"      # wave_setup.SLOW_BREAK
WAVE_ABC_STAGES = ("ABC", "일봉ABC")                       # wave_setup.ABC · ABC_1D
WAVE_SLOW_BREAK_STAGES = (WAVE_SLOW_BREAK, "일봉장기선돌파")  # wave_setup.SLOW_BREAK · SLOW_BREAK_1D
DAILY_MARK = "일봉"                 # 일봉 사건의 마크 앞에 붙인다 — `일봉🔓단기선돌파`
WAVE_RETRACE = "되돌림"            # wave_setup.RETRACE — 시간 순서가 곧 읽는 순서다
# ⓐ가 잡는 세 자리 중 **장기선 터치**만 앞쪽 마크로 뽑는다. 반등이 아직
# 하락인 장기선(위쪽 저항)까지 되돌린 자리라 셋 중 제일 큰 사건인데
# (wave_setup._detect_abc의 우선순위도 같다), 열 줄 중 한 줄꼴로 드물어서
# 줄 끝에 '장기선' 세 글자로만 붙여 두면 '돌파'와 구분이 안 됐다.
SLOW_TOUCH_TAG = "🧱장기선터치"
# ⓐ 단기선 터치 — 방금 넘긴 선을 다시 눌러 보는 자리(아래쪽 지지 재확인).
# 셋 중 제일 드물다(30일 발화의 6%). 줄 끝 '단기선' 세 글자로는 안 보였다.
FAST_TOUCH_TAG = "🔁단기선터치"
# 돌파 둘도 같은 자리에 마크로 뽑는다. 터치만 마크였을 땐 돌파가 줄 **끝**에
# 글자로만 붙어서, 한 칸 안에서 같은 종류의 사건인데 눈에 걸리는 위치가
# 달랐다. 네 자리를 같은 자리에서 같은 방식으로 읽게 맞춘다.
FAST_BREAK_TAG = "🔓단기선돌파"     # ⓐ 전환 봉 — 단기 저항을 열었다
SLOW_BREAK_TAG = "💥장기선돌파"     # ⓓ 4h 장기 수퍼트렌드가 뒤집힌 봉 — 넷 중 제일 큰 사건

# ⓐ 블록 안의 읽는 순서 — 위에서 아래로 사건이 작아진다.
#   장기선 터치 : 반등이 아직 하락인 장기선(위쪽 저항)까지 되돌린 자리
#   단기선 터치 : 방금 넘긴 선을 다시 눌러 보는 자리
#   🪜회복구간  : 자리 자체는 돌파지만 4h 구조상 마지막 저항대를 오르는 중
#   단기선 돌파 : 전환 봉 자체 — 시장이 한꺼번에 튀면 무더기로 잡혀 제일 많다
# 🪜는 자리(kind)가 아니라 덧붙는 상태라 **터치 둘에는 안 끼어든다** —
# 이미 그쪽 무리에 있는 줄은 그대로 두고, 돌파 무리에서만 앞으로 뽑는다.
ABC_ORDER = ("장기선 터치", "단기선 터치", "단기선 돌파")


def _abc_kind(e) -> str | None:
    """ⓐ 줄이 셋 중 어느 자리인지. ⓐ가 아니면 None."""
    d = e.detail
    if e.signal != "wave_setup" or d.get("stage") not in WAVE_ABC_STAGES:
        return None
    touched = d.get("touched")
    if not touched:
        return None
    return f"{touched} {'돌파' if d.get('kind') == '돌파' else '터치'}"


def _slow_touch(e) -> bool:
    """ⓐ 장기선 터치 줄인지 — 앞쪽 🧱 마크를 이 판정으로 건다."""
    return _abc_kind(e) == "장기선 터치"


def _fast_touch(e) -> bool:
    """ⓐ 단기선 터치 줄인지 — 앞쪽 🔁 마크를 이 판정으로 건다."""
    return _abc_kind(e) == "단기선 터치"


def _fast_break(e) -> bool:
    """ⓐ 단기선 돌파 줄인지 — 전환 봉 자체."""
    return _abc_kind(e) == "단기선 돌파"


def _slow_break(e) -> bool:
    """ⓓ 장기선 돌파 줄인지 — ⓐ와 달리 변형 자체가 그 사건이다."""
    return (e.signal == "wave_setup"
            and e.detail.get("stage") in WAVE_SLOW_BREAK_STAGES)


# ⚡ 줄의 마크(leader_break.wave_mark, 1h·4h 각각) → 파동과 같은 네 마크.
LEADER_WAVE_TAGS = {"장기선 돌파": SLOW_BREAK_TAG, "장기선 터치": SLOW_TOUCH_TAG,
                    "단기선 돌파": FAST_BREAK_TAG, "단기선 터치": FAST_TOUCH_TAG}
LEADER_MARK_TFS = ("30m", "1h", "4h")   # 줄에 싣는 순서 (30m은 10-10~)
# ⚡ 줄 중 4h 480선 위 · 1h 20선 아래 — 칸 맨 위에 모은다(leader_break.third_wave).
WAVE3_TAG = "3️⃣3파눌림목"
# 🔥 떡상 조짐 — 파동·상승초입·⚡ 각각의 fire 판정(signals/*.fire·fire_mark). 먼저 볼 줄.
FIRE_TAG = "🔥"
# 🔥🔥 — 🔥 중 선물 수급까지 맞는 줄(signals/fire2): 상승초입 24h 현선갭 ≤ 0 ·
# ⚡ OI 4h 감소 · 파동 지금 현선갭 ≤ −0.1%. 🔥보다 위에 선다.
FIRE2_TAG = "🔥🔥"


def _fire_tag(d: dict) -> str:
    return FIRE2_TAG if d.get("fire2") else FIRE_TAG
FIRE_SIGNALS = ("wave_setup", "vwap_onset", "leader_break")
# ⚠️ 급락 주의 — ⚡ 줄 중 지금 상위권이거나 4h 장기선(💥·🧱)에 와 있는 줄
WARN_TAG = "⚠️"
# fire_only 모드(설정 notify.fire_only)에서도 🔥 없이 항상 싣는 칸 — 🚀급등봉 · 🚨세력 이탈 ·
# 🔻하락 CHoCH · 🌊일봉 파동(10-04~). 설정 notify.always_show로 바꿀 수 있다 — 값은
# 시그널 이름 또는 `시그널:stage`(그 변형만). 값은 머리에 적을 이름.
ALWAYS_TITLES = {"big_bar": "🧨 <b>하따봉</b>", "spike_bar": "🚀 <b>급등봉</b>",
                 "daily_dip": "📅 <b>일봉 눌림</b>", "vwap_onset": "🟢 <b>상승초입</b>",
                 # 🌱 장기선 돌파 초입 되돌림(12-07) — vwap_onset이 항상 싣는 칸이면 같이 실리고, 머리만 따로
                 "vwap_onset:🌱돌파되돌림": "🌱 <b>15분 되돌림</b>",
                 "box_breakout": "📦 <b>15분 박스권 돌파</b>",   # 12-11
                 "wave_short": "📉 <b>파동끝 숏</b>",      # 12-07
                 "vwap_top_short": "📉 <b>세션VWAP 상단 숏</b>",   # 12-25
                 "wave3_onset": "3️⃣ <b>3파 초입</b>",
                 "wave3_confirm": "3️⃣ <b>3파 확정</b>",
                 "whale_exit": "🚨 <b>세력 이탈</b>",
                 "choch_warn": "🔻 <b>하락 CHoCH</b>",
                 "wave_setup:일봉ABC": "🌊 <b>일봉 파동</b>",
                 "wave_setup:일봉장기선돌파": "🌊 <b>일봉 파동</b>",
                 "leader_break:🎯눌림목타점": "🎯 <b>눌림목 타점</b>",
                 "leader_break:🎯눌림목돌파타점": "🎯 <b>눌림목 돌파 타점</b>",
                 "leader_break:🎯눌림목타점2": "🎯 <b>눌림목 타점2</b>",
                 "leader_break:🎯눌림목타점3": "🎯 <b>눌림목 타점3</b>",
                 "leader_break:🎯눌림목타점4": "🎯 <b>눌림목 타점4</b>",
                 "leader_break:🎯월VWAP하단터치": "🎯 <b>월 VWAP 하단 터치</b>",
                 "leader_break:🧲1h240선터치": "🧲 <b>1h 240선 터치</b>",
                 "leader_break:🧱1h장기선터치": "🧱 <b>1h 장기선 터치</b>",
                 "leader_break:💔1h장기선이탈": "💔 <b>1h 장기선 이탈</b>",
                 "leader_break:1h단기선돌파": "⚡ <b>1h 단기선 돌파</b>",
                 "leader_break:1h단기선터치": "⚡ <b>1h 단기선 터치</b>"}
ALWAYS_SIGNALS = tuple(ALWAYS_TITLES)


def _always_key(e, always) -> str | None:
    """이 줄이 always 목록의 어느 항목에 걸리는지 — 시그널 이름 또는 `시그널:stage`."""
    if e.signal in always:
        return e.signal
    k = f"{e.signal}:{e.detail.get('stage')}"
    if k in always:
        return k
    for t in e.detail.get("triggers") or ():       # ⚡ • 사건 — `leader_break:🎯눌림목타점`
        k = f"{e.signal}:{t}"
        if k in always:
            return k
    return None


def is_fire(e) -> bool:
    """🔥 줄인가 — 파동·상승초입·⚡ 이벤트에 떡상 조짐(fire)이 붙었다."""
    if e.signal not in FIRE_SIGNALS:
        return False
    d = e.detail
    return bool(d.get("fire")) or "🔥진입" in (d.get("triggers") or ())


def fire_only(events, always=ALWAYS_SIGNALS) -> list:
    """🔥 줄과 항상 싣는 칸(🚀급등봉·🚨세력 이탈·🔻하락 CHoCH·🌊일봉 파동)만 남긴다."""
    return [e for e in events if _always_key(e, always) or is_fire(e)]


FIRE_TITLE = "🔥 <b>떡상조짐</b>"


def fire_only_title(events, always=ALWAYS_SIGNALS) -> str:
    """🔥만 보기 메시지 머리 — 실린 줄 종류대로 '🔥 떡상조짐 · 🚀 급등봉 · 🔻 하락 CHoCH'."""
    parts = []
    if any(is_fire(e) for e in events):
        parts.append(FIRE_TITLE)
    present = set()
    for e in events:
        k = _always_key(e, always)
        sk = f"{e.signal}:{e.detail.get('stage')}"
        # 시그널째 실리는 줄이라도 그 변형에 따로 머리가 있으면 그걸 쓴다(12-07 · 🌱 15분 돌파 되돌림)
        present.add(sk if k and sk in ALWAYS_TITLES else k)
    for key, name in ALWAYS_TITLES.items():
        if (key in always or key.split(":")[0] in always) and key in present and name not in parts:
            parts.append(name)
    return " · ".join(parts) or FIRE_TITLE


def _wave_mark(e) -> str | None:
    """🌊·⚡ 줄 앞에 붙일 마크 — 네 자리 중 하나. 아니면 None.

    파동은 사건 자체가 이 네 자리 중 하나고, ⚡는 4h에서 최근 24시간 안에
    단기·장기선을 뚫었거나 건드렸는지를 붙인다(같은 두 선이다).
    마크가 붙으면 줄 끝에 변형 이름을 다시 적지 않는다(두 번 말하게 된다).
    """
    if e.signal == "leader_break":
        # 1h·4h를 각각 싣고 프레임을 앞에 붙인다 — `1h🔁단기선터치 · 4h💥장기선돌파`.
        # 둘 다 없으면 None, 하나만 있으면 그것만.
        parts = [tf + LEADER_WAVE_TAGS[m] for tf in LEADER_MARK_TFS
                 if (m := e.detail.get(f"wave_mark_{tf}")) in LEADER_WAVE_TAGS]
        return " · ".join(parts) or None
    tf = DAILY_MARK if e.detail.get("interval") == "1d" else ""
    if _slow_touch(e):
        return tf + SLOW_TOUCH_TAG
    if _fast_touch(e):
        return tf + FAST_TOUCH_TAG
    if _fast_break(e):
        return tf + FAST_BREAK_TAG
    if _slow_break(e):
        return tf + SLOW_BREAK_TAG
    return None


def _abc_first(e):
    """ⓐ 블록 안에서 자리별로 묶는 정렬 조각 — ABC_ORDER 순서.

    돌파 무리는 🪜회복구간이 붙은 줄을 먼저 뽑아 터치 둘 바로 아래에
    모은다. 터치 줄은 이미 위에 있으므로 🪜가 순서를 바꾸지 않는다.

    파동 ⓐ 밖은 전부 같은 값이라 다른 칸의 순서가 안 흔들린다
    (🍃 조각과 같은 규약). 🍃 그룹핑보다 **앞**에 온다: 어느 자리인지가
    조용한지보다 먼저 읽혀야 한다.
    """
    k = _abc_kind(e)
    if k not in ABC_ORDER:
        return (len(ABC_ORDER) + 1, 1)
    i = ABC_ORDER.index(k)
    # 돌파 무리 안에서만 🪜를 앞으로 — 터치 둘은 이미 위라 건드리지 않는다
    return (i, 0) if (k == "단기선 돌파" and e.detail.get("band")) else (i, 1)


def _variant(e) -> int:
    """같은 칸 안에서 먼저 갈라 놓을 하위 종류. 파동의 ABC/임펄스가 유일하다.

    한 칸에 두 변형이 섞이면 4h 장기선 터치와 일봉 단기선 터치가 번갈아
    나와 읽기 어렵다 —
    정렬 키의 맨 앞에 둬서 블록으로 묶는다.
    """
    if e.signal != "wave_setup":
        return 0
    stage = e.detail.get("stage")
    return WAVE_VARIANTS.index(stage) if stage in WAVE_VARIANTS else len(WAVE_VARIANTS)


def _by_gain_desc(e):
    """24h 수익률 내림차순 정렬 조각 — 못 구한 항목은 뒤로.

    거래대금은 이미 랭크 필터의 하드 하한(min_turnover_usd)을 통과한 종목만
    남아 있어 다시 줄 세워도 새 정보가 없다. 반면 24h 수익률은 or 모드에서
    거래대금으로 통과한 종목은 보지도 않으므로, 화면에서 처음 드러나는
    정보이고 "이 셋업이 지금 먹히는가"에 직접 답한다.
    """
    g = _daily_gain(e.detail)
    return (1, 0.0) if g is None else (0, -g)


BAND_NAME = {"M": "월상단", "Q": "분기상단"}


def _target_tag(d: dict, far: bool = False) -> str | None:
    """🎯 목표가·손절가(12-07 요청) — 두 달(10-01~12-04) 실코드 백테스트로 정한 청산.
    ↩️ 💥되돌림(far=False): 목표 = C파(1파 고점 +5%) · 48h — 위 첫 장애물까지 들고 가면 오히려 손해(+3.1 → −1.1%).
    🌱 🚀(far=True): 목표 = C파와 위 첫 장애물 중 먼 쪽 · 7일 — +2.1 → +6.0%(10월 +7.1 · 기존 +5.4).
    위 첫 장애물 = 75일 큰 매물마디·안 뚫린 4h 하락 OB 중 가까운 것. 2차 = 75일 가장 큰 매물마디. 손절 = 1파 시작."""
    px, top, w0 = d.get("alert_price"), d.get("wave_top"), d.get("wave_start")
    if not px or "bar_kind" not in d or not top:
        return None
    ctg, bar = float(top) * 1.05, d.get("bar_px")
    if far and bar is not None and bar > ctg:
        t, why = bar, d["bar_kind"]
    else:
        t, why = ctg, "C파"
    parts = [f"🎯목표 {_fmt_price(t)}({_pct(t / px - 1)} · {why} · {'7일' if far else '48h'})"]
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


def _band_tags(d: dict) -> list[str]:
    """🟢상승초입 줄 — **어느 배열로 섰는지**와 **어느 밴드에 얼마나 붙었는지**.

    ①이 역배열 또는 정배열이라 둘 중 무엇인지가 줄에서 읽혀야 한다(`↓역배열`
    `↑정배열`). `월상단 -0.8%`는 종가가 월 상단밴드보다 0.8% 아래라는 뜻 —
    판정이 그 밴드 근처인지를 보므로 밴드 위인지 아래인지가 보여야 한다.
    """
    tags = []
    if d.get("grade"):
        tags.append(d["grade"])         # 🎯2.618후보 · ⚠️1배형(11-27)
    if d.get("stage") == "💥3파확정":
        # 3️⃣ 💥 뒤 3파 확정(11-28) — 🎯2.618형 / ⚠️1배형 · 1파 · 2파 되돌림·기간 · 목표가 · 무효선(2파 저점)
        if d.get("wave_type"):
            tags.append(d["wave_type"])
        # ✅파동완성은 3파 확정 줄에 안 붙인다(12-01 · FOLKS 🎯와 같이 떴다) — 1파 고점을 다시 넘었으면
        # '💥 구간이 직전 파동의 끝'이라는 판정이 이미 깨진 것이다. 되돌림 줄에만 남긴다.
        tags.append("3️⃣3파확정" + (f"(💥 {_kst(pd.Timestamp(d['burst_time']))})" if d.get("burst_time") else ""))
        tags.append(f"1파 {_fmt_price(d['wave_start'])}→{_fmt_price(d['wave_top'])}({_pct(d['wave1'])})")
        tags.append(f"2파 되돌림 {d['retrace'] * 100:.0f}% · {d['w2_hours']:.1f}h")
        why = []
        if d.get("v3_v2") is not None and d["v3_v2"] == d["v3_v2"]:
            why.append(f"3파출발 거래량 {d['v3_v2']:.1f}배")
        if d.get("w2_vs_1hst") is not None and d["w2_vs_1hst"] == d["w2_vs_1hst"]:
            why.append(f"2파저점 1h장기선 {_pct(d['w2_vs_1hst'])}")
        if d.get("prem24") is not None:
            why.append(f"현선갭 {d['prem24'] * 100:+.2f}%")
        if why:
            tags.append(" · ".join(why))
        t1, t2, t3 = d["targets"]
        tags.append(f"목표 1배 {_fmt_price(t1)} · 1.618배 {_fmt_price(t2)} · 2.618배 {_fmt_price(t3)}")
        tags.append(f"무효 {_fmt_price(d['w2_low'])} 이탈")
    if d.get("stage") == "💥1:1도달":
        # 🏁 💥 1파가 직전 파동 1:1에 닿았다(12-02 · BILL) — 진입이 아니라 파동 완성 구간 알림
        lv = d.get("levels") or {}
        tags.append(f"🏁파동 1:1 도달(직전파동 {d['prior_ext']:.2f}배"
                    + (f" · 💥 {_kst(pd.Timestamp(d['burst_time']))}" if d.get("burst_time") else "") + ")")
        if lv:
            tags.append(" · ".join(f"{k}배 {_fmt_price(v)}" for k, v in lv.items()))
    if d.get("stage") == "🌱돌파되돌림":
        # 🅱️ 15m 장기선 돌파 초입 되돌림(12-06) — 칸 머리가 '🌱 15분 돌파 되돌림'이라 줄엔 이름도 안 적는다(12-07 요청 ·
        # 되돌림%·1파·CVD·배열 안 적음). 거래대금·1h·4h·24h 상승률은 줄 공통 칸이 붙인다. ✅파동완성(0.786배+)만 표시.
        if d.get("trophy"):
            tags.append("🏆")     # 12-07 — ⭐2+ · 붕괴 위험 0~1 · 직전 하락 5파·복합 아님 · 1파 7%+ · 💧스윕
        if d.get("rocket"):
            # 🚀(12-07) — ⭐3+ · 1파 전 박스 짧음 · 바로 위(+20%) 매물 얇음 · 7일 매물 중심과 9%+ 떨어짐 · 1파 OB·FVG 안 다 뚫림
            tags.append(f"🚀(박스 {d['box_h']:.0f}h · 위 +20% 매물 {d['up30'] * 100:.0f}%)")
            tg = _target_tag(d, far=True)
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
            tg = _target_tag(d, far=True)
            if tg:
                tags.append(tg)
        if d.get("score") is not None:
            # ⭐ 크게 움직일 점수(12-07) — 1파+10%·OI+5%·4h+3%·1h장기선 상승·위 매물 적음·호가 얇음 중 몇 개
            parts = d.get("score_parts") or ()
            tags.append(f"⭐{d['score']}/{d.get('score_max', 6)}" + (f"({'·'.join(parts)})" if parts else ""))
        if d.get("done_1to1"):
            tags.append(f"{d['done_1to1']}(직전파동 {d['prior_ext']:.2f}배)")
        return tags
    if d.get("stage") == "💥되돌림":
        # ↩️ 💥 뒤 되돌림(11-28) — 지금 몇 % 되돌렸는지 · 1파 · 분할 진입 자리 · 무효선
        head = []
        if d.get("wave_pos") == "B":
            head.append("🅱️B파 되돌림 예상")              # 12-03 — 💥가 A파 시작(앞에 A·B 없음)
        elif d.get("wave_pos") == "C":
            head.append(f"⚠️C파 진행 예상(직전파동 {d['prior_ext']:.2f}배)")   # 💥가 이미 C파
        if d.get("score") is not None:
            # ⭐ 3파 기대 점수(12-03) — RSI1h 65+ · ABC(1h단기선 +4%) · 꼬리회복 · 매수유지 중 몇 개
            parts = []
            for p in d.get("score_parts") or ():
                if p == "RSI" and d.get("rsi1h") is not None:
                    parts.append(f"RSI1h {d['rsi1h']:.0f}")
                elif p == "ABC" and d.get("fast1h_dist") is not None:
                    parts.append(f"ABC {_pct(d['fast1h_dist'])}")
                else:
                    parts.append(p)
            head.append(f"⭐3파 기대 {d['score']}/4" + (f"({' · '.join(parts)})" if parts else ""))
        else:
            if d.get("abc"):
                # 🔤 되돌림 봉 종가가 1h 단기 수트(상승)선 +4%+ 위 — 2파 ABC 뒤 1파 고점 돌파 64%(11-29)
                head.append(f"🔤ABC파동 예상(1h단기선 {_pct(d['fast1h_dist'])})")
            if d.get("buy_hold"):
                # 💪 되돌림 동안 시장가 매수 비율이 1파 때보다 안 줄었다(11-30 · MARSCOIN·SWARMS)
                diff = (d["taker_pb"] - d["taker_w1"]) * 100
                head.append(f"💪매수유지(매수 {d['taker_pb'] * 100:.1f}% · 1파 대비 {diff:+.1f}%p)")
        if d.get("trophy") or d.get("warn_parts"):
            # 🏆(12-07) — 🅱️B파 예상 & 💪SOS & (💧스윕 또는 🌱스프링) · ⚠️(12-08) 🏆 못 됨 — 빠진 조건 표시
            why = ["SOS"] + (["스윕"] if d.get("sweep") else []) + (["스프링"] if d.get("spring") else [])
            if d.get("brk7d"):
                why.append("7일고점 돌파")                            # 12-07 — 추세 조건(필수)
            if d.get("d_ma20") is not None and d["d_ma20"] > 0 and not d.get("star20"):
                why.append(f"일봉20선 {_pct(d['d_ma20'])}")
            if "ob4_above" in d:
                # 12-07 — 위 +5% 안 4h 하락 OB 없음(조건). 그 위 가장 가까운 것까지 거리
                why.append("위 4h OB " + (_pct(d["ob4_above"]) if d["ob4_above"] is not None else "없음"))
            head.insert(0, f"🏆({'·'.join(why)})" if d.get("trophy")
                        else f"⚠️🏆 아님({' · '.join(d['warn_parts'])})({'·'.join(why)})")
            extra = []
            if d.get("star20"):
                # 🌟(12-07) — 7일 고점 돌파 & 일봉 20선 위: 두 달 31건 · 48h 최고 중앙 +21.5% · +9.09%(10월 +8.1 · 기존 +10.1)
                extra.append(f"🌟일봉20선 위({_pct(d['d_ma20'])})")
            if d.get("road"):
                # 🛣️(12-07) — 위 +20~50% 구간 매물이 얇다(75일 매물 중 15% 이하) — 가장 강한 자리
                extra.append(f"🛣️길 비어있음(+20~50% 매물 {d['mid75'] * 100:.0f}%)")
            if d.get("leg_poc_tap"):
                # ⚓(12-07) — 되돌림이 1파 매물 중심까지 내려옴(C파 1:1 40% · 붕괴 26%)
                extra.append("⚓1파 매물중심까지 되돌림")
            tg = _target_tag(d)
            if tg:
                extra.append(tg)
            head[1:1] = extra
        tags[0:0] = head
        if d.get("done_1to1"):
            # ✅ 💥 1파가 직전 파동의 1:1 이상을 채운 자리(11-28 · GUN·TAG) — 진입이 아니라 완성 알림
            tags.append(f"{d['done_1to1']}(직전파동 {d['prior_ext']:.2f}배)")
        tags.append(f"↩️💥되돌림 {d['retrace'] * 100:.0f}%"
                    + (f"(💥 {_kst(pd.Timestamp(d['burst_time']))})" if d.get("burst_time") else ""))
        # 1파 구간·분할 자리(38.2~78.6%)·무효선은 줄에 안 적는다(11-30 요청)
    if d.get("burst_vol_mult") is not None:
        # 💥 상승초입 자리에서 15m 거래량 폭증(11-25~) — 몇 배였는지와 그 봉 대금
        tags.append(f"💥폭증 {d['burst_vol_mult']:.0f}배"
                    + (f" ${d['burst_bar_usd'] / 1e6:.1f}M" if d.get("burst_bar_usd") else ""))
    if d.get("trend"):
        tags.append(ALIGN_TAG.get(d["trend"], d["trend"]))
    if d.get("band_dist") is not None:
        name = BAND_NAME.get(d.get("near_band"), d.get("near_band") or "상단")
        tags.append(f"{name} {_pct(d['band_dist'])}")
    return tags


def _dwell_tag(d: dict) -> str:
    """조건에 머문 시간 — `4h째`, 하루가 넘으면 `1.5일째`.

    판정할 수 없는 봉에서 끊겼으면(in_capped) 그보다 오래였을 수 있어 `+`를
    붙인다. 역배열은 MA960이 서는 마지막 ≈10h만 잴 수 있어서 `10h+째`가 된다.
    """
    hours = d["in_bars"] * 15 / 60
    text = f"{hours:.0f}h" if hours < 24 else f"{hours / 24:.1f}일"
    return text + ("+째" if d.get("in_capped") else "째")


def _turnover_tag(d: dict) -> str:
    """24h 거래대금 — `$8.4M` 꼴. 모르면 빈 문자열.

    ⚡ 줄을 이 값으로 세우므로 **줄에 보여야 한다.** 안 보이면 왜 이 순서인지
    알 수가 없고, 거래대금은 '실제로 들어가고 나올 수 있는 자리인가'를
    말해 주는 값이라 그 자체로 읽을 값이기도 하다.
    """
    v = d.get("turnover_24h")
    if not v:
        return ""
    v = float(v)
    if v >= 1e9:
        return f"${v / 1e9:.1f}B"
    if v >= 1e6:
        return f"${v / 1e6:.0f}M" if v >= 1e7 else f"${v / 1e6:.1f}M"
    return f"${v / 1e3:.0f}K"


def _turnover_desc(e):
    """⚡ 줄을 24h 거래대금 내림차순으로 세우는 조각. ⚡ 밖은 전부 같은 값.

    ⚡는 대상 선정이 이미 24h 상승률 순(=순위표)이라, 줄까지 같은 축으로
    세우면 순위표를 두 번 읽는 셈이 된다. 거래대금은 **줄에서 처음 드러나는
    다른 축**이고, 실제로 들어가고 나올 수 있는 자리인지를 말해 준다 —
    하한(min_turnover_usd)이 100만 달러뿐이라 통과분 안에서도 자릿수가 갈린다.

    다른 칸은 랭크 필터의 하드 하한을 이미 통과한 종목만 남아 거래대금으로
    다시 줄 세워도 새 정보가 없다. 그래서 ⚡에만 건다.

    **⚡ 칸의 정렬 축이다** — 그 앞에 단기선 터치·돌파(1h·4h) 줄을 맨 위로 올리는
    묶음 하나만 있다(_leader_fast_first). 예전엔 ↗️1h돌파 → 🪜회복구간 → 🍃조용으로
    묶고 그 안에서 세웠는데, 묶음이 셋이나 되니 정작 거래대금 순서가 묶음
    안으로 숨었다. 셋 다 정렬에서 빼고 **표시로만** 남긴다 — 승률 차이는
    실측으로 남아 있지만(1h 돌파 64.5% / 터치 62.7% / 없음 60.4%), 그건
    줄을 보고 사람이 고르면 되는 정보지 순서를 정할 축은 아니라는 판단이다.
    """
    if e.signal != "leader_break":
        return (0, 0.0)
    v = e.detail.get("turnover_24h")
    return (1, 0.0) if v is None else (0, -float(v))


# ⚡ 줄에서 맨 위로 올리는 마크(1h·4h 어느 쪽이든) — 단기선을 건드렸거나 뚫은 줄.
LEADER_FAST_MARKS = ("단기선 돌파", "단기선 터치")


def _leader_fast_first(e) -> int:
    """⚡ 줄의 층 — 0: 🔥 재떡상 조짐 · 1: 3️⃣3파 눌림목 · 2: 1h 단기선 · 3: 4h 단기선 · 4: 나머지.

    **🔥(장기 강세 코인의 식은 눌림 바닥)가 맨 위**, 그다음 3파 눌림목(4h 480선 위 ·
    1h 20선 아래), 그다음 **1h 단기선 터치·돌파(🔓·🔁) 줄**, 그다음 **4h 단기선 줄**이다
    (앞 층에 들면 뒤 층 마크와 무관하게 거기 선다). 신규(•)·추적(↳) 둘 다 같고, 칸을
    조립할 때 층마다 • → ↳ 순으로 싣는다. 층 안은 거래대금 순이다.

    장기선 마크(🧱·💥)는 끌어올리지 않는다 — 요청이 단기선이었다. 마크는
    프레임마다 하나(장기선 돌파 > 장기선 터치 > 단기선 돌파 > 단기선 터치)라서,
    같은 창에서 장기선까지 건드린 프레임은 장기선 마크가 붙는다.
    ⚡ 밖은 전부 0이라 다른 칸의 순서가 안 흔들린다.
    """
    if e.signal != "leader_break":
        return 0
    if e.detail.get("fire"):
        return 0
    if e.detail.get("wave3"):
        return 1
    for i, tf in enumerate(LEADER_MARK_TFS):
        if e.detail.get(f"wave_mark_{tf}") in LEADER_FAST_MARKS:
            return i + 2
    return len(LEADER_MARK_TFS) + 2


LEADER_TIERS = len(LEADER_MARK_TFS) + 2     # 🔥 · 3파 · 30m · 1h · 4h — 이 층들은 ↳까지 끌어올린다


def _fire_first(e) -> int:
    """🌊·🟢·⚡ 칸에서 🔥🔥 → 🔥 → 나머지. ⚡는 그 뒤 층(_leader_fast_first)이 다시 가른다.
    다른 칸은 0."""
    if e.signal not in ("wave_setup", "vwap_onset", "leader_break"):
        return 0
    if e.detail.get("fire2"):
        return 0
    return 1 if e.detail.get("fire") else 2


def _spike_desc(e):
    """🚀 줄을 거래량 배수 내림차순으로. 급등봉 밖은 전부 같은 값.

    몸통 크기가 아니라 **거래량 배수**로 세운다 — 몸통은 잡코인일수록 쉽게
    커지지만, 평소의 몇 배가 들어왔는지는 그 종목 자신과의 비교라 공평하다.
    """
    if e.signal != "spike_bar":
        return (0, 0.0)
    v = e.detail.get("vol_mult")
    return (1, 0.0) if v is None else (0, -float(v))


def _quiet_first(e):
    """🍃조용을 칸 맨 위로 올리는 정렬 조각.

    ⚡ 알림은 16%쯤만 조용한 종목인데 상승률 순으로만 세우면 목록 여기저기
    흩어져, 폰에서 스크롤하며 이모지를 찾아야 한다. 이 축의 성과 차이가
    가장 크므로(leader_break.quiet 참고) 먼저 묶어 보여준다.

    **⚡에는 안 건다.** ⚡는 거래대금 한 축으로만 세운다 — 묶음을 얹으면 정작
    거래대금 순서가 묶음 안으로 숨는다. 🍃는 거기서 표시로만 남는다.
    """
    if e.signal == "leader_break":
        return 0
    return 0 if e.detail.get("quiet") else 1


def _grade_first(e) -> int:
    """🎯2.618후보 줄을 칸 맨 위로(11-27 요청) — 상승초입·3파 초입·3파 확정. ⚠️1배형은 맨 아래."""
    if e.detail.get("score") is not None:
        return -e.detail["score"]           # ⭐3파 기대 점수 높은 순(12-03)
    abc, hold = bool(e.detail.get("abc")), bool(e.detail.get("buy_hold"))
    if abc or hold:
        return -3 if abc and hold else (-2 if abc else -1)   # 🔤ABC(11-29)·💪매수유지(11-30) — 맨 위, 둘 다면 더 위
    g = e.detail.get("grade") or e.detail.get("wave_type")
    return 0 if g and g.startswith("🎯") else (2 if g and g.startswith("⚠️") else 1)


def _new_order(e):
    """신규 줄 — 변형·🍃로 묶고, ⚡는 단기선 마크 먼저·거래대금 순,
    나머지는 24h 수익률 순."""
    return (_variant(e), _grade_first(e), _fire_first(e), *_abc_first(e), *_spike_desc(e), _leader_fast_first(e),
            *_turnover_desc(e), _quiet_first(e), *_by_gain_desc(e), e.symbol)


def _hold_order(e):
    """추적 줄 — 신규 줄과 같은 축(⚡는 단기선 마크 먼저·거래대금 순),
    동률이면 최신 발생 순."""
    return (_variant(e), _grade_first(e), _fire_first(e), *_abc_first(e), *_spike_desc(e), _leader_fast_first(e),
            *_turnover_desc(e), _quiet_first(e), *_by_gain_desc(e),
            -e.bar_time.timestamp())


def _returns_tag(d: dict) -> str | None:
    """1h·4h·24h·7d 종목 수익률 — 구할 수 있는 것만 이어 붙인다.

    구간은 시그널마다 다르다. 7d를 채우는 건 파동뿐이고, 1h는 상승초입·
    크립토 모멘텀만 받는다 — 없는 키는 그냥 빠진다.

    24h는 바이낸스 24hr 티커 값(gain_24h)이 있으면 그쪽을 쓴다. 캔들 역산은
    마지막 마감봉 기준이라 최대 4시간 묵는데, 티커는 호출 시점 롤링이다.
    """
    parts = []
    for label, key in (("1h", "ret_1h"), ("4h", "ret_4h")):
        v = d.get(key)
        if v is not None:
            parts.append(f"{label} {_pct(v)}")
    day = _daily_gain(d)
    if day is not None:
        parts.append(f"24h {_pct(day)}")
    if d.get("ret_7d") is not None:
        parts.append(f"7d {_pct(d['ret_7d'])}")
    return " · ".join(parts) if parts else None


# 소제목이 수익률 세 칸의 순서까지 말해 준다 — 줄에서는 숫자만 이어 붙여
# 폭을 줄인다. 파동 줄은 라벨을 반복하면 62칸이 되어 폰에서 두 줄로 접힌다
# (다른 칸은 41칸이라 한 줄에 들어간다).
WAVE_HEADERS = {"ABC": "  ⓐ <b>ABC</b> · 4h 돌파·터치 · 4h/24h/7d",
                WAVE_SLOW_BREAK: "  ⓓ <b>장기선 돌파</b> · 4h 장기 상승 전환 · 4h/24h/7d",
                "일봉ABC": "  ⓔ <b>일봉 ABC</b> · 일봉 돌파·터치 · 4h/24h/7d",
                "일봉장기선돌파": "  ⓕ <b>일봉 장기선 돌파</b> · 일봉 장기 상승 전환 · 4h/24h/7d",
                WAVE_RETRACE: "  ⓒ <b>되돌림</b> · 4h 돌파 후 · 4h/24h/7d",
                "임펄스": "  ⓑ <b>임펄스</b> · 일봉 터치 · 4h/24h/7d"}


def _returns_compact(d: dict) -> str | None:
    """4h·24h·7d를 라벨 없이 한 덩어리로 — `-0.3/+2.3/-6.7%`.

    구간 이름은 블록 소제목에 한 번만 적으므로 자리만 지키면 된다.
    못 구한 구간은 건너뛰지 않고 –로 채운다 — 빼면 남은 숫자가 어느
    구간인지 알 수 없게 된다.
    """
    vals = (d.get("ret_4h"), _daily_gain(d), d.get("ret_7d"))
    if all(v is None for v in vals):
        return None
    return "/".join("–" if v is None else _pct(v)[:-1] for v in vals) + "%"


def _wave_tag(d: dict) -> str:
    """파동 — 어느 변형인지와, 무슨 선에 닿았는지.

    둘 다 '터치'라서 변형 이름만으로는 어느 선인지 알 수 없다. 수퍼트렌드선
    값은 싣지 않고 어느 선인지만 적는다 — ABC는 장기선(저항), 임펄스는
    단기선이다. 봉 주기(4h/일봉)는 적지 않는다: 줄에 붙는 수익률의 `4h`와
    글자가 겹쳐 서로 다른 뜻으로 두 번 나온다.
    """
    stage = d.get("stage", "")
    if stage in WAVE_SLOW_BREAK_STAGES:
        # 선을 건드린 게 아니라 넘겨 마감한 봉이다 — 소제목이 다 말한다
        return "장기선 돌파"
    if stage == WAVE_RETRACE:
        # ⓒ는 선을 건드린 게 아니라 되돌림 레벨까지 밀린 자리다 —
        # 지금 어디인지는 앞의 📐가 말하고, 여기엔 그 레벨 값을 적는다.
        lv = d.get("wave_level")
        return f"되돌림 {_fmt_price(lv)}" if lv is not None else stage
    line = d.get("touched") or ("장기선" if stage in WAVE_ABC_STAGES else "단기선")
    return f"{stage} {line} {d.get('kind', '터치')}"


# 🎯 타점 이름 옆에 붙이는 한 줄 설명(11-06) — 이름만으로는 어느 봉·어느 선인지 안 보인다
TRIGGER_DESC = {
    "🎯눌림목타점": "15m 정배열·장기선터치",
    "🎯눌림목타점2": "15m 월VWAP상단 터치",
    "🎯눌림목타점3": "15m 장기선 터치·이탈",
    "🎯눌림목타점4": "1h 월VWAP상단 돌파 후 VWAP 터치",
    "🎯눌림목돌파타점": "15m 장기선 상승전환",
}


def _trig_label(name: str) -> str:
    """'🎯눌림목타점2' → '🎯눌림목타점2(15m 월VWAP상단 터치)'. 설명이 없는 사건은 이름 그대로."""
    desc = TRIGGER_DESC.get(name)
    return f"{name}({desc})" if desc else name


def _event_line(e, url: str, name: str, kind: str) -> str:
    d = e.detail
    head = (f"• <a href=\"{url}\">{_short_symbol(e.symbol, kind, name)}</a>"
            f"  <b>{_fmt_price(e.price)}</b>")
    tags = []
    if d.get("intrabar"):
        tags.append("⏳진행봉")     # 봉 미마감 잠정 판정 — 마감 때 되돌릴 수 있음
    if d.get("quiet"):
        tags.append(QUIET_TAG)      # 거래대금·변동성이 작은 종목 (leader_break.quiet)
    if d.get("band"):
        tags.append(BAND_TAG)
    if e.signal == "leader_break" and d.get("wave3"):
        tags.insert(0, WAVE3_TAG)       # 칸 맨 위에 모이는 이유 — 줄 맨 앞에 둔다
    if e.signal == "leader_break" and d.get("triggers"):
        # 이 줄이 **왜 지금 • 로 났는지** — 마감된 봉에서 새로 생긴 사건
        tags.insert(0, "🆕" + "·".join(_trig_label(t) for t in d["triggers"]))
    if e.signal == "leader_break" and d.get("warn"):
        tags.insert(0, WARN_TAG)
    if e.signal in FIRE_SIGNALS and d.get("fire"):
        tags.insert(0, _fire_tag(d))        # 먼저 볼 줄 — 칸 맨 위에 모이고 줄 맨 앞에 선다
    wm = _wave_mark(e)
    if wm:
        tags.append(wm)
    if _early(e):
        tags.append(EARLY_TAG)
    tt = _turn_tag(d)
    if tt:
        tags.append(tt)
    if e.signal != "leader_break":
        # ⚡는 ↗️1h 대신 단기·장기선 마크(위 wm, 1h·4h)를 쓴다. 파동은 둘 다 싣는다.
        tags += _resist_tags(d)
    ft = _fib_tag(d)
    if ft:
        tags.append(ft)
    if e.signal == "vwap_onset":
        tags += _band_tags(d)
    if e.signal == "wave_short":
        # 📉 파동끝 숏(12-07) — 1~3파(C파 시작→첫 고점) · 4파 되돌림(0.382) · 5파 역피보 자리 · RSI 다이버
        tags.append(f"1~3파 {_pct(d['wave'])} · 4파 되돌림 {d['retrace']:.3f}")
        lv = d.get("levels") or {}
        tags.append(" · ".join(f"{k} {_fmt_price(v)}" for k, v in lv.items()))
        if d.get("rsi_top") is not None:
            tags.append(f"RSI {d['rsi_top']:.0f}→{d['rsi_now']:.0f}" + (" 하락다이버" if d.get("div") else ""))
        if d.get("oi_div"):
            # 12-12 — 1.13 닿은 때 OI(USD)가 첫 고점 때보다 낮음
            tags.append(f"OI 다이버(첫 고점 대비 {_pct(d['oi_chg'])})")
    if e.signal == "vwap_top_short":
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
    if e.signal == "box_breakout":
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
    if e.signal == "choch_warn":
        # 🔻 하락 CHoCH — 익절·청산 경고. 언제(5m 봉, 차트처럼 봉 시작 시각) · 어느
        # 저점을 깼는지 · 직전 스윙 고점에서 얼마나 내려왔는지 · 큰 흐름(4h 960선) 위 거리.
        tags.append(f"🕒{_kst(e.bar_time)} {d.get('interval', '5m')}봉")
        tags.append(f"저점 {_fmt_price(d['broken_low'])} 이탈")
        if d.get("from_high") is not None:
            tags.append(f"고점대비 {_pct(d['from_high'])}")
        if d.get("ma_long_gap") is not None:
            tags.append(f"4h{d.get('ma_long', 960)}선 {_pct(d['ma_long_gap'])}")
        rk = _rank_tag(d)
        if rk:
            tags.append(rk)
        day = _daily_gain(d)
        if day is not None:
            tags.append(f"24h {_pct(day)}")
        tv = _turnover_tag(d)
        if tv:
            tags.append(tv)
    if e.signal == "wave3_onset":
        # 3️⃣ 3파 초입 — 언제 240선을 뚫었는지 · 그 뒤 얼마나 올랐다 내려왔는지 · 월 VWAP 거리 · 거래량
        if d.get("grade"):
            tags.append(d["grade"])     # 🎯2.618후보 · ⚠️1배형(11-27)
        if d.get("break_time"):
            tags.append(f"🕒240선돌파 {_kst(pd.Timestamp(d['break_time']))}")
        if d.get("rise_after") is not None:
            tags.append(f"돌파후고점 {_pct(d['rise_after'])}")
        if d.get("retrace") is not None:
            tags.append(f"되돌림 {d['retrace'] * 100:.0f}%")
        if d.get("ma480_dist") is not None:
            tags.append(f"480선 {_pct(d['ma480_dist'])}")
        if d.get("vwap_dist") is not None:
            tags.append(f"월VWAP {_pct(d['vwap_dist'])}")
        if d.get("vol_mult") is not None:
            tags.append(f"💥1h거래량 {d['vol_mult']:.0f}배")
        day = _daily_gain(d)
        if day is not None:
            tags.append(f"24h {_pct(day)}")
        tv = _turnover_tag(d)
        if tv:
            tags.append(tv)
    if e.signal == "wave3_confirm":
        # 3️⃣ 3파 확정(11-27) — 1파 고점 돌파. 등급 · 1파 크기 · 2파 되돌림 · 2파 저점 위치 · 목표가(1파 길이 배수)
        if d.get("grade"):
            tags.append(d["grade"])
        if d.get("break_time"):
            tags.append(f"🕒240선돌파 {_kst(pd.Timestamp(d['break_time']))}")
        tags.append(f"1파 {_pct(d['wave1'])}")
        tags.append(f"2파 되돌림 {d['retrace'] * 100:.0f}%")
        loc = f"2파저점 {_fmt_price(d['w2_low'])}(240선 {_pct(d['w2_vs_240'])}"
        if d.get("w2_vs_vwap") is not None:
            loc += f" · 월VWAP {_pct(d['w2_vs_vwap'])}"
        tags.append(loc + ")")
        t1, t2, t3 = d["targets"]
        tags.append(f"목표 1배 {_fmt_price(t1)} · 1.618배 {_fmt_price(t2)} · 2.618배 {_fmt_price(t3)}")
        day = _daily_gain(d)
        if day is not None:
            tags.append(f"24h {_pct(day)}")
        tv = _turnover_tag(d)
        if tv:
            tags.append(tv)
    if e.signal == "whale_exit":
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
    if e.signal == "daily_dip":
        # 📅 일봉 눌림 — 어느 선에 닿았는지 · 그 선 값 · 풀(⚡/🚀) 며칠째
        tag = {"볼밴하단": "📉볼밴하단터치", "일봉단기선터치": "🔁일봉단기선터치",
               "일봉단기선이탈": "💔일봉단기선이탈"}.get(d.get("stage"), d.get("stage"))
        tags.append(tag)
        if d.get("level") is not None:
            tags.append(f"{'하단' if d.get('stage') == '볼밴하단' else '선'} {_fmt_price(d['level'])}")
        if d.get("pool_kind"):
            tags.append(f"{d['pool_kind']} {d.get('pool_days', 0)}일째")
        if d.get("gain_24h") is not None:
            tags.append(f"24h {_pct(d['gain_24h'])}")
        tv = _turnover_tag(d)
        if tv:
            tags.append(tv)
    if e.signal == "big_bar":
        # 🧨 하따봉 — 15m봉 고가가 시가 대비 +25% 이상. 언제 · 고가 기준 상승 · 종가 몸통 · 거래량
        tags.append(f"🕒{_kst(e.bar_time)}")
        tags.append(f"고가 {_pct(d['rise_high'])}")
        tags.append(f"종가 {_pct(d['body'])}")
        if d.get("vol_mult") is not None:
            tags.append(f"거래량 {d['vol_mult']:.0f}배")
        tv = _turnover_tag(d)
        if tv:
            tags.append(tv)
    if e.signal == "spike_bar" and d.get("stage") == "장기선터치":
        # 🧱 급등 뒤 상승 중인 15m 장기 수트(30×6)를 캔들이 내려와 터치(종가는 선 위) —
        # 터치 시각 · 지지선 값 · 급등봉 대비 지금
        tags.append(f"🧱15m장기선터치 🕒{_kst(e.bar_time)}")
        tags.append(f"지지선 {_fmt_price(d['line'])}")
        tags.append(f"급등 🕒{_kst(d['spike_time'])} 몸통 {_pct(d['body'])}")
        if d.get("since") is not None:
            tags.append(f"급등 후 {_pct(d['since'])}")
    elif e.signal == "spike_bar" and d.get("stage") in (
            "눌림목타점", "눌림목돌파타점", "눌림목타점2", "눌림목타점3", "눌림목타점4", "월VWAP하단터치",
            "1h장기선터치", "1h장기선이탈"):
        # 🎯 급등 뒤 — 눌림목타점: 120>240>480 · 240선 위 · 상승 장기 수트 터치,
        # 눌림목돌파타점: 240>480>960(또는 480>960)에서 장기 수트 하락→상승 전환. ⚡ 🎯과 같은 정의
        tname, _, rest = (d.get("tag") or ("🎯" + d["stage"])).partition(" ")
        tags.append(f"{_trig_label(tname)}{' ' + rest if rest else ''} 🕒{_kst(e.bar_time)}")
        tags.append(f"급등 🕒{_kst(d['spike_time'])} 몸통 {_pct(d['body'])}")
        if d.get("since") is not None:
            tags.append(f"급등 후 {_pct(d['since'])}")
    elif e.signal == "spike_bar":
        # **봉이 언제 터졌는지를 맨 앞에 적는다.** 스캔이 매시 한 번이라 이
        # 줄은 최대 한 시간 묵은 소식이고, 15분봉이라 네 봉 중 어느 봉인지에
        # 따라 지금 가격과의 거리가 완전히 다르다. 시각이 없으면 읽을 수 없다.
        tags.append(f"🕒{_kst(e.bar_time)}")
        tags.append(f"몸통 {_pct(d['body'])}")
        tags.append(f"거래량 {d['vol_mult']:.0f}배")
    if e.signal == "leader_break":
        # **24h 상승률 몇 위로 뽑힌 종목인지.** ↳추적 줄에는 진작 있었는데
        # 정작 새로 알리는 줄에는 없어서, 목록만 보고는 1위가 깬 건지 10위가
        # 깬 건지 알 수가 없었다. 순위 밖이면 감시 며칠째인지를 대신 적는다.
        rk = _rank_tag(d)
        if rk:
            tags.append(rk)
    if e.signal in RETURN_SIGNALS:
        rt = _returns_tag(d)
        if rt:
            tags.append(rt)
    if e.signal == "mss" or d.get("label") == "MSS":
        # MSS는 MSS 태그만 — 배열 상태는 붙이지 않는다
        tags.append(f"⚠️MSS 저점 {_fmt_price(d['broken_low'])} 이탈"
                    if d.get("broken_low") else "⚠️MSS")
    else:
        if d.get("stage") in PULLBACK_STAGES:
            # 눌림목 — 타점(밴드 터치)과 대기(밴드 위)를 한눈에 구분
            tags.append("🎯타점" if d["stage"] == "타점" else "대기")
        if e.signal in ("wave_short", "box_breakout", "vwap_top_short"):
            day = _daily_gain(d)
            if day is not None:
                tags.append(f"24h {_pct(day)}")
        if e.signal in ("spike_bar", "vwap_onset", "wave_short", "box_breakout", "vwap_top_short"):
            tv = _turnover_tag(d)
            if tv:
                tags.append(tv)
        if e.signal == "wave_setup":
            tv = _turnover_tag(d)
            if tv:
                tags.append(tv)     # ⚡와 같은 값·같은 표기 — 들어갈 수 있는 자리인지
        if e.signal == "wave_setup" and wm is None:
            # 마크가 붙은 줄은 선·방식을 이미 다 말했다 — 두 번 안 적는다.
            # 마크 없는 변형(ⓒ 되돌림 등)만 여기서 이름을 붙인다.
            tags.append(_wave_tag(d))
        if e.signal == "pump_early" and d.get("rise") is not None:
            hours = int(d.get("rise_bars", 1)) * 4
            tags.append(f"{hours}h +{d['rise'] * 100:.1f}%"
                        + (f" · 저점대비 +{d['total_gain'] * 100:.0f}%"
                           if d.get("total_gain") is not None else ""))
        if e.signal == "downtrend_reversal" and d.get("broken_low"):
            tags.append(f"직전저점 {_fmt_price(d['broken_low'])} 이탈")
        if e.signal == "leader_break":
            # 24h 상승률 순위로 뽑힌 종목이 15m 추세선을 깬 자리
            # (24h 상승률은 위 수익률 태그에 이미 들어간다)
            tv = _turnover_tag(d)
            if tv:
                tags.append(tv)     # 줄을 이 값으로 세운다 — 보여야 순서가 읽힌다
            if d.get("triggers"):
                # • 가 15m 이탈이 아니라 사건(3파 진입·단기선)으로 난 줄 — 사건은
                # 맨 앞 🆕에 있고, 여기엔 추적 줄과 같은 15m 20선 위/아래를 적는다.
                if d.get("above_ma") is not None:
                    ma = d.get("ma_period", 20)
                    tags.append(f"{ma}선 위" if d["above_ma"] else f"🔻{ma}선 아래")
            else:
                tags.append(f"{d.get('interval', '15m')} "
                            f"{d.get('ma_period', 60)}SMA {_fmt_price(d['ma'])} 이탈")
        if d.get("align") and not _early(e):
            tags.append(_align_tag(d))
    return head + (" · " + " · ".join(tags) if tags else "")


def _rank_tag(d: dict) -> str:
    """⚡ 줄의 순위 조각 — 지금 순위, 아니면 `추적 N일차 · 최고 M위`.

    **최고 순위를 같이 적는 이유**: '추적 2일차'만 있으면 이 종목이 1위까지
    갔다가 밀린 건지 원래 10위였는지 알 수가 없어서, 추적 줄이 죄다 똑같아
    보인다. 최고 순위는 감시 창 안에서 잰 값이다(state.best_rank).
    """
    if d.get("rank"):
        return f"{d['rank']}위"
    if d.get("watch_days") is None:
        return ""
    tag = f"추적 {d['watch_days']}일차"
    return f"{tag} · 최고 {d['best_rank']}위" if d.get("best_rank") else tag


# 배열 태그 앞의 글리프 — **이평선이 어떻게 쌓였는지를 그린 것**이다.
# 정배열은 짧은 선이 위(120>240>480), 역배열은 그 반대, 혼조는 엇갈림.
#
# 🟩🟨🟥을 먼저 써 봤다가 뺐다: 큰 색 블록이 줄마다 하나씩 박혀 정작 중요한
# 마크(🍃·↗️·🪜)보다 눈에 먼저 걸렸고, 무엇보다 **초록이 '좋다'로 읽히는데
# 뜻은 정반대**였다 — 정배열은 이미 오를 만큼 오른 자리라 셋 중 제일 나쁘다
# (실측 승률 57.6% · 쪽박 22%, 혼조는 67.2% · 16%). 색은 서열을 암시하는데
# 그 서열이 틀렸다. 화살표는 **배치를 그릴 뿐 좋고 나쁨을 말하지 않는다.**
#
# 이모지가 아닌 맨 글리프라 ↗️(저항 테스트)와 무게가 확실히 다르다 —
# 같은 화살표라도 줄에서 튀지 않는다.
ALIGN_TAG = {"정배열": "↑정배열", "혼조": "↔혼조", "역배열": "↓역배열"}


def _align_tag(d: dict) -> str:
    """1h(⚡)·4h(나머지) 배열 태그. 모르면 빈 문자열."""
    a = d.get("align")
    return ALIGN_TAG.get(a, a or "")


LEADER_LABEL = "크립토 모멘텀 눌림목/이탈"

# ⚡ 줄에만 붙는 표시. 거래대금·변동성이 작아 위아래로 덜 흔들리는 종목이라는
# 뜻이고, 거르지는 않는다 — 왜 이 축을 표시하는지는 leader_break.quiet 참고.
# 줄 앞쪽(수익률보다 먼저)에 둔다: 뒤에 붙이면 모바일에서 줄바꿈에 묻힌다.
QUIET_TAG = "🍃조용"

# ⚡ 줄에만. 4h 장기가 상승인 채로 단기가 눌림을 끝낸 자리 —
# 전환은 선을 되찾는 순간, 터치는 그 뒤 눌릴 때마다 선이 받쳐 주는 자리다
# (leader_break.turn_up). 같은 성격이라 같은 아이콘을 쓰고 말만 나눈다.
TURN_TAGS = {"전환": "🔼단기전환", "터치": "🔼단기선터치"}
TURN_TAG = TURN_TAGS["전환"]        # 저장된 예전 이벤트는 kind 없이 True였다


def _turn_tag(d: dict) -> str | None:
    """🔼 표시 — 값이 True뿐이던 시절의 이벤트는 전환으로 읽는다."""
    t = d.get("turn_up")
    if not t:
        return None
    return TURN_TAGS.get(t, TURN_TAG) if isinstance(t, str) else TURN_TAG


# ⚡·🌊 공통. 1h(·15m) 단기선이 **위에** 있는 채로 캔들이 아래에서 올라와
# 닿은 자리다(leader_break.resist_test). 두 칸에서 같은 뜻으로 읽히도록
# 판정도 같은 함수를 쓴다 — 파동 쪽은 scanner._mark_wave_lines가 붙인다.
RESIST_TAGS = {"터치": "↗️1h단기선터치", "돌파": "↗️1h단기선돌파"}
RESIST15_TAGS = {"터치": "↗️15m단기선터치", "돌파": "↗️15m단기선돌파"}


def _resist_tags(d: dict) -> list[str]:
    """1h·15m 저항 테스트 표시 — 큰 눈금부터. 둘 다 붙을 수 있다."""
    out = []
    for key, tags in (("resist_1h", RESIST_TAGS), ("resist_15m", RESIST15_TAGS)):
        r = d.get(key)
        if isinstance(r, str) and r in tags:
            out.append(tags[r])
    return out

# ⚡ 역배열 줄에 붙는 표시. 정배열이 '상승 추세 안의 눌림'이라면 역배열은
# '하락 추세에서 막 돌아서는 자리'라 성격이 정반대인데, 두 종류가 한 칸에
# 섞여 나오므로 눈에 띄는 마크로 가른다. 정배열은 뒤쪽 배열 태그 그대로.
# (🌱는 꺼져 있는 🌱펌핑초기 칸의 이모지이기도 하다 — 그 시그널을 되살리면
#  둘 중 하나를 바꿔야 한다.)
EARLY_TAG = "🌱상승초기"
# 🪜회복구간 — 4h 120선 < 480선(아직 하락 구조)인데 캔들이 그 사이. 바닥에서
# 올라와 120선은 되찾았고 480선이 남은 자리다(leader_break.recovery_band).
# **배열 태그와 같이 읽어야 한다** — 같은 🪜인데 1h 혼조면 경로승률 70%,
# 정배열이면 56%로 갈린다. 그래서 거르지 않고 나란히 둔다.
BAND_TAG = "🪜회복구간"


def _fib_tag(d: dict) -> str | None:
    """📐 되돌림 — 직전 파동의 고점·저점 대비 지금 어디까지 밀렸는지.

    1.0을 넘으면 저점을 깬 것이라 되돌림이 아니라 이탈이다. 구간 이름
    (0.618/0.786)이 아니라 실제 값을 적는다 — 어디쯤인지가 바로 보인다.
    """
    v = d.get("fib")
    if v is None:
        return None
    return f"📐{v:.2f} 저점이탈" if v >= 1.0 else f"📐{v:.2f}"


def _early(e) -> bool:
    """⚡의 역배열 줄인지 — 이 표시가 붙으면 뒤쪽 배열 태그는 생략한다."""
    return e.signal == "leader_break" and e.detail.get("align") == "역배열"


def _board_lines(board: list) -> list[str]:
    """24h 상승률 순위표 — 조건과 무관하게 상위 몇 종을 그대로 적는다."""
    out = ["📈 <b>24h 상승률 TOP</b>"]
    for b in board:
        gain = b.get("gain_24h")
        price = b.get("price")
        out.append(f"{b['rank']}. <a href=\"{chart_url(b['symbol'], 'crypto')}\">"
                   f"{_short_symbol(b['symbol'], 'crypto', '')}</a>"
                   + (f"  {_fmt_price(price)}" if price else "")
                   + (f" · {gain * 100:+.0f}%" if gain is not None else ""))
    return out


def format_events(events_crypto: list, events_etf: list,
                  etf_names: dict[str, str],
                  ongoing_crypto: list = (), ongoing_etf: list = (),
                  events_stocks: list = (), ongoing_stocks: list = (),
                  crypto_board: list = (), community: dict | None = None,
                  title: str | None = None) -> str:
    """텔레그램 메시지 — 시그널별 → 시장별. 신규는 상세 줄, 추적 중 종목은
    같은 칸 아래 ↳ 한 줄로 붙는다.

    crypto_board가 있으면 ⚡칸 맨 위에 24h 상승률 순위표를 먼저 싣는다 —
    이탈·제외 조건과 무관한 '지금 뭐가 오르고 있나' 목록이다.

    community가 있으면 맨 아래 📣칸에 커뮤니티 언급 요약을 붙인다. 시그널이
    아니라 참고용 요약이라, 칸 순서에서도 맨 뒤다.

    title을 주면 머리('🚨 4h 시그널')를 그걸로 바꾼다 — 🔥만 보기 모드용.
    """
    now_kst = pd.Timestamp.now(tz=KST).strftime("%m-%d %H:%M")
    # 시그널이 하나도 없는데 커뮤니티 칸만 있는 메시지도 나간다(4시간마다).
    # 그때까지 '🚨 4h 시그널'을 달면 뭔가 잡힌 줄 알고 열어 보게 된다.
    has_signal = bool(events_crypto or events_etf or events_stocks
                      or ongoing_crypto or ongoing_etf or ongoing_stocks
                      or crypto_board)
    head = title or ("🚨 <b>4h 시그널</b>" if has_signal else "📣 <b>커뮤니티 반응</b>")
    lines = [f"{head} · {now_kst} KST"]

    markets = [("크립토", events_crypto, ongoing_crypto, "crypto"),
               ("ETF", events_etf, ongoing_etf, "etf"),
               ("주식", events_stocks, ongoing_stocks, "etf")]   # 주식 링크 규칙은 ETF와 동일

    def label_of(e):
        label = e.detail.get("label", e.signal)
        return DISPLAY_GROUP.get(label, label)

    present = {label_of(e) for _, new, hold, _ in markets for e in list(new) + list(hold)}
    if crypto_board and not present:
        # 순위표만 나가는 메시지(board_always) — 머리가 이미 '📈 24h 상승률 TOP'이라 ⚡칸 머리·순위표
        # 머리를 또 달면 같은 제목이 두 번 찍힌다(11-27). 순위만 바로 잇는다.
        lines.append("")
        lines.extend(_board_lines(crypto_board)[1:] if title and "상승률 TOP" in title
                     else _board_lines(crypto_board))
        crypto_board = ()
    if crypto_board:            # 순위표만 있고 이벤트가 없어도 칸은 만든다
        present.add(LEADER_LABEL)
    ordered = [k for k in SIGNAL_ORDER if k in present] + \
              sorted(k for k in present if k not in SIGNAL_ORDER)

    def hold_line(e, kind):
        d = e.detail
        name = etf_names.get(e.symbol, "") if kind != "crypto" else ""
        if e.signal == "leader_break":
            # 감시 창 안이면 선 위로 복귀해도 남는다 — 순위·선 위아래를 같이 보여준다
            ma = d.get("ma_period", 60)
            tags = [_rank_tag(d) or f"추적 {d.get('watch_days', 0)}일차",
                    f"{ma}선 위" if d.get("above_ma") else f"🔻{ma}선 아래"]
            ft = _fib_tag(d)
            if ft:
                tags.insert(0, ft)
            wm = _wave_mark(e)          # ↗️1h 대신 단기·장기선 마크(1h·4h)
            if wm:
                tags.insert(0, wm)
            tt = _turn_tag(d)
            if tt:
                tags.insert(0, tt)
            if _early(e):
                tags.insert(0, EARLY_TAG)
            if d.get("band"):
                tags.insert(0, BAND_TAG)
            if d.get("quiet"):
                tags.insert(0, QUIET_TAG)
            if d.get("wave3"):
                tags.insert(0, WAVE3_TAG)
            if d.get("warn"):
                tags.insert(0, WARN_TAG)
            if d.get("fire"):
                tags.insert(0, _fire_tag(d))
            day = _daily_gain(d)
            if day is not None:
                tags.append(f"24h {_pct(day)}")
            tv = _turnover_tag(d)
            if tv:
                tags.append(tv)
            # 1h 배열 — 신규(•) 줄엔 진작 있었는데 추적(↳) 줄에만 없었다.
            # 게이트가 통과시킨 두 배열(정배열·혼조)의 성적이 실측에서 크게
            # 갈려서(57.6% vs 67.2%), 어느 쪽인지 모르면 줄을 못 읽는다.
            # 🌱상승초기가 붙은 줄은 그 마크가 이미 역배열을 말한다.
            if d.get("align") and not _early(e):
                tags.append(_align_tag(d))
            return (f"↳ {_short_symbol(e.symbol, kind, name)}"
                    + (f"  {_fmt_price(d['last_price'])}" if d.get("last_price") else "")
                    + " · " + " · ".join(tags))
        if e.signal == "vwap_onset":
            # 조건에 얼마나 머물렀는지를 같이 적는다 — 방금 들어온 자리와
            # 하루째 눌러앉은 자리는 같은 줄이라도 뜻이 다르다.
            tags = list(_band_tags(d))
            if d.get("fire"):
                tags.insert(0, _fire_tag(d))
            if d.get("tracked"):
                # 10일 추적 — 언제 떴는지와 그 뒤 얼마인지. 조건이 풀려도 남는다
                tags.insert(0, f"🕒{_kst(e.bar_time)}")
                if d.get("since") is not None:
                    tags.append(f"이후 {_pct(d['since'])}")
            elif d.get("in_bars"):
                tags.append(_dwell_tag(d))
            day = _daily_gain(d)
            if day is not None:
                tags.append(f"24h {_pct(day)}")
            if d.get("ret_7d") is not None:
                tags.append(f"7d {_pct(d['ret_7d'])}")
            tv = _turnover_tag(d)
            if tv:
                tags.append(tv)
            return (f"↳ {_short_symbol(e.symbol, kind, name)}"
                    + (f"  {_fmt_price(d['last_price'])}" if d.get("last_price") else "")
                    + " · " + " · ".join(tags))
        if e.signal == "spike_bar":
            # 추적 줄의 존재 이유는 '터진 뒤에 값을 지키는가'다 — 급등봉
            # 종가 대비 지금이 어디인지가 없으면 신규 줄을 하루 더 반복하는
            # 것에 지나지 않는다.
            tags = [f"🕒{_kst(e.bar_time)}", f"몸통 {_pct(d['body'])}",
                    f"거래량 {d['vol_mult']:.0f}배"]
            if d.get("since") is not None:
                tags.append(f"이후 {_pct(d['since'])}")
            tv = _turnover_tag(d)
            if tv:
                tags.append(tv)
            return (f"↳ {_short_symbol(e.symbol, kind, name)}"
                    + (f"  {_fmt_price(d['last_price'])}" if d.get("last_price") else "")
                    + " · " + " · ".join(tags))
        tags = [f"{_age_days(e.bar_time)}d"]
        if e.signal == "wave_setup" and d.get("fire"):
            tags.insert(0, _fire_tag(d))
        if d.get("tracked") and d.get("since") is not None:
            tags.append(f"이후 {_pct(d['since'])}")     # 10일 추적 — 발생가 대비 지금
        wm = _wave_mark(e)
        if wm:
            tags.append(wm)
        if d.get("quiet"):
            tags.append(QUIET_TAG)      # ⚡·파동 공통 — 조용한 종목 표시
        if d.get("band"):
            tags.append(BAND_TAG)       # ⚡·파동 공통 — 4h 240·480선 사이
        tags += _resist_tags(d)         # ⚡·파동 공통 — 1h·15m 단기선 터치·돌파
        if e.signal == "wave_setup":
            # 파동만 구간 세트를 싣는다 — refresh_detail이 매 스캔 갱신하므로
            # 세 값 모두 지금 값이다. 다른 시그널의 ret_4h는 트리거 봉에
            # 얼어붙은 값이라 추적 줄에 실으면 묵은 숫자가 나간다.
            rt = _returns_compact(d)
            if rt:
                tags.append(rt)
            tv = _turnover_tag(d)
            if tv:
                tags.append(tv)
            if wm is not None:
                pass                # 앞의 마크가 이미 말한다 — 두 번 안 적는다
            elif d.get("touched"):
                # ⓐ는 세 자리를 다 잡으므로 소제목만으론 구분이 안 된다.
                # 돌파는 선이 하나뿐이라 '돌파'만 적으면 짧고 명확하다.
                tags.append("돌파" if d.get("kind") == "돌파" else d["touched"])
            elif d.get("stage") == WAVE_RETRACE:
                # ⓒ는 되돌림이 깊어지는 게 유일한 라이브 정보다 —
                # refresh_detail이 매 스캔 다시 잰 값이 여기 실린다.
                ft = _fib_tag(d)
                if ft:
                    tags.append(ft)
        else:
            day = _daily_gain(d)
            if day is not None:
                tags.append(f"24h {_pct(day)}")   # 정렬 기준을 줄에도 드러낸다
        if e.signal == "mss" or d.get("label") == "MSS":
            # MSS는 신규 줄과 같은 형식으로 — 깨진 저점 레벨 포함
            tags.append(f"⚠️MSS 저점 {_fmt_price(d['broken_low'])} 이탈"
                        if d.get("broken_low") else "⚠️MSS")
        else:
            if d.get("stage") in PULLBACK_STAGES:
                tags.append("🎯타점" if d["stage"] == "타점" else "대기")
            # 파동은 배열 태그를 뺀다 — 판정이 수퍼트렌드라 이평선 배열은
            # 조건에 안 들어가고, 한글 두 글자가 줄 폭에서 제일 비싸다
            if d.get("align") and e.signal != "wave_setup":
                tags.append(_align_tag(d))
        price = d.get("last_price")
        return (f"↳ {_short_symbol(e.symbol, kind, name)}"
                + (f"  {_fmt_price(price)}" if price else "")
                + " · " + " · ".join(tags))

    for label in ordered:
        lines.append("")
        lines.append(DIVIDER)
        lines.append(f"{SIGNAL_EMOJI.get(label, '▪')} <b>{label}</b>")
        for mtitle, new, hold, kind in markets:
            new_sel = sorted((e for e in new if label_of(e) == label),
                             key=_new_order)
            hold_sel = sorted((e for e in hold if label_of(e) == label),
                              key=_hold_order)
            board = crypto_board if (label == LEADER_LABEL and kind == "crypto") else ()
            if not new_sel and not hold_sel and not board:
                continue
            if board:
                lines.append("")
                lines.extend(_board_lines(board))
            if not new_sel and not hold_sel:
                continue
            lines.append("")
            lines.append(f"{MARKET_EMOJI.get(mtitle, '▪')} <b>{mtitle}</b>")
            variant = None      # 파동 추적 블록의 변형 소제목 추적용

            def new_line(e):
                name = etf_names.get(e.symbol, "") if kind != "crypto" else ""
                market = "KR" if (kind != "crypto" and e.symbol[:1].isdigit()) else "US"
                return _event_line(e, chart_url(e.symbol, kind, market), name, kind)

            # ⚡ — 🔥·3파 눌림목·단기선 터치·돌파 줄은 **추적(↳) 줄까지 칸 맨
            # 위로** 올린다. 신규 뒤에 추적을 붙이는 순서 그대로면 추적 줄이
            # 신규 스무 줄 아래에 묻힌다. 층(🔥 → 3파 → 1h 단기선 → 4h 단기선)마다
            # • → ↳ 순이고 나머지는 그 아래 • → ↳. 다른 칸은 층이 없어 예전
            # 순서 그대로다.
            lifted = set()
            for tier in range(LEADER_TIERS):
                for sel, render in ((new_sel, new_line),
                                    (hold_sel, lambda e: hold_line(e, kind))):
                    for e in sel:
                        if (e.signal == "leader_break"
                                and _leader_fast_first(e) == tier):
                            lines.append(render(e))
                            lifted.add(id(e))
            for e in new_sel:
                if id(e) not in lifted:
                    lines.append(new_line(e))
            # 추적 리스트 — 종목마다 한 줄, 현재가 포함. 자르지 않고 전부 보여준다
            # (길어지면 split_chunks가 여러 메시지로 나눠 보낸다).
            # 파동은 변형이 바뀌는 자리에 소제목을 넣는다 — 이미 변형별로
            # 묶여 있으므로 줄마다 변형 이름을 반복할 이유가 없고, 서른 줄
            # 내내 같은 말이 붙으면 정작 다른 값이 눈에 안 들어온다.
            for e in hold_sel:
                if id(e) in lifted:
                    continue
                stage = e.detail.get("stage") if e.signal == "wave_setup" else None
                if stage is not None and stage != variant:
                    lines.append(WAVE_HEADERS.get(stage, f"  {stage}"))
                    variant = stage
                lines.append(hold_line(e, kind))

    lines.extend(_community_lines(community or {}))
    return "\n".join(lines)


def _esc(text) -> str:
    """텔레그램 HTML 이스케이프 — `&`·`<`·`>`만. 따옴표는 건드리지 않는다."""
    return html.escape(str(text), quote=False)


def _community_lines(c: dict) -> list[str]:
    """📣 커뮤니티 언급 칸 — **커뮤니티마다 한 덩어리**로 싣는다.

    시그널 칸이 아니라 참고용 요약이다. 덩어리 하나는 머리줄 + 티커 한 줄 +
    인용 몇 줄이고, 티커 줄은 스캐너가 이미 문자열로 만들어 준다 — 소스마다
    숫자의 뜻이 달라서(24h 증가폭 / 글 수 / 강세·약세) 한 모양으로 억지로
    맞추면 오히려 헷갈린다.

    💬 인용문이 붙는 이유: 숫자만 보면 **왜 그 종목이 불리는지**를 알 수 없다.
    사람 글은 그대로 실으므로 반드시 이스케이프한다(`<`가 들어오면 텔레그램이
    파싱을 실패해 메시지 자체가 안 간다). 단 `quote=False`다 — 기본값으로
    escape 하면 따옴표까지 `&#x27;`로 바뀌어 화면에 그대로 찍힌다.

    ❓ 줄은 국내 갤러리를 통틀어 하나다 — 사전이 전역이라 갤러리마다 쪼개면
    자리만 먹고 후보는 흩어진다(data_community 모듈 설명 참고).
    """
    blocks = c.get("sources") or ()
    if not blocks:
        return []
    out = ["", DIVIDER, "📣 <b>커뮤니티 언급</b>"]
    for b in blocks:
        head = f"{b.get('emoji', '•')} <b>{_esc(b.get('label', ''))}</b>"
        if b.get("note"):
            head += f" · {_esc(b['note'])}"
        out.append(head)
        if b.get("rows"):
            out.append("  " + " · ".join(_esc(r) for r in b["rows"]))
        for q in b.get("quotes") or ():
            out.append("  💬 " + _esc(q))
    if c.get("unmatched"):
        # 사전에 넣을 후보 — 여기 자주 뜨는 말이 곧 못 잡고 있는 종목이다
        out.append("❓ <b>미매칭</b> · " + " · ".join(
            f"{_esc(w)} {n}" for w, n in c["unmatched"]))
    return out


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
    import html
    import re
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

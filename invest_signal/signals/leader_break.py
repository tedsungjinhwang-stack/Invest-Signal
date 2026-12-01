"""크립토 모멘텀 눌림목/이탈 시그널 — 크립토 선물 전용.

24시간 상승률 **상위 top_n종**(+ 밀려난 뒤 watch_days 동안 이월)을 감시하고,
1h 배열로 거른다(blocked()). 감시 종목은 전부 ↳ 추적 줄로 보이고, • 신규는
**마감된 봉에서 새로 생긴 사건**으로 낸다(entry_mode "wave", 09-28~):
3파 진입 · 1h 단기선 터치·돌파 · 4h 단기선 터치·돌파(entry_triggers()).

아래는 예전 방식(entry_mode "15m")의 설명이다 — detect()가 그대로 남아 있다:
15분봉 종가가 ma(기본 20)선을 **하향 이탈하는 첫 봉**에서 알린다.
하루 사이 가장 많이 오른 주도주가 단기 추세선을 깨는 자리를 잡는다.

다른 시그널과 두 가지가 다르다:
  · 4h봉이 아니라 **15m봉**으로 판정한다 (20봉 = 5시간).
  · 종목 선정이 횡단면 순위라 스캐너가 대상 top_n종을 먼저 고른 뒤
    이 모듈의 detect를 종목별로 부른다.

'첫 봉'만 알리므로 선 아래에 머무는 동안 반복 알림은 없다. 선 위로
복귀했다가 다시 깨면 새 이탈로 다시 알린다.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..indicators import (alignment, anchored_vwap_bands, atr, pct_over, sma, stacked_any,
                          supertrend_full)
from . import SignalEvent

NAME = "leader_break"
LABEL = "크립토 모멘텀 눌림목/이탈"
CRYPTO_ONLY = True      # ETF·주식 스캔에서는 돌리지 않는다
INTERVAL = "15m"
KLINE_LIMIT = 200       # ma + grace + 여유 (ma를 키워도 넉넉하도록)
ALIGN_INTERVAL = "1h"   # blocked() 구조 판정용 — 종목마다 따로 받는다
ALIGN_LIMIT = 1000      # MA960 성립(🧲1h240선터치의 240>480>960, 10-20) + 여유 — 예전 600(MA480)
TREND_INTERVAL = "4h"   # quiet()·turn_up() 판정용 — 스캔이 받아둔 프레임을 쓴다
TREND_LIMIT = 600
# 3️⃣3파 눌림목 — 4h MA960을 봐야 해서 따로 받는다(스캔 4h는 750봉이라 모자란다).
# 1000은 현물 미러의 요청당 상한이다(선물은 1500). MA960이 마지막 41봉에 선다.
WAVE3_LIMIT = 1000


@dataclass(frozen=True)
class Params:
    top_n: int = 10             # 24h 상승률 상위 몇 종을 볼지
    board_top: int = 10         # 알림 맨 위에 조건 없이 적어줄 상위 종목 수
    ma: int = 20                # 15m봉 SMA 기간 (20봉 = 5시간)
    grace_bars: int = 4         # 소급 판정 봉 수 — 15m×4 = 1시간(스캔 주기)
    min_turnover_usd: float = 1_000_000   # 24h 거래대금 하한(유동성)
    watch_min_turnover_usd: float | None = None   # 12-01 — 이월 감시 종목 하한(None이면 min_turnover_usd)
    watch_days: int = 5         # 상위권에서 밀려난 뒤에도 계속 볼 기간
    max_watch: int = 60         # 한 스캔에서 15m 캔들을 받을 최대 종목 수
    track_break_only: bool = True   # 추적도 '20선 아래'인 동안만 (복귀하면 제외)
    exhausted_filter: bool = True        # 아래 blocked() 조건에 걸리면 대상에서 제외
    require_aligned: bool = True         # 1h 배열을 보는지 (끄면 배열 무관 전부 통과)
    allow_bearish: bool = False          # 켜면 역배열도 통과
    allow_mixed: bool = False            # 켜면 혼조도 통과 (②는 안 건다)
    allow_short_history: bool = False    # 이력이 짧아 배열 판정 불가면 통과시킬지
    # ↗️(1h·15m 단기선 터치·돌파)가 붙은 줄만 남긴다. 20선 이탈만으로는
    # '눌렸다'까지고, 반등이 실제로 선을 다시 건드리는지가 타점에 가깝다.
    # 신규·추적 양쪽에 걸리고, 걸러진 신규는 **상태에 기록하지 않는다** —
    # 같은 봉이 다음 스캔에서 ↗️를 얻으면 그때 나가야 하기 때문이다.
    require_resist: bool = False
    # 🪜회복구간 — 4h 120선 < 480선(아직 하락 구조)인데 캔들이 **그 사이**에
    # 있는 상태. 바닥에서 올라와 120선은 되찾았고 480선이 남은 자리다.
    # **거르지 않고 표시만 한다**(quiet과 같은 성격).
    band_enabled: bool = True
    band_mas: tuple = (120, 480)     # 4h 프레임 기준 (20일 · 80일)
    exhausted_mas: tuple = (120, 240, 480)   # 1h봉 정배열 판정선
    # ② 4h 장기 수퍼트렌드가 상승이어야 한다 — 선은 turn_slow_* 를 같이 쓴다
    # '조용한' 종목 표시 기준 — 거르지 않고 태그만 붙인다(quiet() 참고)
    quiet_enabled: bool = True               # 🍃조용 표시 (10-11 config에서 끔)
    quiet_turnover_usd: float = 6_000_000    # 24h 거래대금이 이 아래이고
    quiet_atr_pct: float = 0.073             # 4h ATR÷종가가 이 아래면 조용
    quiet_atr_period: int = 14
    # 📐 되돌림 표시 — 1h 파동의 저점·고점 대비 지금 어디까지 밀렸는지.
    # 프레임은 구조 판정과 같은 것을 쓴다(ALIGN_INTERVAL/ALIGN_LIMIT).
    fib_enabled: bool = True
    fib_fast_period: int = 22       # 단기 수퍼트렌드 — 파동의 시작·끝
    fib_fast_mult: float = 3.0
    fib_slow_period: int = 30       # 장기 수퍼트렌드 — 저점 구간의 시작
    fib_slow_mult: float = 6.0
    fib_min: float = 0.5            # 이 아래면 표시하지 않는다
    # 🔼 단기전환 — 4h 장기가 상승인 채로 단기가 하락→상승으로 뒤집힌 자리.
    # 눌림이 끝나고 다시 붙는 지점이다(되돌림이 '얼마나'라면 이건 '언제').
    turn_enabled: bool = True
    turn_fast_period: int = 22
    turn_fast_mult: float = 3.0
    turn_slow_period: int = 30
    turn_slow_mult: float = 6.0
    turn_bars: int = 3              # 전환·터치 후 이 봉 수까지 표시 (3 × 4h = 12시간)
    turn_touch: bool = True         # 단기선 터치도 같이 표시할지
    # ↗️ 1h 저항 테스트 — 위 🔼와 정반대 국면. 1h 단기선이 **위에** 있고
    # 캔들이 아래에서 올라와 그 선을 건드리거나 뚫는 자리다(resist_test()).
    # 프레임은 구조 판정과 같은 것을 쓴다(ALIGN_INTERVAL/ALIGN_LIMIT).
    turn1h_enabled: bool = True
    turn1h_bars: int = 24           # 터치·돌파 후 이 봉 수까지 표시 (24시간)
    turn1h_require_bearish: bool = False  # 1h 장기도 하락이어야 하는지
    # ↗️ 15m 저항 테스트 — 같은 판정을 한 단계 더 잘게. 15m 프레임은 이탈
    # 본판정용으로 이미 받아 두므로 추가 요청이 없다.
    turn15m_enabled: bool = True
    turn15m_bars: int = 8           # 터치·돌파 후 이 봉 수까지 표시 (2시간)
    turn15m_require_bearish: bool = False
    # 🧱🔁🔓💥 단기·장기선 터치·돌파 — ⚡ 줄의 마크(wave_mark()).
    # 선은 파동과 같은 두 수퍼트렌드(turn_fast_* 22×3 · turn_slow_* 30×6)를
    # **1h와 4h 두 프레임에 각각** 건다. 줄에는 `1h🔁단기선터치 · 4h💥장기선돌파`
    # 처럼 프레임을 앞에 붙여 둘 다 싣는다. 창은 둘 다 24시간이다.
    wave_mark_enabled: bool = True
    wave_mark_30m_bars: int = 48    # 30m 창 (48 × 30m = 24시간, 10-10~). 0이면 안 본다
    wave_mark_1h_bars: int = 24     # 1h 창 (24 × 1h = 24시간)
    wave_mark_4h_bars: int = 6      # 4h 창 (6 × 4h = 24시간)
    # 3️⃣ 3파 눌림목 — 4h 종가가 MA480 위(큰 추세는 위) · 1h 종가가 MA20 아래
    # (짧게 눌렸다). ⚡ 칸 맨 위에 모은다(third_wave()).
    wave3_enabled: bool = True
    wave3_ma_4h: int = 480      # 10-04: 960 → 480 (≈80일선)
    wave3_ma_1h: int = 20
    # • 신규 알림을 무엇으로 낼지. "wave"(기본, 09-28~): 마감된 봉에서 새로 생긴
    # ① 3파 진입 ② 1h 단기선 터치·돌파 ③ 4h 단기선 터치·돌파(entry_triggers()).
    # "15m": 예전 동작 — 15m 종가가 ma선을 하향 이탈한 첫 봉(detect()).
    entry_mode: str = "wave"
    entry_1h_bars: int = 2          # 마감된 1h봉 중 최근 몇 개까지 볼지 (스캔 한 번 놓쳐도 잡게)
    entry_4h_bars: int = 1          # 마감된 4h봉 중 최근 몇 개 (4h봉 하나를 매시 스캔 넷이 본다)
    # 🎯 눌림목돌파타점(10-11~, 10-12 이름 바꿈) — 15m MA240 > MA480 > MA960 또는 MA480 > MA960
    # 정배열에서 15m 장기 수퍼트렌드(30×6)가 하락→상승으로 전환한 마감 15m봉.
    # 🎯 눌림목타점(10-12~) — 15m MA120 > MA240 > MA480 정배열 · 캔들이 MA240 위(저가 > 선)에서
    # 상승 중인 15m 장기 수트를 내려와 터치(종가는 선 위, 직전 봉은 안 닿음)한 마감 15m봉.
    # 둘 다 최근 entry_15m_bars봉(4 = 1시간 = 스캔 간격) 안.
    entry_w3: bool = True           # 🆕3파진입 •
    entry_1h_fast: bool = True      # 🆕1h단기선터치/돌파 •
    entry_fast_touch_up: bool = False   # 11-29 — 터치는 단기 수트가 상승(지지선)일 때만
    entry_fast_touch_down: bool = False # 12-01 — 터치는 단기 수트가 하락(선이 위 저항선)일 때만
    entry_1h_slow_break: bool = True    # 11-29 — False면 💔1h장기선이탈은 안 내고 🧱터치만
    entry_4h_fast: bool = True      # 🆕4h단기선터치/돌파 •
    entry_pullback: bool = True             # 🎯눌림목타점(터치)
    entry_touch_align: tuple = (120, 240, 480)
    entry_touch_above: int = 240
    entry_pullback_break: bool = True       # 🎯눌림목돌파타점(전환)
    # 정배열 묶음 — 하나 또는 여럿(OR). 10-11: 240>480>960 또는 480>960
    entry_pullback_align: tuple = ((240, 480, 960), (480, 960))
    entry_pullback_st: tuple = (30, 6.0)
    entry_15m_bars: int = 4
    # 🧱1h장기선터치 · 💔1h장기선이탈(10-13~) — 1h 장기 수퍼트렌드(30×6)가 **상승**인데 캔들이 내려와
    # 선을 터치(종가는 선 위)하거나 뚫은(종가가 선 아래 → 수트 하락 전환) 마감 1h봉. 직전 봉은 선에
    # 안 닿았어야 한다(내려오는 첫 봉). 최근 entry_1h_bars봉 안.
    entry_1h_slow: bool = True
    # 🧲1h240선터치(10-20~) — 1h MA240 > MA480 > MA960 정배열인데, 직전 1h봉은 저가가 MA240 위였고
    # 이번 마감 1h봉 저가가 MA240까지 내려옴(터치 또는 하회). 최근 entry_1h_bars봉 안.
    entry_1h_ma240: bool = True
    entry_1h_ma_align: tuple = (240, 480, 960)
    # 🎯눌림목타점2(10-13~) — 15m 캔들이 **월 앵커드 VWAP 상단선(+1σ)** 위에 있다가 내려와 닿거나
    # 아래로 하회한 마감 15m봉(직전 봉은 저가가 선 위). 밴드는 4h로 재서 15m에 얹는다(상승초입과 같은 선).
    entry_vwap_upper: bool = True
    entry_vwap_lower: bool = True           # 🎯월VWAP하단터치(10-18~) — 같은 판정을 월 VWAP 하단선(−1σ)으로
    # 🎯눌림목타점4(10-26~) — 1h봉: 최근 entry_vwap_retest_days(7)일 안에 월 VWAP 상단선 위로 **종가 돌파**한
    # 적이 있고, 내려오면서 직전 봉 저가는 VWAP 위 → 이번 봉 저가가 VWAP까지(터치·하회).
    # 월 VWAP·상단선은 1h 프레임(1,000봉 ≈ 41일)에서 바로 잰다.
    entry_vwap_retest: bool = True
    entry_vwap_retest_days: float = 7
    # 🎯눌림목타점3(10-14~) — 15m 장기 수퍼트렌드(entry_pullback_st, 30×6)가 상승인데 캔들이 내려와 선을
    # 터치하거나(종가는 선 위) 뚫은(종가가 선 아래, 10-17~) 마감 15m봉(직전 봉은 선에 안 닿음).
    # 최근 entry_15m_bars봉 안.
    entry_15m_slow_touch: bool = True
    # 그 터치 봉이 **이전에 생긴 2h 상승 FVG** 구간이면 📦2hFVG 표시를 같이 단다(10-18~ 표시만, 10-14~17엔 조건). FVG = 마감된 2h봉 셋에서 첫 봉
    # 고가 < 셋째 봉 저가인 빈 구간 [첫 봉 고가, 셋째 봉 저가]. 생긴 뒤 가격이 구간 위로 떠났다가(2h봉
    # 저가 > 위 끝) 되돌아와 터치 봉의 고가~저가가 구간에 걸쳐야 한다. 그 사이 2h 종가가 아래 끝 밑으로
    # 마감했으면 무효. False면 FVG 없이 터치만.
    entry_15m_slow_fvg: bool = True
    fvg_tf: str = "2h"
    entry_vwap_anchor: str = "M"
    entry_vwap_mult: float = 1.0
    entry_1h_slow_st: tuple = (30, 6.0)
    rearm_hours: int = 24           # 같은 종목은 이 시간 안에 • 로 다시 안 알린다
    # rearm_hours 안이라도 또 내는 사건(10-13: 1h 장기선 터치·이탈 — 내려오는 첫 봉이라 반복이 적다)
    rearm_exempt: tuple = ("🧱1h장기선터치", "💔1h장기선이탈", "🎯눌림목타점2", "🎯눌림목타점3",
                           "🎯눌림목타점4", "📦2hFVG", "🧲1h240선터치", "🎯월VWAP하단터치")
    # 🔥 재떡상 조짐 — 장기 강세 코인(4h MA480 +40% 위)이 단기 과열이 식고(4h MA120
    # 대비 +20% 이하) 3일 저점 근처(+10% 이내)까지 눌린 자리(fire_mark()).
    fire_enabled: bool = True
    fire_low_bars: int = 18             # 3일 = 4h × 18
    fire_from_low_max: float = 0.10
    fire_ma_long: int = 480
    fire_ma_long_min: float = 0.40
    fire_ma_mid: int = 120
    fire_ma_mid_max: float = 0.20
    fire_trigger: bool = True           # 🔥 조건이 마감된 4h봉에서 새로 서면 • 로 알린다
    # ⚠️ 급락 주의 — 지금 24h 상승률 상위권이거나 4h 장기선(💥돌파·🧱터치)에 와 있는 줄
    warn_enabled: bool = True


def leaders(ticker: dict[str, dict], symbols: set[str],
            params: Params = Params()) -> list[tuple[str, dict]]:
    """24h 상승률 상위 top_n종 — (심볼, 통계) 목록을 상승률 내림차순으로.

    symbols(스캔 유니버스)에 있고 거래대금 하한을 넘는 종목만 후보다.
    하한이 없으면 상위권이 거래가 거의 없는 잡코인으로 채워진다.
    """
    cand = [(s, t) for s, t in ticker.items()
            if s in symbols and t["quote_volume"] >= params.min_turnover_usd]
    cand.sort(key=lambda kv: kv[1]["change_pct"], reverse=True)
    return cand[:max(0, params.top_n)]


def watch_list(top: list[tuple[str, dict]], recent: dict, symbols: set[str],
               params: Params = Params(),
               ticker: dict[str, dict] | None = None) -> list[tuple[str, dict | None]]:
    """이번 스캔에서 15m을 확인할 종목 — 현재 상위권 + 최근 상위권 잔류분.

    상위권은 하루에도 여러 번 바뀌므로, 한 번 뽑힌 종목이 순위에서 밀렸다고
    바로 눈을 떼면 정작 꺾이는 순간을 놓친다. recent(마지막 등재 시각)에
    남아 있는 종목을 최근 등재 순으로 이어 붙이되, 매 스캔 캔들을 받아야
    하므로 max_watch로 총량을 묶는다. 반환값의 두 번째 항목은 마지막 등재
    시각(현재 상위권이면 None)이라 호출 측이 '추적 N일차'를 붙일 수 있다.

    **이월분에도 거래대금 하한을 적용한다.** 상위권에 들 때는 하한을
    넘었어도 그 뒤 거래가 말라붙는 종목이 많은데, 그대로 두면 max_watch
    슬롯을 차지해 더 최근 상위권 종목을 밀어낸다. ticker를 안 주면
    (테스트 등) 하한 검사를 건너뛴다.
    """
    out: list[tuple[str, dict | None]] = [(s, None) for s, _ in top]
    in_top = {s for s, _ in top}
    room = max(0, params.max_watch - len(out))

    def liquid(sym: str) -> bool:
        if ticker is None:
            return True
        floor = (params.min_turnover_usd if params.watch_min_turnover_usd is None
                 else params.watch_min_turnover_usd)
        return (ticker.get(sym) or {}).get("quote_volume", 0) >= floor

    carried = sorted((s for s in recent
                      if s not in in_top and s in symbols and liquid(s)),
                     key=lambda s: recent[s], reverse=True)
    out.extend((s, recent[s]) for s in carried[:room])
    return out


def blocked(df1h: pd.DataFrame, params: Params = Params(),
            df4h: pd.DataFrame | None = None) -> bool:
    """대상에서 뺄 자리인지 — True면 제외. **1h 프레임으로 본다.**

    ① **통과시킬 배열을 고른다**(require_aligned). 기본은 정배열만이었고,
       allow_mixed·allow_bearish로 혼조·역배열을 각각 열 수 있다.
       require_aligned를 끄면 배열 판정 자체를 안 본다.

       **원래 전제는 실측에서 뒤집혔다.** "24h 상승률 상위인데 1h가
       역배열·혼조면 하락 추세 안의 반등이라 눌림으로 볼 자리가 아니다"라고
       적어 놨었는데, 31일 리플레이(현물 미러 370종, 15m 20선 이탈 10,651건,
       이탈 봉 종가 진입·전진 7일)에서 정배열이 세 버킷 중 **꼴찌**였다:

           배열     경로승률   MFE     MAE     대박    쪽박
           정배열    57.6%   12.4%   −8.9%   35%    22%
           혼조      67.2%   14.1%   −7.7%   38%    16%
           역배열    65.8%   16.1%   −6.8%   43%    18%

       정배열은 이미 오를 만큼 오른 자리라 20선 이탈이 '눌림'이 아니라
       '첫 균열'인 경우가 많다(쪽박률이 셋 중 제일 높다). 혼조·역배열은
       깊은 데서 올라오는 중이라 더 빠질 여지가 적고 반등폭이 크다.

       그래서 **allow_mixed를 켰다** — 정배열 + 혼조. 알림은 하루 328 →
       566건(퍼프 환산)으로 늘고 경로 승률은 57.8 → 61.8%, 쪽박률은
       20 → 18%가 된다. allow_bearish까지 켜면 712건/일·62.7%인데,
       ⚡가 이미 전체 알림의 88%라 거기까지는 안 갔다.

       **단, 이득은 "감시 이월분"에서만 나온다.** 지금 이 순간 24h 상승률
       TOP10인 종목만 따로 보면 세 배열이 평평했다(51.8/51.0/49.7%).
       열흘 전 상위였다가 밀린 종목의 되돌림이 깊어서 생기는 차이다.
       국면 의존도 크다 — 전반 12일 vs 후반 12일로 쪼개면 혼조 승률이
       59.8% → 72.5%로 흔들린다(방향은 양쪽 다 같다).
    ② **정배열일 때만 4h 장기 수퍼트렌드가 하락이면 제외**
       (exhausted_filter). 캔들이 4h 장기선 **위**에 있어야 통과다. 큰
       추세가 아직 안 꺾였다는 확인이고, 꺾였으면 오를 만큼 오른 뒤
       돌아선 것이라 새로 잡을 눌림이 아니다. 실측에서도 정배열·수트↓가
       쪽박률 33%로 전 버킷 최악이라 이건 제대로 자르고 있다.

       **정배열에만 건다.** 역배열은 장기선 아래인 게 정상이라 걸면 통째로
       다시 잘리고, 혼조는 걸면 오히려 나빠진다 — 혼조·수트↓(70.9%)가
       혼조·수트↑(64.5%)보다 좋아서, 혼조에 ②를 걸면 정배열+혼조 승률이
       61.8% → 59.8%로 떨어진다.

       고정 이동평균 대신 수퍼트렌드를 쓴다. 트레일링 스톱이라 얕은 눌림엔
       안 꺾이고 추세가 실제로 돌아설 때 꺾인다 — '오를 만큼 오른 뒤'를
       묻는 조건에 이쪽이 맞다. 선은 turn_slow_period × turn_slow_mult
       (기본 30×6)이며, turn_enabled를 꺼도 이 게이트는 계속 쓴다.

    MA480을 못 구할 만큼 이력이 짧으면 alignment가 None을 주므로 ①에서
    걸린다. 1h 프레임이라 480봉 = **20일**이다 — 4h로 보던 때의 80일보다
    문턱이 훨씬 낮아 신규 상장이 덜 잘린다. 그래도 통과시키려면
    allow_short_history를 켠다.

    df4h가 없거나 봉이 모자라면 ②를 건너뛴다 — ①과 같이 **판단 불가는
    제외하지 않는다**.
    """
    aligned = alignment(df1h, tuple(params.exhausted_mas))
    passable = {"정배열"}
    if params.allow_mixed:
        passable.add("혼조")
    if params.allow_bearish:
        passable.add("역배열")
    if params.require_aligned and aligned not in passable:
        if aligned is None and params.allow_short_history:
            return False        # 판단 불가는 통과 (설정으로 켰을 때만)
        return True
    if not params.exhausted_filter or aligned != "정배열":
        return False
    if df4h is None or len(df4h) < params.turn_slow_period + 2:
        return False
    d = supertrend_full(df4h, params.turn_slow_period,
                        params.turn_slow_mult)["dir"].iloc[-1]
    return bool(not pd.isna(d) and d <= 0)


def recovery_band(df4h: pd.DataFrame | None,
                  params: Params = Params()) -> bool | None:
    """🪜회복구간인지 — 4h 120선 < 480선인데 종가가 그 사이.

    **거르지 않고 표시만 한다.** 120선(20일)이 480선(80일) 아래면 큰 눈금은
    아직 하락 구조인데, 그 안에서 종가가 120선 위로 올라와 480선을 향하는
    자리다 — 바닥에서 올라와 마지막 저항대를 오르는 중이라는 뜻이다.

    **1h 배열과 같이 읽어야 한다.** 31일 리플레이(top_n 10 · 게이트 ·
    ↗️1h 요구, 2,821건)에서 같은 🪜인데 1h 배열로 정반대로 갈렸다:

        🪜 · 1h 혼조   425건  경로승률 69.9%  MFE 11.9%  대박 33%  쪽박  7%
        🪜 · 1h 정배열 312건  경로승률 56.2%  MFE 10.8%  대박 31%  쪽박 18%
        (전체)       2,821건  경로승률 64.1%  MFE 13.5%  대박 36%  쪽박 20%

    혼조 쪽은 여러 눈금이 함께 전환을 시도하는 자리이고, 정배열 쪽은 1h만
    반짝 올라 이미 소진된 자리로 읽힌다. 그래서 마크 하나로 거르지 않고
    배열 태그와 나란히 두어 사용자가 같이 읽게 한다.

    짧은 선은 240에서 120으로 넓혔다 — 240~480은 거의 전부 120~480 안에
    들어가고(240에만 걸리는 건 2,821건 중 9건), 붙는 비중이 16% → 26%가
    되는 대신 갈림이 19.4%p → 13.7%p로 조금 무뎌진다. 방향은 그대로다.

    선을 못 구할 만큼 이력이 짧으면 None — 붙이지도, 아니라고도 하지 않는다.
    """
    if not params.band_enabled or df4h is None:
        return None
    short, long_ = sorted(params.band_mas)
    if len(df4h) < long_:
        return None
    close = df4h["Close"]
    a, b = sma(close, short).iloc[-1], sma(close, long_).iloc[-1]
    if pd.isna(a) or pd.isna(b):
        return None
    price = float(close.iloc[-1])
    return bool(a < b and a <= price <= b)


def quiet(stat: dict | None, df4h: pd.DataFrame | None,
          params: Params = Params()) -> bool | None:
    """'조용한' 자리인지 — 거래대금이 작고 4h 변동성이 낮은 종목.

    **거르는 조건이 아니라 표시용이다.** 최근 10일 퍼프 알림 1785건 실측
    (`scripts/debug_probe.py`의 PROBE_MODE=leaders)에서 이 시그널의 대박
    (7일 내 고점 +20% 이상)과 쪽박(저점 −15% 이하)은 **같은 축**에 있었다 —
    이미 크게 오르고 변동성이 터진 종목이 양쪽을 다 만들어서, 대박을 남기는
    조건이 곧 쪽박을 남기는 조건이었다. 확장도·변동성·거래대금·직전 상승폭
    어느 것으로 잘라도 최상위 구간은 대박률 36~44%에 쪽박률 49~67%였다.

    유일하게 비대칭이었던 게 거래대금 하위 구간이다. 24h 거래대금 $6.2M
    미만에서 대박률은 28%→25%로 거의 안 깎이는데 쪽박률이 37%→10%로
    떨어졌고, 3일 뒤 중앙 수익률이 플러스(+0.7%)인 유일한 구간이었다
    (경로 승률 68% — 전체 평균은 53%). 변동성 조건을 같이 걸면 쪽박률이
    8%까지 내려간다. 그래서 두 조건을 AND로 본다.

    판단에 필요한 값이 없으면 None — 조용하다고도, 아니라고도 하지 않는다.
    """
    if not params.quiet_enabled:
        return None
    turnover = (stat or {}).get("quote_volume")
    if turnover is None or df4h is None or len(df4h) <= params.quiet_atr_period:
        return None
    a = atr(df4h, params.quiet_atr_period).iloc[-1]
    close = float(df4h["Close"].iloc[-1])
    if pd.isna(a) or close <= 0:
        return None
    return bool(float(turnover) < params.quiet_turnover_usd
                and float(a) / close < params.quiet_atr_pct)


def last_wave(df: pd.DataFrame, params: Params = Params()):
    """마지막으로 **닫힌** 파동의 (저점, 고점). 없으면 None. **1h 프레임.**

    파동 한 사이클:
        장기 하락 전환 ─┐  이 구간 최저 저가 = 저점
        단기 상향 돌파 ─┘
                        │  이 구간 최고 고가 = 고점
        단기 하향 돌파 ──  파동 확정 (= 눌림 시작)

    저점은 **장기가 다시 깨질 때까지 고정**이다. 그동안 단기가 여러 번
    오르내리면 같은 저점에 고점만 다른 파동이 이어진다 — 되돌림을 매번
    원래 파동 바닥 기준으로 재려는 것이다.

    저점 구간을 장기 기준으로 잡는 이유: 장기는 단기보다 늦게 깨지므로
    그 창이 하락의 깊은 부분만 덮고, 하락 중의 잔 반등에 흔들리지 않는다.
    단기 기준으로 자르면 마지막 짧은 다리만 봐서 진짜 바닥을 놓친다.

    **30m에서 1h으로 옮겼다.** 30m 파동은 폭이 2~8%밖에 안 돼서 분모가
    작았고, 조금만 밀려도 되돌림이 1.0을 훌쩍 넘었다(📐2.28·📐9.28 같은
    값이 실제로 나왔다). 같은 종목을 1h으로 재면 폭이 8~79%가 되고 값도
    0.6~1.2로 돌아온다. 게이트가 이미 받아 두는 프레임이라 요청도 준다.
    """
    n = len(df)
    if n < max(params.fib_fast_period, params.fib_slow_period) + 2:
        return None
    fast = supertrend_full(df, params.fib_fast_period, params.fib_fast_mult)
    slow = supertrend_full(df, params.fib_slow_period, params.fib_slow_mult)
    fd, sd = fast["dir"], slow["dir"]
    high, low = df["High"], df["Low"]

    def flip(series, i, up):
        a, b = series.iloc[i - 1], series.iloc[i]
        if pd.isna(a) or pd.isna(b):
            return False
        return (b > 0 >= a) if up else (b < 0 <= a)

    lo = lo_from = start = None
    closed = None
    for i in range(1, n):
        if flip(sd, i, up=False):           # 장기 하락 전환 → 저점 구간 시작
            lo, lo_from, start = None, i, None
        if flip(fd, i, up=True):            # 단기 상향 돌파 → 파동 시작
            if lo is None:
                if lo_from is None:
                    continue                # 장기 전환을 아직 못 봤다
                lo = float(low.iloc[lo_from:i + 1].min())
            start = i
        elif start is not None and flip(fd, i, up=False):
            closed = (lo, float(high.iloc[start:i].max()))
            start = None
    if closed is None or closed[1] <= closed[0]:
        return None
    return closed


def retrace(df: pd.DataFrame, params: Params = Params()) -> float | None:
    """마지막 닫힌 파동 대비 **지금** 되돌림 비율. 표시 기준 미만이면 None.

    (고점 − 현재가) ÷ (고점 − 저점). 1.0을 넘으면 저점을 깬 것이라
    되돌림이 아니라 이탈인데, 값은 그대로 돌려주고 표시 쪽에서 가른다.

    매 스캔 현재가로 다시 재는 값이다 — 되돌아 올라가면 표시도 사라진다.
    파동이 닫힌 시점의 값으로 재면 안 된다: 단기 수퍼트렌드는 고점에서
    조금만 밀려도 뒤집혀서, 그 순간 되돌림은 구조적으로 0.3 언저리다
    (PTB 10일 실측 9개 파동이 전부 0.09~0.34였다).
    """
    if not params.fib_enabled or df is None or not len(df):
        return None
    wave = last_wave(df, params)
    if wave is None:
        return None
    lo, hi = wave
    back = (hi - float(df["Close"].iloc[-1])) / (hi - lo)
    return back if back >= params.fib_min else None


TURN_FLIP = "전환"
TURN_TOUCH = "터치"


WAVE_SLOW_BREAK = "장기선 돌파"
WAVE_SLOW_TOUCH = "장기선 터치"
WAVE_FAST_BREAK = "단기선 돌파"
WAVE_FAST_TOUCH = "단기선 터치"


def below_1h_ma(df1h: pd.DataFrame | None, params: Params = Params()) -> float | None:
    """1h 종가가 MA(wave3_ma_1h, 기본 20) **아래**면 그 거리(음수), 아니면 None.

    3파 눌림목의 두 조건 중 싼 쪽이다 — 1h 프레임은 구조 판정에서 이미 받아
    두므로, 스캐너는 이걸 먼저 보고 통과한 종목만 4h 1,000봉을 따로 받는다.
    """
    k = params.wave3_ma_1h
    if not params.wave3_enabled or df1h is None or len(df1h) < k:
        return None
    c = df1h["Close"]
    m = c.iloc[-k:].mean()
    last = float(c.iloc[-1])
    return last / m - 1 if last < m else None


def third_wave(df1h: pd.DataFrame | None, df4h: pd.DataFrame | None,
               params: Params = Params()) -> dict | None:
    """3️⃣ 3파 눌림목 — ⚡ 종목 중 **4h 종가가 MA(wave3_ma_4h, 기본 480) 위**이고 **1h 종가가
    MA20 아래**인 자리. 해당하면 거리 둘을 담은 dict, 아니면 None.

    4h MA480(≈80일, 10-04에 960에서 낮춤)은 큰 흐름이 아직 위라는 확인이고, 1h 20선 하회는 그 안에서
    짧게 눌린 자리다 — 파동으로 치면 1파(상위권 급등) 뒤 2파 조정을 지나 3파를
    노리는 눌림이라는 뜻으로 붙인 이름이다. 판정은 넘겨받은 프레임의 마지막
    봉 종가로 한다 — 스캐너는 **마감된 봉만** 넘긴다(• 3파진입과 같은 기준).

    4h 이력이 그 봉 수(480봉 = 80일)가 안 되는 종목은 이동평균을 못 구해 None이다 —
    신규 상장은 이 표시가 안 붙는다.
    """
    d1 = below_1h_ma(df1h, params)
    k = params.wave3_ma_4h
    if d1 is None or df4h is None or len(df4h) < k:
        return None
    c = df4h["Close"]
    m = c.iloc[-k:].mean()
    last = float(c.iloc[-1])
    if not last > m:
        return None
    return {"d1h": d1, "d4h": last / m - 1}


ENTRY_W3 = "3파진입"
ENTRY_FIRE = "🔥진입"
ENTRY_PULLBACK = "🎯눌림목타점"          # 10-12 — 정배열 · 240선 위 · 상승 장기 수트 터치
ENTRY_PULLBACK_BREAK = "🎯눌림목돌파타점"  # 10-11의 🎯눌림목타점(장기 수트 상승 전환) — 10-12 이름 바꿈
ENTRY_VWAP_UPPER = "🎯눌림목타점2"       # 10-13 — 월 VWAP 상단선(+1σ)으로 내려와 터치·하회
ENTRY_VWAP_LOWER = "🎯월VWAP하단터치"   # 10-18 — 월 VWAP 하단선(−1σ)으로 내려와 터치·하회(10-18 타점4 → 꺼짐, 10-26 이름 바꿈)
ENTRY_VWAP_RETEST = "🎯눌림목타점4"      # 10-26 — 1h: 월 VWAP 상단선 위로 돌파했다가 내려와 월 VWAP선 터치·하회
FVG_MARK = "📦2hFVG"                    # 10-18 — 타점3 자리가 이전 2h 상승 FVG면 같이 붙는 표시
ENTRY_15M_SLOW_TOUCH = "🎯눌림목타점3"   # 10-14 — 상승 15m 장기 수트(30×6)로 내려와 터치·이탈 + 이전 2h FVG 자리
ENTRY_1H_MA240 = "🧲1h240선터치"        # 10-20 — 1h 240>480>960 정배열에서 캔들이 1h MA240으로 내려와 터치·하회
ENTRY_1H_SLOW_TOUCH = "🧱1h장기선터치"     # 10-13 — 상승 1h 장기 수트로 내려와 터치(종가는 선 위)
ENTRY_1H_SLOW_BREAK = "💔1h장기선이탈"     # 10-13 — 상승 1h 장기 수트를 종가로 뚫음(수트 하락 전환)


def fire_series(df4h: pd.DataFrame | None, params: Params = Params()) -> np.ndarray | None:
    """4h 봉마다 🔥 조건(True/False). 못 재는 봉은 False. 프레임이 짧으면 None."""
    if not params.fire_enabled or df4h is None or len(df4h) < params.fire_ma_long:
        return None
    c, lo = df4h["Close"], df4h["Low"]
    from_low = c / lo.rolling(params.fire_low_bars).min() - 1
    long_ = c / c.rolling(params.fire_ma_long).mean() - 1
    mid = c / c.rolling(params.fire_ma_mid).mean() - 1
    ok = (from_low <= params.fire_from_low_max) & (long_ >= params.fire_ma_long_min) \
        & (mid <= params.fire_ma_mid_max)
    return ok.fillna(False).to_numpy(bool)


def fire_mark(df4h: pd.DataFrame | None, params: Params = Params()) -> bool | None:
    """🔥 재떡상 조짐 — 넘겨받은 4h 프레임 마지막 봉에서 세 조건이 다 서는지.

      ① 3일(18봉) 저점 대비 +10% 이내 — 눌림 바닥 근처
      ② 종가가 4h MA480(≈80일)보다 +40% 이상 위 — 장기 대세 상승 코인
      ③ 4h MA120(≈20일) 대비로는 +20% 이하 — 단기 과열은 식었다

    퍼프 백테스트(08-01~09-21, ⚡ 매시 재현)·실제 ⚡ 알림에서 같은 날 뜬 ⚡끼리
    비교해 '−15%보다 +30% 먼저' 비율이 세 구간 모두 크게 높았다(+20·+22·+32%p,
    표시 비율 6~7%). 표시된 줄은 3일 저점에서 ≈5% 위였고 이후 상승의 80%대가
    알림 뒤에 남아 있었다(초입). 스캐너는 **마감된 4h봉**만 넘긴다(분석과 같은 기준).
    """
    ok = fire_series(df4h, params)
    if ok is None:
        return None
    return bool(ok[-1])


def _closed(df: pd.DataFrame | None, hours: int, now: pd.Timestamp):
    """now 기준 **마감된 봉만** — 봉 시각(시작) + 주기 ≤ now. 인트라바 프레임의
    진행 중인 봉을 뗀다. None이면 None."""
    if df is None:
        return None
    return df[df.index + pd.Timedelta(hours=hours) <= now]


def to_30m(df15: pd.DataFrame | None) -> pd.DataFrame | None:
    """15m봉 → 30m봉. 15m 둘이 다 찬 봉만 남긴다(진행 중인 30m은 버린다) — 30m 마크용,
    받아 둔 15m를 묶으므로 따로 받지 않는다."""
    if df15 is None or not len(df15):
        return df15
    g = df15.resample("30min")
    out = g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last",
                 "Volume": "sum"})
    return out[g["Close"].count() == 2].dropna()


def _fast_events(df: pd.DataFrame, params: Params, bars: int):
    """마지막 bars개 봉에서 단기선(22×3) 사건 — (봉 위치, '돌파'|'터치') 목록.

    돌파는 단기 수퍼트렌드가 하락→상승으로 뒤집힌 봉, 터치는 봉의 고가~저가가
    단기선을 걸친 봉이다(wave_mark와 같은 정의). 한 봉이 둘 다면 돌파다.
    entry_fast_touch_up(11-29)이면 터치는 단기 수트가 상승 중(선이 아래 지지선)일 때만,
    entry_fast_touch_down(12-01)이면 하락 중(선이 위 저항선)일 때만.
    """
    if len(df) < params.turn_fast_period + 2:
        return []
    st = supertrend_full(df, params.turn_fast_period, params.turn_fast_mult)
    d = st["dir"].to_numpy(float)
    line = st["line"].to_numpy(float)
    hi = df["High"].to_numpy(float)
    lo = df["Low"].to_numpy(float)
    out = []
    for t in range(max(1, len(df) - max(1, bars)), len(df)):
        if d[t] > 0 and d[t - 1] < 0:
            out.append((t, "돌파"))
        elif (not np.isnan(line[t]) and lo[t] <= line[t] <= hi[t]
              and (not params.entry_fast_touch_up or d[t] > 0)
              and (not params.entry_fast_touch_down or d[t] < 0)):
            out.append((t, "터치"))
    return out


def vwap_upper_touches(df15: pd.DataFrame | None, df4h: pd.DataFrame | None, params: Params,
                       bars: int, band: str = "upper") -> list[int]:
    """🎯눌림목타점2(band="upper") · 🎯월VWAP하단터치(band="lower") — 마지막 bars봉 중 '직전 봉은 월 VWAP
    상단(하단)선 위(저가 > 선), 이번 봉은 저가가 선까지 내려옴(터치 또는 하회)' 15m봉 위치.
    선은 4h로 낸 값을 15m에 얹는다."""
    if df15 is None or df4h is None or len(df15) < 3 or len(df4h) < 10:
        return []
    got = anchored_vwap_bands(df4h, params.entry_vwap_anchor, params.entry_vwap_mult)
    if got is None:
        return []
    upper = got[2 if band == "upper" else 1].dropna()
    if upper.empty:
        return []
    up = upper.reindex(df15.index, method="ffill").to_numpy(float)
    lo = df15["Low"].to_numpy(float)
    return [t for t in range(max(1, len(df15) - max(1, bars)), len(df15))
            if not np.isnan(up[t]) and not np.isnan(up[t - 1])
            and lo[t - 1] > up[t - 1] and lo[t] <= up[t]]


def fvg_zones(df15: pd.DataFrame, tf: str = "2h") -> list[tuple]:
    """15m을 tf(2h)봉으로 묶어 상승 FVG 목록 —
    (생긴 시각=셋째 봉 마감, 아래 끝, 위 끝, 무효 시각|None, 떠난 시각|None).

    다 찬 tf봉만 쓴다. 무효 시각은 생긴 뒤 tf 종가가 아래 끝 밑으로 마감한 첫 봉의 마감 시각.
    떠난 시각은 생긴 뒤 tf봉 저가가 위 끝보다 위(구간을 완전히 벗어나 위로)인 첫 봉의 마감 시각 —
    **이전에 생긴 FVG로 되돌아와 닿는 자리**만 보려고 쓴다(10-14).
    """
    if df15 is None or len(df15) < 16:
        return []
    step = pd.Timedelta(tf)
    n_sub = int(step / pd.Timedelta(minutes=15))
    g = df15.resample(tf, origin="epoch")
    b = g.agg({"High": "max", "Low": "min", "Close": "last"})
    b = b[g["Close"].count() == n_sub].dropna()
    if len(b) < 3:
        return []
    hi, lo, cl = b["High"].to_numpy(float), b["Low"].to_numpy(float), b["Close"].to_numpy(float)
    end = b.index + step
    out = []
    for i in range(2, len(b)):
        if not (end[i] - end[i - 2]) == 2 * step:      # 사이에 빈 봉이 있으면 건너뛴다
            continue
        bot, top = hi[i - 2], lo[i]
        if not top > bot:
            continue
        dead = left = None
        for j in range(i + 1, len(b)):
            if left is None and lo[j] > top:
                left = end[j]
            if cl[j] < bot:
                dead = end[j]
                break
        out.append((end[i], bot, top, dead, left))
    return out


def vwap_retest_events(h1: pd.DataFrame | None, params: Params, bars: int) -> list[int]:
    """🎯눌림목타점4 — 마지막 bars봉 중 '최근 entry_vwap_retest_days(7)일 안에 월 VWAP 상단선 위로 종가
    돌파한 적이 있고, 직전 봉 저가는 VWAP 위 → 이번 봉 저가가 VWAP까지(터치·하회)' 1h봉 위치(10-26)."""
    if h1 is None or len(h1) < 10:
        return []
    got = anchored_vwap_bands(h1, params.entry_vwap_anchor, params.entry_vwap_mult)
    if got is None:
        return []
    vwap, upper = got[0].to_numpy(float), got[2].to_numpy(float)
    idx = h1.index.tz_convert(None) if h1.index.tz is not None else h1.index
    period = idx.to_period(params.entry_vwap_anchor).astype(str).to_numpy()
    lo, cl = h1["Low"].to_numpy(float), h1["Close"].to_numpy(float)
    above = cl > upper                      # NaN 비교는 False
    win = int(params.entry_vwap_retest_days * 24)
    out = []
    for t in range(max(1, len(h1) - max(1, bars)), len(h1)):
        if np.isnan(vwap[t]) or np.isnan(vwap[t - 1]) or period[t] != period[t - 1]:
            continue
        if lo[t - 1] > vwap[t - 1] and lo[t] <= vwap[t] and above[max(0, t - win):t].any():
            out.append(t)
    return out


def ma_touch_events(df: pd.DataFrame | None, align, bars: int) -> list[int]:
    """마지막 bars개 봉에서 '정배열(align, 짧은 선이 위)인데 직전 봉 저가는 첫 선(align[0]) 위,
    이번 봉 저가가 그 선까지 내려옴(터치 또는 하회)' 봉 위치."""
    align = tuple(align)
    if df is None or len(df) < max(align) + 2:
        return []
    ok = stacked_any(df["Close"], align)
    ma = df["Close"].rolling(int(align[0])).mean().to_numpy(float)
    lo = df["Low"].to_numpy(float)
    return [t for t in range(max(1, len(df) - max(1, bars)), len(df))
            if ok[t] and not np.isnan(ma[t - 1]) and lo[t - 1] > ma[t - 1] and lo[t] <= ma[t]]


def slow_line_events(df: pd.DataFrame, st, bars: int) -> list[tuple[int, str]]:
    """마지막 bars개 봉에서 **상승 중인** 장기 수트로 내려온 첫 봉 — (위치, '터치'|'이탈').

    직전 봉 수트가 상승이고 그 봉은 선에 안 닿았는데(저가 > 선), 이번 봉이 선까지 내려왔다.
    이번 봉도 상승이면 터치(종가는 선 위), 하락으로 뒤집혔으면 이탈(종가가 선 아래).
    이탈 봉의 선은 뒤집혀 위로 올라가므로 직전 봉의 선(지지선)으로 본다.
    """
    if df is None or len(df) < int(st[0]) + 3:
        return []
    full = supertrend_full(df, int(st[0]), float(st[1]))
    d, line = full["dir"].to_numpy(float), full["line"].to_numpy(float)
    hi, lo = df["High"].to_numpy(float), df["Low"].to_numpy(float)
    out = []
    for t in range(max(2, len(df) - max(1, bars)), len(df)):
        if not d[t - 1] > 0 or np.isnan(line[t - 1]) or not lo[t - 1] > line[t - 1]:
            continue
        if d[t] > 0 and lo[t] <= line[t] <= hi[t]:
            out.append((t, "터치"))
        elif d[t] < 0:
            out.append((t, "이탈"))
    return out


def w3_candidate(df1h: pd.DataFrame | None, params: Params, now: pd.Timestamp) -> bool:
    """3파 진입을 볼 가치가 있는지 — 마감된 1h 최근 봉들 중 20선 아래가 있나.

    스캐너가 이걸 보고 통과한 종목만 4h 1,000봉을 따로 받는다.
    """
    h1 = _closed(df1h, 1, now)
    k = params.wave3_ma_1h
    if not params.wave3_enabled or h1 is None or len(h1) < k + 1:
        return False
    c = h1["Close"]
    m = c.rolling(k).mean()
    tail = max(1, params.entry_1h_bars)
    return bool((c.iloc[-tail:] < m.iloc[-tail:]).any())


def _aligns(al) -> tuple:
    """(240, 480, 960) 하나든 묶음 여럿이든 묶음 튜플로."""
    return (tuple(al),) if al and not isinstance(al[0], (tuple, list)) else tuple(tuple(x) for x in al)


def st_flip_bars(df15: pd.DataFrame | None, aligns, st, lo: int) -> list[int]:
    """lo번째 봉부터 '15m 정배열(aligns 중 하나) + 장기 수트 하락→상승 전환' 봉 위치."""
    aligns = _aligns(aligns)
    if df15 is None or len(df15) < min(max(al) for al in aligns) + 2:
        return []
    ok = stacked_any(df15["Close"], aligns)
    d = supertrend_full(df15, int(st[0]), float(st[1]))["dir"].to_numpy(float)
    return [t for t in range(max(1, lo), len(df15)) if ok[t] and d[t] > 0 and d[t - 1] < 0]


def st_touch_bars(df15: pd.DataFrame | None, align, above: int, st, lo: int) -> list[int]:
    """lo번째 봉부터 '15m 정배열(align) · 캔들이 MA(above) 위(저가 > 선) · **상승 중인** 장기 수트를
    내려와 터치(저가 ≤ 선 ≤ 고가, 종가는 선 위, 직전 봉은 안 닿음)' 봉 위치."""
    align = tuple(align)
    if df15 is None or len(df15) < max(max(align), above) + 2:
        return []
    c = df15["Close"]
    ok = stacked_any(c, align)
    ma = c.rolling(int(above)).mean().to_numpy(float)
    full = supertrend_full(df15, int(st[0]), float(st[1]))
    line, d = full["line"].to_numpy(float), full["dir"].to_numpy(float)
    hi, low, cl = (df15[k].to_numpy(float) for k in ("High", "Low", "Close"))

    def touch(t: int) -> bool:
        return not np.isnan(line[t]) and low[t] <= line[t] <= hi[t]

    return [t for t in range(max(1, lo), len(df15))
            if ok[t] and low[t] > ma[t] and d[t] > 0 and d[t - 1] > 0
            and touch(t) and cl[t] > line[t] and not touch(t - 1)]


def pullback_flips(df15: pd.DataFrame | None, params: Params, bars: int) -> list[int]:
    """🎯 눌림목돌파타점 — 마지막 bars봉 중 '15m 정배열(240>480>960 또는 480>960) + 장기 수트
    하락→상승 전환' 봉 위치."""
    n = 0 if df15 is None else len(df15)
    return st_flip_bars(df15, params.entry_pullback_align, params.entry_pullback_st,
                        n - max(1, bars))


def pullback_touches(df15: pd.DataFrame | None, params: Params, bars: int) -> list[int]:
    """🎯 눌림목타점 — 마지막 bars봉 중 '15m 120>240>480 정배열 · 캔들이 240선 위 · 상승 장기
    수트(30×6) 터치' 봉 위치."""
    n = 0 if df15 is None else len(df15)
    return st_touch_bars(df15, params.entry_touch_align, params.entry_touch_above,
                         params.entry_pullback_st, n - max(1, bars))


def entry_triggers(df1h: pd.DataFrame | None, df4h: pd.DataFrame | None,
                   df4h_long: pd.DataFrame | None, params: Params,
                   now: pd.Timestamp,
                   df15: pd.DataFrame | None = None) -> list[tuple[str, pd.Timestamp]]:
    """• 신규 알림 사건 — **마감된 봉에서 새로 생긴 것만**. (이름, 그 봉의 마감 시각).

      3파진입        직전 1h봉은 아니었는데 이번 1h봉에서 '1h 종가 < 1h MA20 이면서
                     4h 종가 > 4h MA480'이 됐다(4h는 그 1h봉 마감 시점까지 마감된
                     4h봉으로 본다)
      1h단기선터치/돌파  마감된 1h봉이 단기선(22×3)을 걸쳤거나 단기가 뒤집혔다
      4h단기선터치/돌파  마감된 4h봉에서 같은 사건
      🔥진입          마감된 4h봉에서 🔥 조건(fire_mark)이 새로 섰다(직전 봉은 아님)
      🎯눌림목돌파타점  15m 240>480>960(또는 480>960) 정배열에서 15m 장기 수트(30×6)가
                     하락→상승 전환(10-11~, 10-12 이름 바꿈)
      🎯눌림목타점     15m 120>240>480 정배열 · 캔들이 240선 위 · 상승 중인 15m 장기 수트를
                     내려와 터치(종가는 선 위)(10-12~)
      🎯눌림목타점2    월 VWAP 상단선(+1σ) 위에 있던 15m 캔들이 내려와 선에 닿거나 하회(10-13~)
      🎯월VWAP하단터치  월 VWAP 하단선(−1σ) 위에 있던 15m 캔들이 내려와 선에 닿거나 하회(10-18~, 꺼 둠)
      🎯눌림목타점4    1h: 최근 7일 안에 월 VWAP 상단선(+1σ) 위로 종가 돌파한 적이 있고, 내려오면서
                     월 VWAP선에 닿거나 하회한 마감 1h봉(직전 봉 저가는 VWAP 위)(10-26~)
      🎯눌림목타점3    상승 중인 15m 장기 수트(30×6)로 내려와 터치하거나 뚫은 봉(10-14~, 이탈은 10-17~).
                     그 봉이 이전에 생겨 살아 있는 2h 상승 FVG에 걸치면 📦2hFVG를 같이 단다(10-18~ 표시만)
      🧲1h240선터치    1h 240>480>960 정배열에서 캔들이 1h MA240으로 내려와 터치·하회(10-20~)
      🧱1h장기선터치   상승 중인 1h 장기 수트(30×6)로 내려와 터치, 종가는 선 위(10-13~)
      💔1h장기선이탈   상승 중인 1h 장기 수트를 종가로 뚫음 — 수트 하락 전환(10-13~)

    1h는 최근 entry_1h_bars개(기본 2 — 스캔 한 번을 놓쳐도 잡게), 4h는 최근
    entry_4h_bars개(기본 1 — 4h봉 하나를 매시 스캔 넷이 본다)를 본다. 같은 봉이
    두 번 나가는 건 호출 측의 dedup과 rearm_hours가 막는다.
    """
    out: list[tuple[str, pd.Timestamp]] = []
    hour, four = pd.Timedelta(hours=1), pd.Timedelta(hours=4)
    q = pd.Timedelta(minutes=15)
    if params.entry_pullback_break or params.entry_pullback:
        h15 = _closed(df15, 0.25, now)
        if params.entry_pullback_break:
            for t in pullback_flips(h15, params, params.entry_15m_bars):
                out.append((ENTRY_PULLBACK_BREAK, h15.index[t] + q))
        if params.entry_pullback:
            for t in pullback_touches(h15, params, params.entry_15m_bars):
                out.append((ENTRY_PULLBACK, h15.index[t] + q))
    if params.entry_15m_slow_touch and df15 is not None:
        h15s = _closed(df15, 0.25, now)
        # 터치든 이탈(종가가 선 아래 → 수트 하락 전환)이든 — 2h FVG 자리면 타점(10-17)
        hits = [t for t, _ in slow_line_events(h15s, params.entry_pullback_st,
                                               params.entry_15m_bars)]
        zones = fvg_zones(h15s, params.fvg_tf) if hits and params.entry_15m_slow_fvg else []
        for t in hits:
            bar_end = h15s.index[t] + q
            out.append((ENTRY_15M_SLOW_TOUCH, bar_end))
            if params.entry_15m_slow_fvg:
                lo_t, hi_t = float(h15s["Low"].iloc[t]), float(h15s["High"].iloc[t])
                bar_open = h15s.index[t]
                # 이전에 생겨서 가격이 위로 떠났다가(left) 되돌아와 닿은 FVG — 있으면 📦 표시만(10-18)
                if any(left is not None and left <= bar_open
                       and (dead is None or dead > bar_end)
                       and lo_t <= top and hi_t >= bot
                       for made, bot, top, dead, left in zones):
                    out.append((FVG_MARK, bar_end))
    if (params.entry_vwap_upper or params.entry_vwap_lower) and df15 is not None:
        h15v = _closed(df15, 0.25, now)
        if params.entry_vwap_upper:
            for t in vwap_upper_touches(h15v, df4h, params, params.entry_15m_bars):
                out.append((ENTRY_VWAP_UPPER, h15v.index[t] + q))
        if params.entry_vwap_lower:
            for t in vwap_upper_touches(h15v, df4h, params, params.entry_15m_bars, "lower"):
                out.append((ENTRY_VWAP_LOWER, h15v.index[t] + q))
    h1 = _closed(df1h, 1, now)
    if h1 is not None and len(h1) > 2:
        if params.entry_vwap_retest:
            for t in vwap_retest_events(h1, params, params.entry_1h_bars):
                out.append((ENTRY_VWAP_RETEST, h1.index[t] + hour))
        if params.entry_1h_ma240:
            for t in ma_touch_events(h1, params.entry_1h_ma_align, params.entry_1h_bars):
                out.append((ENTRY_1H_MA240, h1.index[t] + hour))
        if params.entry_1h_slow:
            for t, kind in slow_line_events(h1, params.entry_1h_slow_st, params.entry_1h_bars):
                if kind != "터치" and not params.entry_1h_slow_break:
                    continue
                out.append((ENTRY_1H_SLOW_TOUCH if kind == "터치" else ENTRY_1H_SLOW_BREAK,
                            h1.index[t] + hour))
        if params.entry_1h_fast:
            for t, kind in _fast_events(h1, params, params.entry_1h_bars):
                out.append((f"1h단기선{kind}", h1.index[t] + hour))
        k1, k4 = params.wave3_ma_1h, params.wave3_ma_4h
        l4 = _closed(df4h_long, 4, now)
        if (params.entry_w3 and params.wave3_enabled and l4 is not None and len(l4) >= k4
                and len(h1) > k1 + 1):
            c4 = l4["Close"]
            up4 = pd.Series((c4 > c4.rolling(k4).mean()).to_numpy(),
                            index=l4.index + four)          # 4h봉 마감 시각
            close_t = h1.index + hour
            up = up4.reindex(close_t, method="ffill").fillna(False).astype(bool).to_numpy()
            c1 = h1["Close"]
            below = (c1 < c1.rolling(k1).mean()).to_numpy()
            w3 = below & up
            for t in range(max(1, len(h1) - max(1, params.entry_1h_bars)), len(h1)):
                if w3[t] and not w3[t - 1]:
                    out.append((ENTRY_W3, close_t[t]))
    h4 = _closed(df4h, 4, now)
    if h4 is not None and len(h4) > 2:
        if params.entry_4h_fast:
            for t, kind in _fast_events(h4, params, params.entry_4h_bars):
                out.append((f"4h단기선{kind}", h4.index[t] + four))
        # 🔥 조건이 마감된 4h봉에서 **새로** 섰다 — 직전 봉은 아니었는데 이번 봉에서 참
        if params.fire_trigger:
            ok = fire_series(h4, params)
            if ok is not None and len(ok) >= 2 and ok[-1] and not ok[-2]:
                out.append((ENTRY_FIRE, h4.index[-1] + four))
    return out


ENTRY_ORDER = (ENTRY_FIRE, ENTRY_PULLBACK, ENTRY_VWAP_UPPER, ENTRY_15M_SLOW_TOUCH, FVG_MARK,
               ENTRY_VWAP_RETEST, ENTRY_VWAP_LOWER, ENTRY_1H_MA240, ENTRY_PULLBACK_BREAK, ENTRY_1H_SLOW_BREAK,
               ENTRY_1H_SLOW_TOUCH, ENTRY_W3, "1h단기선돌파", "1h단기선터치", "4h단기선돌파", "4h단기선터치")


def entry_event(symbol: str, triggers: list, df15: pd.DataFrame,
                params: Params = Params()) -> "SignalEvent | None":
    """사건 목록을 **종목당 • 하나**로 묶는다. 없으면 None.

    봉 시각은 사건 봉 중 가장 늦은 마감 시각(dedup 키가 된다), 가격은 지금 값
    (15m 마지막 종가)이다. 사건 이름은 ENTRY_ORDER 순으로 detail["triggers"]에
    싣는다. 15m 20선 위/아래와 1h·4h 수익률도 같이 채운다 — 예전 15m 이탈
    줄에 있던 값이다.
    """
    if not triggers:
        return None
    names = sorted({n for n, _ in triggers},
                   key=lambda n: ENTRY_ORDER.index(n) if n in ENTRY_ORDER else 99)
    when = max(t for _, t in triggers)
    close = df15["Close"]
    n = len(close)
    detail = {"label": LABEL, "interval": INTERVAL, "ma_period": params.ma,
              "triggers": names,
              "ret_1h": pct_over(close, 4, n - 1),
              "ret_4h": pct_over(close, 16, n - 1)}
    if n >= params.ma:
        m = float(sma(close, params.ma).iloc[-1])
        detail["ma"] = m
        detail["above_ma"] = bool(float(close.iloc[-1]) >= m)
    return SignalEvent(symbol=symbol, signal=NAME, bar_time=pd.Timestamp(when),
                       price=float(close.iloc[-1]), detail=detail)


def wave_mark(df: pd.DataFrame | None, params: Params = Params(),
              bars: int = 24) -> str | None:
    """⚡ 줄의 마크 — 단기선·장기선을 **최근에** 뚫었거나 건드렸는지.

    프레임에 무관한 계산이다. 스캐너가 **1h와 4h로 한 번씩** 부른다(창은
    둘 다 24시간 — 1h 24봉, 4h 6봉). 두 프레임 모두 스캔이 이미 받아 둔
    것이라 추가 요청이 없다. 처음엔 4h만 보다가(09-26) 1h로 옮겼고(09-27),
    둘 다 싣기로 했다 — 4h는 큰 흐름의 선을, 1h는 눌림 안의 잔 전환을 본다.

    파동과 **같은 두 선**(단기 22×3 · 장기 30×6 수퍼트렌드)을 보고 같은 네
    이름을 쓴다. 다른 점은 파동의 전제(장기는 아직 하락)를 걸지 않는다는 것 —
    ⚡ 종목은 대부분 이미 오른 뒤라, 그 전제를 걸면 마크가 거의 안 붙는다.

      장기선 돌파 — 장기 수퍼트렌드가 하락→상승으로 뒤집힌 봉
      장기선 터치 — 봉의 고가~저가가 장기선을 걸쳤다
      단기선 돌파 — 단기 수퍼트렌드가 하락→상승으로 뒤집힌 봉
      단기선 터치 — 봉의 고가~저가가 단기선을 걸쳤다

    터치는 파동과 같은 정의다(`저가 ≤ 선 ≤ 고가`). 선이 지지(아래)인지
    저항(위)인지는 가르지 않는다 — '지금 그 선에 와 있다'가 이 마크의 뜻이다.

    마지막 bars봉 안에서 찾고, 여럿이면 **큰 사건 하나만**
    돌려준다: 장기선 돌파 > 장기선 터치 > 단기선 돌파 > 단기선 터치(파동 칸의
    읽는 순서와 같다). 돌파는 하락에서 뒤집힌 것만 센다 — ATR 워밍업 구간의
    dir은 NaN이라 'not up'으로 세면 유령 돌파가 생긴다(파동 _break_index와 같다).

    해당 없으면 None.
    """
    if not params.wave_mark_enabled or df is None:
        return None
    need = max(params.turn_fast_period, params.turn_slow_period) + 2
    if len(df) < need:
        return None
    fast = supertrend_full(df, params.turn_fast_period, params.turn_fast_mult)
    slow = supertrend_full(df, params.turn_slow_period, params.turn_slow_mult)
    hi = df["High"].to_numpy(float)
    lo = df["Low"].to_numpy(float)
    last = len(df) - 1
    first = max(1, last - max(1, bars) + 1)
    found = set()
    for st, brk, tch in ((slow, WAVE_SLOW_BREAK, WAVE_SLOW_TOUCH),
                         (fast, WAVE_FAST_BREAK, WAVE_FAST_TOUCH)):
        d = st["dir"].to_numpy(float)
        line = st["line"].to_numpy(float)
        for i in range(first, last + 1):
            if d[i] > 0 and d[i - 1] < 0:
                found.add(brk)
            if not np.isnan(line[i]) and lo[i] <= line[i] <= hi[i]:
                found.add(tch)
    for name in (WAVE_SLOW_BREAK, WAVE_SLOW_TOUCH, WAVE_FAST_BREAK, WAVE_FAST_TOUCH):
        if name in found:
            return name
    return None


def turn_up(df4h: pd.DataFrame, params: Params = Params()) -> "str | bool | None":
    """4h에서 **장기가 상승인 채로** 단기가 눌림을 끝냈는지. 두 모양이 있다.

    - ``"전환"`` — 단기가 하락에서 상승으로 막 뒤집혔다.
    - ``"터치"`` — 단기가 이미 상승인데 봉이 단기선까지 밀렸다 닿았다.

    같은 사건의 앞뒤다. 전환은 선을 되찾는 순간이고, 터치는 그 뒤 눌릴
    때마다 선이 받쳐 주는 자리다. 전환을 놓치고 들어온 종목은 터치에서만
    보인다 — 그래서 둘 다 잡되 어느 쪽인지는 줄에 적는다. 한 봉이 둘 다면
    **전환이 이긴다**(선을 되찾는 게 다시 받히는 것보다 큰 사건이다).

    장기가 **상승**이어야 한다는 게 파동 ⓐABC와 정반대다. 거기선 하락 추세
    안의 반등을 잡지만, 여기는 이미 선 추세 안의 눌림이 끝나는 자리다.

    봉 하나만 보면 표시가 4시간 만에 사라진다 — 스캔은 매시간 도는데 그 사이
    상태는 그대로다. turn_bars(기본 3봉 = 12시간) 안이면 계속 표시한다.
    해당 없으면 False, 판단할 봉이 모자라면 None.
    """
    if not params.turn_enabled or df4h is None:
        return None
    need = max(params.turn_fast_period, params.turn_slow_period) + 2
    if len(df4h) < need:
        return None
    fast = supertrend_full(df4h, params.turn_fast_period, params.turn_fast_mult)
    slow = supertrend_full(df4h, params.turn_slow_period, params.turn_slow_mult)
    last = len(df4h) - 1
    sd = slow["dir"].iloc[last]
    if pd.isna(sd) or sd <= 0:
        return False                    # 장기가 상승이 아니면 이 자리가 아니다
    fd, fl = fast["dir"], fast["line"]
    touched = False
    for i in range(last, max(0, last - params.turn_bars), -1):
        a, b = fd.iloc[i - 1], fd.iloc[i]
        if pd.isna(a) or pd.isna(b):
            continue
        if b > 0 >= a:
            return TURN_FLIP            # 전환이 터치를 이긴다
        # 단기가 상승인 채로 봉이 선까지 밀렸다 — 눌림을 선이 받은 자리
        if params.turn_touch and b > 0 and not touched:
            line = fl.iloc[i]
            if not pd.isna(line) and float(df4h["Low"].iloc[i]) <= float(line) \
                    <= float(df4h["High"].iloc[i]):
                touched = True
    return TURN_TOUCH if touched else False


RESIST_TOUCH = "터치"
RESIST_BREAK = "돌파"


def _line_test(df: pd.DataFrame, params: Params, bars: int,
               require_bearish: bool) -> "str | bool | None":
    """**단기선이 위에 있는 채로** 캔들이 아래에서 올라와 닿았는지.

    - ``"터치"`` — 단기가 아직 하락인데 고가가 선까지 올라갔다(저항 확인).
    - ``"돌파"`` — 종가가 선을 넘어 단기가 상승으로 뒤집혔다.

    뚫으면 국면이 바뀌고 못 뚫으면 저항이 확인된다. 어느 쪽이든 지금 무슨
    일이 벌어지는지가 그 줄에서 보여야 하므로 둘 다 잡되 말로 나눈다.
    한 봉이 둘 다면 **돌파가 이긴다**.

    프레임에 무관한 계산이라 1h·15m이 같이 쓴다 — 눈금만 다르고 묻는 건
    같다. bars 안이면 계속 표시하고, 해당 없으면 False, 봉이 모자라면 None.
    """
    if df is None:
        return None
    need = max(params.turn_fast_period, params.turn_slow_period) + 2
    if len(df) < need:
        return None
    fast = supertrend_full(df, params.turn_fast_period, params.turn_fast_mult)
    last = len(df) - 1
    sd = None
    if require_bearish:
        sd = supertrend_full(df, params.turn_slow_period,
                             params.turn_slow_mult)["dir"]
    fd, fl = fast["dir"], fast["line"]
    touched = False
    for i in range(last, max(0, last - bars), -1):
        a, b = fd.iloc[i - 1], fd.iloc[i]
        if pd.isna(a) or pd.isna(b):
            continue
        # 장기는 **직전 봉** 기준으로 본다 — 세게 뚫는 봉은 장기까지 같이
        # 뒤집혀서, 그 봉으로 재면 정작 잡고 싶은 돌파가 통째로 걸러진다.
        if sd is not None:
            prev = sd.iloc[i - 1]
            if pd.isna(prev) or prev >= 0:
                continue
        if b > 0 >= a:
            return RESIST_BREAK     # 돌파가 터치를 이긴다
        # 단기가 아직 하락 — 선이 위에 있으므로 고가가 닿으면 저항 테스트다
        if b <= 0 and not touched:
            line = fl.iloc[i]
            if not pd.isna(line) and float(df["Low"].iloc[i]) <= float(line) \
                    <= float(df["High"].iloc[i]):
                touched = True
    return RESIST_TOUCH if touched else False


def resist_test(df1h: pd.DataFrame, params: Params = Params()) -> "str | bool | None":
    """1h 단기선 저항 테스트 — _line_test를 1h 설정으로 부른다.

    turn1h_require_bearish면 1h 장기까지 하락이어야 한다. **기본은 꺼져
    있다** — ⚡ 게이트가 1h 정배열을 요구하므로 통과 종목의 1h 장기는 거의
    항상 상승이고, 켜 두면 이 표시가 구조적으로 안 붙는다. 꺼진 상태에서는
    '큰 추세는 살아 있는데 1h 단기가 꺾인 눌림'에서 그 단기선을 다시
    건드리거나 뚫는 자리를 잡는다.
    """
    if not params.turn1h_enabled:
        return None
    return _line_test(df1h, params, params.turn1h_bars,
                      params.turn1h_require_bearish)


def resist_test_15m(df15: pd.DataFrame,
                    params: Params = Params()) -> "str | bool | None":
    """15m 단기선 저항 테스트 — 1h과 같은 판정을 한 단계 더 잘게.

    15m 프레임은 이탈 본판정용으로 이미 받아 두므로 **추가 요청이 없다.**
    1h이 '눌림이 돌아서나'를 보면 이건 그 안의 잔 파동을 본다 — 같은
    종목에 1h과 15m이 같이 붙으면 두 눈금이 함께 돌아섰다는 뜻이다.

    창은 turn15m_bars(기본 8봉 = 2시간)다. 스캔이 매시간 도니 4봉이면 겨우
    한 스캔 간격이라, 그 두 배를 둬서 직전 스캔에서 난 사건도 한 번 더 보인다.
    """
    if not params.turn15m_enabled:
        return None
    return _line_test(df15, params, params.turn15m_bars,
                      params.turn15m_require_bearish)


def tracking(df: pd.DataFrame, params: Params = Params()) -> dict | None:
    """현재 상태 스냅샷 — 종가가 ma선 위인지 아래인지.

    track_break_only(기본 켬)면 **지금 ma선 아래인 종목만** 돌려준다 —
    추적 목록도 이탈 조건을 그대로 받는다는 뜻이다. 끄면 감시 창 안의
    전 종목을 선 위/아래 상관없이 상태만 보여준다(예전 동작).
    데이터가 모자라 ma선을 못 구하면 None.
    """
    if len(df) < params.ma:
        return None
    m = sma(df["Close"], params.ma)
    if pd.isna(m.iloc[-1]):
        return None
    close, ma = float(df["Close"].iloc[-1]), float(m.iloc[-1])
    if params.track_break_only and close >= ma:
        return None                  # 선 위로 복귀 — 이탈 상태가 아니다
    return {"label": LABEL, "last_price": close, "ma": ma,
            "above_ma": bool(close >= ma), "ma_period": params.ma,
            "interval": INTERVAL}


def detect(df: pd.DataFrame, symbol: str, params: Params = Params()) -> list[SignalEvent]:
    """마감된 15m OHLC(오름차순, UTC 인덱스)에서 ma선 하향 이탈을 찾는다.

    마지막 grace_bars+1개 봉을 각각 후보로 본다 — 스캔이 1시간 간격이라
    그 사이에 지나간 봉에서 발생한 이탈도 소급해 잡는다.
    중복 발송 방지는 호출 측(state)이 dedup_key로 처리한다.
    """
    n = len(df)
    if n < params.ma + 2:
        return []
    close = df["Close"]
    m = sma(close, params.ma)

    events = []
    for t in range(max(params.ma, n - 1 - params.grace_bars), n):
        if pd.isna(m.iloc[t]) or pd.isna(m.iloc[t - 1]):
            continue
        # 하향 '이탈' — 직전 봉은 선 위(또는 선상), 이번 봉은 선 아래
        if not (close.iloc[t] < m.iloc[t] and close.iloc[t - 1] >= m.iloc[t - 1]):
            continue
        events.append(SignalEvent(
            symbol=symbol,
            signal=NAME,
            bar_time=df.index[t],
            price=float(close.iloc[t]),
            detail={
                "label": LABEL,
                "ma": float(m.iloc[t]),
                "ma_period": params.ma,
                "interval": INTERVAL,
                # 15m봉이라 1h=4봉·4h=16봉. 24h는 스캐너가 티커에서 붙인다
                # (gain_24h) — 캔들 역산보다 지연이 없다.
                "ret_1h": pct_over(close, 4, t),
                "ret_4h": pct_over(close, 16, t),
            },
        ))
    return events

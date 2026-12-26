"""🌱 15분 되돌림(12-06 요청 · 1000XEC) — 15m 장기선(수퍼트렌드 30×6)을 상승 돌파한 뒤 처음 눌리는 자리.

15m 120<240<480 역배열(또는 480만 240 아래 · 120이 막 240 위)인 채로 장기 수트가 하락→상승 돌파한 뒤 24h 안에 1파의
20% 이상 되돌린 첫 봉. 🚀(매물 얇음 · 붕괴방지) 또는 🧱(바로 위 매물벽)만 보낸다. 자세한 조건은 early_pullbacks 설명.

12-26 — 예전 '상승초입'(월 VWAP 밴드 진입 · 💥 거래량 폭증과 그 되돌림 · 3파 확정) 모듈에서 이것만 남겼다(요청).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..indicators import supertrend_full
from . import SignalEvent

NAME = "early_pullback"
CRYPTO_ONLY = True
INTERVAL = "15m"
KLINE_LIMIT = 1000                     # MA480 + 7일 매물 중심까지 + 여유(요청당 상한)


@dataclass(frozen=True)
class Params:
    bear_st: tuple = (30, 6.0)           # 장기 수퍼트렌드 (ATR 기간, 배수)
    grace_bars: int = 4                 # 15m × 4 = 1시간(스캔 주기)
    # 🌱 장기선 돌파 초입 되돌림(12-06 요청) — 15m 120<240<480 역배열 · 장기 수트(30×6)가 상승 돌파한 지
    # early_bars 안 · 1파(돌파 전 24h 최저 → 고점, +early_leg_min 이상)의 early_pullback 이상 되돌린 상태에서
    # 1파 시작부터 누적 CVD(시장가 매수−매도 대금)가 양수인 첫 15m봉. 💥 폭증과 무관하다. None이면 끔.
    # 퍼프 522종 30일(24h $8M+ · 1파 5%+): CVD 양수 587건 1파 고점 돌파 73% · −7% 먼저 40% vs 음수 714건 61% · 47%.
    early_pullback: float | None = None
    early_bars: int = 96
    early_leg_min: float = 0.05
    early_align: tuple = (120, 240, 480)
    # 12-08(요청 · BB) — 역배열이던 게 맨 앞 선(120)만 다음 선(240) 위로 막 올라간 경우도 인정: 최근 이만큼 봉 안에
    # 완전 역배열이었고, 나머지(240<480)는 그대로이며, 120이 240보다 early_align_cross_max 이하로만 위. 0이면 안 본다.
    early_align_grace: int = 0
    early_align_cross_max: float = 0.03
    # 12-12(요청 · BIO) — 120<240이고 480이 240 아래(TAG 모양 · 완전 역배열 아님)도 인정. ⚠️ 표시를 붙인다.
    # 두 달: 🌱 🚀·🧱 하루 +0.7건 · C파 도달 69%(지금과 같음) · 붕괴 33%(지금 26%) · 7일 평균 −0.5%(지금 +1.3%)
    early_align_tag: bool = False
    # 12-12(요청 · BIO) — 그 모양(align_tag)일 때만 🚀·🧱의 '7일 매물 중심 ±9% 밖' 조건을 풀고 ⚠️ 표시.
    # 두 달: 하루 +1.7건 · C파 62% · 붕괴 35% · 7일 평균 +0.4%(완전 역배열까지 풀면 −2.4%라 거기는 안 푼다)
    early_tag_poc7: bool = False
    # 12-15(요청 · LSK) — 🚀·🧱의 '1파 전 박스 36h 이하' 조건을 풀고 길면 ⚠️ 표시. LSK 12-15 23:30 KST는 박스 210h ·
    # ⭐5로 빠졌다(그 뒤 +11%). 두 달: 하루 +2.6건 · 붕괴 ~40% · 7일 평균 ~−1.9%(72h+는 ⭐4+여도 붕괴 66%).
    early_long_box: bool = False
    # 12-08(요청 · BB) — 1파 시작부터 누적 CVD 하한(1파~지금 거래대금 대비 비율). None이면 '> 0'(예전 그대로)
    early_cvd_min_ratio: float | None = None
    early_cvd: bool = True
    # 📦 박스 위험(12-07) — early_box_risk() 5개 중 이만큼 이상이면 안 보낸다. None이면 안 본다.
    early_box_max: int | None = None
    # 🧱 매물벽(12-07 요청 · 제타) — 🚀 조건 중 '바로 위 매물 얇음'만 못 맞춘 ⭐4+도 🧱 표시로 보낸다(거르지 않음).
    # 38일 35건(하루 ~0.9) · 48h 붕괴 63% · 7일 손절 먼저 81% · 평균 −8.4% · 7일 +50% 8% — 뚫으면 크게(제타 +141%)
    early_wall: bool = False
    # 12-08(요청 · BB) — 되돌림이 1파 OB·FVG를 다 뚫어도 🚀·🧱에서 빼지 않고 ⚠️ 표시만. 두 달 12건(하루 ~0.2) ·
    # 48h 붕괴 58% · 7일 손절 먼저 67% · −5.2%(10월 +3.7 · 이후 −8.2) — 약한 자리
    early_zones_warn: bool = False


def _h1(df15: pd.DataFrame) -> pd.DataFrame:
    """15m → 1h. 다 찬 1h봉 + **마지막(진행 중) 1h봉은 지금까지의 15m로**(12-02 · BARD).
    진행 중 1h봉을 버리면 정시 사이 스캔(:30)에서 그 시간 💥가 1h 장기 수트 판정을 못 받아
    다음 정시까지 밀렸다(14:00 💥 → 14:15 되돌림이 15:04에). 과거 봉은 예전과 같다."""
    g = df15.resample("1h")
    h1 = g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    cnt = g["Close"].count()
    keep = cnt == 4
    if len(keep):
        keep.iloc[-1] = cnt.iloc[-1] > 0
    return h1[keep].dropna()


def _st1h_line(df15: pd.DataFrame) -> np.ndarray:
    """15m 봉마다 그 봉이 든 1h봉(진행 중이면 지금까지)의 1h 장기 수트(30×6) 선 값 — 못 재면 NaN."""
    h1 = _h1(df15)
    if len(h1) < 32:
        return np.full(len(df15), np.nan)
    line = supertrend_full(h1, 30, 6.0)["line"]
    return line.reindex(df15.index.floor("1h")).to_numpy(float)


def _st1h_up(df15: pd.DataFrame) -> np.ndarray:
    """15m 봉마다 '그 봉이 든 1h봉(진행 중이면 지금까지)의 1h 장기 수트(30×6)가 상승인가'."""
    h1 = _h1(df15)
    if len(h1) < 32:
        return np.zeros(len(df15), bool)
    d = supertrend_full(h1, 30, 6.0)["dir"]
    return (d.reindex(df15.index.floor("1h")).to_numpy(float) > 0)


DONE_1TO1 = "✅파동완성"
DONE_OVER = "✅파동완성·⛔숏금지"
DONE_MIN, DONE_MAX = 0.786, 1.7     # 12-05 0.9 → 0.786(요청 · TAKE C파 0.90배 → 1:0.786 완성으로 본다)


def _break_start(up1h: np.ndarray | None, w0i: int) -> int | None:
    """1파 시작(w0i) 전 마지막 1h 장기 수트 하락 전환 봉 — 직전 파동은 그 뒤 저점부터 센다(12-02 · BILL)."""
    if up1h is None:
        return None
    flips = np.flatnonzero(up1h[:-1] & ~up1h[1:]) + 1
    flips = flips[flips < w0i]
    return int(flips[-1]) if len(flips) else None


def prior_ext(hi: np.ndarray, lo: np.ndarray, w0i: int, leg: float, lookback: int = 672,
              max_age: int = 192, max_retr: float = 0.786, start: int | None = None) -> float | None:
    """💥 1파가 사실은 **더 큰 흐름의 3파 1:1 완성**인지(11-28 · GUN) — 1파 시작(W0) 전 7일 안의
    최저가 A → 그 뒤 최고가 B를 직전 파동으로 보고, 1파 길이 ÷ (B−A)를 낸다. W0가 A보다 높고
    (B 뒤 23.6%+ 되돌린 2파 저점) 직전 파동이 +5% 이상일 때만, 아니면 None.
    0.9배+면 💥가 직전 파동의 1:1 이상을 채운 자리다(GUN 1.04배 · TAG 1.79배) — 그 되돌림은 진입 자리가
    아니라 "✅파동완성" 알림으로만 낸다. 💥 되돌림 538건(10-07~11-28, 7일)에서 0.9~1.15배 48건은
    3파 확정 50%·1배+ 21%(전체 54%·30%), W0 이탈 50%(전체 41%)."""
    a0 = max(0, w0i - lookback)
    if start is not None:
        # 1h 장기 상승 수트가 깨졌으면 그 전 구조는 무효 — 하락 전환 뒤 저점부터(12-02 · BILL 11-29 저점 → 1.24배).
        # 💥 되돌림 732건 백테스트에서 7일 최저와 ✅·⛔ 성적이 같아(고점돌파 55%·47~50%) 카운팅이 차트에 가까운 쪽으로.
        a0 = max(a0, start)
    if w0i - 3 - a0 <= 4:
        return None
    ai = a0 + int(np.nanargmin(lo[a0:w0i - 3]))
    a, w0 = lo[ai], lo[w0i]
    if not a < w0:
        return None
    bi = ai + int(np.nanargmax(hi[ai:w0i + 1]))
    b = float(hi[bi])
    prior = b - a
    # 2파 되돌림은 B 뒤 실제 최저(B~W0)로 잰다 — W0(💥 전 24h 최저)보다 앞에서 더 깊이 빠졌으면 그게 2파 저점이고,
    # 78.6%를 넘게 빠졌으면 A·B 구조는 깨진 것(12-03 로직 점검)
    w2 = float(np.nanmin(lo[bi:w0i + 1]))
    if prior / a < 0.05 or not 0.236 <= (b - w2) / prior <= max_retr:
        return None
    if w0i - bi > max_age:
        # 직전 고점이 1파 시작보다 2일(192봉) 넘게 앞이면 같은 흐름이 아니다(11-30 · SWARMS 5일 전 고점·72% 되돌림
        # → 그 뒤 2.618형). 💥 되돌림 ✅ 115건 중 2일 안·되돌림 78.6% 이하 75건은 1.618+ 12%, 빠진 40건은 20%.
        return None
    return float(leg / prior)


def inner_ab(hi: np.ndarray, lo: np.ndarray, w0i: int, t: int,
             line1: np.ndarray | None = None, up1h: np.ndarray | None = None) -> tuple[float, float] | None:
    """💥 직전 24h 안(1파 시작 W0 ~ 💥 봉 전)의 A·B — (A 고점, B 저점) 또는 None(12-05 · TAKE).
    A 고점 = W0 뒤 그때까지의 최고가를 새로 쓴 봉 j, B = j 다음 봉 ~ 💥 전 최저가(같은 봉 안 순서는 모르니 j는 뺀다).
    **A가 하락 중인 1h 장기 수트선을 고가로 건드렸고(선 이상)** +5% 이상, B가 A의 38.2%(35%부터)~78.6%를 되돌렸을 때만.
    (1h 장기 수트가 이미 상승인 1파 안의 작은 흔들림 — GUN·BILL·RE·MARSCOIN — 은 A·B로 안 본다.)
    여러 개면 가장 최근 A. 있으면 💥 상승은 C파다 — C 길이는 B부터 잰다.
    TAKE 12-05: 08:00 0.03209 → 10:15 0.06334(하락 1h 장기선 0.0571 돌파) → 10:30 0.05155(37.7%) → 18:00 💥."""
    if line1 is None or up1h is None:
        return None
    w0 = float(lo[w0i])
    best = None
    run = w0
    for j in range(w0i + 1, t - 1):
        if hi[j] <= run:
            continue
        run = float(hi[j])
        a = run
        if a / w0 - 1 < 0.05:
            continue
        b = float(np.nanmin(lo[j + 1:t]))
        if not b > w0:
            continue
        r = (a - b) / (a - w0)
        touched = (not up1h[j]) and not np.isnan(line1[j]) and a >= line1[j]
        if touched and 0.35 <= r <= 0.786:           # 38.2%를 꼬리 오차 감안해 35%부터(TAKE 37.7%)
            best = (a, b)
    return best


def _done_tag(ext: float | None) -> str | None:
    """0.786~1.7배 ✅파동완성(12-05 0.9 → 0.786) — 0.9~1.7배 💥 되돌림 112건은 C파 시작 이탈 46%(전체 42%, 앞/뒤 달 45/46%).
    1.7배 초과 ✅파동완성·⛔숏금지 — 95건 이탈 41%·1배+ 33%로 평범하다(새 큰 파동일 수 있어 숏도 말린다)."""
    if ext is None or ext < DONE_MIN:
        return None
    return DONE_1TO1 if ext <= DONE_MAX else DONE_OVER


# ── 🏆 판정 재료(12-07) — 퍼프 522종 30일(10-28~12-05) 백테스트에서 그대로 옮긴 계산 ──────────────────────


def _vp_bins(hi: np.ndarray, lo: np.ndarray, v: np.ndarray, nb: int) -> tuple:
    """매물대 — 봉마다 거래대금을 고가~저가 구간에 고르게 나눠 쌓는다. (구간 경계 nb+1개, 구간별 거래대금)."""
    ed = np.linspace(np.nanmin(lo), np.nanmax(hi), nb + 1)
    w = np.zeros(nb)
    for h, l, x in zip(hi, lo, v):
        if not (np.isfinite(h) and np.isfinite(l) and np.isfinite(x)):
            continue
        i0 = max(0, int(np.searchsorted(ed, l, "right")) - 1)
        i1 = min(nb - 1, int(np.searchsorted(ed, h, "right")) - 1)
        w[i0:i1 + 1] += x / (i1 - i0 + 1)
    return ed, w


def _burst_supply(df4h: pd.DataFrame | None, at, price: float) -> dict:
    """↩️ 🏆 매물대(12-07) — 알림 봉이 든 4h봉 **전까지**.
    poc30: 30일(180봉) 매물 중심(POC)이 지금가 대비 몇 % 위(음수면 아래) — 크게 간 ↩️는 −2~+2%, 안 오른 건 +17%.
    near30: 30일 매물 중 지금가~+20% 구간 비율 — 🌱 크게 간 건 15~20%, 안 오른 건 33%(🚀 바로 위 얇음).
    mid75: 75일(450봉) 매물 중 지금가 +20~50% 구간 비율 — 크게 간 건 10%, 안 오른 건 23%(🛣️ 길 비어있음).
    못 재면(4h 부족·거래대금 없음) None."""
    out = {"poc30": None, "near30": None, "mid75": None, "tgt1": None, "tgt2": None, "node1": None}
    if df4h is None or len(df4h) == 0 or "QuoteVolume" not in df4h or not price > 0:
        return out
    m = int(np.searchsorted(df4h.index, at, side="right")) - 1
    hi, lo, v = (df4h[k].to_numpy(float) for k in ("High", "Low", "QuoteVolume"))
    for key, nb, bins in (("poc30", 180, 80), ("mid75", 450, 100)):
        if m - nb < 0:
            continue
        ed, w = _vp_bins(hi[m - nb:m], lo[m - nb:m], v[m - nb:m], bins)
        if not w.sum() > 0:
            continue
        mid = (ed[:-1] + ed[1:]) / 2
        if key == "poc30":
            out[key] = float(mid[int(np.argmax(w))] / price - 1)
            out["near30"] = float(w[(mid > price) & (mid <= price * 1.2)].sum() / w.sum())
        else:
            out[key] = float(w[(mid > price * 1.2) & (mid <= price * 1.5)].sum() / w.sum())
    # 🎯 목표 매물대(12-07 요청) — 75일(없으면 30일 이상 있는 만큼) 매물 중 지금가 +5% 위:
    # 1차 = 가장 가까운 큰 마디(최대 마디의 절반 이상) · 2차 = 가장 큰 마디. 🌱 🚀 중앙 +29%·+59%(48h 도달 25%·11%) ·
    # ↩️ 🏆 +7%·+15%(43%·41%)
    a = max(0, m - 450)
    if m - a >= 180:
        ed, w = _vp_bins(hi[a:m], lo[a:m], v[a:m], 100)
        mid = (ed[:-1] + ed[1:]) / 2
        up = mid > price * 1.05
        if w.sum() > 0 and up.any():
            big = np.flatnonzero(up & (w >= 0.5 * w.max()))
            out["tgt1"] = float(mid[big[0]]) if len(big) else None
            out["tgt2"] = float(mid[up][int(np.argmax(w[up]))])
        near = np.flatnonzero((mid > price * 1.02) & (w >= 0.5 * w.max())) if w.sum() > 0 else []
        out["node1"] = float(mid[near[0]]) if len(near) else None
    return out


def _barrier(sup: dict, ob4: float | None, price: float) -> dict:
    """🎯 위 첫 장애물(12-07 요청) — 75일 큰 매물마디(+2% 위 · 최대 마디 절반+)와 안 뚫린 4h 하락 OB 중 가까운 것.
    두 달 검증: 멀수록 7일 최고가 커지고 붕괴가 준다(🌱 🚀 5% 안 +13%·붕괴 22% → 40%+ +42%·6%)."""
    cand = []
    if sup.get("node1") is not None:
        cand.append((float(sup["node1"]), "매물대"))
    if ob4 is not None:
        cand.append((price * (1 + ob4), "4h OB"))
    if not cand:
        return {"bar_px": None, "bar_pct": None, "bar_kind": None}
    px, kind = min(cand)
    return {"bar_px": px, "bar_pct": float(px / price - 1), "bar_kind": kind}


def _qv(df15: pd.DataFrame) -> np.ndarray:
    return (df15["QuoteVolume"] if "QuoteVolume" in df15 else df15["Volume"] * df15["Close"]).to_numpy(float)


def _bear_ob_above(df4h: pd.DataFrame | None, at, price: float, look: int = 450) -> float | None:
    """↩️ 🏆 위 4h 하락 오더블록(12-07) — 알림 봉이 든 4h봉 전까지 75일(450봉) 안, 양봉 뒤 3봉 안에 그 저가 아래로
    종가가 내려가고(2×ATR14 하락) 그 뒤 종가로 고가를 다시 넘지 않은(안 뚫린) 양봉 = 하락 OB. 지금가 +0.3% 위에 있는
    것 중 가장 가까운 OB 하단까지 거리. 없으면 None."""
    if df4h is None or len(df4h) == 0 or not price > 0:
        return None
    end = int(np.searchsorted(df4h.index, at, side="right")) - 1     # 알림 봉이 든 4h봉(진행 중일 수 있다)
    if end < 20:
        return None
    o, h, l, c = (df4h[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    tr = pd.Series(h - l).rolling(14).mean().to_numpy()
    best = None
    for i in range(max(14, end - look), end - 3):
        if not (c[i] > o[i] and l[i] > price * 1.003):
            continue
        nxt = slice(i + 1, i + 4)
        if not (c[nxt] < l[i]).any() or h[i] - np.nanmin(l[nxt]) < 2 * tr[i]:
            continue
        if (c[i + 1:end] > h[i]).any():                                 # 이미 뚫림(완화) — 닫힌 4h봉 종가로만 본다
            continue
        dist = float(l[i] / price - 1)
        best = dist if best is None else min(best, dist)
    return best


def _box_hours(hi: np.ndarray, lo: np.ndarray, w0i: int, width: float = 0.15, cap: int = 2000) -> float:
    """🚀 1파 시작(W0) 전 박스 — W0에서 거꾸로 고가/저가 폭이 width(15%) 안에 머문 시간(h).
    🌱 크게 간 건 ~31h, 안 오른 건 50h, 붕괴는 62h(12-07)."""
    n = 0
    while w0i - n - 1 >= 0 and n < cap:
        a = w0i - n - 1
        if np.nanmax(hi[a:w0i + 1]) / np.nanmin(lo[a:w0i + 1]) - 1 > width:
            break
        n += 1
    return n / 4


def _poc7_vs_low(df15: pd.DataFrame, ti: int, k: int, bars: int = 672, bins: int = 120) -> float | None:
    """🚀 붕괴방지 — 최근 7일(15m 672봉+알림 봉) 매물 중심(POC)이 되돌림 저점 대비 몇 %. ±3% 안이면 박스 한가운데
    (붕괴 56% · 12-07)."""
    hi, lo = (df15[x].to_numpy(float) for x in ("High", "Low"))
    a = max(0, k - bars)
    ed, w = _vp_bins(hi[a:k + 1], lo[a:k + 1], _qv(df15)[a:k + 1], bins)
    if not w.sum() > 0:
        return None
    pb = float(np.nanmin(lo[ti + 1:k + 1])) if k > ti else float(lo[k])
    i = int(np.argmax(w))
    return float((ed[i] + ed[i + 1]) / 2 / pb - 1)


def _zones_all_broken(df15: pd.DataFrame, w0i: int, ti: int, k: int) -> bool:
    """🚀 붕괴방지 — 1파 안 수요 구역(상승 FVG · 장대양봉 앞 마지막 음봉 OB, W0 위) 중 되돌림이 닿은 것이 있고,
    닿은 것 모두를 종가로 뚫었나(12-07 · 롱 −1.5~−2.5%)."""
    o, hi, lo, c = (df15[x].to_numpy(float) for x in ("Open", "High", "Low", "Close"))
    w0 = lo[w0i]
    tr = pd.Series(hi - lo).rolling(14).mean().to_numpy()
    zs = [(i, hi[i - 2], lo[i]) for i in range(w0i + 2, ti + 1) if lo[i] > hi[i - 2]]
    for d in range(max(w0i, 14), ti + 1):
        if c[d] - o[d] >= 1.5 * tr[d]:
            js = [j for j in range(max(0, w0i - 8, d - 8), d) if c[j] < o[j]]
            if js:
                zs.append((d, lo[js[-1]], hi[js[-1]]))
    zs = [z for z in zs if z[1] > w0]
    pb = float(np.nanmin(lo[ti + 1:k + 1])) if k > ti else float(lo[k])
    tapped = [z for z in zs if pb <= z[2]]
    return bool(tapped) and all((c[z[0] + 1:k + 1] < z[1]).any() for z in tapped)


# ROCKET_POC7 0.03 → 0.09(12-07 요청 · 두 달 검증): 되돌림 저점이 7일 매물 중심에서 9%+ 떨어진 것만 —
# 🚀 86→64건 · 7일 손절 먼저 34→27%(10월 29→17 · 기존 36→30) · 롱(먼 목표·7일) +5.98→+6.44%(15일씩 4구간 모두 +)
ROCKET_MIN_SCORE, ROCKET_BOX_H, ROCKET_UP30, ROCKET_POC7 = 3, 36.0, 0.25, 0.09
WALL_UP30_STAR3 = 0.40     # 🧱 ⭐3은 위 매물 40%까지만(12-08 · 38일 ⭐3 & 25~40% 17건 +1.45% · 40%+ 27건 −2.30%)


def early_wall(d: dict, allow_broken: bool = False, allow_poc7: bool = False, allow_long_box: bool = False) -> bool:
    """🌱 🧱 매물벽(12-07 요청) — 박스 짧음 · 7일 매물중심 ±9% 밖 · OB·FVG 다 뚫림 아님인데 바로 위(+20% 안) 30일 매물이
    25% 넘게 깔린 자리 중 ⭐4+(위 매물 얼마든) 또는 ⭐3 & 위 매물 40% 이하(12-08 · 에덴). 🚀에선 빠지지만 표시를 달아 보낸다
    (뚫으면 크게 · 대부분은 막힌다). 38일: 57건(하루 ~1.5) · 48h 붕괴 49% · 7일 손절 먼저 64% · 평균 −4.5%."""
    box, up, poc7 = d.get("box_h"), d.get("up30"), d.get("poc7_low")
    sc = d.get("score") or 0
    return bool((sc >= ROCKET_MIN_SCORE + 1 or (sc >= ROCKET_MIN_SCORE and up is not None and up <= WALL_UP30_STAR3))
                and box is not None and (allow_long_box or box <= ROCKET_BOX_H)
                and up is not None and up > ROCKET_UP30
                and (allow_poc7 or not (poc7 is not None and abs(poc7) <= ROCKET_POC7))
                and (allow_broken or not d.get("zones_broken")))


def early_rocket(d: dict, allow_broken: bool = False, allow_poc7: bool = False,
                 allow_long_box: bool = False) -> bool:
    """🌱 🚀(12-07 요청) — ⭐3+ & 매물대(1파 전 박스 36h 이하 · 30일 매물 중 바로 위 +20% 안 25% 이하) &
    붕괴방지(7일 매물 중심이 되돌림 저점 ±9% 밖 · 1파 OB·FVG 다 뚫림 아님).
    🌱 1,518건(38일): 133건(하루 ~3.5) · 붕괴 25%(전체 46%) · C파 0.618 71% · 1:1 48% · 1.272 32% ·
    롱(1파 시작 손절·고점+5% 익절·48h) +2.22%(4등분 +4.2/+1.6/+2.5/+1.2) · +20% 간 종목 상당수 포함."""
    box, up, poc7 = d.get("box_h"), d.get("up30"), d.get("poc7_low")
    return bool((d.get("score") or 0) >= ROCKET_MIN_SCORE
                and box is not None and (allow_long_box or box <= ROCKET_BOX_H)
                and up is not None and up <= ROCKET_UP30
                and (allow_poc7 or not (poc7 is not None and abs(poc7) <= ROCKET_POC7))
                and (allow_broken or not d.get("zones_broken")))


STAGE = "🌱돌파되돌림"
LABEL = "15분 되돌림"    # 12-11 요청 이름 변경(📦 15분 박스권 돌파와 구분) · 12-07 요청 — 🟢상승초입 칸이 아니라 따로 칸('ABC B파 되돌림'에서 이름 변경 — ↩️ B파 표시와 헷갈림)


def _align_masks(mas: list, grace: int, cross_max: float) -> tuple:
    """(역배열, 막 풀린 역배열) — 역배열: mas[0] < mas[1] < … (NaN이면 False).
    막 풀린 역배열(12-08 · BB): 최근 grace봉 안에 역배열이었고, 맨 앞 선만 다음 선 위로 cross_max 이하로 올라섰으며
    나머지 순서(mas[1] < mas[2] < …)는 그대로. grace 0이면 없음."""
    n = len(mas[0])
    bear = np.ones(n, dtype=bool)
    for a, b in zip(mas, mas[1:]):
        bear &= a < b                            # NaN이면 False — 못 재는 봉은 안 낸다
    soft = np.zeros(n, dtype=bool)
    if grace and len(mas) >= 2:
        rest = np.ones(n, dtype=bool)
        for a, b in zip(mas[1:], mas[2:]):
            rest &= a < b
        recent = pd.Series(bear.astype(float)).rolling(int(grace) + 1, min_periods=1).max().to_numpy() > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            gap = mas[0] / mas[1] - 1
        soft = ~bear & recent & rest & (gap >= 0) & (gap <= cross_max)
    return bear, soft


def early_pullbacks(df15: pd.DataFrame, df4h: pd.DataFrame, symbol: str,
                    params: Params = Params()) -> list[SignalEvent]:
    """🌱 15m 장기선 돌파 초입 되돌림(12-06 · 1000XEC) — 15m early_align(120<240<480) 역배열인 채로 장기 수트
    (bear_st, 30×6)가 하락→상승 돌파한 뒤 early_bars(24h) 안, 1파의 early_pullback(23.6%) 이상 되돌린 상태에서
    1파 시작(돌파 봉까지 24h 최저)부터 누적 CVD가 양수인 첫 15m봉(마지막 grace_bars+1봉 안).
    1파 고점 = 1파 시작부터 지금까지 최고가 — 새 고점이 나오면 되돌림을 다시 센다. 1파 시작을 깨거나
    장기 수트가 다시 꺾이면 그 돌파는 끝. 돌파 하나에 한 번만 낸다."""
    if params.early_pullback is None:
        return []
    has_cvd = "TakerBuyQuote" in df15 and "QuoteVolume" in df15
    if params.early_cvd and not has_cvd:
        return []
    n = len(df15)
    p, m = int(params.bear_st[0]), float(params.bear_st[1])
    if n < max(params.early_align) + 2 or n < p + 98:
        return []
    d = supertrend_full(df15, p, m)["dir"].to_numpy()
    hi, lo, c = (df15[k].to_numpy(float) for k in ("High", "Low", "Close"))
    mas = [df15["Close"].rolling(int(w)).mean().to_numpy() for w in params.early_align]
    bear, soft = _align_masks(mas, params.early_align_grace, params.early_align_cross_max)
    if params.early_align_tag and len(mas) >= 3:
        tag = (mas[0] < mas[1]) & (mas[2] < mas[1]) & ~bear & ~soft   # NaN이면 False
    else:
        tag = np.zeros(n, dtype=bool)
    if has_cvd:
        qv = df15["QuoteVolume"].to_numpy(float)
        cum = np.nancumsum(2 * df15["TakerBuyQuote"].to_numpy(float) - qv)
    win, last = int(params.early_bars), n - 1 - params.grace_bars
    out = []
    for f in np.flatnonzero((d[1:] > 0) & (d[:-1] < 0)) + 1:
        if f < 96 or f + win < last:
            continue
        w0i = f - 96 + int(np.nanargmin(lo[f - 96:f + 1]))
        w0 = float(lo[w0i])
        ti = w0i + int(np.nanargmax(hi[w0i:f + 1]))
        top, inpb = float(hi[ti]), False
        for k in range(f + 1, min(n, f + win + 1)):
            if d[k] < 0 or lo[k] <= w0:
                break
            if hi[k] > top:
                top, ti, inpb = float(hi[k]), k, False
                continue
            leg = top - w0
            if leg / w0 >= params.early_leg_min and lo[k] <= top - params.early_pullback * leg:
                inpb = True
            if not inpb or not (bear[k] or soft[k] or tag[k]):
                continue
            cvd = float(cum[k] - (cum[w0i - 1] if w0i > 0 else 0.0)) if has_cvd else None
            if params.early_cvd:
                if params.early_cvd_min_ratio is None:
                    if not cvd > 0:
                        continue
                elif not cvd / max(float(np.nansum(qv[w0i:k + 1])), 1e-9) >= params.early_cvd_min_ratio:
                    continue
            if k >= last:
                dd = {"label": LABEL, "interval": INTERVAL, "stage": STAGE,
                      "flip_time": df15.index[f].isoformat(), "wave_start": w0, "wave_top": top,
                      "wave1": leg / w0, "retrace": float((top - lo[k]) / leg),
                      "flip_hours": float(k - f) / 4,
                      # 12-07 — 줄에는 이름·거래대금·1h·4h·24h 상승률만(요청). 24h는 티커 값이 있으면 그쪽
                      "ret_1h": float(c[k] / c[k - 4] - 1), "ret_4h": float(c[k] / c[k - 16] - 1),
                      "ret_24h": float(c[k] / c[k - 96] - 1),
                      "w0_time": df15.index[w0i].isoformat(), "top_time": df15.index[ti].isoformat(),
                      "align_soft": bool(soft[k]), "align_tag": bool(tag[k])}
                dd.update(h1_up=bool(_st1h_up(df15)[k]), overhead=_overhead(df15, k))
                sup = _burst_supply(df4h, df15.index[k], float(c[k]))
                dd.update(box_h=_box_hours(hi, lo, w0i), up30=sup["near30"], poc7_low=_poc7_vs_low(df15, ti, k),
                          zones_broken=_zones_all_broken(df15, w0i, ti, k), tgt1=sup["tgt1"], tgt2=sup["tgt2"],
                          alert_price=float(c[k]))
                dd.update(_barrier(sup, _bear_ob_above(df4h, df15.index[k], float(c[k])), float(c[k])))
                if params.early_box_max is not None:
                    # 📦 박스 위험 재료 — 1파 시작 전 7일(672봉) 범위 · 1파 고점이 그 고점 대비 어디 · 1파 동안 CVD 비율
                    p0 = max(0, w0i - 672)
                    if w0i - p0 > 100:
                        ph, pl = float(np.nanmax(hi[p0:w0i])), float(np.nanmin(lo[p0:w0i]))
                        dd.update(range7d=ph / pl - 1, top_vs_7dhi=top / ph - 1)
                    if has_cvd:
                        lq = float(np.nansum(qv[w0i:ti + 1]))
                        if lq > 0:
                            dd["leg_cvd"] = float((cum[ti] - (cum[w0i - 1] if w0i > 0 else 0.0)) / lq)
                if cvd is not None:
                    dd.update(cvd_usd=cvd, cvd_ratio=float(cvd / np.nansum(qv[w0i:k + 1])))
                # 12-07(요청 · SEI) 💥 되돌림과 같은 규칙으로 직전 파동 대비 1파 길이 — 0.786배+면 ✅파동완성 표시만(안 거른다).
                # 24h 안 A·B(돌파 봉 전)가 있으면 1파는 C파, 길이는 B부터.
                up1h = _st1h_up(df15)
                ab = inner_ab(hi, lo, w0i, f, _st1h_line(df15), up1h)
                ext = (float((top - ab[1]) / (ab[0] - w0)) if ab is not None
                       else prior_ext(hi, lo, w0i, leg, start=_break_start(up1h, w0i)))
                dd.update(prior_ext=ext, done_1to1=_done_tag(ext))
                out.append(SignalEvent(symbol=symbol, signal=NAME, bar_time=df15.index[k],
                                       price=float(c[k]), detail=dd))
            break
    return out


def _overhead(df15: pd.DataFrame, k: int, bars: int = 672, up: float = 0.2, bins: int = 120) -> float | None:
    """매물대(볼륨 프로파일) — 최근 bars봉(7일) 가격대별 거래대금 중 지금 종가 위 +up(20%) 구간 비중(12-07).
    봉마다 거래대금을 고가~저가 구간에 고르게 나눠 쌓는다. 못 재면 None."""
    if k + 1 < bars:
        return None
    w = df15.iloc[k - bars + 1:k + 1]
    hi, lo = w["High"].to_numpy(float), w["Low"].to_numpy(float)
    v = (w["QuoteVolume"] if "QuoteVolume" in w else w["Volume"] * w["Close"]).to_numpy(float)
    a, b = np.nanmin(lo), np.nanmax(hi)
    if not b > a:
        return None
    edges = np.geomspace(a, b, bins + 1)
    vol = np.zeros(bins)
    li = np.clip(np.searchsorted(edges, lo, side="right") - 1, 0, bins - 1)
    hj = np.clip(np.searchsorted(edges, hi, side="right") - 1, 0, bins - 1)
    for x, y, q in zip(li, hj, v):
        if q == q:
            vol[x:y + 1] += q / (y - x + 1)
    mids = np.sqrt(edges[:-1] * edges[1:])
    c = float(df15["Close"].iloc[k])
    tot = vol.sum()
    return float(vol[(mids > c) & (mids <= c * (1 + up))].sum() / tot) if tot > 0 else None


# ⭐ 🅱️ 크게 움직일 점수(12-07) — 🅱️ 1,755건(퍼프 30일): 0점 48h +20% 0.7% · 3점 7.1% · 4점+ 14.4% · 5~6점 19~22%
# (앞/뒤 기간 같은 방향). 높을수록 −7% 먼저도 41%→49~53%로 같이 는다 — 방향이 아니라 '크게 움직일' 점수.
EARLY_SCORE_PARTS = (("1파", "wave1", lambda v: v >= 0.10),          # 1파 +10%+
                     ("OI", "oi_leg", lambda v: v >= 0.04),          # 1파 동안 OI(USD) +4%+(12-08 5→4% · 에덴 · 38일: 🚀 +1건)
                     ("4h", "ret_4h", lambda v: v >= 0.03),          # 알림 봉 4h +3%+
                     ("1h장기", "h1_up", lambda v: bool(v)),          # 1h 장기 수트 상승
                     ("매물", "overhead", lambda v: v <= 0.5),        # 위 +20% 매물이 7일 거래대금의 50% 이하
                     ("호가", "ask_thin", lambda v: v <= 0.4))        # +2% 매도 잔량 ≤ 1h 평균 대금 × 0.4


# 📦 박스 위험(12-07) — 🅱️ 1,755건에서 1파 크기를 통제하고도 '48h 1파 시작~1파 고점+5% 사이에 갇힘'이 앞/뒤 기간 모두
# 늘던 조건. 3개+ 237건: 돌파 13%(전체 26%) · 박스 39%(30%) · 붕괴 49%(43%) · 48h +20% 0.4%(5.4%) — 안 보낸다(요청).
EARLY_BOX_PARTS = (("호가두꺼움", "ask_thin", lambda v: v >= 0.8),          # +2% 매도 잔량 ≥ 1h 평균 대금 × 0.8
                   ("모멘텀없음", "ret_4h", lambda v: v <= 0.005),         # 알림 봉 4h +0.5% 이하
                   ("7일폭좁음", "range7d", lambda v: v <= 0.2),           # 1파 시작 전 7일 고저폭 20% 이하
                   ("천장근처", "top_vs_7dhi", lambda v: v >= -0.08),      # 1파 고점이 그 7일 고점의 −8% 안(박스 천장)
                   ("1파매수약함", "leg_cvd", lambda v: v <= 0.01))         # 1파 동안 CVD ÷ 대금 1% 이하


def early_box_risk(d: dict) -> dict:
    """🅱️ 줄 detail로 📦 박스 위험 개수 — 값이 없는 항목은 안 맞은 것으로 센다."""
    hit = [name for name, key, ok in EARLY_BOX_PARTS if d.get(key) is not None and ok(d[key])]
    return {"box_risk": len(hit), "box_parts": hit}


def early_score(d: dict) -> dict:
    """🅱️ 줄 detail로 ⭐ 점수 — 값이 없는 항목(OI·호가 못 받음)은 안 맞은 것으로 센다."""
    hit = [name for name, key, ok in EARLY_SCORE_PARTS if d.get(key) is not None and ok(d[key])]
    return {"score": len(hit), "score_parts": hit, "score_max": len(EARLY_SCORE_PARTS)}



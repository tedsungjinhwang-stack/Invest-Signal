"""바이낸스 USDT 4h 캔들 수집 — 선물(fapi) 우선, 미국 IP에선 현물 미러 폴백.

fapi.binance.com·api.binance.com은 미국 IP(GitHub Actions 러너 포함)에서
HTTP 451로 차단된다. 공식 현물 데이터 미러 data-api.binance.vision은
미국에서도 열려 있어서, source=auto(기본)면 fapi가 막혔을 때 현물 USDT
페어로 자동 전환한다(현물·퍼프 4h 가격은 MA 시그널 용도로는 사실상 동일).
진짜 퍼프 데이터가 필요하면 BINANCE_FAPI_BASE로 프록시를 지정하거나
미국 외 환경에서 실행하면 된다.
"""

import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

FAPI_BASE = "https://fapi.binance.com"
SPOT_MIRROR_BASE = "https://data-api.binance.vision"
# 바이낸스 공식 과거 데이터 저장소(S3) — 미국 IP에서도 접근 가능.
# USDT-M 선물 심볼 폴더 목록으로 '퍼프 상장 여부'를 판별하는 데 쓴다.
DATA_VISION_S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
UM_KLINES_PREFIX = "data/futures/um/monthly/klines/"
KLINE_INTERVAL = "4h"

# 분당 요청 가중치 한도(선물 2400)에 여유를 두고 이 값을 넘으면 잠시 쉰다.
WEIGHT_SOFT_LIMIT = 1800

# 현물 유니버스에서 뺄 스테이블코인(스테이블/스테이블 페어는 시그널 무의미)
STABLE_BASES = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "EUR", "EURI", "AEUR",
                "USDE", "USD1", "XUSD", "BUSD"}


class GeoBlockedError(RuntimeError):
    """미국 등 제한 지역 IP에서 바이낸스가 451을 돌려줄 때."""


def _safe(exc: Exception) -> str:
    """예외 메시지에서 URL 자격증명(user:pass@)을 지운 문자열.

    프록시 연결 실패 예외는 프록시 URL을 통째로 담고 있어서 그대로 찍으면
    BINANCE_PROXY의 아이디·비밀번호가 로그에 남는다. 퍼블릭 레포는 Actions
    로그도 공개되므로(시크릿 자동 마스킹은 값이 정확히 일치할 때만 걸린다)
    로그로 내보내기 전에 여기서 지운다.
    """
    return re.sub(r"(?<=//)[^/\s@]+:[^/\s@]+@", "***:***@", str(exc))


def fapi_base() -> str:
    # GitHub Actions는 미설정 시크릿을 빈 문자열로 넘기므로 빈 값도 기본값 취급
    return (os.environ.get("BINANCE_FAPI_BASE") or FAPI_BASE).rstrip("/")


def _proxies_for(base: str) -> dict | None:
    """fapi 요청만 BINANCE_PROXY(비미국 프록시)로 보낸다.

    현물 미러·S3는 미국에서도 열려 있으므로 직결 유지 — 프록시가 죽어도
    폴백 경로는 영향을 받지 않는다. 형식: http://user:pass@ip:port 또는
    socks5h://user:pass@ip:port.
    """
    p = os.environ.get("BINANCE_PROXY") or None
    if p and base == fapi_base():
        return {"http": p, "https": p}
    return None


def _get(session: requests.Session, base: str, path: str,
         params: dict | None = None, tries: int = 3) -> requests.Response:
    url = f"{base}{path}"
    delay = 1.0
    proxies = _proxies_for(base)
    for attempt in range(1, tries + 1):
        try:
            rsp = session.get(url, params=params, timeout=20, proxies=proxies)
        except requests.RequestException:
            if attempt == tries:
                raise
            time.sleep(delay)
            delay *= 2
            continue
        if rsp.status_code == 451:
            raise GeoBlockedError(
                "바이낸스 API가 이 IP(제한 지역)를 차단했습니다(HTTP 451).")
        if rsp.status_code in (418, 429):        # 레이트리밋 — 쉬고 재시도
            wait = int(rsp.headers.get("Retry-After", "30"))
            time.sleep(min(wait, 120))
            continue
        if rsp.status_code >= 500 and attempt < tries:
            time.sleep(delay)
            delay *= 2
            continue
        rsp.raise_for_status()
        _throttle(rsp)
        return rsp
    raise RuntimeError(f"바이낸스 요청 실패: {path}")


def _throttle(rsp: requests.Response) -> None:
    used = rsp.headers.get("X-MBX-USED-WEIGHT-1M")
    if used and used.isdigit() and int(used) >= WEIGHT_SOFT_LIMIT:
        time.sleep(25)


def usdt_perp_symbols(session: requests.Session,
                      exclude: set[str] | None = None) -> list[str]:
    """거래 중인 전체 USDT 무기한 심볼 (fapi)."""
    info = _get(session, fapi_base(), "/fapi/v1/exchangeInfo").json()
    exclude = exclude or set()
    out = [s["symbol"] for s in info.get("symbols", [])
           if s.get("contractType") == "PERPETUAL"
           and s.get("status") == "TRADING"
           and s.get("quoteAsset") == "USDT"
           and s["symbol"] not in exclude]
    return sorted(out)


def usdt_spot_symbols(session: requests.Session,
                      exclude: set[str] | None = None) -> list[str]:
    """거래 중인 전체 USDT 현물 페어 (vision 미러) — 스테이블 베이스 제외."""
    info = _get(session, SPOT_MIRROR_BASE, "/api/v3/exchangeInfo").json()
    exclude = exclude or set()
    out = [s["symbol"] for s in info.get("symbols", [])
           if s.get("status") == "TRADING"
           and s.get("quoteAsset") == "USDT"
           and s.get("isSpotTradingAllowed", True)
           and s.get("baseAsset") not in STABLE_BASES
           and s["symbol"] not in exclude]
    return sorted(out)


def _parse_s3_listing(text: str) -> tuple[list[str], bool, str | None]:
    """S3 ListObjects XML → (심볼 목록, 다음 페이지 여부, NextMarker)."""
    syms = re.findall(
        r"<Prefix>" + re.escape(UM_KLINES_PREFIX) + r"([^/<]+)/</Prefix>", text)
    truncated = "<IsTruncated>true</IsTruncated>" in text
    m = re.search(r"<NextMarker>([^<]+)</NextMarker>", text)
    return syms, truncated, m.group(1) if m else None


def um_futures_symbols(session: requests.Session) -> set[str]:
    """USDT-M 선물로 상장된 적 있는 심볼 집합 (공식 데이터 저장소 S3 목록).

    fapi가 막힌 미국 IP에서도 접근된다. 상장폐지된 퍼프도 포함되므로
    'ADX처럼 현물 전용인 코인'을 걸러내는 용도로만 쓴다.
    """
    out: set[str] = set()
    marker = None
    for _ in range(20):                 # 안전 상한 — 실제로는 1~2페이지
        params = {"prefix": UM_KLINES_PREFIX, "delimiter": "/"}
        if marker:
            params["marker"] = marker
        rsp = session.get(DATA_VISION_S3, params=params, timeout=20)
        rsp.raise_for_status()
        syms, truncated, marker = _parse_s3_listing(rsp.text)
        out.update(s for s in syms if "_" not in s)   # BTCUSDT_210625 분기물 제외
        if not truncated or not syms:
            break
        if marker is None:              # 델리미터 응답엔 NextMarker가 있지만 방어
            marker = UM_KLINES_PREFIX + syms[-1] + "/"
    if not out:
        raise RuntimeError("퍼프 심볼 목록이 비어 있음")
    return out


def parse_klines(rows: list, now_ms: int | None = None,
                 include_live: bool = False) -> pd.DataFrame:
    """kline 배열 → OHLCV DataFrame(UTC 인덱스).

    기본은 진행 중인 마지막 봉을 버린다(마감 확정 봉만 판정).
    include_live=True면 진행 중 봉도 포함 — 인트라바 판정용.
    """
    if now_ms is None:
        now_ms = int(time.time() * 1000)
    keep = rows if include_live else [r for r in rows if int(r[6]) <= now_ms]   # r[6] = closeTime(ms)
    if not keep:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    cols = {
        "Open": [float(r[1]) for r in keep],
        "High": [float(r[2]) for r in keep],
        "Low": [float(r[3]) for r in keep],
        "Close": [float(r[4]) for r in keep],
        "Volume": [float(r[5]) for r in keep],
    }
    if all(len(r) > 10 for r in keep):
        # 거래대금 · 시장가 매수(테이커) 대금 — 💪매수유지(11-30)
        cols["QuoteVolume"] = [float(r[7]) for r in keep]
        cols["TakerBuyQuote"] = [float(r[10]) for r in keep]
    df = pd.DataFrame(cols, index=pd.to_datetime([int(r[0]) for r in keep], unit="ms", utc=True))
    df.index.name = "OpenTime"
    return df


def resolve_source(session: requests.Session, requested: str,
                   exclude: set[str], log=print) -> tuple[str, list[str]]:
    """설정된 source(auto|fapi|spot_mirror)를 실제 소스+심볼 목록으로 확정.

    auto 모드는 451뿐 아니라 어떤 fapi 실패(타임아웃·연결 리셋 등)에도
    현물 미러로 폴백한다 — 지역 차단이 늘 깔끔한 451로 오지는 않는다.
    """
    if requested in ("auto", "fapi"):
        try:
            syms = usdt_perp_symbols(session, exclude)
            if os.environ.get("BINANCE_PROXY"):
                log("[binance] BINANCE_PROXY 경유로 fapi(선물) 접속 성공")
            return "fapi", syms
        except GeoBlockedError:
            if requested == "fapi":
                raise
            log("[binance] fapi 451 차단 — 현물 미러(data-api.binance.vision)로 폴백")
        except Exception as e:              # noqa: BLE001
            if requested == "fapi":
                raise
            log(f"[binance] fapi 실패({_safe(e)}) — 현물 미러로 폴백")
    syms = usdt_spot_symbols(session, exclude)
    try:
        # 퍼프 상장 이력 없는 현물 전용 코인(ADX 등)은 스캔에서 제외
        perps = um_futures_symbols(session)
        before = len(syms)
        syms = [s for s in syms if s in perps]
        log(f"[binance] 퍼프 미상장 제외: 현물 {before}종 → {len(syms)}종")
    except Exception as e:                  # noqa: BLE001 — 목록 조회 실패가 스캔을 막지 않게
        log(f"[binance] 퍼프 심볼 목록 조회 실패({_safe(e)}) — 현물 전체 스캔")
    return "spot_mirror", syms


# ── 캔들 캐시(10-13) ────────────────────────────────────────────────────────
# 매시간 같은 과거 봉을 처음부터 다시 받지 않는다. 마감된 봉은 바뀌지 않으므로 지난 실행에서
# 받은 봉을 파일로 남겨 두고(load_cache/save_cache — 워크플로가 actions/cache로 이어 준다),
# 다음 실행은 **그 뒤에 생긴 봉 + 진행 중 봉만** 받아 이어 붙인다. 돌려주는 값은 처음부터
# limit개를 받았을 때와 같다(마지막 limit개 · 진행 중 봉 처리 동일).
# 캐시가 없거나(첫 실행·새 종목), 요청 길이보다 짧거나, 빈 구간이 길거나, 이어 붙인 자리가
# 안 맞으면 처음부터 다 받는다.
_STEP_MS = {"1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000,
            "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000, "6h": 21_600_000,
            "8h": 28_800_000, "12h": 43_200_000, "1d": 86_400_000}
TAIL_MAX = 99                   # 이어 받기 요청 상한 — 100 미만이면 가중치 1
_cache: dict[tuple, "np.ndarray"] = {}     # (source, symbol, interval) → 마감된 봉 [open_ms, o, h, l, c, v, close_ms, 거래대금, 테이커 매수 대금]
_cache_lock = threading.Lock()
_cache_on = False
cache_stats = {"tail": 0, "full": 0}


def _rows_arr(rows: list):
    import numpy as np
    if not rows:
        return np.empty((0, 9))
    nan = float("nan")
    return np.array([[float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]),
                      float(r[5]), float(r[6]),
                      float(r[7]) if len(r) > 10 else nan, float(r[10]) if len(r) > 10 else nan]
                     for r in rows])


def _pad9(arr):
    """11-30 전 캐시(7열)는 거래대금·테이커 열을 NaN으로 채운다 — 처음부터 다시 받지 않게."""
    import numpy as np
    if arr.shape[1] >= 9:
        return arr
    return np.hstack([arr, np.full((len(arr), 9 - arr.shape[1]), np.nan)])


def _arr_df(arr, include_live: bool, now_ms: int) -> pd.DataFrame:
    """parse_klines와 같은 결과 — 배열판."""
    arr = _pad9(arr)
    keep = arr if include_live else arr[arr[:, 6] <= now_ms]
    if not len(keep):
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    df = pd.DataFrame({"Open": keep[:, 1], "High": keep[:, 2], "Low": keep[:, 3],
                       "Close": keep[:, 4], "Volume": keep[:, 5],
                       "QuoteVolume": keep[:, 7], "TakerBuyQuote": keep[:, 8]},
                      index=pd.to_datetime(keep[:, 0].astype("int64"), unit="ms", utc=True))
    df.index.name = "OpenTime"
    return df


def load_cache(path: str) -> int:
    """캐시 파일을 읽고 캐시를 켠다. 읽은 항목 수(없거나 깨졌으면 0 — 처음부터 받는다)."""
    import gzip
    import pickle
    global _cache_on
    _cache_on = True
    try:
        with gzip.open(path, "rb") as f:
            got = pickle.load(f)
        if isinstance(got, dict):
            # 11-30 전 캐시(7열 — 거래대금·테이커 매수 대금 없음)는 버리고 처음부터 다시 받는다(요청)
            _cache.update({k: v for k, v in got.items() if getattr(v, "ndim", 0) == 2 and v.shape[1] >= 9})
    except Exception:                           # noqa: BLE001 — 캐시는 없어도 된다
        return 0
    return len(_cache)


def save_cache(path: str) -> int:
    """캐시를 파일로 쓴다. 쓴 항목 수."""
    import gzip
    import pickle
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with _cache_lock:
        snap = dict(_cache)
    tmp = f"{path}.tmp"
    with gzip.open(tmp, "wb", compresslevel=6) as f:
        pickle.dump(snap, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return len(snap)


def _cached_klines(session, base, path, symbol, source, interval, limit, include_live):
    import numpy as np
    step = _STEP_MS[interval]
    key = (source, symbol, interval)
    now_ms = int(time.time() * 1000)
    with _cache_lock:
        old = _cache.get(key)
    if old is not None:
        old = _pad9(old)
    if old is not None and len(old) >= limit - 1:
        missing = int((now_ms - (old[-1, 0] + step)) // step) + 1   # 비는 마감 봉 + 진행 중 봉
        if 0 <= missing <= TAIL_MAX - 2:
            rows = _get(session, base, path, {"symbol": symbol, "interval": interval,
                                              "limit": missing + 2}).json()   # 1봉 겹쳐 받아 이음매 확인
            new = _rows_arr(rows)
            now_ms = int(time.time() * 1000)        # 마감 여부는 응답 받은 뒤 시각으로(parse_klines와 같게)
            if len(new) and new[0, 0] <= old[-1, 0] and np.isin(new[0, 0], old[:, 0]):
                merged = np.vstack([old[old[:, 0] < new[0, 0]], new])
                closed = merged[merged[:, 6] <= now_ms]
                with _cache_lock:
                    _cache[key] = closed[-max(len(old), limit):]
                    cache_stats["tail"] += 1
                return _arr_df(merged[-limit:], include_live, now_ms)
    rows = _get(session, base, path, {"symbol": symbol, "interval": interval,
                                      "limit": limit}).json()
    now_ms = int(time.time() * 1000)
    arr = _rows_arr(rows)
    closed = arr[arr[:, 6] <= now_ms] if len(arr) else arr
    with _cache_lock:
        if old is None or len(closed) >= len(old):
            _cache[key] = closed
        cache_stats["full"] += 1
    return _arr_df(arr, include_live, now_ms)


def klines(session: requests.Session, symbol: str, source: str,
           interval: str = KLINE_INTERVAL, limit: int = 600,
           include_live: bool = False) -> pd.DataFrame:
    """임의 인터벌 캔들 — 4h 시그널 외에 15m 크립토 모멘텀 눌림목/이탈 판정에도 쓴다.

    캐시가 켜져 있으면(load_cache) 지난번 뒤에 생긴 봉만 받아 이어 붙인다 — 결과는 같다.
    """
    if source == "fapi":
        base, path = fapi_base(), "/fapi/v1/klines"
    else:
        base, path = SPOT_MIRROR_BASE, "/api/v3/klines"
    if _cache_on and interval in _STEP_MS and limit <= 1500:
        return _cached_klines(session, base, path, symbol, source, interval, limit,
                              include_live)
    rows = _get(session, base, path,
                {"symbol": symbol, "interval": interval, "limit": limit}).json()
    return parse_klines(rows, include_live=include_live)


def premium_mean(session: requests.Session, symbol: str, source: str, hours: int = 24) -> float | None:
    """최근 hours시간 프리미엄 지수(선물 ÷ 인덱스 − 1) 1h 종가 평균 — 현물 미러 소스면 None(11-28)."""
    if source != "fapi":
        return None
    rows = _get(session, fapi_base(), "/fapi/v1/premiumIndexKlines",
                {"symbol": symbol, "interval": "1h", "limit": hours + 1}).json()
    df = parse_klines(rows)
    return float(df["Close"].tail(hours).mean()) if len(df) else None


def index_klines(session: requests.Session, symbol: str, source: str,
                 interval: str = "5m", limit: int = 30) -> pd.DataFrame | None:
    """선물 인덱스 가격 캔들 — 여러 거래소 **현물** 가격의 가중 평균(현선갭용).

    선물(fapi)에만 있는 값이라 현물 미러 소스면 None.
    """
    if source != "fapi":
        return None
    rows = _get(session, fapi_base(), "/fapi/v1/indexPriceKlines",
                {"pair": symbol, "interval": interval, "limit": limit}).json()
    return parse_klines(rows)


def open_interest_hist(session: requests.Session, symbol: str, source: str,
                       period: str = "5m", limit: int = 60, value: bool = False) -> pd.Series | None:
    """미결제약정(OI, 계약 수) 이력 — 시각(UTC) → OI. 선물(fapi)에만 있어 아니면 None.

    시각은 그 시점의 스냅샷이다(5m면 5분마다). value=True면 계약 수 대신 USD 가치(sumOpenInterestValue).
    """
    if source != "fapi":
        return None
    rows = _get(session, fapi_base(), "/futures/data/openInterestHist",
                {"symbol": symbol, "period": period, "limit": limit}).json()
    if not rows:
        return None
    key = "sumOpenInterestValue" if value else "sumOpenInterest"
    return pd.Series([float(r[key]) for r in rows],
                     index=pd.to_datetime([int(r["timestamp"]) for r in rows], unit="ms",
                                          utc=True)).sort_index()


def ask_depth_usd(session: requests.Session, symbol: str, source: str, pct: float = 0.02) -> float | None:
    """선물 호가창 매도 잔량(USD) — 최우선 매도호가부터 +pct 안. 선물(fapi)만, 아니면 None(12-07 🅱️ 호가 두께)."""
    if source != "fapi":
        return None
    book = _get(session, fapi_base(), "/fapi/v1/depth", {"symbol": symbol, "limit": 1000}).json()
    asks = [(float(p), float(q)) for p, q in book.get("asks") or ()]
    if not asks:
        return None
    lim = asks[0][0] * (1 + pct)
    return float(sum(p * q for p, q in asks if p <= lim))


def klines_4h(session: requests.Session, symbol: str, source: str,
              limit: int = 600, include_live: bool = False) -> pd.DataFrame:
    return klines(session, symbol, source, KLINE_INTERVAL, limit, include_live)


def ticker_24h(session: requests.Session, source: str) -> dict[str, dict]:
    """전 종목 24시간 통계 — 한 번의 요청으로 {심볼: {상승률, 거래대금}}.

    캔들로 24h 상승률을 역산하면 마지막 '마감된' 4h봉 기준이라 최대 4시간
    묵은 값이 된다. 이 엔드포인트는 호출 시점 기준 롤링 24시간이라 주도주
    순위를 실시간으로 매길 수 있다.
    """
    if source == "fapi":
        base, path = fapi_base(), "/fapi/v1/ticker/24hr"
    else:
        base, path = SPOT_MIRROR_BASE, "/api/v3/ticker/24hr"
    out = {}
    for r in _get(session, base, path).json():
        try:
            out[r["symbol"]] = {
                "change_pct": float(r["priceChangePercent"]) / 100,
                "quote_volume": float(r["quoteVolume"]),   # 24h 거래대금(USDT)
                "last": float(r["lastPrice"]),
            }
        except (KeyError, TypeError, ValueError):
            continue
    return out


def fetch_all(session: requests.Session, symbols: list[str], source: str,
              limit: int = 600, pause: float = 0.1,
              log=print, workers: int = 6,
              include_live: bool = False) -> dict[str, pd.DataFrame]:
    """전 심볼 4h 캔들 병렬 수집. 개별 실패는 건너뛰고, 451은 즉시 중단.

    requests.Session은 스레드 간 공유가 안전하지 않아 워커 스레드마다
    세션을 하나씩 만든다(인자로 받은 session은 단일 워커일 때만 사용).
    페이싱: 워커당 요청 뒤 pause씩 쉬므로 워커 6 × klines 가중치 5 기준
    분당 ~1500으로 fapi 한도(2400)에 여유가 있고, 초과 조짐이 보이면
    _throttle이 해당 워커를 재운다.
    """
    out: dict[str, pd.DataFrame] = {}
    failed = []
    workers = max(1, int(workers))
    tls = threading.local()
    sessions, sess_lock = [], threading.Lock()

    def get_session() -> requests.Session:
        if workers == 1:
            return session
        if getattr(tls, "s", None) is None:
            tls.s = requests.Session()
            with sess_lock:
                sessions.append(tls.s)
        return tls.s

    def one(sym: str) -> pd.DataFrame:
        df = klines_4h(get_session(), sym, source, limit, include_live=include_live)
        if pause:
            time.sleep(pause)
        return df

    geo_err = None
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(one, sym): sym for sym in symbols}
            done = 0
            for fut in as_completed(futs):
                sym = futs[fut]
                try:
                    out[sym] = fut.result()
                except GeoBlockedError as e:
                    geo_err = e
                    ex.shutdown(cancel_futures=True)
                    break
                except Exception as e:             # noqa: BLE001 — 종목별 실패는 스캔 전체를 막지 않는다
                    failed.append(sym)
                    log(f"[binance] {sym} 수집 실패: {_safe(e)}")
                done += 1
                if done % 100 == 0:
                    log(f"[binance] {done}/{len(symbols)} 수집")
    finally:
        for s in sessions:
            s.close()
    if geo_err is not None:
        raise geo_err
    if failed:
        log(f"[binance] 실패 {len(failed)}종: {', '.join(failed[:10])}"
            + (" ..." if len(failed) > 10 else ""))
    return out

"""스캔 모드 고르기(12-25) — 외부 크론이 5분마다 불러도 전체 스캔은 30분마다 한 번, 그 사이는 watch(감시 코인만).

  close     전체 · 4h봉이 막 닫힌 시(UTC 0/4/8/12/16/20시)의 앞 30분
  intrabar  전체 · 나머지 시의 앞 30분
  onset     전체 · 뒤 30분(순위표 + 상승초입·숏·박스 등)
  watch     가벼운 확인 · 감시 중인 코인만(scanner.run_watch)

전체 스캔이 끝나면 state/vwap_watch.json에 시각(ts)이 남는다. 그게 25분보다 오래됐거나(크론이 밀린 경우 포함) 정각·30분의
첫 5분이면 전체, 아니면 watch. 크론이 예전처럼 30분마다만 불러도 늘 전체로 돈다. 표준 라이브러리만 쓴다.
"""

import json
import sys
from datetime import datetime, timezone

FULL_EVERY_MIN = 25
SLOT_MIN, SLOT_GAP_MIN = 5, 10


def pick(now: datetime, last_full: datetime | None) -> str:
    age = 10 ** 9 if last_full is None else (now - last_full).total_seconds() / 60
    if age < FULL_EVERY_MIN and not (now.minute % 30 < SLOT_MIN and age >= SLOT_GAP_MIN):
        return "watch"
    if now.minute >= 30:
        return "onset"
    return "close" if now.hour % 4 == 0 else "intrabar"


def last_full(path: str) -> datetime | None:
    try:
        with open(path, encoding="utf-8") as f:
            return datetime.fromisoformat(json.load(f)["ts"])
    except Exception:                           # noqa: BLE001 — 없거나 깨졌으면 전체 스캔
        return None


if __name__ == "__main__":
    print(pick(datetime.now(timezone.utc), last_full(sys.argv[1])))

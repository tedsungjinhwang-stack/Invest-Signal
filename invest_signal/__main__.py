"""CLI 진입점: python -m invest_signal [--mode close|intrabar|onset|watch] [--dry-run]

`--history N`을 주면 스캔하지 않고 최근 발송된 알림 원문 N건을 출력한다.
"""

import argparse
import re
import sys
from datetime import timedelta, timezone

from . import data_binance, scanner, sent_log

KST = timezone(timedelta(hours=9))


def _plain(text: str) -> str:
    """텔레그램 HTML 태그를 벗겨 터미널에서 읽기 좋게."""
    text = re.sub(r'<a href="[^"]*">([^<]*)</a>', r"\1", text)
    return re.sub(r"</?[a-z]+>", "", text)


def show_history(state_path: str, limit: int, raw: bool = False) -> int:
    rows = sent_log.recent(sent_log.default_path(state_path), limit)
    if not rows:
        print("발송 기록 없음 — 아직 알림이 나가지 않았거나 30일이 지나 정리됐다.")
        return 0
    from datetime import datetime
    for i, r in enumerate(rows):
        ts = datetime.fromisoformat(r["ts"]).astimezone(KST)
        head = f"═══ {ts:%Y-%m-%d %H:%M} KST · {r.get('mode', '?')}"
        c = r.get("counts") or {}
        if c:
            head += " · " + " ".join(f"{k} {v}" for k, v in c.items() if v)
        print(head)
        print(r["text"] if raw else _plain(r["text"]))
        if i != len(rows) - 1:
            print()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="invest_signal", description="바이낸스 무기한 신호 스캐너")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--state", default="state/alerts_state.json")
    p.add_argument("--mode", choices=["close", "intrabar", "onset", "watch"], default="intrabar",
                   help="close 4시간 마감(순위표 포함) · intrabar 정시 · onset 30분 · watch 5분마다 숏만 (scripts/pick_mode.py)")
    p.add_argument("--dry-run", action="store_true", help="알림 발송·상태 저장 없이 결과만 출력")
    p.add_argument("--history", nargs="?", type=int, const=5, default=None, metavar="N",
                   help="스캔 대신 최근 발송 알림 N건 출력 (기본 5)")
    p.add_argument("--raw", action="store_true", help="--history에서 HTML 태그 그대로")
    p.add_argument("--kline-cache", default=None, metavar="PATH",
                   help="캔들 캐시 파일 — 지난 실행 뒤에 생긴 봉만 받아 이어 붙인다(결과 동일)")
    args = p.parse_args(argv)
    if args.history is not None:
        return show_history(args.state, args.history, args.raw)
    if args.kline_cache:
        print(f"[cache] 캔들 캐시 {data_binance.load_cache(args.kline_cache)}개 불러옴 — {args.kline_cache}")
    if args.mode == "watch":                    # 캐시는 읽기만 — 저장은 전체 스캔이 한다
        return scanner.run_watch(args.config, args.state, dry_run=args.dry_run)
    try:
        return scanner.run(args.config, args.state, mode=args.mode, dry_run=args.dry_run)
    finally:
        if args.kline_cache:
            st, n = data_binance.cache_stats, data_binance.save_cache(args.kline_cache)
            print(f"[cache] 이어 받기 {st['tail']}회 · 처음부터 {st['full']}회 · {n}개 저장")


if __name__ == "__main__":
    sys.exit(main())

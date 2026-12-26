# Invest-Signal

바이낸스 USDT 무기한 전 종목(대형주 19종 제외)을 GitHub Actions에서 스캔해 텔레그램으로 알린다.

> 2026-12-26에 꺼져 있던 신호(상승초입 · 하따봉 · 급등봉 · 일봉 눌림 · 3파 · 하락 CHoCH · 하락전환 · MSS · 펌핑초기 · 파동),
> ETF·주식 스캔, 커뮤니티 요약을 지웠다. 예전 코드와 분석 기록은 그 전 커밋(`09a12f9`~`830b76b`)에 있다.

## 신호

| 알림 | 파일 | 조건 | 확인 |
|---|---|---|---|
| 🌱 15분 되돌림 | `early_pullback` | 15m 장기선(30×6) 상승 돌파 뒤 첫 눌림 · 🚀 또는 🧱 | 30분 |
| 🚀 모멘텀 눌림목 | `mom_pullback` | 월 VWAP 상단 위 · 파동 +15%↑의 0.236↑ 되돌림 → 세션 VWAP 상단 다시 터치 | 30분 |
| 📦 15분 박스권 돌파 | `box_breakout` | 24h+ 좁은 박스를 거래량 5배로 돌파 | 30분 |
| ⚡ 모멘텀 1h 단기선 | `leader_break` | 24h 상승률 TOP5(10일 안) 종목이 1h 단기선(22×3) 돌파·터치 | 1시간 |
| 📉 세션VWAP 상단 숏 | `vwap_top_short` | TOP5였던(3일) 코인이 1h 단기선을 건드린 뒤 세션 VWAP 상단 터치 | **5분** |
| 📉 파동끝 숏 | `wave_short` | 5파가 역피보 1.13 도달 · RSI 하락 다이버 | 30분 |
| 🚨 세력 이탈 | `whale_exit` | 선물·현물 가격 차(현선갭) 10%↑ 등 | 1시간 |

자세한 조건은 각 파일(`invest_signal/signals/`) 머리말, 값과 백테스트 결과는 `config.yaml` 주석에 있다.
📈 24h 상승률 순위표는 신호 알림마다 맨 아래 붙고, 순위표만 가는 메시지는 4시간에 한 번이다(KST 1·5·9·13·17·21시).

## 실행

외부 크론(cron-job.org)이 5분마다 `scan.yml`의 `workflow_dispatch`를 부른다(`*/5 * * * *`). 모드는 `scripts/pick_mode.py`가 고른다.

| 모드 | 언제 | 하는 일 |
|---|---|---|
| `close` | UTC 0·4·8·12·16·20시 정각 | 전체 + 순위표 |
| `intrabar` | 나머지 정시 | 전체 |
| `onset` | 매시 30분 | ⚡·🚨 빼고 전체 |
| `watch` | 그 사이 5분마다 | 📉 세션VWAP 상단 숏만(상단 터치만 남은 코인) |

`schedule:` 트리거는 쓰지 않는다 — 수십 분씩 밀리고 외부 크론과 겹쳐 알림이 두 번 나갔다.
`scan.yml`을 고쳐 푸시하면 즉시 한 번 돈다.

## 설정

GitHub Secrets — `TELEGRAM_BOT_TOKEN` · `TELEGRAM_CHAT_ID`(필수), `BINANCE_PROXY`(`http://아이디:비밀번호@호스트:포트`) 또는
`BINANCE_FAPI_BASE`. 미국 러너에서는 선물 API가 막혀(451) 둘 중 하나가 없으면 현물 미러로 대신한다.
외부 크론의 GitHub 토큰은 이 저장소의 **Actions: Read and write** 권한 하나면 된다.

`state/` — `alerts_state.json`(보낸 알림 · ⚡ 등재 이력), `sent_log.jsonl`(보낸 원문 500건), `vwap_watch.json`(📉 감시 목록). 봇이 커밋한다.

## 로컬

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python -m invest_signal --dry-run              # 보내지 않고 메시지만 출력 (--mode close|intrabar|onset|watch)
python -m invest_signal --history 5            # 최근 보낸 알림 원문
```

새 신호는 `box_breakout.py`를 본떠 만들고 `scanner.scan`, `notify.SECTIONS`·`TAGS`, `config.yaml`에 등록한다.

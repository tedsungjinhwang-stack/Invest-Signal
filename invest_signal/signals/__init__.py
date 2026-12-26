"""시그널 모듈 — 시그널 하나당 파일 하나.

새 시그널은 box_breakout.py를 본떠 Params와 detect(df15, df4h, symbol, params) -> list[SignalEvent]를 만들고
scanner.scan에 등록한 뒤 notify.SECTIONS·TAGS에 칸 이름과 줄 모양을 적는다.
"""

from dataclasses import dataclass, field

import pandas as pd


@dataclass(frozen=True)
class SignalEvent:
    """시그널 1건 — 어떤 종목의 어떤 봉에서 무슨 시그널이 떴는지."""

    symbol: str
    signal: str                 # 예: "box_breakout"
    bar_time: pd.Timestamp      # 트리거 봉의 시작 시각(UTC)
    price: float                # 트리거 봉 종가
    detail: dict = field(default_factory=dict)

    @property
    def dedup_key(self) -> str:
        """상태 파일에서 중복 알림을 막을 때 쓰는 키.

        단계(눌림목의 대기/타점)가 있으면 키에 포함한다 — 같은 봉이
        인트라바에서 '대기'로 알림된 뒤 마감 때 밴드를 터치해 '타점'이
        되면 그건 새 정보라 다시 알려야 한다.
        """
        base = f"{self.symbol}|{self.signal}|{self.bar_time.isoformat()}"
        stage = self.detail.get("stage")
        return f"{base}|{stage}" if stage else base

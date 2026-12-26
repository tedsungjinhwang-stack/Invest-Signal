"""지표 계산 테스트."""

import numpy as np
import pandas as pd

from invest_signal.indicators import sma


def _df(closes, volumes, start="2025-03-30"):
    idx = pd.date_range(start, periods=len(closes), freq="4h", tz="UTC")
    c = pd.Series([float(x) for x in closes], index=idx)
    return pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c,
                         "Volume": [float(v) for v in volumes]})


def test_sma_basic():
    s = pd.Series([1.0, 2.0, 3.0, 4.0])
    out = sma(s, 2)
    assert pd.isna(out.iloc[0])
    assert out.iloc[1] == 1.5
    assert out.iloc[3] == 3.5


def test_alignment_states():
    from invest_signal.indicators import alignment
    idx = pd.date_range("2025-01-01", periods=600, freq="4h", tz="UTC")
    down = pd.Series(np.linspace(400.0, 100.0, 600), index=idx)
    df_down = pd.DataFrame({"Open": down, "High": down, "Low": down, "Close": down})
    assert alignment(df_down) == "역배열"
    up = pd.Series(np.linspace(100.0, 400.0, 600), index=idx)
    df_up = pd.DataFrame({"Open": up, "High": up, "Low": up, "Close": up})
    assert alignment(df_up) == "정배열"
    assert alignment(df_up.iloc[:100]) is None   # 480선 계산 불가

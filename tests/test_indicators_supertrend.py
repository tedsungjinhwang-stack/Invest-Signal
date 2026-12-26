"""ATR·수퍼트렌드 지표 테스트 — 합성 데이터로 정의를 고정한다."""

import numpy as np
import pandas as pd

from invest_signal.indicators import atr, rma, true_range


def frame(closes, highs=None, lows=None):
    idx = pd.date_range("2025-01-01", periods=len(closes), freq="4h", tz="UTC")
    c = pd.Series([float(x) for x in closes], index=idx)
    h = pd.Series([float(x) for x in (highs if highs is not None else closes)], index=idx)
    lo = pd.Series([float(x) for x in (lows if lows is not None else closes)], index=idx)
    return pd.DataFrame({"Open": c, "High": np.maximum(c, h),
                         "Low": np.minimum(c, lo), "Close": c})


def test_rma_seeds_with_sma_then_smooths():
    """Wilder 평활 — 첫 값은 n개 단순평균, 이후 (prev*(n-1)+x)/n."""
    s = pd.Series([float(i) for i in range(1, 11)])
    out = rma(s, 3)
    assert out.iloc[:2].isna().all()          # n-1개는 아직 값 없음
    assert out.iloc[2] == 2.0                 # (1+2+3)/3
    assert out.iloc[3] == (2.0 * 2 + 4.0) / 3
    assert out.iloc[4] == (out.iloc[3] * 2 + 5.0) / 3


def test_true_range_uses_previous_close():
    df = frame(closes=[10, 12], highs=[10, 13], lows=[10, 11])
    tr = true_range(df)
    assert tr.iloc[1] == 3.0                  # max(13-11, |13-10|, |11-10|) = 3


def test_atr_is_rma_of_true_range():
    rng = np.random.default_rng(0)
    c = 100 + np.cumsum(rng.normal(0, 1, 200))
    df = frame(c, c + 1.0, c - 1.0)
    assert np.allclose(atr(df, 14).dropna(), rma(true_range(df), 14).dropna())

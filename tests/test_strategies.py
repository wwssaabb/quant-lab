"""三策略测试：因子选股 / CTA趋势 / 均值回归。"""
import numpy as np
import pandas as pd
import pytest
from quantlab.strategies.factor import FactorStrategy
from quantlab.strategies.cta import CTAStrategy
from quantlab.strategies.meanrev import MeanReversionStrategy


def make_ohlc(n=300, trend=0.0, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 10 * np.exp(np.cumsum(rng.normal(trend, 0.015, n)))
    return pd.DataFrame({
        "date": dates, "open": close, "high": close * 1.01,
        "low": close * 0.99, "close": close, "volume": rng.integers(1e6, 5e6, n),
    })


def test_factor_ic_and_layers():
    df = make_ohlc()
    # 动量因子：过去20日收益
    df["momentum"] = df["close"].pct_change(20)
    st = FactorStrategy(factor_cols=["momentum"])
    res = st.evaluate(df)
    assert "ic" in res and "icir" in res
    assert "layer_returns" in res and len(res["layer_returns"]) == 5
    assert np.isfinite(res["ic"])


def test_factor_multitest_correction():
    df = make_ohlc()
    df["momentum"] = df["close"].pct_change(20)
    df["vol20"] = df["close"].pct_change().rolling(20).std()
    st = FactorStrategy(factor_cols=["momentum", "vol20"])
    res = st.evaluate(df)
    assert "ic_corrected" in res
    assert set(res["ic_corrected"].keys()) == {"momentum", "vol20"}


def test_cta_signals():
    df = make_ohlc(trend=0.001)
    st = CTAStrategy(fast=5, slow=20)
    sig = st.signals(df)
    assert "signal" in sig.columns and "position" in sig.columns
    assert set(sig["position"].unique()).issubset({0, 1})
    assert sig["position"].notna().all()


def test_meanreversion_signals():
    df = make_ohlc()
    st = MeanReversionStrategy(window=20, entry_z=-2.0, exit_z=0.0)
    sig = st.signals(df)
    assert "zscore" in sig.columns and "position" in sig.columns
    assert set(sig["position"].unique()).issubset({0, 1})
    # 均值回归在超卖时才入场，信号应该稀疏
    assert sig["position"].mean() < 0.5

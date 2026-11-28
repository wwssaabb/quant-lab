"""回测运行器测试：信号->净值闭环、成本计入、合成数据标记。"""
import numpy as np
import pandas as pd
import pytest
from quantlab.runner import run_signal_backtest


def make_df(n=100, with_source=False):
    rng = np.random.default_rng(7)
    close = 10 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)))
    df = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=n), "close": close,
                       "position": np.concatenate([np.zeros(50), np.ones(50)])})
    if with_source:
        df["source"] = "SYNTHETIC"
    return df


def test_runner_produces_nav_and_metrics():
    df = make_df()
    res = run_signal_backtest(df)
    assert len(res["nav"]) == len(df)
    assert "sharpe" in res["metrics"]
    assert res["nav"].iloc[-1] > 0
    assert res["data_quality"] == "REAL"


def test_runner_flags_synthetic():
    df = make_df(with_source=True)
    res = run_signal_backtest(df)
    assert res["data_quality"] == "SYNTHETIC"


def test_runner_accounts_costs():
    # 无交易时净值恒为1（无成本）；有交易时净值含成本
    flat = make_df()
    flat["position"] = 0
    r0 = run_signal_backtest(flat)
    assert r0["nav"].iloc[-1] == pytest.approx(1.0)
    # 一次买入+持有，若价格不变则应因成本略低于1
    flat2 = make_df()
    flat2["close"] = 10.0
    flat2["position"] = 1
    r1 = run_signal_backtest(flat2)
    assert r1["nav"].iloc[-1] < 1.0

"""绩效指标测试。"""
import numpy as np
import pandas as pd
import pytest
from quantlab.engine.metrics import compute_metrics, max_drawdown


def _nav(daily_returns):
    # 净值曲线以 1.0 为基准起点，再逐日累积
    return pd.Series([1.0] + list(np.cumprod(1 + np.asarray(daily_returns))))


def test_max_drawdown_basic():
    nav = pd.Series([1.0, 1.2, 0.9, 1.1, 1.0])
    dd = max_drawdown(nav)
    # 峰值1.2到谷底0.9，回撤25%
    assert dd == pytest.approx(-0.25)


def test_metrics_keys_and_annualization():
    # 252个交易日，每日0.1%收益
    r = pd.Series([0.001] * 252)
    nav = _nav(r)
    m = compute_metrics(r, nav, periods_per_year=252)
    for k in ["total_return", "annual_return", "annual_vol", "sharpe", "max_drawdown", "calmar"]:
        assert k in m
    assert m["total_return"] == pytest.approx(nav.iloc[-1] - 1, rel=1e-6)
    # 年化用几何口径 CAGR：(1+r)^252 - 1
    assert m["annual_return"] == pytest.approx((1.001 ** 252) - 1, rel=1e-6)


def test_sharpe_zero_vol_guard():
    r = pd.Series([0.0] * 10)
    nav = _nav(r)
    m = compute_metrics(r, nav, periods_per_year=252, risk_free_rate=0.0)
    assert np.isfinite(m["sharpe"])

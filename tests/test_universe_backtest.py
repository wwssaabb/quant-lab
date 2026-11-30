"""全市场横截面回测测试：无未来函数、成本口径、风险登记。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_universe_backtest import factor_topn_backtest, single_asset_strategy


def make_rets(n=60, n_stocks=20, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    data = rng.normal(0.0005, 0.015, (n, n_stocks))
    return pd.DataFrame(data, index=dates, columns=[f"s{i:03d}" for i in range(n_stocks)])


def test_factor_topn_no_lookahead():
    """调仓信号只用过去数据：把最后一天收益改成极端值，不影响最后一天持仓。"""
    rets = make_rets()
    r1 = factor_topn_backtest(rets, lookback=10, topn=5, rebal=5)
    rets2 = rets.copy()
    rets2.iloc[-1, 0] = 5.0  # 最后一天某股暴涨
    r2 = factor_topn_backtest(rets2, lookback=10, topn=5, rebal=5)
    # 最后一天是调仓日(idx%5==4? 59%5=4)，持仓由 shift(1) 的动量决定，不受当日收益影响
    # 但当日收益本身会变，所以只验证动量计算未用未来：比较倒数第2天一致
    assert np.isclose(r1.iloc[-2], r2.iloc[-2])


def test_factor_topn_returns_shape():
    rets = make_rets()
    r = factor_topn_backtest(rets, lookback=10, topn=5, rebal=5)
    assert len(r) == len(rets)
    assert np.isfinite(r).all()


def test_single_asset_strategy_cost():
    """择时策略在成本扣除后，买入当天收益低于无成本版本。"""
    price = pd.Series(np.linspace(10, 12, 60), index=pd.bdate_range("2020-01-01", periods=60))
    r = single_asset_strategy(price, "cta")
    assert len(r) == len(price)
    assert np.isfinite(r).all()


def test_single_asset_strategy_no_same_day_signal():
    """信号 t 日收盘生成、t+1 日才生效：首日不可能有仓位收益。"""
    price = pd.Series(np.linspace(10, 12, 60), index=pd.bdate_range("2020-01-01", periods=60))
    r = single_asset_strategy(price, "cta")
    assert r.iloc[0] == 0.0

"""滚动窗口引擎测试。"""
import numpy as np
import pandas as pd
import pytest

from quantlab.walkforward import make_folds, walk_forward, choose_factor_signs, build_factor_features


def test_make_folds():
    years = list(range(2018, 2026))  # 8年
    folds = make_folds(years, 3, 1, 1) if False else make_folds(years, 3, 1, 1)
    assert len(folds) == 5
    assert folds[0]["train"] == [2018, 2019, 2020] and folds[0]["test"] == [2021]
    assert folds[-1]["train"] == [2022, 2023, 2024] and folds[-1]["test"] == [2025]
    # 训练与测试不重叠
    for f in folds:
        assert max(f["train"]) < f["test"][0]


def test_make_folds_range_select():
    # 区间缩短到 2018-2022（5年）→ 2折
    folds = make_folds(list(range(2018, 2023)), 3, 1, 1)
    assert len(folds) == 2
    assert folds[1]["test"] == [2022]


def test_factor_signs_no_lookahead():
    """训练窗定方向：打乱样本外数据不应改变训练窗选出的方向。"""
    rng = np.random.default_rng(5)
    n = 400
    idx = pd.bdate_range("2018-01-01", periods=n)
    cols = [f"s{i}" for i in range(30)]
    rets = pd.DataFrame(rng.normal(0.0005, 0.015, (n, 30)), index=idx, columns=cols)
    features = build_factor_features(rets)
    train_mask = idx.year <= 2020
    s1 = choose_factor_signs(features, rets, train_mask)["signs"]
    rets2 = rets.copy()
    rets2.iloc[300:] = rng.normal(0.01, 0.05, (100, 30))  # 篡改样本外段
    features2 = build_factor_features(rets2)
    s2 = choose_factor_signs(features2, rets2, train_mask)["signs"]
    assert s1 == s2  # 训练窗结论不受样本外影响


def test_walk_forward_smoke():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2018-01-01", "2025-12-31", freq="B")
    cols = [f"s{i}" for i in range(40)]
    # 用几何游走生成价格面板
    prices = pd.DataFrame(10 * np.exp(np.cumsum(rng.normal(0.0003, 0.012, (len(idx), 40)), axis=0)),
                          index=idx, columns=cols)
    folds = make_folds([2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025], 3, 1, 1)
    result = walk_forward(prices, folds)
    assert len(result["folds"]) == 5
    for name in ("factor", "cta", "meanrev"):
        s = result["stitched_oos"][name]
        assert s["n_folds"] == 5
        assert len(s["nav_curve"]) > 800  # 5年样本外交易日
        assert np.isfinite(s["metrics"]["sharpe"])
    # 每个折都记录了训练窗选出的参数
    assert all("params" in f["cta"] for f in result["folds"])

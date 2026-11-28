"""按策略选股测试。"""
import numpy as np
import pandas as pd
import pytest

from quantlab.picker import pick_all, pick_factor, pick_cta, pick_meanrev


def make_panel(n=400, seed=9):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-01", periods=n)
    cols = [f"s{i:03d}" for i in range(60)]
    data = 10 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (n, 60)), axis=0))
    return pd.DataFrame(data, index=idx, columns=cols)


def test_pick_all_structure():
    panel = make_panel()
    out = pick_all(panel, topn=10)
    assert "as_of" in out and "compliance" in out
    assert "不构成投资建议" in out["compliance"]
    assert set(out["strategies"].keys()) == {"factor", "cta", "meanrev"}
    for name, s in out["strategies"].items():
        assert "picks" in s
        assert len(s["picks"]) <= 10


def test_pick_cta_ordering():
    panel = make_panel()
    r = pick_cta(panel, topn=5)
    vals = [p["momentum_60d"] for p in r["picks"]]
    assert vals == sorted(vals, reverse=True)  # 动量从高到低
    assert all(p["ma20"] > p["ma60"] for p in r["picks"])
    assert all(p["momentum_60d"] > 0 for p in r["picks"])


def test_pick_meanrev_threshold():
    panel = make_panel()
    r = pick_meanrev(panel, topn=10)
    assert all(p["zscore"] <= -2.0 for p in r["picks"])
    vals = [p["zscore"] for p in r["picks"]]
    assert vals == sorted(vals)  # Z 从低到高


def test_pick_factor_signals_from_train_only():
    """因子方向只由训练窗决定：篡改最新收益率不影响训练窗 IC。"""
    panel = make_panel()
    r1 = pick_factor(panel, train_years=2, topn=5)
    panel2 = panel.copy()
    panel2.iloc[-1] = panel.iloc[-2].values * 5  # 篡改最新一日
    r2 = pick_factor(panel2, train_years=2, topn=5)
    assert r1["ics"] == r2["ics"]  # 训练窗 IC 不受最新日影响

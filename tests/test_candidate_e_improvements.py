"""候选 E 增量回归：现金替代收益 + 波动率目标（禁杠杆）。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from quantlab.stable.candidate_e import (
    CASH_SOURCE, E_OUT, vol_target_scale, returns_with_cash,
)
from quantlab.stable.candidate_d import ASSETS
from quantlab.stable.research import MACRO_PATH


def _idx(n: int = 120) -> pd.DatetimeIndex:
    return pd.bdate_range("2022-01-01", periods=n)


def test_vol_target_cap_and_monotonic():
    """波动率目标上限 1.0（禁杠杆），高波动期缩放更小。"""
    low = [0.001 if i % 2 == 0 else -0.001 for i in range(60)]
    high = [0.02 if i % 2 == 0 else -0.02 for i in range(60)]
    f = pd.DataFrame({"ret_hs300_close": low + high}, index=_idx())
    s = vol_target_scale(f, target=0.10, window=20)
    assert s.notna().all()
    assert float(s.max()) <= 1.0 + 1e-12
    assert float(s.iloc[-1]) < float(s.iloc[59])
    assert float(s.min()) >= 0.0


def test_zero_risk_weight_earns_cash_carry():
    """风险仓位为零时，组合收益等于现金 carry 扣现金 ETF 交易成本。"""
    idx = _idx(10)
    w = pd.DataFrame(0.0, index=idx, columns=ASSETS)
    rets = pd.DataFrame(0.0, index=idx, columns=ASSETS)
    cash = pd.Series(0.0001, index=idx)
    r, cost = returns_with_cash(w, rets, cash)
    assert float(r.iloc[0]) < 0.0001       # 首日买入现金 ETF 有成本
    assert float(r.iloc[1]) > 0.00009      # 之后纯 carry
    assert float(cost.iloc[0]) > 0.0
    assert float(cost.iloc[1:].abs().sum()) < 1e-12


def test_cash_series_aligned_and_clean():
    """现金替代序列已对齐 A 股日历，且无极端跳空。"""
    panel = pd.read_parquet(MACRO_PATH)
    assert CASH_SOURCE in panel.columns
    assert panel[CASH_SOURCE].notna().all()
    daily = panel[CASH_SOURCE].pct_change().dropna()
    assert float(daily.abs().max()) < 0.005
    assert float((1 + daily).prod() ** (252 / len(daily)) - 1) > 0


def test_ablation_improves_over_baseline():
    """两项增量应改善 OOS Calmar，且样本外使用次数如实登记。"""
    j = json.loads(E_OUT.read_text(encoding="utf-8"))
    assert set(j["ablation"]) == {"baseline", "cash_only", "vol_only", "both"}
    base = j["ablation"]["baseline"]["metrics"]
    final = j["ablation"]["both"]["metrics"]
    assert final["calmar"] > base["calmar"]
    assert final["sharpe"] > base["sharpe"]
    assert final["max_drawdown"] > base["max_drawdown"]  # 回撤绝对值更小
    assert j["meta"]["oos_usage"] == 4
    assert j["meta"]["vol_target"]["cap"] == 1.0
    assert j["meta"]["vol_target"]["in_grid"] is False

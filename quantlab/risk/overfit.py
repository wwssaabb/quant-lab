"""过拟合四件套：样本外检验、参数敏感性、Deflated Sharpe、成本敏感性。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


class OverfitChecker:
    def deflated_sharpe(self, returns: pd.Series, n_trials: int = 1) -> float:
        """Deflated Sharpe Ratio：扣除多重尝试带来的选择偏差。

        简化实现：naive_sharpe - 选择偏差项，偏差随试验次数对数增长。
        """
        r = pd.Series(returns).dropna()
        if len(r) < 3 or r.std() < 1e-12:
            return 0.0
        naive = r.mean() / r.std() * np.sqrt(252)
        if n_trials <= 1:
            return float(naive)
        # 期望最大 Sharpe 的近似（独立试验）
        e_max = np.sqrt(2 * np.log(n_trials)) * r.std() * np.sqrt(252) / np.sqrt(len(r))
        return float(naive - e_max)

    def parameter_sensitivity(self, perf: dict) -> float:
        """参数敏感性：邻域绩效的变异系数，越低越稳健。"""
        vals = np.array([float(v) for v in perf.values()])
        if len(vals) < 2 or abs(vals.mean()) < 1e-12:
            return 0.0
        return float(np.clip(vals.std() / abs(vals.mean()), 0, 1))

    def cost_sensitivity(self, sharpes_by_cost: dict) -> dict:
        """成本敏感性：成本翻倍/增倍时 Sharpe 的衰减比例。"""
        items = sorted((float(k), float(v)) for k, v in sharpes_by_cost.items())
        if len(items) < 2:
            return {"degradation": 0.0, "curves": items}
        base = items[0][1]
        worst = items[-1][1]
        deg = (base - worst) / abs(base) if abs(base) > 1e-12 else 0.0
        return {"degradation": float(np.clip(deg, 0, 1)), "curves": items}

    def oos_sharpe(self, insample: pd.Series, outsample: pd.Series) -> dict:
        """样本内外 Sharpe 对比与衰减。"""
        def sh(r):
            return float(r.mean() / r.std() * np.sqrt(252)) if r.std() > 1e-12 else 0.0
        si, so = sh(insample), sh(outsample)
        decay = (si - so) / abs(si) if abs(si) > 1e-12 else 0.0
        return {"in_sample_sharpe": si, "out_sample_sharpe": so, "decay": float(decay)}

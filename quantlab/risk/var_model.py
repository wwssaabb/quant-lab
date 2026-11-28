"""尾部风险：历史模拟 VaR / CVaR。"""
from __future__ import annotations

import numpy as np
import pandas as pd


class VarModel:
    def compute(self, returns: pd.Series, confidence: float = 0.95) -> dict:
        r = pd.Series(returns).dropna()
        if len(r) < 10:
            return {"var_95": 0.0, "cvar_95": 0.0}
        q = float(np.quantile(r, 1 - confidence))
        tail = r[r <= q]
        cvar = float(tail.mean()) if len(tail) else q
        key = f"var_{int(confidence * 100)}"
        ckey = f"cvar_{int(confidence * 100)}"
        return {key: q, ckey: cvar}

"""成本模型：口径来自 config/params.json，禁止硬编码。

佣金：万2.5双边，最低5元每笔。
印花税：万5，仅卖出。
滑点：万2，双边；冲击成本已并入滑点不单独建模。
"""
from __future__ import annotations

import json
from pathlib import Path

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "params.json"


def load_params(path: str | Path | None = None) -> dict:
    p = Path(path) if path else _CONFIG_PATH
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


class CostModel:
    def __init__(self, params: dict | None = None):
        cfg = (params or load_params())["costs"]
        self.commission_rate = cfg["commission_rate"]
        self.commission_min = cfg["commission_min"]
        self.stamp_tax_rate = cfg["stamp_tax_rate"]
        self.slippage_rate = cfg["slippage_rate"]

    def commission(self, turnover: float) -> float:
        return max(turnover * self.commission_rate, self.commission_min)

    def stamp_tax(self, turnover: float, is_sell: bool) -> float:
        return turnover * self.stamp_tax_rate if is_sell else 0.0

    def slippage_cost(self, turnover: float) -> float:
        return turnover * self.slippage_rate

    def total_cost(self, turnover: float, is_sell: bool) -> dict:
        comm = self.commission(turnover)
        tax = self.stamp_tax(turnover, is_sell)
        slip = self.slippage_cost(turnover)
        return {
            "commission": comm,
            "stamp_tax": tax,
            "slippage": slip,
            "total": comm + tax + slip,
        }

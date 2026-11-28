"""事件驱动回测引擎（单标的账户模型，多标的策略在策略层组合调用）。

约束：无杠杆、无做空——买入总额不得超过可用现金，卖出不得超过持仓。
成本口径来自 CostModel，与 config/params.json 逐项一致。
"""
from __future__ import annotations

import pandas as pd

from .costs import CostModel


class BacktestEngine:
    def __init__(self, initial_capital: float = 100000.0, cost_model: CostModel | None = None):
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.position = 0
        self.cost = cost_model or CostModel()
        self.trades: list[dict] = []
        self.equity_curve: list[dict] = []

    def can_buy(self, amount: float, price: float) -> bool:
        if amount <= 0 or price <= 0:
            return False
        shares = int(amount // price)
        if shares <= 0:
            return False
        turnover = shares * price
        fee = self.cost.total_cost(turnover, is_sell=False)["total"]
        return turnover + fee <= self.cash + 1e-9

    def can_sell(self, shares: int) -> bool:
        return 0 < shares <= self.position

    def buy(self, price: float, shares: int, date=None) -> bool:
        if shares <= 0 or price <= 0:
            return False
        turnover = shares * price
        fee = self.cost.total_cost(turnover, is_sell=False)["total"]
        if turnover + fee > self.cash + 1e-9:
            return False  # 无杠杆
        self.cash -= turnover + fee
        self.position += shares
        self.trades.append({"date": date, "side": "buy", "price": price, "shares": shares, "fee": fee})
        return True

    def sell(self, price: float, shares: int, date=None) -> bool:
        if not self.can_sell(shares):
            return False  # 无做空
        turnover = shares * price
        fee = self.cost.total_cost(turnover, is_sell=True)["total"]
        self.cash += turnover - fee
        self.position -= shares
        self.trades.append({"date": date, "side": "sell", "price": price, "shares": shares, "fee": fee})
        return True

    def mark_to_market(self, price: float, date=None) -> float:
        equity = self.cash + self.position * price
        self.equity_curve.append({"date": date, "equity": equity, "cash": self.cash, "position": self.position})
        return equity


def rolling_windows(years: list, train_years: int = 3, test_years: int = 1, step_years: int = 1) -> list[dict]:
    """生成滚动窗口：train_years 训练 -> test_years 样本外测试，窗口逐年滚动。

    入参 years 为按时间升序的年度序列（如年度标签列表）。
    """
    ys = list(years)
    windows = []
    i = 0
    while i + train_years + test_years <= len(ys):
        train = ys[i:i + train_years]
        test = ys[i + train_years:i + train_years + test_years]
        windows.append({"train": train, "test": test})
        i += step_years
    return windows

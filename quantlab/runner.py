"""策略回测运行器：把策略信号接入回测引擎，产出净值/指标/仓位序列。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine.backtest import BacktestEngine
from .engine.metrics import compute_metrics
from .engine.costs import load_params


def run_signal_backtest(
    df: pd.DataFrame,
    signal_col: str = "position",
    initial_capital: float | None = None,
) -> dict:
    """把 0/1 仓位信号接到事件驱动引擎，逐日盯市。

    signal=1 表示满仓持有，signal=0 表示空仓；无杠杆无做空。
    """
    params = load_params()
    capital = float(initial_capital or params["capital"]["initial"])
    engine = BacktestEngine(initial_capital=capital)
    price_col = "close"
    position_state = 0
    daily_returns = []

    for i, row in df.iterrows():
        price = float(row[price_col])
        target = int(row[signal_col]) if signal_col in row and np.isfinite(row[signal_col]) else 0
        if target == 1 and position_state == 0:
            # 用当前全部现金按收盘价买入（整数股）
            shares = int(engine.cash // (price * (1 + engine.cost.commission_rate + engine.cost.slippage_rate)))
            engine.buy(price, shares, date=row.get("date"))
            position_state = 1 if shares > 0 else 0
        elif target == 0 and position_state == 1:
            engine.sell(price, engine.position, date=row.get("date"))
            position_state = 0
        equity = engine.mark_to_market(price, date=row.get("date"))
        daily_returns.append(equity)

    equity = pd.Series(daily_returns, index=df.index)
    nav = equity / capital
    rets = nav.pct_change().fillna(0.0)
    metrics = compute_metrics(rets, nav)
    is_synthetic = "source" in df.columns and (df["source"] == "SYNTHETIC").any()
    return {
        "nav": nav, "returns": rets, "metrics": metrics,
        "trades": engine.trades,
        "data_quality": "SYNTHETIC" if is_synthetic else "REAL",
    }

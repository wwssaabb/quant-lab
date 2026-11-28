"""绩效指标：净值、年化、波动、Sharpe、最大回撤、Calmar。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def max_drawdown(nav: pd.Series) -> float:
    """最大回撤（负值），如 -0.25 表示回撤25%。"""
    running_max = nav.cummax()
    drawdown = nav / running_max - 1.0
    return float(drawdown.min())


def compute_metrics(
    daily_returns: pd.Series,
    nav: pd.Series | None = None,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
) -> dict:
    r = pd.Series(daily_returns).dropna()
    if nav is None:
        nav = (1 + r).cumprod()
    total_return = float(nav.iloc[-1] / nav.iloc[0] - 1) if len(nav) > 1 else 0.0
    n = len(r)
    years = n / periods_per_year if n else 1.0
    annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 and (1 + total_return) > 0 else 0.0
    excess = r - risk_free_rate / periods_per_year
    vol = float(excess.std()) * np.sqrt(periods_per_year) if n > 1 else 0.0
    sharpe = float(excess.mean() / excess.std() * np.sqrt(periods_per_year)) if n > 1 and excess.std() > 1e-12 else 0.0
    mdd = max_drawdown(nav)
    calmar = annual_return / abs(mdd) if mdd < 0 else 0.0
    return {
        "total_return": total_return,
        "annual_return": float(annual_return),
        "annual_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "calmar": float(calmar),
        "n_days": n,
        "years": years,
    }

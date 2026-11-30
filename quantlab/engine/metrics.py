"""绩效指标：净值、年化、波动、Sharpe、最大回撤、Calmar、交易级期望收益。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def max_drawdown(nav: pd.Series) -> float:
    """最大回撤（负值），如 -0.25 表示回撤25%。"""
    running_max = nav.cummax()
    drawdown = nav / running_max - 1.0
    return float(drawdown.min())


def compute_trade_metrics(
    daily_returns: pd.Series,
    positions: pd.Series,
    periods_per_year: int = 252,
    bootstrap: int = 1000,
    seed: int = 42,
) -> dict:
    """按完整交易(entry→exit)计算胜率、盈亏比与期望收益。

    daily_returns 必须是已扣成本的日收益；positions 是当日持仓(0/1)。
    一段持仓从 0→1 开始，到 1→0 结束；期末未平仓按收盘价标记平仓。
    期望收益 = 胜率×平均盈利 − 败率×平均亏损，并给 bootstrap 95% 置信区间。
    """
    r = pd.Series(daily_returns).fillna(0.0).to_numpy(dtype=float)
    p = pd.Series(positions).fillna(0.0).to_numpy(dtype=float)
    n = min(len(r), len(p))
    r, p = r[:n], p[:n]
    trades: list[float] = []
    in_trade = False
    seg = 0.0
    for i in range(n):
        if p[i] > 0.5:
            if not in_trade:
                in_trade, seg = True, 0.0
            seg = (1.0 + seg) * (1.0 + r[i]) - 1.0
            if i == n - 1 or p[i + 1] <= 0.5:
                trades.append(float(seg))
                in_trade = False
    if not trades:
        return {
            "n_trades": 0, "trades_per_year": 0.0,
            "win_rate": 0.0, "loss_rate": 0.0,
            "avg_win": 0.0, "avg_loss": 0.0,
            "expectancy": 0.0, "expectancy_ci_low": 0.0, "expectancy_ci_high": 0.0,
            "expectancy_annualized": 0.0, "profit_factor": 0.0,
        }

    arr = np.asarray(trades, dtype=float)
    wins = arr[arr > 0]
    losses = np.abs(arr[arr < 0])
    win_rate = len(wins) / len(arr)
    loss_rate = len(losses) / len(arr)
    avg_win = float(wins.mean()) if len(wins) else 0.0
    avg_loss = float(losses.mean()) if len(losses) else 0.0
    expectancy = win_rate * avg_win - loss_rate * avg_loss

    def _exp(sample: np.ndarray) -> float:
        w = sample[sample > 0]
        l = np.abs(sample[sample < 0])
        return (len(w) / len(sample)) * (w.mean() if len(w) else 0.0) - \
               (len(l) / len(sample)) * (l.mean() if len(l) else 0.0)

    rng = np.random.default_rng(seed)
    boot = np.array([_exp(rng.choice(arr, size=len(arr), replace=True)) for _ in range(bootstrap)])
    years = n / periods_per_year if n else 1.0
    return {
        "n_trades": int(len(arr)),
        "trades_per_year": float(len(arr) / years) if years > 0 else 0.0,
        "win_rate": float(win_rate),
        "loss_rate": float(loss_rate),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "expectancy": float(expectancy),
        "expectancy_ci_low": float(np.percentile(boot, 2.5)),
        "expectancy_ci_high": float(np.percentile(boot, 97.5)),
        "expectancy_annualized": float(expectancy * len(arr) / years) if years > 0 else 0.0,
        "profit_factor": float(wins.sum() / losses.sum()) if losses.sum() > 0 else float("inf"),
    }


def compute_metrics(
    daily_returns: pd.Series,
    nav: pd.Series | None = None,
    periods_per_year: int = 252,
    risk_free_rate: float = 0.0,
    positions: pd.Series | None = None,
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
    out = {
        "total_return": total_return,
        "annual_return": float(annual_return),
        "annual_vol": vol,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "calmar": float(calmar),
        "n_days": n,
        "years": years,
    }
    if positions is not None:
        out.update(compute_trade_metrics(daily_returns, positions, periods_per_year))
    return out

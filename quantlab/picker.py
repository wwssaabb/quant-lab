"""按策略选股：在最新交易日截面上输出各策略的信号清单（研究用途）。

合规边界：仅展示策略信号与打分，不构成投资建议、不提供买卖点、不承诺收益。
多因子：训练窗定因子方向 -> 最新截面综合打分 TopN。
CTA：个股双均线(20/60) + 60日动量 > 0 -> 趋势信号。
均值回归：个股 20 日 Z-Score <= -2 -> 超卖信号（仅做多口径）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .walkforward import (
    FACTOR_WINDOW, IC_MIN, build_factor_features, choose_factor_signs,
    _year_mask,
)


def _latest_signals(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """返回最新截面数据表与日期。"""
    latest = panel.index.max()
    close = panel.iloc[-1]
    valid = close.notna()
    return pd.DataFrame({"close": close[valid]}), latest


def pick_factor(panel: pd.DataFrame, train_years: int = 3, topn: int = 20) -> dict:
    """多因子选股：训练窗定方向，最新截面按综合得分选 TopN。"""
    rets = panel.pct_change().clip(-0.11, 0.11)
    features = build_factor_features(rets)
    years = sorted(set(panel.index.year))
    train = years[-train_years - 1:-1] if len(years) > train_years else years[:-1]
    tr_mask = _year_mask(rets.index, train)
    fs = choose_factor_signs(features, rets, tr_mask)
    active = [n for n, s in fs["signs"].items() if s != 0]
    if not active:
        return {"strategy": "factor", "train_years": train, "signs": fs["signs"],
                "ics": fs["ics"], "picks": [], "note": "训练窗无显著因子，本期无信号"}
    score = sum(features[n] * fs["signs"][n] for n in active) / len(active)
    latest_score = score.iloc[-1].dropna()
    top = latest_score.nlargest(min(topn, len(latest_score)))
    picks = []
    for sym, sc in top.items():
        picks.append({
            "symbol": sym,
            "score": round(float(sc), 4),
            "reversal_z": round(float(features["reversal"].iloc[-1].get(sym, np.nan)), 4),
            "lowvol_z": round(float(features["lowvol"].iloc[-1].get(sym, np.nan)), 4),
            "momentum_z": round(float(features["momentum"].iloc[-1].get(sym, np.nan)), 4),
        })
    return {"strategy": "factor", "train_years": train, "signs": fs["signs"],
            "ics": {k: round(v, 4) for k, v in fs["ics"].items()},
            "active_factors": active, "picks": picks}


def pick_cta(panel: pd.DataFrame, topn: int = 20) -> dict:
    """CTA 趋势：个股 MA20>MA60 且 60日动量>0，按动量强度排序。"""
    close = panel.iloc[-1]
    ma20 = panel.rolling(20).mean().iloc[-1]
    ma60 = panel.rolling(60).mean().iloc[-1]
    mom60 = panel.iloc[-1] / panel.iloc[-61] - 1 if len(panel) > 61 else pd.Series(dtype=float)
    signal = (ma20 > ma60) & (mom60 > 0)
    candidates = mom60[signal.fillna(False)].dropna().nlargest(topn)
    picks = []
    for sym, m in candidates.items():
        picks.append({"symbol": sym, "momentum_60d": round(float(m), 4),
                      "ma20": round(float(ma20[sym]), 3), "ma60": round(float(ma60[sym]), 3)})
    return {"strategy": "cta", "n_signals": int(signal.fillna(False).sum()),
            "params": "MA20/MA60 + 60日动量>0", "picks": picks}


def pick_meanrev(panel: pd.DataFrame, topn: int = 20, window: int = 20, entry_z: float = -2.0) -> dict:
    """均值回归：个股 20 日 Z-Score <= -2（超卖），按 Z 从低到高排序。"""
    ma = panel.rolling(window).mean().iloc[-1]
    std = panel.rolling(window).std().iloc[-1]
    close = panel.iloc[-1]
    z = (close - ma) / std.replace(0, np.nan)
    candidates = z[z <= entry_z].dropna().nsmallest(topn)
    picks = []
    for sym, zv in candidates.items():
        picks.append({"symbol": sym, "zscore": round(float(zv), 4),
                      "ma20": round(float(ma[sym]), 3), "close": round(float(close[sym]), 3)})
    return {"strategy": "meanrev", "n_signals": int((z <= entry_z).sum()),
            "params": f"Z{window} <= {entry_z}", "picks": picks}


def pick_all(panel: pd.DataFrame, topn: int = 20) -> dict:
    """三策略最新截面选股汇总。"""
    latest = panel.index.max()
    out = {
        "as_of": str(pd.Timestamp(latest).date()),
        "universe_size": int(panel.iloc[-1].notna().sum()),
        "compliance": "仅为策略信号研究输出，不构成投资建议、不是买卖点、不承诺收益",
        "strategies": {},
    }
    for name, fn in (("factor", pick_factor), ("cta", pick_cta), ("meanrev", pick_meanrev)):
        try:
            out["strategies"][name] = fn(panel, topn=topn)
        except Exception as e:
            out["strategies"][name] = {"strategy": name, "error": f"{type(e).__name__}: {e}", "picks": []}
    return out

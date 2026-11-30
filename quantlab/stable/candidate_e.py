"""候选 E：带波动率刹车的跨资产趋势轮动（训练窗选参，样本外一次检验）。

预注册假设：高波动阶段把总仓位减半，可在不牺牲太多收益的前提下进一步压低回撤，
改善 Calmar / Sharpe。所有参数（含是否启用刹车、阈值分位）只在训练窗内按 Calmar 选。

2026-11-30 增量（两项固定规则，不扩大参数网格）：
1. 现金替代收益：空仓/剩余仓位按 511880 货币 ETF 前复权日收益计 carry，
   现金 ETF 换手按基金口径计佣金与滑点（免印花税）。
2. 波动率目标：按 40 日实现波动把风险仓位缩放至年化目标 10%，
   由于禁止杠杆，缩放系数上限为 1.0；替代原二值刹车，不再叠加。

消融实验 baseline / cash_only / vol_only / both 各自独立训练窗选参、样本外一次检验。
样本外使用次数从 3 增至 4（本次为同一 OOS 区间的再次检验，如实登记）。
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from quantlab.engine.metrics import compute_metrics
from .research import (
    MACRO_PATH, OUT, CAPITAL, CM, build_features, make_folds, macro_gates,
    returns_from_weights, trade_cost, random_path_check,
)
from .candidate_d import ASSETS, precompute

E_OUT = OUT.parent / "stable_candidate_e.json"
LOOKBACKS = (120, 180, 250)
REBALS = (10, 20)
MACRO_OPTIONS = (True, False)
VOL_WINDOWS = (20, 40)
VOL_PCTS = (None, 70, 80, 90)
VOL_TARGET = 0.10          # 年化目标波动，固定规则，不进参数网格
VOL_TARGET_WINDOW = 40     # 实现波动窗口，固定规则
CASH_SOURCE = "cash_etf_close"


# ---------- 增量组件 ----------

def vol_target_scale(f: pd.DataFrame, target: float = VOL_TARGET,
                     window: int = VOL_TARGET_WINDOW) -> pd.Series:
    """按实现波动缩放风险仓位；cap=1.0，禁止杠杆。"""
    vol = f["ret_hs300_close"].rolling(window).std() * np.sqrt(252.0)
    scale = (target / vol.replace(0, np.nan)).clip(upper=1.0)
    return scale.fillna(1.0).clip(lower=0.0, upper=1.0)


def returns_with_cash(weights: pd.DataFrame, rets: pd.DataFrame, cash_ret: pd.Series,
                      capital: float = CAPITAL, mult: float = 1.0) -> tuple[pd.Series, pd.Series]:
    """风险资产权重 + 剩余现金权重 的日收益与成本序列。

    weights 为已滞后、当日生效的风险资产权重；现金权重 = 1 - 风险权重之和。
    风险资产按股票口径（含卖出印花税），现金 ETF 按基金口径（免印花税）。
    """
    delta = weights.diff().fillna(weights)
    buy_risk = delta.clip(lower=0).sum(axis=1)
    sell_risk = (-delta).clip(lower=0).sum(axis=1)
    cash_w = 1.0 - weights.sum(axis=1)
    cash_delta = cash_w.diff().fillna(cash_w)
    buy_cash = cash_delta.clip(lower=0)
    sell_cash = (-cash_delta).clip(lower=0)
    cost_risk = pd.Series(
        [trade_cost(b, s, capital, CM, mult) for b, s in zip(buy_risk, sell_risk)],
        index=weights.index,
    )
    cost_cash = pd.Series(
        [mult * (CM.commission_ratio(b, capital) + CM.commission_ratio(s, capital)
                 + (b + s) * CM.slippage_rate)
         for b, s in zip(buy_cash, sell_cash)],
        index=weights.index,
    )
    gross = (weights * rets.fillna(0.0)).sum(axis=1) + cash_w * cash_ret.fillna(0.0)
    return gross - cost_risk - cost_cash, cost_risk + cost_cash


# ---------- 信号 ----------

def signal_e(f: pd.DataFrame, cache: dict, n: int, macro_on: bool, rebal: int,
             vol_window: int | None = None, vol_pct: float | None = None,
             vol_target: bool = False) -> pd.DataFrame:
    """目标权重：趋势成立的资产等权持有；高波动降仓；其余资金留在现金 ETF。"""
    gates = macro_gates(f, 1.0).to_numpy()
    weights = pd.DataFrame(0.0, index=f.index, columns=ASSETS)
    brake_vol = None
    brake_thresh = None
    if vol_window is not None:
        brake_vol = f["ret_hs300_close"].rolling(vol_window).std()
        brake_thresh = brake_vol.rolling(252, min_periods=60).quantile(
            (vol_pct or 80) / 100).shift(1)
    scale = vol_target_scale(f) if vol_target else pd.Series(1.0, index=f.index)
    state = np.zeros(len(ASSETS))
    for i in range(len(f)):
        if i % rebal == 0:
            active = []
            for j, a in enumerate(ASSETS):
                c = cache[a]
                ok = (c["cum"].iloc[i] > c[f"ma{n}"].iloc[i]) and (c[f"mom{n}"].iloc[i] > 0)
                if macro_on and not gates[i]:
                    ok = False
                if ok:
                    active.append(j)
            state = np.zeros(len(ASSETS))
            if active:
                state[active] = 1.0 / len(active)
                if brake_vol is not None and pd.notna(brake_thresh.iloc[i]) \
                        and brake_vol.iloc[i] > brake_thresh.iloc[i]:
                    state *= 0.5  # 原二值刹车
                if vol_target:
                    state *= scale.iloc[i]  # 波动率目标替代刹车，不叠加
        weights.iloc[i] = state
    return weights


def _grid(mode: str) -> list[dict]:
    if mode in ("vol_only", "both"):
        return [{"n": n, "macro_on": m, "rebal": r, "vol_window": None, "vol_pct": None,
                 "vol_target": True}
                for n, m, r in itertools.product(LOOKBACKS, MACRO_OPTIONS, REBALS)]
    return [{"n": n, "macro_on": m, "rebal": r, "vol_window": vw, "vol_pct": vp,
             "vol_target": False}
            for n, m, r, vw, vp in itertools.product(
                LOOKBACKS, MACRO_OPTIONS, REBALS, VOL_WINDOWS, VOL_PCTS)]


def _run_mode(mode: str, f: pd.DataFrame, cache: dict, rets: pd.DataFrame,
              cash_ret: pd.Series | None, panel: pd.DataFrame, folds: list[dict]) -> dict:
    grid = _grid(mode)
    signals = []
    for cfg in grid:
        w = signal_e(f, cache, **cfg).shift(1).fillna(0)
        signals.append((cfg, w))
    use_cash = mode in ("cash_only", "both")
    if use_cash and cash_ret is None:
        raise ValueError(f"模式 {mode} 需要现金替代收益序列")

    oos_parts, exp_parts, cost_parts, selected = [], [], [], []
    for fold in folds:
        tr_idx = panel.index[np.isin(panel.index.year, fold["train"])]
        te_idx = panel.index[np.isin(panel.index.year, fold["test"])]
        best = None
        for idx, (cfg, w_full) in enumerate(signals):
            w = w_full.loc[tr_idx]
            if use_cash:
                r, _ = returns_with_cash(w, rets.loc[tr_idx], cash_ret.loc[tr_idx])
            else:
                r, _ = returns_from_weights(w, rets.loc[tr_idx])
            # 交易级口径：只要有风险敞口就算在交易内，避免缩放仓位被误判为空仓
            m = compute_metrics(r, positions=(w.sum(axis=1) > 1e-9).astype(float))
            if m["n_trades"] < 10:
                continue
            if best is None or m["calmar"] > best["score"]:
                best = {"idx": idx, "cfg": cfg, "score": m["calmar"], "calmar": m["calmar"]}
        if best is None:
            w = pd.DataFrame(0.0, index=te_idx, columns=ASSETS)
            sel = {"cfg": None, "score": None, "calmar": None}
        else:
            w = signals[best["idx"]][1].loc[te_idx]
            sel = {"cfg": best["cfg"], "score": best["score"], "calmar": best["calmar"]}
        if use_cash:
            r, c = returns_with_cash(w, rets.loc[te_idx], cash_ret.loc[te_idx])
        else:
            r, c = returns_from_weights(w, rets.loc[te_idx])
        oos_parts.append(r)
        exp_parts.append(w.sum(axis=1))
        cost_parts.append(c)
        selected.append({"train": fold["train"], "test": fold["test"], **sel})

    oos = pd.concat(oos_parts).sort_index()
    exposure = pd.concat(exp_parts).sort_index()
    cost = pd.concat(cost_parts).sort_index()
    m = compute_metrics(oos, positions=(exposure > 1e-9).astype(float))
    cost_sens = {}
    for mult in (1.5, 2.0, 3.0):
        mm = compute_metrics(oos + cost * (1 - mult),
                             positions=(exposure > 1e-9).astype(float))
        cost_sens[f"x{mult}"] = {
            "calmar": mm["calmar"], "sharpe": mm["sharpe"],
            "expectancy": mm["expectancy"],
        }
    return {
        "metrics": {k: (float(v) if np.isfinite(v) else None) for k, v in m.items()},
        "random_check": random_path_check(oos),
        "cost_sensitivity": cost_sens,
        "selected_folds": selected,
        "grid_size": len(grid),
        "mean_exposure": float(exposure.mean()),
        "_oos": oos,
    }


def run() -> dict:
    panel = pd.read_parquet(MACRO_PATH)
    f = build_features(panel)
    if CASH_SOURCE not in panel.columns:
        raise SystemExit(f"面板缺少 {CASH_SOURCE}，请先运行 scripts/fetch_cash_proxy.py")
    cash_ret = panel[CASH_SOURCE].pct_change().fillna(0.0)
    cache = precompute(f)
    rets = pd.DataFrame({a: f[f"ret_{a}"] for a in ASSETS}, index=f.index).fillna(0.0)
    folds = make_folds(sorted(set(panel.index.year)))

    ablation = {}
    for mode in ("baseline", "cash_only", "vol_only", "both"):
        ablation[mode] = _run_mode(
            mode, f, cache, rets, cash_ret if mode in ("cash_only", "both") else None,
            panel, folds,
        )
        m = ablation[mode]["metrics"]
        print(f"[E/{mode}] Calmar={m['calmar']:.3f} Sharpe={m['sharpe']:.3f} "
              f"Exp={m['expectancy']:.5f} trades={m['n_trades']} "
              f"exposure={ablation[mode]['mean_exposure']:.3f}")

    final = ablation["both"]
    payload = {
        "meta": {
            "as_of": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "hypothesis": "现金替代收益 + 波动率目标（固定规则）改善 Calmar / Sharpe",
            "selection_rule": "训练窗内按成本后 Calmar 最大选参（≥10笔交易），样本外一次检验",
            "oos_usage": 4,  # 原 E 检验 3 次 + 本次同一 OOS 再次检验 1 次
            "grid_size": final["grid_size"],
            "vol_target": {"target_annual_vol": VOL_TARGET, "window": VOL_TARGET_WINDOW,
                           "cap": 1.0, "in_grid": False},
            "cash_proxy": {"symbol": "511880", "source": CASH_SOURCE, "in_grid": False},
        },
        "selected_folds": final["selected_folds"],
        "metrics": final["metrics"],
        "random_check": final["random_check"],
        "cost_sensitivity": final["cost_sensitivity"],
        "ablation": {
            k: {kk: vv for kk, vv in v.items() if kk != "_oos"}
            for k, v in ablation.items()
        },
    }
    E_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[done] {E_OUT}")
    return payload


if __name__ == "__main__":
    run()

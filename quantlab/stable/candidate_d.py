"""候选 D：训练窗内优选参数的跨资产趋势轮动（不触碰样本外做选择）。

这是对方案赛马池的显式扩展：A/B/C 全部未过门槛后，新增一个独立假设——
"宏观闸门可能过度过滤，让训练窗自己决定要不要用闸门、用多长趋势窗口"。
参数只在每个训练窗内按 Calmar 选优，样本外一次性检验，绝不回头调参。
"""
from __future__ import annotations

import json
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.engine.metrics import compute_metrics
from .research import (
    MACRO_PATH, OUT, build_features, make_folds, macro_gates,
    returns_from_weights, random_path_check,
)

ASSETS = ("hs300_close", "zz500_close", "gem_close", "gold_etf_close")
LOOKBACKS = (60, 120, 180, 250)
REBALS = (5, 10, 20)
MACRO_OPTIONS = (False, True)
D_OUT = OUT.parent / "stable_candidate_d.json"


def precompute(f: pd.DataFrame) -> dict:
    """预计算趋势/动量，避免在参数网格里反复滚动。"""
    cache = {}
    for a in ASSETS:
        ret = f[f"ret_{a}"]
        cum = (1 + ret).cumprod()
        cache[a] = {"ret": ret, "cum": cum}
        for n in LOOKBACKS:
            cache[a][f"ma{n}"] = cum.rolling(n).mean()
            cache[a][f"mom{n}"] = (1 + ret).rolling(n).apply(np.prod, raw=True) - 1.0
    return cache


def signal_d(f: pd.DataFrame, cache: dict, n: int, macro_on: bool,
             rebal: int) -> pd.DataFrame:
    """目标权重：趋势成立的资产等权持有；全不成立的调仓日转现金。"""
    gates = macro_gates(f, 1.0).to_numpy()
    weights = pd.DataFrame(0.0, index=f.index, columns=ASSETS)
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
        weights.iloc[i] = state
    return weights


def run() -> dict:
    panel = pd.read_parquet(MACRO_PATH)
    f = build_features(panel)
    cache = precompute(f)
    rets = pd.DataFrame({a: f[f"ret_{a}"] for a in ASSETS}, index=f.index).fillna(0.0)
    years = sorted(set(panel.index.year))
    folds = make_folds(years)

    grid = list(itertools.product(LOOKBACKS, MACRO_OPTIONS, REBALS))
    signals = {}
    for n, macro_on, rebal in grid:
        signals[(n, macro_on, rebal)] = signal_d(f, cache, n, macro_on, rebal).shift(1).fillna(0)

    oos_parts, exp_parts, selected, fold_detail = [], [], [], []
    for fold in folds:
        tr = np.isin(panel.index.year, fold["train"])
        te = np.isin(panel.index.year, fold["test"])
        tr_idx, te_idx = panel.index[tr], panel.index[te]
        best = None
        for key, w_full in signals.items():
            w = w_full.loc[tr_idx]
            r, _ = returns_from_weights(w, rets.loc[tr_idx])
            m = compute_metrics(r, positions=w.sum(axis=1))
            score = m["calmar"] if m["n_trades"] >= 10 else -9.0
            if best is None or score > best["score"]:
                best = {"key": key, "score": score, "calmar": m["calmar"],
                        "sharpe": m["sharpe"]}
        w = signals[best["key"]].loc[te_idx]
        r, c = returns_from_weights(w, rets.loc[te_idx])
        oos_parts.append(r)
        exp_parts.append(w.sum(axis=1))
        selected.append({"train": fold["train"], "test": fold["test"], **best})
        fold_detail.append({"test_year": fold["test"], "days": len(r),
                            "total_return": round(float((1 + r).prod() - 1), 4)})

    oos = pd.concat(oos_parts).sort_index()
    exposure = pd.concat(exp_parts).sort_index()
    m = compute_metrics(oos, positions=exposure)
    cost_sens = {}
    cost = pd.concat([returns_from_weights(signals[s["key"]].loc[panel.index[np.isin(panel.index.year, [s["test"]])]], rets.loc[panel.index[np.isin(panel.index.year, [s["test"]])]])[1]
                      for s in selected]).sort_index()
    for mult in (1.5, 2.0, 3.0):
        mm = compute_metrics(oos + cost * (1 - mult), positions=exposure)
        cost_sens[f"x{mult}"] = {"calmar": mm["calmar"], "sharpe": mm["sharpe"],
                                 "expectancy": mm["expectancy"]}
    payload = {
        "meta": {
            "as_of": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "hypothesis": "宏观闸门可能过度过滤；训练窗内自行决定是否启用闸门与趋势窗口",
            "selection_rule": "每个训练窗内按成本后 Calmar 最大选参（要求≥10笔交易），样本外一次性检验",
            "oos_usage": 1,
            "grid": {"lookbacks": LOOKBACKS, "macro_on": MACRO_OPTIONS, "rebal": REBALS},
        },
        "selected_folds": selected,
        "folds": fold_detail,
        "metrics": {k: (float(v) if np.isfinite(v) else None) for k, v in m.items()},
        "random_check": random_path_check(oos),
        "cost_sensitivity": cost_sens,
    }
    D_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[D] OOS Calmar={m['calmar']:.3f} Sharpe={m['sharpe']:.3f} "
          f"Expectancy={m['expectancy']:.5f} trades={m['n_trades']}")
    print(f"[done] {D_OUT}")
    return payload


if __name__ == "__main__":
    run()

"""稳定盈利候选策略研究引擎（P1-P2）。

严格按《稳定盈利策略研究方案.md》口径：
- 日频、无杠杆无做空、资金 ¥100000、成本来自 config/params.json；
- 信号 t 日收盘生成，t+1 日生效；外盘特征已在 P0 统一 shift(1)；
- 3 年训练 + 1 年样本外逐年滚动，拼接真实 OOS 收益；
- 三候选赛马：A 宏观过滤 ETF 趋势 / B 跨资产动量轮动 / C 宏观条件化多因子；
- 统一输出 Calmar、Sharpe、Expectancy 与过拟合四件套证据。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quantlab.engine.costs import CostModel, load_params
from quantlab.engine.metrics import compute_metrics, compute_trade_metrics
from quantlab.strategy_params import StrategyParams

MACRO_PATH = ROOT / "data_cache" / "macro" / "macro_panel.parquet"
OUT = ROOT / "output" / "stable_strategy_results.json"
CAPITAL = float(load_params()["capital"]["initial"])
CM = CostModel()


# ---------- 特征 ----------

def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=panel.index)
    for col in ("sox", "dxy_proxy", "wti", "gold"):
        s = panel[col]
        f[f"{col}_mom20"] = s / s.shift(20) - 1.0
        f[f"{col}_z60"] = (s - s.rolling(60).mean()) / s.rolling(60).std().replace(0, np.nan)
    close = panel["hs300_close"]
    vol = panel["hs300_volume"]
    f["ret_hs300_close"] = close.pct_change()
    f["mom20_hs300"] = close.pct_change(20)
    f["trend120"] = (close > close.rolling(120).mean()).astype(float)
    f["vol_z20"] = (vol - vol.rolling(20).mean()) / vol.rolling(20).std().replace(0, np.nan)
    for name in ("hs300_close", "zz500_close", "gem_close", "gold_etf_close"):
        s = panel[name]
        f[f"ret_{name}"] = s.pct_change()
        f[f"mom60_{name}"] = s.pct_change(60)
    return f.fillna(0.0)


def macro_gates(f: pd.DataFrame, risk_scale: float = 1.0) -> pd.Series:
    """宏观风险闸门：全部为 True 表示风险正常，可持仓。"""
    return (
        (f["sox_mom20"] > 0) &
        (f["dxy_proxy_mom20"] < 0.03 * risk_scale) &
        (f["wti_mom20"] < 0.10 * risk_scale) &
        (f["gold_mom20"] < 0.05 * risk_scale)
    )


# ---------- 成本 ----------

def trade_cost(buy: float, sell: float, capital: float = CAPITAL,
               cm: CostModel = CM, mult: float = 1.0) -> float:
    """buy/sell 为单边换手占资金比例；返回收益口径的成本。"""
    return mult * (
        cm.commission_ratio(buy, capital) + cm.commission_ratio(sell, capital) +
        sell * cm.stamp_tax_rate + (buy + sell) * cm.slippage_rate
    )


def returns_from_positions(pos: pd.Series, asset_ret: pd.Series,
                           capital: float = CAPITAL, mult: float = 1.0) -> tuple[pd.Series, pd.Series]:
    """0/1 仓位日收益与成本序列；pos 必须是已滞后、当日生效的仓位。"""
    delta = pos.diff().fillna(pos)
    buy = delta.clip(lower=0)
    sell = (-delta).clip(lower=0)
    cost = pd.Series(
        [trade_cost(b, s, capital, CM, mult) for b, s in zip(buy, sell)],
        index=pos.index,
    )
    gross = pos * asset_ret.fillna(0.0)
    return gross - cost, cost


def returns_from_weights(weights: pd.DataFrame, rets: pd.DataFrame,
                         capital: float = CAPITAL, mult: float = 1.0) -> tuple[pd.Series, pd.Series]:
    """多资产权重日收益；weights 为已滞后、当日生效的权重矩阵。"""
    delta = weights.diff().fillna(weights)
    buy = delta.clip(lower=0).sum(axis=1)
    sell = (-delta).clip(lower=0).sum(axis=1)
    cost = pd.Series(
        [trade_cost(b, s, capital, CM, mult) for b, s in zip(buy, sell)],
        index=weights.index,
    )
    gross = (weights * rets.fillna(0.0)).sum(axis=1)
    return gross - cost, cost


# ---------- 候选信号 ----------

def signal_a(f: pd.DataFrame, trend_window: int = 120, risk_scale: float = 1.0,
             buffer_days: int = 2, liquidity: bool = True) -> pd.Series:
    """候选 A：宏观风险过滤的 ETF 趋势择时；返回 t 日收盘后的目标仓位。"""
    # 用累计收益重建价格，避免把原始收盘价带进特征面板
    cum = (1 + f["ret_hs300_close"]).cumprod()
    close_trend = (cum > cum.rolling(trend_window).mean()) & (f["mom20_hs300"] > 0)
    base = close_trend.astype(bool)
    if liquidity:
        base &= (f["vol_z20"] > -0.5)
    base &= macro_gates(f, risk_scale)

    state = 0
    out = []
    vals = base.to_numpy()
    for i, v in enumerate(vals):
        if state == 0 and v and i >= buffer_days - 1 and all(vals[i - buffer_days + 1:i + 1]):
            state = 1
        elif state == 1 and not v and i >= buffer_days - 1 and not any(vals[i - buffer_days + 1:i + 1]):
            state = 0
        out.append(state)
    return pd.Series(out, index=f.index)


def signal_b(f: pd.DataFrame, lookback: int = 60, buffer: float = 0.02,
             rebal: int = 5, macro_filter: bool = True) -> pd.DataFrame:
    """候选 B：跨资产动量轮动（沪深300/中证500/创业板/黄金ETF/现金）。"""
    assets = ["hs300", "zz500", "gem", "gold_etf"]
    rets = pd.DataFrame({a: f[f"ret_{a}_close"] for a in assets}, index=f.index)
    mom = pd.DataFrame({a: f[f"mom60_{a}_close"] for a in assets}, index=f.index)
    if lookback != 60:
        mom = pd.DataFrame({a: (1 + rets[a]).rolling(lookback).apply(np.prod, raw=True) - 1
                            for a in assets}, index=f.index)
    gates = macro_gates(f, 1.0) if macro_filter else pd.Series(True, index=f.index)
    weights = pd.DataFrame(0.0, index=f.index, columns=assets + ["cash"])
    current = "cash"
    for i in range(len(f)):
        if i % rebal == 0:
            m = mom.iloc[i]
            best = m.idxmax()
            eligible = bool(gates.iloc[i]) and pd.notna(m[best]) and m[best] > 0
            if not eligible:
                current = "cash"
            elif current == "cash":
                current = best
            elif best != current:
                cur_m = m.get(current, np.nan)
                if pd.notna(cur_m) and m[best] > cur_m + buffer:
                    current = best
            if current != "cash":
                weights.iloc[i, weights.columns.get_loc(current)] = 1.0
        else:
            if i > 0:
                weights.iloc[i] = weights.iloc[i - 1]
    return weights


def signal_c(rets: pd.DataFrame, f: pd.DataFrame, signs: dict, topn: int = 50,
             rebal: int = 5) -> pd.DataFrame:
    """候选 C：宏观状态条件化多因子选股。signs 由训练窗 IC 决定。"""
    aligned = f.reindex(rets.index).fillna(0.0)
    risk_on = (
        (aligned["sox_mom20"] > 0) &
        (aligned["dxy_proxy_mom20"] < 0.03) &
        (aligned["wti_mom20"] < 0.10)
    )
    rev = -rets.rolling(20).sum().shift(1)
    lv = -rets.rolling(60).std().shift(1)
    mom = rets.rolling(120).sum().shift(1)

    def zs(df):
        return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)

    score = pd.DataFrame(0.0, index=rets.index, columns=rets.columns)
    for name, feat in (("reversal", rev), ("lowvol", lv), ("momentum", mom)):
        sign = signs.get(name, 0)
        contrib = zs(feat).fillna(0.0) * sign
        if name == "momentum":
            # DataFrame × Series 默认按列对齐会全部变 NaN，必须显式按行广播
            contrib = contrib.mul(risk_on.astype(float).to_numpy(), axis=0)  # risk-off 不使用动量
        score += contrib
    score = (score / max(1, sum(1 for v in signs.values() if v != 0))).fillna(0.0)

    weights = pd.DataFrame(0.0, index=rets.index, columns=rets.columns)
    held: list[str] = []
    for i, d in enumerate(rets.index):
        if i % rebal == 0:
            s = score.iloc[i].dropna()
            # 没有任何有效因子方向时空仓，不用零分随机凑持仓
            held = [] if (s.abs().sum() <= 1e-12 or len(s) == 0) else (
                s.nlargest(topn).index.tolist() if len(s) >= topn else s.index.tolist())
        if held:
            weights.loc[d, held] = 1.0 / len(held)
    return weights


def choose_signs(rets: pd.DataFrame, train_mask: np.ndarray) -> dict:
    """训练窗内按 Spearman IC 定三因子方向（|IC|<0.02 剔除）。"""
    future = rets.shift(-1)
    feats = {
        "reversal": -rets.rolling(20).sum().shift(1),
        "lowvol": -rets.rolling(60).std().shift(1),
        "momentum": rets.rolling(120).sum().shift(1),
    }
    signs = {}
    for name, feat in feats.items():
        a = feat.to_numpy()[train_mask]
        b = future.to_numpy()[train_mask]
        valid = np.isfinite(a) & np.isfinite(b)
        if valid.sum() < 60:
            signs[name] = 0
            continue
        ra = pd.Series(a[valid]).rank().to_numpy()
        rb = pd.Series(b[valid]).rank().to_numpy()
        ic = np.corrcoef(ra, rb)[0, 1] if np.std(ra) > 0 and np.std(rb) > 0 else 0.0
        signs[name] = (1 if ic > 0 else -1) if abs(ic) >= 0.02 else 0
    return signs


# ---------- 回测与检验 ----------

def make_folds(years: list[int], train: int = 3, test: int = 1) -> list[dict]:
    out = []
    i = 0
    while i + train + test <= len(years):
        out.append({"train": years[i:i + train], "test": years[i + train]})
        i += 1
    return out


def oos_backtest(candidate: str, panel: pd.DataFrame, market_rets: pd.DataFrame | None,
                 params: dict | None = None) -> dict:
    params = params or {}
    f = build_features(panel)
    years = sorted(set(panel.index.year))
    folds = make_folds(years)
    pieces, exps, costs = [], [], []
    fold_detail = []

    for fold in folds:
        tr = np.isin(panel.index.year, fold["train"])
        te = np.isin(panel.index.year, fold["test"])
        idx = panel.index[te]
        if candidate == "A":
            target = signal_a(f, params.get("trend_window", 120),
                              params.get("risk_scale", 1.0), params.get("buffer_days", 2))
            pos = target.shift(1).fillna(0).loc[idx]
            r, c = returns_from_positions(pos, f["ret_hs300_close"].loc[idx],
                                          mult=params.get("cost_mult", 1.0))
            exposure = pos
        elif candidate == "B":
            w = signal_b(f, params.get("lookback", 60), params.get("buffer", 0.02),
                         params.get("rebal", 5)).shift(1).fillna(0).loc[idx]
            asset_rets = pd.DataFrame({a: f[f"ret_{a}_close"] for a in
                                       ("hs300", "zz500", "gem", "gold_etf")}).loc[idx]
            r, c = returns_from_weights(w, asset_rets, mult=params.get("cost_mult", 1.0))
            exposure = w.sum(axis=1)
        else:
            signs = choose_signs(market_rets, tr)
            w = signal_c(market_rets, f, signs, params.get("topn", 50),
                         params.get("rebal", 5)).shift(1).fillna(0).loc[idx]
            r, c = returns_from_weights(w, market_rets.loc[idx],
                                        mult=params.get("cost_mult", 1.0))
            exposure = w.sum(axis=1)
        pieces.append(r)
        costs.append(c)
        exps.append(exposure)
        fold_detail.append({"test_year": fold["test"], "days": len(r),
                            "total_return": round(float((1 + r).prod() - 1), 4)})

    oos = pd.concat(pieces).sort_index()
    exposure = pd.concat(exps).sort_index()
    cost = pd.concat(costs).sort_index()
    m = compute_metrics(oos, positions=exposure)
    return {
        "candidate": candidate, "params": params, "folds": fold_detail,
        "oos_returns": oos, "exposure": exposure, "cost": cost, "metrics": m,
    }


def random_path_check(oos: pd.Series, block: int = 20, n: int = 500, seed: int = 7) -> dict:
    """块状 bootstrap 随机路径对照：打乱时序但保留收益分布。"""
    arr = oos.to_numpy()
    rng = np.random.default_rng(seed)
    actual = compute_metrics(oos)["sharpe"]
    sims = []
    for _ in range(n):
        idx = rng.integers(0, len(arr) - block, size=len(arr) // block + 1)
        sample = np.concatenate([arr[i:i + block] for i in idx])[:len(arr)]
        sims.append(compute_metrics(pd.Series(sample))["sharpe"])
    sims = np.asarray(sims)
    return {
        "actual_sharpe": float(actual), "random_mean": float(sims.mean()),
        "random_p95": float(np.percentile(sims, 95)),
        "deflated_z": float((actual - sims.mean()) / sims.std()) if sims.std() > 0 else 0.0,
        "random_n": n, "block_days": block,
    }


def sensitivity(candidate: str, panel: pd.DataFrame, market_rets, grid: dict) -> dict:
    """邻域网格：统计正期望比例与最差 Calmar，识别悬崖式衰减。"""
    import itertools
    keys = list(grid)
    combos = list(itertools.product(*[grid[k] for k in keys]))
    rows = []
    for vals in combos:
        p = dict(zip(keys, vals))
        try:
            res = oos_backtest(candidate, panel, market_rets, p)
            m = res["metrics"]
            rows.append({"params": p, "expectancy": m["expectancy"],
                         "calmar": m["calmar"], "sharpe": m["sharpe"]})
        except Exception as e:
            rows.append({"params": p, "error": str(e)[:100]})
    good = [r for r in rows if r.get("expectancy", 0) > 0]
    calmars = [r["calmar"] for r in rows if "calmar" in r]
    return {
        "n_combos": len(rows),
        "positive_expectancy_ratio": len(good) / len(rows) if rows else 0.0,
        "median_calmar": float(np.median(calmars)) if calmars else 0.0,
        "min_calmar": float(min(calmars)) if calmars else 0.0,
        "rows": rows,
    }


def load_market_panel() -> pd.DataFrame:
    from scripts.run_universe_backtest import load_panel
    panel, _ = load_panel()
    return panel.pct_change().clip(-0.11, 0.11)


def run_all() -> dict:
    panel = pd.read_parquet(MACRO_PATH)
    market_rets = load_market_panel().reindex(panel.index).fillna(0.0)
    results = {}
    for name in ("A", "B", "C"):
        base = oos_backtest(name, panel, market_rets)
        m = base["metrics"]
        # 成本敏感性：不重跑信号，只放大成本序列再还原净值
        cost_sens = {}
        for mult in (1.5, 2.0, 3.0):
            r = base["oos_returns"] + base["cost"] * (1 - mult)
            cm = compute_metrics(r, positions=base["exposure"])
            cost_sens[f"x{mult}"] = {"calmar": cm["calmar"], "sharpe": cm["sharpe"],
                                     "expectancy": cm["expectancy"]}
        result = {
            "metrics": {k: (float(v) if np.isfinite(v) else None) for k, v in m.items()},
            "folds": base["folds"],
            "random_check": random_path_check(base["oos_returns"]),
            "cost_sensitivity": cost_sens,
        }
        if name == "A":
            result["sensitivity"] = sensitivity("A", panel, market_rets, {
                "trend_window": [60, 120, 180],
                "risk_scale": [0.6, 1.0, 1.6],
                "buffer_days": [1, 2, 3],
            })
        elif name == "B":
            result["sensitivity"] = sensitivity("B", panel, market_rets, {
                "lookback": [40, 60, 90], "rebal": [3, 5, 10],
            })
        results[name] = result
        print(f"[{name}] OOS Calmar={m['calmar']:.3f} Sharpe={m['sharpe']:.3f} "
              f"Expectancy={m['expectancy']:.5f} trades={m['n_trades']}")

    payload = {
        "meta": {
            "as_of": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "capital": CAPITAL, "costs": json.loads(json.dumps(load_params()["costs"])),
            "date_start": str(panel.index.min().date()), "date_end": str(panel.index.max().date()),
            "folds": "3年训练+1年样本外，逐年滚动，OOS拼接",
            "candidates": {
                "A": "宏观风险过滤 ETF 趋势择时",
                "B": "跨资产动量轮动",
                "C": "宏观状态条件化多因子选股",
            },
            "data_gaps": str(ROOT / "output" / "macro_data_gaps.json"),
        },
        "results": results,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[done] {OUT}")
    return payload


if __name__ == "__main__":
    run_all()

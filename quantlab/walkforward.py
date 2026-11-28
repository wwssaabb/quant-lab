"""Walk-Forward 滚动窗口引擎（口径：3年样本内训练 + 1年样本外测试，逐年滚动）。

关键纪律：
- 训练窗只用于「选参数 / 定因子方向」，样本外年度用训练窗确定的规则，绝不回头用样本外数据调参。
- CTA / 均值回归：固定参数网格，按训练窗内 Sharpe 选最优参数，样本外用该参数。
- 多因子：训练窗内计算三因子 IC 符号与显著性，样本外只用通过检验的因子及其方向。
- 把各折样本外日收益拼接成一条真实 OOS 净值曲线（不是把全区间回测标成 OOS）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine.costs import CostModel
from .engine.metrics import compute_metrics
from .strategies.cta import CTAStrategy
from .strategies.meanrev import MeanReversionStrategy
from .strategy_params import StrategyParams

# 参数网格（训练窗内选优，样本外固定使用）
CTA_GRID = [(10, 30), (20, 60), (30, 90)]                 # (fast, slow)
MR_GRID = [(10, -1.5), (20, -2.0), (30, -2.5)]            # (window, entry_z)
FACTOR_WINDOW = {"reversal": 20, "lowvol": 60, "momentum": 120}
IC_MIN = 0.02  # 因子 IC 绝对值低于此值视为不显著，样本外剔除


def make_folds(years: list[int], train_years: int = 3, test_years: int = 1, step: int = 1) -> list[dict]:
    """生成滚动窗口：train_years 训练 -> test_years 样本外，逐年滚动。"""
    ys = list(years)
    folds = []
    i = 0
    while i + train_years + test_years <= len(ys):
        train = ys[i:i + train_years]
        test = ys[i + train_years:i + train_years + test_years]
        folds.append({"train": train, "test": test})
        i += step
    return folds


def _year_mask(index: pd.DatetimeIndex, years: list[int]) -> np.ndarray:
    y = index.year
    return np.isin(y, years)


def _sharpe(r: pd.Series) -> float:
    r = pd.Series(r).dropna()
    return float(r.mean() / r.std() * np.sqrt(252)) if len(r) > 5 and r.std() > 1e-12 else 0.0


def build_factor_features(rets: pd.DataFrame, params: StrategyParams | None = None) -> dict[str, pd.DataFrame]:
    """在全区间收益上计算三因子（shift(1) 防未来函数），训练/样本外共用同一特征。"""
    p = params or StrategyParams()
    def zcross(df):
        return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)
    rev = -rets.rolling(p.factor_reversal).sum().shift(1)
    lv = -rets.rolling(p.factor_lowvol).std().shift(1)
    mom = rets.rolling(p.factor_momentum).sum().shift(1)
    return {"reversal": zcross(rev), "lowvol": zcross(lv), "momentum": zcross(mom)}


def choose_factor_signs(features: dict, rets: pd.DataFrame, train_mask: np.ndarray) -> dict:
    """训练窗内算各因子 Spearman IC，定方向与显著性。"""
    future = rets.shift(-1)  # 次日收益（仅用于训练窗 IC 估计）
    signs = {}
    ics = {}
    for name, feat in features.items():
        f = feat.to_numpy()[train_mask]
        r = future.to_numpy()[train_mask]
        valid = np.isfinite(f) & np.isfinite(r)
        if valid.sum() < 60:
            signs[name], ics[name] = 0, 0.0
            continue
        a, b = f[valid], r[valid]
        ra = pd.Series(a).rank().to_numpy()
        rb = pd.Series(b).rank().to_numpy()
        ic = float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) > 0 and np.std(rb) > 0 else 0.0
        ics[name] = ic
        signs[name] = (1 if ic > 0 else -1) if abs(ic) >= IC_MIN else 0
    return {"signs": signs, "ics": ics}


def factor_oos_returns(rets: pd.DataFrame, features: dict, signs: dict,
                       test_mask: np.ndarray, topn: int = 50, rebal: int = 5,
                       cost: CostModel | None = None,
                       capital: float | None = None) -> pd.Series:
    """样本外年度：用训练窗确定的因子方向打分选股（不在样本外调方向）。"""
    cm = cost or CostModel()
    capital = capital or StrategyParams().capital
    date_idx = rets.index
    active = [n for n, s in signs.items() if s != 0]
    if not active:
        # 训练窗没有任何显著因子 -> 样本外空仓（诚实：不猜方向）
        return pd.Series(0.0, index=date_idx[test_mask])
    score = sum(features[n] * signs[n] for n in active) / len(active)

    test_positions = np.where(test_mask)[0]
    daily = pd.Series(0.0, index=date_idx)
    held: list[str] = []
    for k, pos in enumerate(test_positions):
        if k % rebal == 0:
            s = score.iloc[pos].dropna()
            new_held = s.nlargest(topn).index.tolist() if len(s) >= topn else s.index.tolist()
            turnover = 1.0 if not held else len(set(new_held) - set(held)) / max(len(held), 1)
            fee = 2 * cm.commission_ratio(turnover, capital) + turnover * (
                cm.stamp_tax_rate + 2 * cm.slippage_rate)
            held = new_held
        else:
            fee = 0.0
        if held:
            r = rets.iloc[pos][held].mean()
            daily.iloc[pos] = (float(r) if np.isfinite(r) else 0.0) - fee
    return daily[test_mask]


def cta_param_select_and_oos(price: pd.Series, train_mask: np.ndarray, test_mask: np.ndarray,
                             cost: CostModel | None = None,
                             params: StrategyParams | None = None) -> dict:
    """CTA：auto_select=True 训练窗内按 Sharpe 选网格最优；否则用用户固定参数。"""
    cm = cost or CostModel()
    p = params or StrategyParams()
    if p.auto_select:
        best = None
        for fast, slow in CTA_GRID:
            sig = CTAStrategy(fast=fast, slow=slow).signals(pd.DataFrame({"close": price}))
            r = (sig["position"].shift(1).fillna(0) * price.pct_change().fillna(0))
            s = _sharpe(r.iloc[np.where(train_mask)[0]])
            if best is None or s > best["is_sharpe"]:
                best = {"params": (fast, slow), "is_sharpe": s, "series": r}
        fast, slow = best["params"]
        is_sharpe = best["is_sharpe"]
        series = best["series"]
    else:
        fast, slow = p.cta_fast, p.cta_slow
        sig = CTAStrategy(fast=fast, slow=slow).signals(pd.DataFrame({"close": price}))
        pos = sig["position"].shift(1).fillna(0)
        series = pos * price.pct_change().fillna(0)
        is_sharpe = _sharpe(series.iloc[np.where(train_mask)[0]])
        oos_r = _apply_position_cost(series.iloc[np.where(test_mask)[0]],
                                     pos.iloc[np.where(test_mask)[0]], cm, p.capital)
        return {"params": f"MA{fast}/{slow}", "is_sharpe": is_sharpe, "oos_returns": oos_r}
    oos_r = _apply_position_cost(series.iloc[np.where(test_mask)[0]],
                                 series.shift(1).fillna(0).iloc[np.where(test_mask)[0]], cm, p.capital)
    return {"params": f"MA{fast}/{slow}", "is_sharpe": is_sharpe, "oos_returns": oos_r}


def mr_param_select_and_oos(price: pd.Series, train_mask: np.ndarray, test_mask: np.ndarray,
                            cost: CostModel | None = None,
                            params: StrategyParams | None = None) -> dict:
    """均值回归：auto_select=True 训练窗选网格最优；否则用用户固定参数。"""
    cm = cost or CostModel()
    p = params or StrategyParams()
    if p.auto_select:
        best = None
        for window, entry_z in MR_GRID:
            sig = MeanReversionStrategy(window=window, entry_z=entry_z, exit_z=0.0).signals(
                pd.DataFrame({"close": price}))
            r = sig["position"].shift(1).fillna(0) * price.pct_change().fillna(0)
            s = _sharpe(r.iloc[np.where(train_mask)[0]])
            if best is None or s > best["is_sharpe"]:
                best = {"params": (window, entry_z), "is_sharpe": s, "series": r, "pos": sig["position"]}
        window, entry_z = best["params"]
        series, pos_shift, is_sharpe = best["series"], best["pos"].shift(1).fillna(0), best["is_sharpe"]
    else:
        window, entry_z = p.mr_window, p.mr_entry_z
        sig = MeanReversionStrategy(window=window, entry_z=entry_z, exit_z=p.mr_exit_z).signals(
            pd.DataFrame({"close": price}))
        pos_shift = sig["position"].shift(1).fillna(0)
        series = pos_shift * price.pct_change().fillna(0)
        is_sharpe = _sharpe(series.iloc[np.where(train_mask)[0]])
    oos_r = _apply_position_cost(series.iloc[np.where(test_mask)[0]],
                                 pos_shift.iloc[np.where(test_mask)[0]], cm, p.capital)
    return {"params": f"W{window}/Z{entry_z}", "is_sharpe": is_sharpe, "oos_returns": oos_r}


def _apply_position_cost(gross: pd.Series, pos: pd.Series, cm: CostModel,
                         capital: float | None = None) -> pd.Series:
    """按仓位切换扣成本：0->1 买(佣金+滑点)，1->0 卖(佣金+印花税+滑点)。"""
    capital = capital or StrategyParams().capital
    out = pd.Series(0.0, index=gross.index)
    prev = 0.0
    for i, (g, p) in enumerate(zip(gross.to_numpy(), pos.to_numpy())):
        p = 0.0 if not np.isfinite(p) else p
        fee = 0.0
        if p > prev + 0.5:
            fee = cm.commission_ratio(1.0, capital) + cm.slippage_rate
        elif p < prev - 0.5:
            fee = cm.commission_ratio(1.0, capital) + cm.stamp_tax_rate + cm.slippage_rate
        out.iloc[i] = float(g) - fee * abs(p - prev)
        prev = p
    return out


def compute_fold(rets: pd.DataFrame, price: pd.Series, features: dict, fold: dict,
                 params: StrategyParams | None = None) -> dict | None:
    """计算单折：训练窗定参/定方向 -> 样本外检验。

    返回的 oos 序列带日期，可序列化缓存。单折只依赖 train 三年 + test 一年，
    与整体区间起点无关，因此可按 test 年份跨区间复用。
    """
    idx = rets.index
    tr_mask = _year_mask(idx, fold["train"])
    te_mask = _year_mask(idx, fold["test"])
    if tr_mask.sum() < 60 or te_mask.sum() < 20:
        return None
    rec = {"train": fold["train"], "test": fold["test"], "oos": {}}

    p = params or StrategyParams()
    fs = choose_factor_signs(features, rets, tr_mask)
    fr = factor_oos_returns(rets, features, fs["signs"], te_mask,
                            topn=p.topn, rebal=p.rebal, capital=p.capital)
    rec["factor"] = {
        "params": "+".join([n for n, s in fs["signs"].items() if s != 0]) or "无显著因子(空仓)",
        "is_sharpe": round(float(np.mean([abs(v) for v in fs["ics"].values()])), 3),
        "oos_sharpe": round(_sharpe(fr), 3),
        "oos_return": round(float((1 + fr).prod() - 1), 4),
    }
    rec["oos"]["factor"] = {"dates": [str(pd.Timestamp(d).date()) for d in idx[te_mask]],
                             "returns": [round(float(v), 8) for v in fr.to_numpy()]}

    ct = cta_param_select_and_oos(price, tr_mask, te_mask, params=p)
    rec["cta"] = {
        "params": ct["params"], "is_sharpe": round(ct["is_sharpe"], 3),
        "oos_sharpe": round(_sharpe(ct["oos_returns"]), 3),
        "oos_return": round(float((1 + ct["oos_returns"]).prod() - 1), 4),
    }
    rec["oos"]["cta"] = {"dates": [str(pd.Timestamp(d).date()) for d in idx[te_mask]],
                          "returns": [round(float(v), 8) for v in ct["oos_returns"].to_numpy()]}

    mr = mr_param_select_and_oos(price, tr_mask, te_mask, params=p)
    rec["meanrev"] = {
        "params": mr["params"], "is_sharpe": round(mr["is_sharpe"], 3),
        "oos_sharpe": round(_sharpe(mr["oos_returns"]), 3),
        "oos_return": round(float((1 + mr["oos_returns"]).prod() - 1), 4),
    }
    rec["oos"]["meanrev"] = {"dates": [str(pd.Timestamp(d).date()) for d in idx[te_mask]],
                              "returns": [round(float(v), 8) for v in mr["oos_returns"].to_numpy()]}
    return rec


def assemble_walk_forward(fold_records: list[dict]) -> dict:
    """把（可来自缓存的）各折结果拼接成最终 walkforward 契约。"""
    oos_curves = {"factor": [], "cta": [], "meanrev": []}
    oos_dates = {"factor": [], "cta": [], "meanrev": []}
    for rec in fold_records:
        for name in oos_curves:
            oos = rec["oos"][name]
            oos_curves[name].append(np.asarray(oos["returns"]))
            oos_dates[name].extend(oos["dates"])
    stitched = {}
    for name in oos_curves:
        if oos_curves[name]:
            r = pd.Series(np.concatenate(oos_curves[name]), index=pd.DatetimeIndex(oos_dates[name]))
        else:
            r = pd.Series(dtype=float)
        nav = (1 + r).cumprod()
        m = compute_metrics(r, nav)
        stitched[name] = {
            "nav_curve": [{"date": str(pd.Timestamp(d).date()), "nav": round(float(v), 6)}
                          for d, v in zip(r.index, nav.values)],
            "metrics": {k: round(float(v), 6) for k, v in m.items()
                        if isinstance(v, (int, float, np.floating))},
            "n_folds": len(oos_curves[name]),
        }
    clean_folds = [{k: v for k, v in rec.items() if k != "oos"} for rec in fold_records]
    return {"folds": clean_folds, "stitched_oos": stitched,
            "method": "3年训练窗选参/定因子方向 → 1年样本外检验，逐年滚动；样本外收益拼接成真实OOS曲线"}


def walk_forward(panel: pd.DataFrame, folds: list[dict], fold_cache=None, cache_ns: str = "",
                 params: StrategyParams | None = None) -> dict:
    """执行完整滚动窗口。

    fold_cache: 可选的可序列化缓存（dict），key = f"{cache_ns}:{test_year}"。
                命中则跳过计算 —— 因为单折只依赖 test 年前3年训练窗，跨区间可复用。
    """
    p = params or StrategyParams()
    rets = panel.pct_change().clip(-0.11, 0.11)
    eqw = rets.mean(axis=1).fillna(0.0)
    price = (1 + eqw).cumprod() * 10
    features = build_factor_features(rets, p)

    records = []
    for fold in folds:
        # cache_ns 由调用方纳入参数 hash，这里只拼 test 年
        key = f"{cache_ns}:{fold['test'][0]}"
        rec = fold_cache.get(key) if fold_cache is not None else None
        if rec is None:
            rec = compute_fold(rets, price, features, fold, params=p)
            if rec is not None and fold_cache is not None:
                fold_cache[key] = rec
        if rec is not None:
            records.append(rec)
    return assemble_walk_forward(records)

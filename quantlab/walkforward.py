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


def build_factor_features(rets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """在全区间收益上计算三因子（shift(1) 防未来函数），训练/样本外共用同一特征。"""
    def zcross(df):
        return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)
    rev = -rets.rolling(FACTOR_WINDOW["reversal"]).sum().shift(1)
    lv = -rets.rolling(FACTOR_WINDOW["lowvol"]).std().shift(1)
    mom = rets.rolling(FACTOR_WINDOW["momentum"]).sum().shift(1)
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
                       cost: CostModel | None = None) -> pd.Series:
    """样本外年度：用训练窗确定的因子方向打分选股（不在样本外调方向）。"""
    cm = cost or CostModel()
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
            fee = turnover * (cm.commission_rate + cm.slippage_rate +
                              cm.commission_rate + cm.stamp_tax_rate + cm.slippage_rate)
            held = new_held
        else:
            fee = 0.0
        if held:
            r = rets.iloc[pos][held].mean()
            daily.iloc[pos] = (float(r) if np.isfinite(r) else 0.0) - fee
    return daily[test_mask]


def cta_param_select_and_oos(price: pd.Series, train_mask: np.ndarray, test_mask: np.ndarray,
                             cost: CostModel | None = None) -> dict:
    """CTA：训练窗内按 Sharpe 选 (fast,slow)，样本外用该参数。"""
    cm = cost or CostModel()
    best = None
    for fast, slow in CTA_GRID:
        sig = CTAStrategy(fast=fast, slow=slow).signals(pd.DataFrame({"close": price}))
        r = (sig["position"].shift(1).fillna(0) * price.pct_change().fillna(0))
        is_r = r.iloc[np.where(train_mask)[0]]
        s = _sharpe(is_r)
        if best is None or s > best["is_sharpe"]:
            best = {"params": (fast, slow), "is_sharpe": s, "series": r}
    fast, slow = best["params"]
    oos_r = _apply_position_cost(best["series"].iloc[np.where(test_mask)[0]],
                                 best["series"].shift(1).fillna(0).iloc[np.where(test_mask)[0]], cm)
    return {"params": f"MA{fast}/{slow}", "is_sharpe": best["is_sharpe"], "oos_returns": oos_r}


def mr_param_select_and_oos(price: pd.Series, train_mask: np.ndarray, test_mask: np.ndarray,
                            cost: CostModel | None = None) -> dict:
    """均值回归：训练窗内按 Sharpe 选 (window, entry_z)，样本外用该参数。"""
    cm = cost or CostModel()
    best = None
    for window, entry_z in MR_GRID:
        sig = MeanReversionStrategy(window=window, entry_z=entry_z, exit_z=0.0).signals(
            pd.DataFrame({"close": price}))
        r = sig["position"].shift(1).fillna(0) * price.pct_change().fillna(0)
        is_r = r.iloc[np.where(train_mask)[0]]
        s = _sharpe(is_r)
        if best is None or s > best["is_sharpe"]:
            best = {"params": (window, entry_z), "is_sharpe": s, "series": r, "pos": sig["position"]}
    window, entry_z = best["params"]
    pos_shift = best["pos"].shift(1).fillna(0)
    oos_r = _apply_position_cost(best["series"].iloc[np.where(test_mask)[0]],
                                 pos_shift.iloc[np.where(test_mask)[0]], cm)
    return {"params": f"W{window}/Z{entry_z}", "is_sharpe": best["is_sharpe"], "oos_returns": oos_r}


def _apply_position_cost(gross: pd.Series, pos: pd.Series, cm: CostModel) -> pd.Series:
    """按仓位切换扣成本：0->1 买(佣金+滑点)，1->0 卖(佣金+印花税+滑点)。"""
    out = pd.Series(0.0, index=gross.index)
    prev = 0.0
    for i, (g, p) in enumerate(zip(gross.to_numpy(), pos.to_numpy())):
        p = 0.0 if not np.isfinite(p) else p
        fee = 0.0
        if p > prev + 0.5:
            fee = cm.commission_rate + cm.slippage_rate
        elif p < prev - 0.5:
            fee = cm.commission_rate + cm.stamp_tax_rate + cm.slippage_rate
        out.iloc[i] = float(g) - fee * abs(p - prev)
        prev = p
    return out


def walk_forward(panel: pd.DataFrame, folds: list[dict]) -> dict:
    """执行完整滚动窗口，返回各折明细 + 拼接的样本外净值曲线。"""
    rets = panel.pct_change().clip(-0.11, 0.11)
    eqw = rets.mean(axis=1).fillna(0.0)
    price = (1 + eqw).cumprod() * 10
    features = build_factor_features(rets)
    idx = rets.index

    fold_records = []
    oos_curves = {"factor": [], "cta": [], "meanrev": []}
    oos_dates = {"factor": [], "cta": [], "meanrev": []}

    for fold in folds:
        tr_mask = _year_mask(idx, fold["train"])
        te_mask = _year_mask(idx, fold["test"])
        if tr_mask.sum() < 60 or te_mask.sum() < 20:
            continue
        rec = {"train": fold["train"], "test": fold["test"]}

        # 多因子：训练定方向 -> 样本外选股
        fs = choose_factor_signs(features, rets, tr_mask)
        fr = factor_oos_returns(rets, features, fs["signs"], te_mask)
        rec["factor"] = {
            "params": "+".join([n for n, s in fs["signs"].items() if s != 0]) or "无显著因子(空仓)",
            "is_sharpe": round(float(np.mean([abs(v) for v in fs["ics"].values()])), 3),  # 训练窗因子显著性
            "oos_sharpe": round(_sharpe(fr), 3),
            "oos_return": round(float((1 + fr).prod() - 1), 4),
        }
        oos_curves["factor"].append(fr.to_numpy())
        oos_dates["factor"].extend(idx[te_mask])

        # CTA：训练选参 -> 样本外
        ct = cta_param_select_and_oos(price, tr_mask, te_mask)
        rec["cta"] = {
            "params": ct["params"], "is_sharpe": round(ct["is_sharpe"], 3),
            "oos_sharpe": round(_sharpe(ct["oos_returns"]), 3),
            "oos_return": round(float((1 + ct["oos_returns"]).prod() - 1), 4),
        }
        oos_curves["cta"].append(ct["oos_returns"].to_numpy())
        oos_dates["cta"].extend(idx[te_mask])

        # 均值回归：训练选参 -> 样本外
        mr = mr_param_select_and_oos(price, tr_mask, te_mask)
        rec["meanrev"] = {
            "params": mr["params"], "is_sharpe": round(mr["is_sharpe"], 3),
            "oos_sharpe": round(_sharpe(mr["oos_returns"]), 3),
            "oos_return": round(float((1 + mr["oos_returns"]).prod() - 1), 4),
        }
        oos_curves["meanrev"].append(mr["oos_returns"].to_numpy())
        oos_dates["meanrev"].extend(idx[te_mask])

        fold_records.append(rec)

    # 拼接样本外曲线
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
    return {"folds": fold_records, "stitched_oos": stitched,
            "method": "3年训练窗选参/定因子方向 → 1年样本外检验，逐年滚动；样本外收益拼接成真实OOS曲线"}

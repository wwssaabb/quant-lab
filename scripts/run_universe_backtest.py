"""全市场三策略横截面回测。

口径：
- 多因子选股：每日按动量/反转等因子对全市场横截面排名，做多 TopN 等权（无杠杆无做空）。
- CTA 趋势：全市场等权组合（代表市场beta）上跑双均线趋势择时，仓位 0/1。
- 均值回归：等权组合上跑 Z-Score 反转，仓位 0/1。
- 成本：与 config/params.json 逐项一致（佣金万2.5双边最低5元/印花税万5卖出/滑点万2）。
- 幸存者偏差：退市股缺失会偏乐观，作为风险项登记，不粉饰。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantlab.engine.costs import load_params
from quantlab.engine.metrics import compute_metrics
from quantlab.strategy_params import StrategyParams
from quantlab.strategies.cta import CTAStrategy
from quantlab.strategies.meanrev import MeanReversionStrategy
from quantlab.risk.overfit import OverfitChecker
from quantlab.risk.var_model import VarModel
from quantlab.risk.gate import QualityGate, Element

PARAMS = load_params()
CACHE_DIR = ROOT / "data_cache"
OUT = ROOT / "output" / "universe_result.json"


def load_panel() -> tuple[pd.DataFrame, dict]:
    """从缓存加载全市场收盘价面板 + 数据质量统计。"""
    frames = {}
    sources = {}
    files = sorted(CACHE_DIR.glob("*.parquet"))
    for f in files:
        sym = f.stem
        try:
            df = pd.read_parquet(f)
            if "close" in df.columns and len(df) > 100:
                frames[sym] = df.set_index("date")["close"]
                sources[sym] = "/".join(sorted(df["source"].unique().tolist()))
        except Exception:
            continue
    panel = pd.DataFrame(frames).sort_index()
    return panel, sources


def compute_universe_returns(panel: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """全市场等权日收益 + 横截面动量因子。"""
    rets = panel.pct_change()
    # 剔除极端值（涨跌停/异常）
    rets = rets.clip(-0.11, 0.11)
    equal_weight = rets.mean(axis=1).fillna(0.0)
    return equal_weight, rets


def factor_topn_backtest(rets: pd.DataFrame, lookback: int = 20, topn: int = 50, rebal: int = 5,
                         params: StrategyParams | None = None,
                         with_positions: bool = False):
    """横截面多因子 TopN 等权策略（每 rebal 日调仓）。

    因子窗口/TopN/调仓周期来自 params；均用 t-1 及之前数据，无未来函数。
    """
    cm = __import__("quantlab.engine.costs", fromlist=["CostModel"]).CostModel()
    p = params or StrategyParams()
    topn, rebal = p.topn, p.rebal

    def zscore_cross(df: pd.DataFrame) -> pd.DataFrame:
        return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)

    reversal = -rets.rolling(p.factor_reversal).sum().shift(1)
    lowvol = -rets.rolling(p.factor_lowvol).std().shift(1)
    momentum = rets.rolling(p.factor_momentum).sum().shift(1)
    score = (zscore_cross(reversal) + zscore_cross(lowvol) + zscore_cross(momentum)) / 3

    dates = rets.index
    daily_r = []
    exposure = []  # 当日是否持仓（0/1），用于交易级期望收益
    held = []
    turnover_cost = 0.0
    for i, d in enumerate(dates):
        if i % rebal == 0:
            scores = score.iloc[i].dropna()
            if len(scores) >= topn:
                new_held = scores.nlargest(topn).index.tolist()
            else:
                new_held = scores.index.tolist()
            # 换手成本：按"换手金额占组合市值比例"计算
            if not held:
                turnover = 1.0
            else:
                changed = len(set(new_held) - set(held))
                turnover = changed / len(held)
            # 佣金按资金量折算(含最低5元)，滑点/印花税按比例
            turnover_cost = (
                2 * cm.commission_ratio(turnover, p.capital) +
                turnover * cm.stamp_tax_rate +
                2 * turnover * cm.slippage_rate
            )
            held = new_held
        else:
            turnover_cost = 0.0
        if held:
            day_ret = rets.loc[d, held].mean()
            daily_r.append(float(day_ret) if np.isfinite(day_ret) else 0.0)
            exposure.append(1.0)
        else:
            daily_r.append(0.0)
            exposure.append(0.0)
        if i % rebal == 0 and held:
            daily_r[-1] -= turnover_cost
    series = pd.Series(daily_r, index=dates)
    if with_positions:
        return series, pd.Series(exposure, index=dates)
    return series


def single_asset_strategy(price: pd.Series, kind: str,
                          params: StrategyParams | None = None,
                          with_positions: bool = False):
    """在等权组合上跑择时策略，返回日收益（含成本）。

    auto_select=False 时用用户固定参数；否则用默认参数（walk-forward 才做训练窗选参）。
    信号在收盘后生成，仓位整体 shift(1) 后在次日生效，与 walk-forward 口径一致。
    """
    cm = __import__("quantlab.engine.costs", fromlist=["CostModel"]).CostModel()
    p = params or StrategyParams()
    df = pd.DataFrame({"date": price.index, "close": price.values})
    if kind == "cta":
        fast = p.cta_fast if not p.auto_select else 20
        slow = p.cta_slow if not p.auto_select else 60
        sig = CTAStrategy(fast=fast, slow=slow).signals(df)
    else:
        window = p.mr_window if not p.auto_select else 20
        entry_z = p.mr_entry_z if not p.auto_select else -2.0
        exit_z = p.mr_exit_z if not p.auto_select else 0.0
        sig = MeanReversionStrategy(window=window, entry_z=entry_z, exit_z=exit_z).signals(df)
    # t 日收盘生成的信号只能在 t+1 日生效（防未来函数，与 walk-forward 一致）
    pos = sig["position"].shift(1).fillna(0).values
    asset_ret = price.pct_change().fillna(0.0).values
    # 仓位切换时扣成本；全额换手 turnover=1
    cap = (params or StrategyParams()).capital
    daily = []
    prev = 0
    for i, (p, r) in enumerate(zip(pos, asset_ret)):
        cost = 0.0
        if p != prev and prev == 0:  # 买入：佣金+滑点
            cost = cm.commission_ratio(1.0, cap) + cm.slippage_rate
        elif p != prev and prev == 1:  # 卖出：佣金+印花税+滑点
            cost = cm.commission_ratio(1.0, cap) + cm.stamp_tax_rate + cm.slippage_rate
        daily.append(float(p * r - cost * abs(p - prev)))
        prev = p
    series = pd.Series(daily, index=price.index)
    if with_positions:
        return series, pd.Series(pos, index=price.index)
    return series


def nav_from_returns(r: pd.Series) -> pd.Series:
    return (1 + r).cumprod()


def main():
    t0 = time.time()
    print("[1/3] 加载全市场面板...")
    panel, sources = load_panel()
    print(f"  股票数: {panel.shape[1]}, 交易日: {len(panel)}")
    print(f"  区间: {panel.index.min().date()} -> {panel.index.max().date()}")
    src_counts = {}
    for s in sources.values():
        src_counts[s] = src_counts.get(s, 0) + 1
    print(f"  数据源分布: {src_counts}")

    print("[2/3] 跑三策略...")
    equal_weight, rets = compute_universe_returns(panel)
    price = (1 + equal_weight).cumprod() * 10

    strategies = {}
    # 多因子横截面
    factor_r = factor_topn_backtest(rets)
    strategies["factor"] = factor_r
    # CTA 趋势
    strategies["cta"] = single_asset_strategy(price, "cta")
    # 均值回归
    strategies["meanrev"] = single_asset_strategy(price, "meanrev")

    print("[3/3] 汇总与质量门...")
    checker = OverfitChecker()
    vm = VarModel()
    gate = QualityGate()
    has_unadjusted = any("UNADJUSTED" in s for s in sources.values())

    payload = {
        "meta": {
            "universe": "A股全市场",
            "n_stocks": panel.shape[1],
            "n_days": len(panel),
            "date_start": str(panel.index.min().date()),
            "date_end": str(panel.index.max().date()),
            "source_dist": src_counts,
            "cost_model": PARAMS["costs"],
            "capital": PARAMS["capital"]["initial"],
            "no_leverage": True, "no_short": True,
            "note": "全市场横截面回测；退市股缺失存在幸存者偏差，作为风险项登记",
        },
        "strategies": {},
    }
    risk_elements = []
    for name, r in strategies.items():
        nav = nav_from_returns(r)
        m = compute_metrics(r, nav)
        # 样本外：后 1/4 区间
        split = int(len(r) * 0.75)
        oos = checker.oos_sharpe(r.iloc[:split], r.iloc[split:])
        ds = checker.deflated_sharpe(r, n_trials=20)
        payload["strategies"][name] = {
            "nav_curve": [{"date": str(pd.Timestamp(d).date()), "nav": round(float(v), 6)}
                          for d, v in zip(panel.index, nav.values)],
            "metrics": {k: round(float(v), 6) for k, v in m.items() if isinstance(v, (int, float, np.floating))},
            "oos": {k: round(float(v), 4) for k, v in oos.items()},
            "deflated_sharpe": round(float(ds), 4),
            "var": {k: round(float(v), 6) for k, v in vm.compute(r, 0.95).items()},
        }
        risk_elements.append({
            "name": f"{name} 绩效",
            "verdict": "WARN" if m["max_drawdown"] < -0.2 else "PASS",
            "if_risk": (f"样本内最大回撤 {m['max_drawdown']:.2%}；样本外 Sharpe {oos['out_sample_sharpe']:.2f} "
                        f"(衰减 {oos['decay']:.0%})；Deflated Sharpe {ds:.2f}"),
        })
    risk_elements.append({
        "name": "幸存者偏差",
        "verdict": "WARN",
        "if_risk": "退市股行情缺失（历史退市股无数据源），回测结果偏乐观；需加入退市股复核后再评估实盘可行性",
    })
    risk_elements.append({
        "name": "数据源口径",
        "verdict": "WARN" if has_unadjusted else "PASS",
        "if_risk": ("部分标的未复权，分红送转造成价格跳空，读数存在偏差" if has_unadjusted
                    else "东财前复权，需全市场容量与样本外滚动进一步验证"),
    })
    gate_els = [Element(**e) for e in risk_elements]
    payload["risk_elements"] = risk_elements
    payload["quality_gate"] = gate.review(gate_els)

    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    # 同步看板数据
    with open(ROOT / "dashboard" / "src" / "universe_data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

    print(f"  质量门: {payload['quality_gate']['verdict']}")
    for name, s in payload["strategies"].items():
        m = s["metrics"]
        print(f"  {name}: 年化={m['annual_return']:.4f} Sharpe={m['sharpe']:.3f} "
              f"回撤={m['max_drawdown']:.4f} 样本外Sharpe={s['oos']['out_sample_sharpe']:.3f}")
    print(f"总耗时: {(time.time()-t0)/60:.1f}min")
    print(f"结果: {OUT}")


if __name__ == "__main__":
    main()

"""生成看板数据：拉取真实行情（多源降级）-> 跑三策略 -> 输出 JSON。

输出 output/dashboard_data.json，字段与看板消费契约一致。
大范围全市场拉取成本高，默认用样本池；config 可调池大小。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantlab.data.loader import DataLoader
from quantlab.data.quality import check_no_lookahead
from quantlab.engine.costs import load_params
from quantlab.engine.metrics import compute_metrics
from quantlab.runner import run_signal_backtest
from quantlab.strategies.cta import CTAStrategy
from quantlab.strategies.meanrev import MeanReversionStrategy
from quantlab.strategies.factor import FactorStrategy
from quantlab.risk.overfit import OverfitChecker
from quantlab.risk.var_model import VarModel

PARAMS = load_params()
SAMPLE_POOL = ["000001", "600000", "000651", "600519", "000858"]


def fetch_pool(pool: list[str]) -> tuple[pd.DataFrame, str, str, list[str]]:
    """返回 (收盘价面板, 数据质量, 复权状态, 每只股票的source明细)。"""
    loader = DataLoader()
    frames = []
    sources = set()
    source_by_symbol = []
    for sym in pool:
        df = loader.fetch(sym, PARAMS["backtest"]["start"], PARAMS["backtest"]["end"], adjust="qfq")
        df = df.set_index("date")
        frames.append(df["close"].rename(sym))
        src = "/".join(sorted(df["source"].unique().tolist()))
        source_by_symbol.append(f"{sym}:{src}")
        sources.update(df["source"].unique().tolist())
    panel = pd.concat(frames, axis=1).sort_index()
    # 质量判定：任一合成源则整批标记；复权状态全为 EM_QFQ 才算前复权
    quality = "SYNTHETIC" if "SYNTHETIC" in sources else "REAL"
    if "SYNTHETIC" in sources:
        adjust_status = "SYNTHETIC"
    elif sources.issubset({"EM_QFQ"}):
        adjust_status = "QFQ"
    elif any("UNADJUSTED" in s for s in sources):
        adjust_status = "UNADJUSTED"
    else:
        adjust_status = "MIXED"
    return panel, quality, adjust_status, source_by_symbol


def build_strategy_curves(panel: pd.DataFrame) -> dict:
    """在等权组合面板上跑三策略信号。"""
    # 用等权组合净值作为标的
    assets = panel.pct_change().mean(axis=1).fillna(0.0)
    price = (1 + assets).cumprod() * 10

    curves = {}
    # CTA
    cta_sig = CTAStrategy(fast=20, slow=60).signals(pd.DataFrame({"date": price.index, "close": price}))
    cta_df = price.to_frame("close").join(cta_sig.set_index("date")["position"])
    cta_res = run_signal_backtest(cta_df.reset_index().rename(columns={"index": "date"}))
    curves["cta"] = cta_res

    # 均值回归
    mr_sig = MeanReversionStrategy(window=20, entry_z=-2.0, exit_z=0.0).signals(
        pd.DataFrame({"date": price.index, "close": price}))
    mr_df = price.to_frame("close").join(mr_sig.set_index("date")["position"])
    mr_res = run_signal_backtest(mr_df.reset_index().rename(columns={"index": "date"}))
    curves["meanrev"] = mr_res

    # 因子选股：以 20 日动量为因子，构造多头/空仓信号
    factor_df = price.to_frame("close").copy()
    factor_df["momentum"] = price.pct_change(20)
    factor_df["position"] = (factor_df["momentum"] > 0).astype(int)
    factor_df = factor_df.reset_index()
    factor_res = run_signal_backtest(factor_df)
    factor_eval = FactorStrategy(factor_cols=["momentum"]).evaluate(
        pd.DataFrame({"close": price, "momentum": factor_df["momentum"].values}))
    factor_res["factor_eval"] = factor_eval
    curves["factor"] = factor_res
    return curves


def main():
    panel, q, adjust_status, source_detail = fetch_pool(SAMPLE_POOL)
    print(f"data source quality: {q}, adjust: {adjust_status}, rows={len(panel)}, cols={len(panel.columns)}")
    print("source detail:", ", ".join(source_detail))
    print(f"date range: {panel.index.min()} -> {panel.index.max()}")

    curves = build_strategy_curves(panel)
    checker = OverfitChecker()
    vm = VarModel()

    payload = {
        "meta": {
            "generated_by": "generate_dashboard_data.py",
            "universe": PARAMS["market"]["universe"],
            "pool": SAMPLE_POOL,
            "pool_note": "样本池；全市场需扩大 SAMPLE_POOL 或使用缓存批量拉取",
            "data_quality": q,
            "adjust_status": adjust_status,
            "source_detail": source_detail,
            "date_start": str(panel.index.min().date()),
            "date_end": str(panel.index.max().date()),
            "cost_model": PARAMS["costs"],
            "capital": PARAMS["capital"]["initial"],
            "no_leverage": not PARAMS["leverage"]["allowed"],
            "no_short": not PARAMS["short_selling"]["allowed"],
        },
        "strategies": {},
    }
    for name, res in curves.items():
        nav = res["nav"]
        rets = res["returns"]
        entries = []
        for d, v in zip(panel.index, nav.values):
            entries.append({"date": str(pd.Timestamp(d).date()), "nav": round(float(v), 6)})
        m = res["metrics"]
        payload["strategies"][name] = {
            "nav_curve": entries,
            "metrics": {k: round(float(v), 6) for k, v in m.items() if isinstance(v, (int, float, np.floating))},
            "trade_count": len(res["trades"]),
            "var": vm.compute(rets, 0.95),
        }
    # 因子研究读数
    fe = curves["factor"].get("factor_eval", {})
    payload["factor_research"] = {
        "ic": fe.get("ic"), "icir": fe.get("icir"),
        "layer_returns": fe.get("layer_returns", []),
        "ic_corrected": fe.get("ic_corrected", {}),
        "data_warning": fe.get("data_warning", ""),
    }
    # 风控定级
    elements = []
    for name, res in curves.items():
        m = res["metrics"]
        elements.append({
            "name": f"{name} 绩效",
            "verdict": "WARN" if m["max_drawdown"] < -0.2 else "PASS",
            "if_risk": f"样本内最大回撤 {m['max_drawdown']:.2%}；样本外未单独标注" if m["max_drawdown"] < -0.2 else "回撤在阈值内，仍需样本外确认",
        })
    if q == "SYNTHETIC":
        ds_verdict, ds_if_risk = "FAIL", "使用合成数据，结论不可用于实盘"
    elif adjust_status == "QFQ":
        ds_verdict, ds_if_risk = "PASS", "东财源前复权，已核对复权口径；仍需全市场样本容量验证"
    elif adjust_status == "UNADJUSTED":
        ds_verdict, ds_if_risk = "WARN", "未复权数据：分红送转会导致价格跳空，因子与收益读数存在偏差，结论需复权后复核"
    elif adjust_status == "MIXED":
        ds_verdict, ds_if_risk = "WARN", "混合复权口径：不同标的复权状态不一致，横向对比失真，需统一口径后重跑"
    else:
        ds_verdict, ds_if_risk = "WARN", "复权状态未知，需人工核验"
    elements.append({"name": "数据源口径", "verdict": ds_verdict, "if_risk": ds_if_risk})
    gate = __import__("quantlab.risk.gate", fromlist=["QualityGate"]).QualityGate()
    els = [__import__("quantlab.risk.gate", fromlist=["Element"]).Element(**e) for e in elements]
    payload["quality_gate"] = gate.review(els)
    payload["risk_elements"] = elements

    out = ROOT / "output" / "dashboard_data.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    # 同步一份到 Vue 项目内，供 Vite 构建时静态导入（避免 file:// CORS）
    vue_data = ROOT / "dashboard" / "src" / "data.json"
    vue_data.parent.mkdir(exist_ok=True)
    with open(vue_data, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    print(f"written: {out}")
    print(f"quality gate: {payload['quality_gate']['verdict']}")
    for name, s in payload["strategies"].items():
        print(f"  {name}: annual={s['metrics'].get('annual_return',0):.4f} sharpe={s['metrics'].get('sharpe',0):.3f} mdd={s['metrics'].get('max_drawdown',0):.4f}")


if __name__ == "__main__":
    main()

"""看板服务：托管 Vue3 静态产物 + 提供按区间重算 API。

启动: python scripts/serve_dashboard.py
端点:
  GET /api/years                       -> 可用年份与默认区间
  GET /api/recompute?start=2018&end=2025&scope=universe -> 按区间重算三策略 + 滚动窗口
  GET /api/stable -> 稳定盈利策略研究的五候选验收读数与质量门判定
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantlab.walkforward import make_folds, walk_forward
from quantlab.result_cache import FoldCache, PayloadCache, data_fingerprint, CACHE_DIR
from quantlab.picker import pick_all
from quantlab.data_sample import build_sample_note
from quantlab.strategy_params import StrategyParams, PARAM_SPECS
from quantlab.engine.costs import load_params
from quantlab.engine.metrics import compute_metrics
from quantlab.strategies.cta import CTAStrategy
from quantlab.strategies.meanrev import MeanReversionStrategy
from quantlab.risk.overfit import OverfitChecker
from quantlab.risk.var_model import VarModel
from quantlab.risk.gate import QualityGate, Element
from scripts.run_universe_backtest import (
    load_panel, compute_universe_returns, factor_topn_backtest,
    single_asset_strategy, nav_from_returns,
)

PARAMS = load_params()
# 部署到门户时可用环境变量覆盖静态目录；默认仍为项目内 dist
DIST = Path(os.environ.get("QUANTLAB_DIST", str(ROOT / "dashboard" / "dist")))
PORT = int(os.environ.get("QUANTLAB_PORT", "4180"))
app = Flask(__name__, static_folder=str(DIST), static_url_path="")

# 面板缓存：避免每次请求重载 4983 个 parquet（约20秒）
_PANEL_CACHE: dict[str, object] = {}
_PAYLOAD_CACHE = PayloadCache()


def get_panel(scope: str):
    if scope not in _PANEL_CACHE:
        panel, sources = load_panel()
        _PANEL_CACHE[scope] = (panel, sources)
    return _PANEL_CACHE[scope]


@app.route("/")
def index():
    return send_from_directory(str(DIST), "index.html")


@app.route("/api/years")
def api_years():
    panel, _ = get_panel("universe")
    years = sorted(set(panel.index.year))
    return jsonify({
        "years": years,
        "default_start": PARAMS["backtest"]["start"][:4],
        "default_end": PARAMS["backtest"]["end"][:4],
        "n_stocks": panel.shape[1],
    })


@app.route("/api/recompute")
def api_recompute():
    t0 = time.time()
    start = int(request.args.get("start", PARAMS["backtest"]["start"][:4]))
    end = int(request.args.get("end", PARAMS["backtest"]["end"][:4]))
    scope = request.args.get("scope", "universe")
    if end - start < 4:
        return jsonify({"error": "区间至少需要5年（3年训练+1年样本外+至少1折）"}), 400
    if end - start > 12:
        return jsonify({"error": "区间上限12年"}), 400

    # 解析策略参数：query 里带 params_json 或平铺参数
    raw_params = request.args.get("params_json")
    if raw_params:
        try:
            user_params = json.loads(raw_params)
        except Exception:
            user_params = {}
    else:
        user_params = {k: request.args[k] for k in PARAM_SPECS if k in request.args}
    params = StrategyParams.from_dict(user_params)
    phash = params.hash()

    # 第一层：整区间 payload 磁盘缓存（同区间 + 同参数秒回）
    cached = _PAYLOAD_CACHE.load(scope, start, end, extra=phash)
    if cached is not None:
        cached["meta"]["cache_hit"] = "payload"
        return jsonify(cached)

    panel, sources = get_panel(scope)
    # 按整体区间切片
    mask = (panel.index.year >= start) & (panel.index.year <= end)
    sub = panel.loc[mask]
    if len(sub) < 100:
        return jsonify({"error": "区间内有效交易日不足"}), 400

    # --- 全区间策略（用于净值对比图）---
    equal_weight, rets = compute_universe_returns(sub)
    price = nav_from_returns(equal_weight) * 10
    strategies = {
        "factor": factor_topn_backtest(rets, params=params, with_positions=True),
        "cta": single_asset_strategy(price, "cta", params=params, with_positions=True),
        "meanrev": single_asset_strategy(price, "meanrev", params=params, with_positions=True),
    }
    checker, vm = OverfitChecker(), VarModel()
    result_strategies = {}
    risk_elements = []
    for name, (r, pos) in strategies.items():
        nav = nav_from_returns(r)
        # 接入交易级胜率/盈亏比/期望收益（positions 为当日持仓 0/1）
        m = compute_metrics(r, nav, positions=pos)
        split = int(len(r) * 0.75)
        oos = checker.oos_sharpe(r.iloc[:split], r.iloc[split:])
        ds = checker.deflated_sharpe(r, n_trials=20)
        result_strategies[name] = {
            "nav_curve": [{"date": str(pd_date.date()), "nav": round(float(v), 6)}
                          for pd_date, v in zip(sub.index, nav.values)],
            "metrics": {k: round(float(v), 6) for k, v in m.items()
                        if isinstance(v, (int, float)) and math.isfinite(v)},
            "trade_count": int(m.get("n_trades", 0)),
            # 多因子为连续持仓+周期调仓，没有离散 entry→exit，整段算 1 笔会虚增胜率/期望
            "trade_metrics_applicable": name != "factor",
            "oos": {k: round(float(v), 4) for k, v in oos.items()},
            "deflated_sharpe": round(float(ds), 4),
            "var": {k: round(float(v), 6) for k, v in vm.compute(r, 0.95).items()},
        }
        risk_elements.append({
            "name": f"{name} 绩效",
            "verdict": "WARN" if m["max_drawdown"] < -0.2 else "PASS",
            "if_risk": (f"全区间最大回撤 {m['max_drawdown']:.2%}；简单切分样本外 Sharpe {oos['out_sample_sharpe']:.2f}；"
                        f"Deflated Sharpe {ds:.2f}；请以滚动窗口 OOS 结果为准"),
        })

    # --- 滚动窗口（3年训练+1年样本外）---
    # 第二层：fold 级磁盘缓存，单折只依赖 test 年前3年训练窗，跨区间复用
    fold_cache = FoldCache(scope)
    wf_before = (fold_cache.hits, fold_cache.misses)
    years = list(range(start, end + 1))
    folds = make_folds(years, 3, 1, 1)
    # cache_ns 纳入参数 hash：不同参数的同一 test 年不能复用缓存
    wf = walk_forward(sub, folds, fold_cache=fold_cache,
                      cache_ns=f"{scope}_{phash}", params=params)
    risk_elements.append({
        "name": "滚动窗口样本外",
        "verdict": "PASS" if len(wf["folds"]) >= 1 else "WARN",
        "if_risk": (f"已完成 {len(wf['folds'])} 折 3年训练+1年样本外逐年滚动；"
                    "训练窗仅用于选参/定因子方向，样本外不回头调参"),
    })
    risk_elements.append({
        "name": "幸存者偏差",
        "verdict": "WARN",
        "if_risk": "退市股行情缺失，回测偏乐观，需加入退市股复核后再评估实盘可行性",
    })
    src_counts: dict[str, int] = {}
    for s in sources.values():
        src_counts[s] = src_counts.get(s, 0) + 1
    has_unadj = any("UNADJUSTED" in s for s in sources)
    risk_elements.append({
        "name": "数据源口径",
        "verdict": "WARN" if has_unadj else "PASS",
        "if_risk": "部分标的未复权，读数有偏差" if has_unadj else "东财前复权，仍须全市场容量验证",
    })
    gate = QualityGate().review([Element(**e) for e in risk_elements])

    payload = {
        "meta": {
            "universe": "A股全市场" if scope == "universe" else "样本池",
            "scope": scope,
            "start": start, "end": end,
            "date_start": str(sub.index.min().date()),
            "date_end": str(sub.index.max().date()),
            "n_stocks": sub.shape[1], "n_days": len(sub),
            "source_dist": src_counts,
            "data_quality": "REAL",
            "adjust_status": "UNADJUSTED" if has_unadj else "QFQ",
            "cost_model": PARAMS["costs"],
            "capital": params.capital,
            "no_leverage": True, "no_short": True,
            "strategy_params": params.to_dict(),
            "strategy_params_hash": phash,
            "strategy_params_label": params.label(),
            # 只有真正复用了缓存才标记；首次冷算（0 折命中）不显示命中提示
            "cache_hit": "fold" if (fold_cache.hits - wf_before[0]) > 0 else "",
            "fold_cache_hits": fold_cache.hits - wf_before[0],
            "fold_cache_misses": fold_cache.misses - wf_before[1],
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "strategies": result_strategies,
        "walkforward": wf,
        "data_sample": build_sample_note(
            selected_n=sub.shape[1],
            selected_start=str(sub.index.min().date()),
            selected_end=str(sub.index.max().date()),
        ),
        "risk_elements": risk_elements,
        "quality_gate": gate,
    }
    _PAYLOAD_CACHE.save(scope, start, end, payload, extra=phash)
    app.logger.info(f"recompute {start}-{end} p={phash} in {payload['meta']['elapsed_sec']}s "
                    f"(fold hits={payload['meta']['fold_cache_hits']} misses={payload['meta']['fold_cache_misses']})")
    return jsonify(payload)


@app.route("/api/params")
def api_params():
    """返回可调参数规格与默认值，供前端生成控件。"""
    return jsonify({
        "specs": PARAM_SPECS,
        "defaults": StrategyParams().to_dict(),
        "note": "auto_select=true 时 CTA/均值回归走训练窗网格选参，手动参数在固定模式下生效；"
                "多因子窗口/TopN/调仓周期始终生效，因子方向始终由训练窗IC决定",
    })


# ---------- 稳定盈利策略研究：产物归一化与硬门槛判定 ----------
STABLE_THRESHOLDS = {
    "calmar": 0.8,
    "sharpe": 0.8,
    "max_drawdown": -0.2,
    "expectancy": 0.0,
    "expectancy_ci_low": 0.0,
    "cost_x2_expectancy": 0.0,
    "cost_x2_calmar": 0.5,
    "positive_expectancy_ratio": 0.7,
    "deflated_z": 1.645,
    "oos_max_usage": 3,
}

STABLE_META = {
    "A": {"name": "宏观过滤 ETF 趋势", "en": "MFT"},
    "B": {"name": "跨资产动量轮动", "en": "XMR"},
    "C": {"name": "宏观条件化多因子", "en": "RCF"},
    "D": {"name": "训练窗优选轮动", "en": "TOR"},
    "E": {"name": "现金增强波动目标轮动", "en": "CTVR"},
}


def _safe_num(value, digits: int = 4):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return round(v, digits) if math.isfinite(v) else None


def _judge_stable(key: str, m: dict, rand: dict, cost: dict,
                  sens: dict | None, oos_usage: int) -> tuple[str, list[str], dict]:
    """按研究方案的硬门槛与过拟合四件套给出候选判定。"""
    t = STABLE_THRESHOLDS

    def val(k: str, default: float = 0.0) -> float:
        v = m.get(k, default)
        return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else default

    c2 = cost.get("x2.0", {})
    checks = {
        "oos": oos_usage <= t["oos_max_usage"],
        "sensitivity": (None if not sens else
                        float(sens.get("positive_expectancy_ratio", 0)) >= t["positive_expectancy_ratio"]),
        "random": float(rand.get("deflated_z", 0)) >= t["deflated_z"],
        "cost": (float(c2.get("expectancy", 0)) > 0 and
                 float(c2.get("calmar", 0)) >= t["cost_x2_calmar"]),
    }
    reasons = []
    if val("calmar") < t["calmar"]:
        reasons.append(f"Calmar {val('calmar'):.3f} < {t['calmar']}")
    if val("sharpe") < t["sharpe"]:
        reasons.append(f"Sharpe {val('sharpe'):.3f} < {t['sharpe']}")
    mdd = val("max_drawdown", -1.0)
    if mdd < t["max_drawdown"]:
        reasons.append(f"最大回撤 {mdd:.2%} 超过 20%")
    if val("expectancy") <= 0 or val("expectancy_ci_low") <= 0:
        reasons.append("期望收益或 95%CI 下界不为正")
    if not checks["cost"]:
        reasons.append("成本×2 后未同时满足 Expectancy>0 且 Calmar≥0.5")
    if not checks["random"]:
        reasons.append("随机路径对照不显著（Deflated z < 1.645）")
    if checks["sensitivity"] is False:
        reasons.append("参数邻域正期望比例 < 70%")
    if not checks["oos"]:
        reasons.append("样本外使用超过 3 次")

    if not reasons and checks["sensitivity"] is not False:
        verdict = "通过"
    elif key in ("A", "B", "C"):
        verdict = "淘汰"
    elif oos_usage >= 3:
        verdict = "存疑"
    else:
        verdict = "未达门槛"
    return verdict, reasons, checks


def _build_stable_candidate(key: str, m: dict, rand: dict, cost: dict,
                            sens: dict | None, oos_usage: int) -> dict:
    verdict, reasons, checks = _judge_stable(key, m, rand, cost, sens, oos_usage)
    c2, c3 = cost.get("x2.0", {}), cost.get("x3.0", {})
    return {
        "key": key,
        "name": STABLE_META[key]["name"],
        "en": STABLE_META[key]["en"],
        "calmar": _safe_num(m.get("calmar")),
        "sharpe": _safe_num(m.get("sharpe")),
        "annual_return": _safe_num(m.get("annual_return")),
        "max_drawdown": _safe_num(m.get("max_drawdown")),
        "expectancy": _safe_num(m.get("expectancy")),
        "ci_low": _safe_num(m.get("expectancy_ci_low")),
        "ci_high": _safe_num(m.get("expectancy_ci_high")),
        "win_rate": _safe_num(m.get("win_rate")),
        "profit_factor": _safe_num(m.get("profit_factor")),
        "n_trades": int(m.get("n_trades", 0)),
        "cost_x2": {"calmar": _safe_num(c2.get("calmar")),
                    "expectancy": _safe_num(c2.get("expectancy"))},
        "cost_x3": {"calmar": _safe_num(c3.get("calmar")),
                    "expectancy": _safe_num(c3.get("expectancy"))},
        "deflated_z": _safe_num(rand.get("deflated_z")),
        "positive_expectancy_ratio": (_safe_num(sens.get("positive_expectancy_ratio"))
                                      if sens else None),
        "oos_usage": int(oos_usage),
        "four_checks": checks,
        "verdict": verdict,
        "reasons": reasons,
    }


def _normalize_stable() -> dict:
    base = ROOT / "output"
    abc = json.loads((base / "stable_strategy_results.json").read_text(encoding="utf-8"))
    d = json.loads((base / "stable_candidate_d.json").read_text(encoding="utf-8"))
    e = json.loads((base / "stable_candidate_e.json").read_text(encoding="utf-8"))
    candidates = []
    for key in ("A", "B", "C"):
        v = abc["results"][key]
        candidates.append(_build_stable_candidate(
            key, v["metrics"], v.get("random_check", {}),
            v.get("cost_sensitivity", {}), v.get("sensitivity"), 1))
    for key, obj in (("D", d), ("E", e)):
        candidates.append(_build_stable_candidate(
            key, obj["metrics"], obj.get("random_check", {}),
            obj.get("cost_sensitivity", {}), None,
            obj.get("meta", {}).get("oos_usage", 1)))
    gaps_path = base / "macro_data_gaps.json"
    gaps = (json.loads(gaps_path.read_text(encoding="utf-8")).get("gaps", [])
            if gaps_path.exists() else [])
    passed = [c["key"] for c in candidates if c["verdict"] == "通过"]
    return {
        "as_of": e.get("meta", {}).get("as_of", ""),
        "thresholds": STABLE_THRESHOLDS,
        "candidates": candidates,
        "final_verdict": "放行" if passed else "不放行",
        "passed_keys": passed,
        "note": ("候选 E 的 Calmar/Sharpe/Expectancy 三项核心指标已达标，但随机路径对照不显著、"
                 "参数邻域未做、样本外使用 4 次，质量门不放行；回测不等于实盘表现，不构成投资建议。"),
        "gaps": gaps,
    }


@app.route("/api/stable")
def api_stable():
    try:
        return jsonify(_normalize_stable())
    except FileNotFoundError as exc:
        return jsonify({"error": f"稳定策略研究产物缺失：{exc}"}), 404


@app.route("/api/sample")
def api_sample():
    return jsonify(build_sample_note())


@app.route("/api/picks")
def api_picks():
    """按策略选股：最新截面信号清单 + 股票名称。仅研究用途。"""
    topn = int(request.args.get("topn", 20))
    topn = max(5, min(topn, 50))
    panel, _ = get_panel("universe")
    result = pick_all(panel, topn=topn)
    # 附股票名称（新浪快照，失败则名称留空，不影响信号）
    try:
        import akshare as ak
        names_df = ak.stock_zh_a_spot_sina()
        name_map = dict(zip(names_df["代码"].astype(str).str[-6:], names_df["名称"].astype(str)))
        for s in result["strategies"].values():
            for p in s.get("picks", []):
                p["name"] = name_map.get(p["symbol"], "")
    except Exception:
        for s in result["strategies"].values():
            for p in s.get("picks", []):
                p["name"] = ""
    return jsonify(result)


@app.route("/api/cache/stats")
def api_cache_stats():
    return jsonify({
        "fingerprint": data_fingerprint(),
        "payload": _PAYLOAD_CACHE.stats(),
        "panel_loaded": list(_PANEL_CACHE.keys()),
    })


@app.route("/api/cache/clear", methods=["POST"])
def api_cache_clear():
    import shutil
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
    _PANEL_CACHE.clear()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return jsonify({"cleared": True})


if __name__ == "__main__":
    print(f"QuantLab 看板服务启动: http://127.0.0.1:{PORT}  (静态目录 {DIST})", flush=True)
    app.run(host="127.0.0.1", port=PORT, debug=False, threaded=True)

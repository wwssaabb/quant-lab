"""研究数据样本说明：从真实统计文件生成，不编造。

数据来源：
- config/params.json          口径（清洗规则、区间、成本）
- data_cache/universe.json    标的池清单与数量
- output/fetch_stats.json     拉取统计（成功/降级/失败、数据源分布）
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def build_sample_note(selected_n: int | None = None, selected_start: str | None = None,
                      selected_end: str | None = None) -> dict:
    """生成数据样本说明（全部来自真实文件）。"""
    params = _load_json(ROOT / "config" / "params.json") or {}
    universe = _load_json(ROOT / "data_cache" / "universe.json") or {}
    stats = _load_json(ROOT / "output" / "fetch_stats.json") or {}
    funnel = _load_json(ROOT / "output" / "universe_funnel.json") or {}

    market = params.get("market", {})
    bt = params.get("backtest", {})
    cost = params.get("costs", {})
    u_count = int(universe.get("count", 0))
    status = stats.get("status", {})
    sources = stats.get("source", {})

    total = int(stats.get("total", u_count))
    fetched = int(status.get("fetched", 0))
    fallback = int(status.get("fetched_fallback", 0))
    failed = int(status.get("failed", 0))
    em_qfq = int(sources.get("EM_QFQ", fetched))
    sina = int(sources.get("SINA_UNADJUSTED", fallback))

    rules = []
    if market.get("exclude_st"):
        rules.append("排除 ST/*ST")
    if market.get("exclude_delisted"):
        rules.append("排除已退市标记")
    if market.get("exclude_suspended"):
        rules.append("剔除停牌日")
    rules.append("仅沪深主板/创业板/科创板（60/00/30/68），不含北交所")

    caveats = []
    if failed > 0:
        caveats.append(f"{failed} 只标的无数据（多为历史退市股），存在幸存者偏差，回测结果偏乐观")
    if sina > 0:
        caveats.append(f"{sina} 只降级新浪未复权源，分红送转会形成价格跳空，读数有偏差")
    caveats.append("样本为当前时点仍存续的标的，历史退市股缺失，未做退市股复核")
    caveats.append("未做容量与冲击成本实测，冲击成本并入滑点假设")

    return {
        "title": "研究数据样本说明",
        "universe": {
            "market": market.get("universe", "A股全市场"),
            "candidate_count": total,
            "cleaned_count": u_count,
            "selected_count": selected_n if selected_n is not None else u_count,
            "clean_rules": rules,
            "funnel": funnel or None,
        },
        "period": {
            "config_start": bt.get("start", ""),
            "config_end": bt.get("end", ""),
            "selected_start": selected_start or bt.get("start", ""),
            "selected_end": selected_end or bt.get("end", ""),
            "frequency": params.get("frequency", "daily"),
            "rolling": bt.get("rolling", {}),
        },
        "data_source": {
            "em_qfq_count": em_qfq,
            "sina_unadjusted_count": sina,
            "fetched_count": fetched,
            "fallback_count": fallback,
            "failed_count": failed,
            "adjust_note": "扩展区间时整段重拉，保证全序列同一前复权基准（前复权价随分红送转调整）",
        },
        "cost_assumption": {
            "commission": f"万{round(cost.get('commission_rate', 0) * 10000, 2)}双边，最低¥{cost.get('commission_min', 0)}/笔",
            "stamp_tax": f"万{round(cost.get('stamp_tax_rate', 0) * 10000, 2)}仅卖出",
            "slippage": f"万{round(cost.get('slippage_rate', 0) * 10000, 2)}，冲击成本并入",
            "leverage": "禁用" if not params.get("leverage", {}).get("allowed", False) else "允许",
            "short": "禁用" if not params.get("short_selling", {}).get("allowed", False) else "允许",
        },
        "caveats": caveats,
        "compliance": "数据样本说明仅供研究复核，不构成投资建议；回测结果不等于实盘表现",
    }

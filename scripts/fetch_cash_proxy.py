"""P0 补充：为空仓资金增加可交易的现金替代收益序列。

选择 511880（银华日利货币 ETF）前复权日线：
- 场内货币 ETF 的未复权价格恒定在 100 附近，收益以份额形式发放；
- 东财前复权价已把这部分收益还原（2018-2026 年化约 2.1%，日波动 0.018%），
  可作为"空仓资金吃 carry"的可交易代理。

本脚本只向既有 macro_panel.parquet 追加 cash_close 列，不改动已有列，
避免重新拉取外盘数据造成面板漂移。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import akshare as ak
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PANEL = ROOT / "data_cache" / "macro" / "macro_panel.parquet"
GAPS = ROOT / "output" / "macro_data_gaps.json"
SYMBOL, NAME = "511880", "cash_etf"
START, END = "20180101", "20261129"


def fetch() -> pd.Series:
    df = ak.fund_etf_hist_em(
        symbol=SYMBOL, period="daily", start_date=START, end_date=END, adjust="qfq"
    )
    s = pd.to_numeric(df["收盘"], errors="coerce")
    s.index = pd.to_datetime(df["日期"], errors="coerce")
    return s.dropna().sort_index()[~s.index.duplicated(keep="last")].rename(f"{NAME}_close")


def main() -> None:
    if not PANEL.exists():
        raise SystemExit(f"找不到宏观面板：{PANEL}，请先运行 fetch_macro_panel.py")
    panel = pd.read_parquet(PANEL)
    s = fetch()
    aligned = s.reindex(panel.index).ffill(limit=5)
    miss = int(aligned.isna().sum())
    if miss:
        raise SystemExit(f"现金替代序列对齐后缺失 {miss} 个交易日，拒绝写入")
    panel[f"{NAME}_close"] = aligned
    panel.to_parquet(PANEL)

    gap = {
        "item": "cash_etf_proxy",
        "status": "qfq_carry_proxy",
        "detail": (
            f"{SYMBOL} 银华日利货币 ETF 东财前复权价作为空仓现金收益代理；"
            f"未复权价恒定在 100 附近不反映 carry，前复权价年化约 2.1%。"
            f"对齐后缺失 {miss}/{len(panel)} 交易日。"
        ),
    }
    data = json.loads(GAPS.read_text(encoding="utf-8")) if GAPS.exists() else {
        "as_of": time.strftime("%Y-%m-%d %H:%M:%S"), "gaps": []
    }
    data["gaps"] = [g for g in data.get("gaps", []) if g.get("item") != gap["item"]] + [gap]
    data["columns"] = list(panel.columns)
    GAPS.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[cash] {SYMBOL} qfq aligned {len(aligned)} days, missing={miss}")
    print(f"[done] {PANEL} shape={panel.shape}; gaps={GAPS}")


if __name__ == "__main__":
    main()

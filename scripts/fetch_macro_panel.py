"""P0 数据探针：拉取跨资产特征与 ETF 日线，生成对齐面板并登记缺口。

口径（与《稳定盈利策略研究方案.md》一致）：
- A 股日历：以 510300 ETF 的交易日为准（新浪日线，L2）。
- 外盘序列（SOX / DXY代理 / WTI / 黄金）统一 shift(1) 后对齐到 A 股交易日，
  避免 A 股收盘早于外盘收盘造成的未来函数。
- 美元指数：AKShare 的东财接口在本次实测触发 push2 限流，改用 FRED 官方
  DTWEXBGS（美元广义贸易加权指数）作为 DXY 代理，并在缺口文件中如实登记。
"""
from __future__ import annotations

import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import akshare as ak

CACHE = ROOT / "data_cache" / "macro"
OUT = CACHE / "macro_panel.parquet"
GAPS = ROOT / "output" / "macro_data_gaps.json"
START, END = "2018-01-01", "2026-11-29"


def _norm(df: pd.DataFrame, date_col: str, value_col: str, name: str) -> pd.Series:
    d = df[[date_col, value_col]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors="coerce")
    d[value_col] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna().set_index(date_col)[value_col].sort_index()
    d.name = name
    return d[~d.index.duplicated(keep="last")]


def fetch_sox() -> pd.Series:
    df = ak.index_us_sox_em()
    return _norm(df, "日期", "最新值", "sox")


def fetch_wti() -> pd.Series:
    df = ak.futures_foreign_hist_sina(symbol="CL")
    return _norm(df, "date", "close", "wti")


def fetch_gold() -> pd.Series:
    df = ak.futures_foreign_hist_sina(symbol="GC")
    return _norm(df, "date", "close", "gold")


def fetch_dxy_proxy() -> pd.Series:
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTWEXBGS"
    with urllib.request.urlopen(url, timeout=60) as r:
        raw = r.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(raw))
    return _norm(df, "observation_date", "DTWEXBGS", "dxy_proxy")


def fetch_etf(symbol: str, name: str) -> pd.DataFrame:
    df = ak.fund_etf_hist_sina(symbol=symbol)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ("open", "high", "low", "close", "volume", "amount"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["date", "close"]).set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    out = df[["open", "high", "low", "close", "volume", "amount"]]
    out.columns = [f"{name}_{c}" for c in out.columns]
    return out


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    gaps = []
    series = {}
    for name, fn in (("sox", fetch_sox), ("wti", fetch_wti),
                     ("gold", fetch_gold), ("dxy_proxy", fetch_dxy_proxy)):
        t = time.time()
        try:
            s = fn()
            series[name] = s
            print(f"[macro] {name}: {len(s)} rows, {s.index.min().date()} -> {s.index.max().date()} ({time.time()-t:.1f}s)")
        except Exception as e:
            gaps.append({"item": name, "status": "fetch_failed", "detail": f"{type(e).__name__}: {e}"})
            print(f"[macro] {name}: FAILED {e}")
    gaps.append({
        "item": "dxy_exact",
        "status": "proxy_used",
        "detail": "AKShare index_global_hist_em(美元指数) 触发东方财富 push2 限流；"
                  "改用 FRED DTWEXBGS 美元广义贸易加权指数作代理。与 ICE DXY 成分权重不同，置信度折损。",
    })
    gaps.append({
        "item": "etf_adjustment",
        "status": "unadjusted",
        "detail": "新浪 ETF 日线未复权；分红除权可能造成价格跳空，成本敏感性中需关注。",
    })

    etfs = {}
    for sym, name in (("sh510300", "hs300"), ("sh510500", "zz500"),
                      ("sz159915", "gem"), ("sh518880", "gold_etf")):
        t = time.time()
        try:
            etfs[name] = fetch_etf(sym, name)
            print(f"[etf] {name}: {len(etfs[name])} rows ({time.time()-t:.1f}s)")
        except Exception as e:
            gaps.append({"item": f"etf_{name}", "status": "fetch_failed", "detail": f"{type(e).__name__}: {e}"})
            print(f"[etf] {name}: FAILED {e}")

    if "hs300" not in etfs:
        raise SystemExit("510300 日线获取失败，无法确定 A 股交易日历")
    calendar = etfs["hs300"].index[(etfs["hs300"].index >= START) & (etfs["hs300"].index <= END)]

    panel = pd.DataFrame(index=calendar)
    for name, s in series.items():
        # 关键：外盘 t 日收盘对 A 股 t 日不可知，统一滞后一日
        lag = s.shift(1).reindex(calendar).ffill(limit=5)
        panel[name] = lag
    for df in etfs.values():
        panel = panel.join(df.reindex(calendar).ffill(limit=5))

    for name, s in series.items():
        miss = int(panel[name].isna().sum())
        gaps.append({
            "item": f"align_{name}",
            "status": "ok" if miss == 0 else "missing_days",
            "detail": f"shift(1)+ffill(limit=5) 后缺失 {miss}/{len(panel)} 交易日",
        })

    panel.to_parquet(OUT)
    GAPS.parent.mkdir(parents=True, exist_ok=True)
    GAPS.write_text(json.dumps({
        "as_of": time.strftime("%Y-%m-%d %H:%M:%S"),
        "calendar": "510300 ETF 交易日（新浪）",
        "rows": len(panel),
        "date_start": str(panel.index.min().date()),
        "date_end": str(panel.index.max().date()),
        "columns": list(panel.columns),
        "gaps": gaps,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] {OUT} shape={panel.shape}; gaps={GAPS}")


if __name__ == "__main__":
    main()

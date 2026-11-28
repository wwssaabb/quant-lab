"""全市场历史行情并发拉取：断点续传 + 并发5 + 失败重试 + 如实统计。

用法：
    python scripts/fetch_universe.py              # 全市场
    python scripts/fetch_universe.py --limit 200  # 先跑200只验证
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import akshare as ak

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantlab.data.universe import build_universe
from quantlab.data.loader import DataLoader, normalize_em_columns
from quantlab.engine.costs import load_params

PARAMS = load_params()
START = PARAMS["backtest"]["start"].replace("-", "")
END = PARAMS["backtest"]["end"].replace("-", "")
CACHE_DIR = ROOT / "data_cache"
MAX_WORKERS = 5
MAX_RETRY = 3
STATS_PATH = ROOT / "output" / "fetch_stats.json"


def fetch_one(symbol: str, refresh: bool = False) -> dict:
    """单只股票：缓存命中则跳过；refresh=True 强制重拉（前复权基准更新时需要）。

    注意：前复权价格会随最新分红送转调整，扩展区间时若只追加新数据、保留旧历史价，
    会在新旧交界处产生口径断裂。因此扩展区间必须整段重拉，保证全序列同一复权基准。
    """
    loader = DataLoader(cache_dir=CACHE_DIR)
    cached = loader.load_cache(symbol)
    if cached is not None and len(cached) > 0 and not refresh:
        src = "/".join(sorted(cached["source"].unique().tolist()))
        return {"symbol": symbol, "status": "cached", "rows": len(cached), "source": src}

    last_err = ""
    for attempt in range(MAX_RETRY):
        try:
            raw = ak.stock_zh_a_hist_em(
                symbol=symbol, period="daily", start_date=START, end_date=END, adjust="qfq")
            if raw is not None and len(raw) > 0:
                df = normalize_em_columns(raw, symbol, "EM_QFQ")
                loader.save_cache(df, symbol)
                return {"symbol": symbol, "status": "fetched", "rows": len(df), "source": "EM_QFQ"}
            last_err = "empty"
        except Exception as e:
            last_err = f"{type(e).__name__}:{str(e)[:60]}"
        if attempt < MAX_RETRY - 1:
            time.sleep(1.5 * (attempt + 1))
    # 东财彻底失败 -> 新浪降级（未复权，如实标记）
    try:
        sina_sym = ("sh" if symbol.startswith("6") else "sz") + symbol
        raw = ak.stock_zh_a_hist_sina(symbol=sina_sym, start_date=PARAMS["backtest"]["start"], end_date=PARAMS["backtest"]["end"])
        if raw is not None and len(raw) > 0:
            from quantlab.data.loader import normalize_columns
            df = normalize_columns(raw, symbol, "SINA_UNADJUSTED")
            loader.save_cache(df, symbol)
            return {"symbol": symbol, "status": "fetched_fallback", "rows": len(df), "source": "SINA_UNADJUSTED"}
    except Exception as e:
        last_err += f" | sina:{type(e).__name__}"
    return {"symbol": symbol, "status": "failed", "rows": 0, "source": "", "error": last_err}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只拉前N只（验证用），0=全市场")
    ap.add_argument("--force-universe", action="store_true", help="强制刷新标的池")
    ap.add_argument("--refresh", action="store_true", help="强制重拉全部（扩展区间/前复权基准更新时必须）")
    args = ap.parse_args()

    print("[1/3] 构建全市场标的池...")
    symbols = build_universe(force=args.force_universe)
    if args.limit:
        symbols = symbols[:args.limit]
    print(f"  标的数: {len(symbols)}")

    # 统计已有缓存；refresh 模式下全部重拉（前复权基准需统一）
    loader = DataLoader(cache_dir=CACHE_DIR)
    if args.refresh:
        cached_n, todo = 0, list(symbols)
        print(f"  refresh 模式：强制重拉全部 {len(todo)} 只（统一前复权基准）")
    else:
        cached_n = sum(1 for s in symbols if loader.load_cache(s) is not None)
        todo = [s for s in symbols if loader.load_cache(s) is None]
        print(f"  已缓存: {cached_n}, 待拉取: {len(todo)}")

    print(f"[2/3] 并发拉取（workers={MAX_WORKERS}）...")
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(fetch_one, s, args.refresh): s for s in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            if i % 200 == 0 or i == len(todo):
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0
                eta = (len(todo) - i) / rate / 60 if rate > 0 else 0
                print(f"  进度 {i}/{len(todo)}  成功={sum(1 for x in results if x['status']!='failed')}  "
                      f"失败={sum(1 for x in results if x['status']=='failed')}  "
                      f"用时={elapsed/60:.1f}min  预计剩余={eta:.1f}min", flush=True)

    print("[3/3] 汇总统计...")
    all_results = [{"symbol": s, "status": "cached", "rows": 0, "source": "cached"} for s in symbols[:cached_n]] + results
    status_count = Counter(r["status"] for r in all_results)
    source_count = Counter(r["source"] for r in all_results if r["source"])
    stats = {
        "total": len(symbols),
        "status": dict(status_count),
        "source": dict(source_count),
        "elapsed_min": round((time.time() - t0) / 60, 2),
        "failed_symbols": [r["symbol"] for r in all_results if r["status"] == "failed"][:50],
        "start": START, "end": END,
    }
    STATS_PATH.parent.mkdir(exist_ok=True)
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"  状态: {dict(status_count)}")
    print(f"  数据源: {dict(source_count)}")
    print(f"  总耗时: {stats['elapsed_min']}min")
    print(f"  统计已写入: {STATS_PATH}")


if __name__ == "__main__":
    main()

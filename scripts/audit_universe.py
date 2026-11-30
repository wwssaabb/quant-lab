"""标的池筛选漏斗审计：从真实文件与实时扫描生成逐层统计。

输出 output/universe_funnel.json，供数据样本说明展示「原本池组成 + 逐层筛除」。

数字分三组，互不混用（数据源/时点不同，明确标注）：
- snapshot：当前时点扫描全市场快照，说明清洗规则筛除了多少（东财优先，限流降级新浪）
- pool：建池清单 universe.json（回测实际使用的池），按板块拆解组成
- pipeline：建池清单 -> 成功取数 -> 实际入回测，每层来自磁盘真实文件
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

OUT = ROOT / "output" / "universe_funnel.json"
UNIVERSE = ROOT / "data_cache" / "universe.json"
STATS = ROOT / "output" / "fetch_stats.json"
CACHE = ROOT / "data_cache"


def scan_snapshot() -> dict:
    """当前时点扫描 A 股快照，统计清洗规则各层筛除数量。"""
    import akshare as ak
    source = "EM"
    try:
        df = ak.stock_zh_a_spot_em()
        code = df["代码"].astype(str)
        name = df["名称"].astype(str)
    except Exception as e:
        source = "SINA"
        df = ak.stock_zh_a_spot_sina()
        code = df["代码"].astype(str).str[-6:]
        name = df["名称"].astype(str)

    st = name.str.contains("ST", case=False, regex=True)
    tui = name.str.contains("退", regex=True)
    excluded_name = st | tui
    bj = code.str.match(r"^(4|8|9)\d{5}$")
    valid = code.str.match(r"^(60|00|30|68)\d{4}$")
    kept = (~excluded_name) & valid

    boards = Counter()
    for c in code[kept]:
        if c.startswith("60"):
            boards["沪主板 60"] += 1
        elif c.startswith("68"):
            boards["科创板 68"] += 1
        elif c.startswith("00"):
            boards["深主板 00"] += 1
        elif c.startswith("30"):
            boards["创业板 30"] += 1

    return {
        "source": source,
        "scanned_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "raw_total": int(len(df)),
        "excluded_st": int(st.sum()),
        "excluded_delisted_mark": int(tui.sum()),
        "excluded_non_sh_sz_code": int((bj | (~valid & ~bj)).sum()),
        "kept_after_clean": int(kept.sum()),
        "kept_boards": dict(boards),
    }


def build_pool_composition() -> dict:
    """建池清单（回测实际使用）按代码前缀拆解组成。"""
    symbols = json.loads(UNIVERSE.read_text(encoding="utf-8"))["symbols"]
    boards = Counter()
    for c in symbols:
        if c.startswith("60"):
            boards["沪主板 60"] += 1
        elif c.startswith("68"):
            boards["科创板 68"] += 1
        elif c.startswith("00"):
            boards["深主板 00"] += 1
        elif c.startswith("30"):
            boards["创业板 30"] += 1
        else:
            boards["其他"] += 1
    return {"count": len(symbols), "boards": dict(boards)}


def build_pipeline() -> dict:
    """建池清单 -> 成功取数 -> 实际入回测，逐层来自磁盘真实文件。"""
    universe_n = json.loads(UNIVERSE.read_text(encoding="utf-8"))["count"]
    stats = json.loads(STATS.read_text(encoding="utf-8"))
    fetched = stats["status"].get("fetched", 0) + stats["status"].get("fetched_fallback", 0)
    failed = stats["status"].get("failed", 0)

    files = sorted(CACHE.glob("*.parquet"))
    too_short = 0
    for f in files:
        try:
            df = pd.read_parquet(f)
            if "close" not in df.columns or len(df) <= 100:
                too_short += 1
        except Exception:
            too_short += 1
    cached_n = len(files)
    in_panel = cached_n - too_short

    return {
        "pool_count": universe_n,
        "fetch_failed": failed,
        "fetch_ok": fetched,
        "cache_files": cached_n,
        "dropped_short_history": too_short,
        "in_backtest": in_panel,
    }


def main():
    snap = scan_snapshot()
    funnel = {
        "title": "标的池筛选漏斗",
        "snapshot": snap,
        "pool": build_pool_composition(),
        "pipeline": build_pipeline(),
        "note": (
            "snapshot 为当前时点实时扫描（东财优先，限流时降级新浪），仅说明清洗规则筛除的规模与口径；"
            "pool 与 pipeline 为磁盘真实文件统计，回测实际使用建池清单 universe.json，"
            "两者时点/数据源不同，数字不完全相等属正常。"
        ),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(funnel, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(funnel, ensure_ascii=False, indent=2))
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()

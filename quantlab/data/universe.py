"""全市场标的池：拉A股列表 -> 清洗ST/退市/北交所 -> 缓存。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

_CACHE = Path(__file__).resolve().parents[2] / "data_cache" / "universe.json"


def build_universe(force: bool = False, cache_path: Path | None = None) -> list[str]:
    """返回清洗后的全市场股票代码列表。

    排除：ST/*ST、退市、北交所(4/8/9开头)、非A股代码。
    结果缓存到 universe.json，避免重复调用耗时接口。
    """
    path = cache_path or _CACHE
    if path.exists() and not force:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)["symbols"]

    import akshare as ak
    # 优先东财（快，63s），限流时降级新浪（12s，带前缀需剥离）
    try:
        df = ak.stock_zh_a_spot_em()
        code = df["代码"].astype(str)
        name = df["名称"].astype(str)
        source = "EM"
    except Exception:
        df = ak.stock_zh_a_spot_sina()
        code = df["代码"].astype(str).str[-6:]  # sh600000 -> 600000
        name = df["名称"].astype(str)
        source = "SINA"
    mask = (
        ~name.str.contains("ST|退", case=False, regex=True)
        & code.str.match(r"^(60|00|30|68)\d{4}$")
    )
    symbols = sorted(code[mask].tolist())
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"count": len(symbols), "symbols": symbols}, f)
    return symbols

"""年份范围测试：口径 end 与缓存数据需支持选到最新年份（2026）。"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_params_end_is_2026():
    params = json.loads((ROOT / "config" / "params.json").read_text(encoding="utf-8"))
    assert params["backtest"]["end"].startswith("2026")


def test_cache_reaches_2026():
    """至少有一只股票的缓存数据进入 2026 年（数据源已验证可得）。"""
    cache = ROOT / "data_cache"
    found = False
    for p in list(cache.glob("*.parquet"))[:50]:
        try:
            df = pd.read_parquet(p, columns=["date"])
            if df["date"].max().year >= 2026:
                found = True
                break
        except Exception:
            continue
    assert found, "缓存中未发现2026年数据"


def test_fetch_refresh_flag_exists():
    """扩展区间必须支持 --refresh 统一前复权基准。"""
    src = (ROOT / "scripts" / "fetch_universe.py").read_text(encoding="utf-8")
    assert "--refresh" in src and "refresh=True" in src

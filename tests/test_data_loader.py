"""数据加载器测试：列标准化、缓存命中、多源降级。"""
import pandas as pd
import pytest
from quantlab.data.loader import normalize_columns, DataLoader


def test_normalize_columns():
    raw = pd.DataFrame({
        "date": ["2024-01-02"], "open": [9.39], "high": [9.42],
        "low": [9.21], "close": [9.21], "volume": [1000],
    })
    out = normalize_columns(raw, symbol="000001")
    assert "symbol" in out.columns
    assert "date" in out.columns and out["date"].dtype.kind == "M"
    assert set(["open", "high", "low", "close", "volume"]).issubset(out.columns)


def test_cache_roundtrip(tmp_path):
    loader = DataLoader(cache_dir=tmp_path)
    df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
        "symbol": ["000001", "000001"],
        "open": [9.4, 9.5], "high": [9.6, 9.7],
        "low": [9.2, 9.3], "close": [9.5, 9.6], "volume": [1000, 1200],
    })
    loader.save_cache(df, "000001")
    loaded = loader.load_cache("000001")
    assert loaded is not None
    assert len(loaded) == 2
    assert loaded["close"].tolist() == [9.5, 9.6]


def test_cache_miss(tmp_path):
    loader = DataLoader(cache_dir=tmp_path)
    assert loader.load_cache("999999") is None


def test_synthetic_fallback_is_flagged(tmp_path):
    loader = DataLoader(cache_dir=tmp_path)
    df = loader.synthetic("000001", n=50)
    assert "source" in df.columns
    assert (df["source"] == "SYNTHETIC").all()
    assert len(df) == 50

"""行情数据加载器。

取数优先级：本地 parquet 缓存 -> 新浪源 -> 东财源 -> 合成桩。
合成桩产生的数据 source 列恒为 SYNTHETIC，禁止用于真实结论，仅供框架跑通。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_STD_COLS = ["date", "symbol", "open", "high", "low", "close", "volume", "source"]


def normalize_columns(raw: pd.DataFrame, symbol: str, source: str = "SINA") -> pd.DataFrame:
    """把各数据源的列统一成标准 schema。"""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["symbol"] = symbol
    df["source"] = source
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    keep = [c for c in _STD_COLS if c in df.columns]
    return df[keep].sort_values("date").reset_index(drop=True)


class DataLoader:
    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else Path(__file__).resolve().parents[2] / "data_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, symbol: str) -> Path:
        return self.cache_dir / f"{symbol}.parquet"

    def save_cache(self, df: pd.DataFrame, symbol: str) -> None:
        df.to_parquet(self._cache_path(symbol), index=False)

    def load_cache(self, symbol: str) -> pd.DataFrame | None:
        p = self._cache_path(symbol)
        if not p.exists():
            return None
        try:
            return pd.read_parquet(p)
        except Exception:
            return None

    def fetch(self, symbol: str, start: str, end: str, adjust: str = "qfq") -> pd.DataFrame:
        """多源取数：缓存优先，新浪 -> 东财，失败返回合成桩。"""
        cached = self.load_cache(symbol)
        if cached is not None and len(cached) > 0:
            return cached

        import akshare as ak
        pure = symbol[-6:] if len(symbol) > 6 else symbol
        errors = []
        # 新浪源
        sina_sym = ("sh" if pure.startswith("6") else "sz") + pure
        try:
            raw = ak.stock_zh_a_hist_sina(symbol=sina_sym, start_date=start, end_date=end)
            if raw is not None and len(raw) > 0:
                df = normalize_columns(raw, pure, "SINA")
                if adjust == "qfq":
                    df = self._apply_qfq(df, pure, start, end)
                self.save_cache(df, pure)
                return df
        except Exception as e:
            errors.append(f"SINA:{type(e).__name__}")
        # 东财源（备援）
        try:
            raw = ak.stock_zh_a_hist_em(symbol=pure, period="daily", start_date=start, end_date=end, adjust=adjust)
            if raw is not None and len(raw) > 0:
                df = normalize_columns(raw, pure, "EM")
                self.save_cache(df, pure)
                return df
        except Exception as e:
            errors.append(f"EM:{type(e).__name__}")
        # 降级：合成桩（明确标记，禁用于真实结论）
        df = self.synthetic(pure, n=250, start=start)
        return df

    def _apply_qfq(self, df: pd.DataFrame, symbol: str, start: str, end: str) -> pd.DataFrame:
        """新浪源用前复权因子表做复权；取不到因子则原样返回并登记。"""
        try:
            import akshare as ak
            factor = ak.stock_zh_a_daily(symbol=("sh" if symbol.startswith("6") else "sz") + symbol, adjust="factor")
            factor["date"] = pd.to_datetime(factor["date"])
            m = df.merge(factor[["date", "factor"]], on="date", how="left")
            if m["factor"].notna().any():
                f = m["factor"].ffill().bfill().fillna(1.0)
                for c in ["open", "high", "low", "close"]:
                    m[c] = m[c] * f
                m["source"] = "SINA_QFQ"
                return m[[c for c in _STD_COLS if c in m.columns]]
        except Exception:
            pass
        df = df.copy()
        df["source"] = "SINA_UNadjusted"
        return df

    def synthetic(self, symbol: str, n: int = 250, start: str = "2018-01-01") -> pd.DataFrame:
        """合成行情桩：几何随机游走 + 固定种子，source 恒为 SYNTHETIC。"""
        rng = np.random.default_rng(abs(hash(symbol)) % (2**32))
        dates = pd.bdate_range(start=start, periods=n)
        ret = rng.normal(0.0003, 0.018, n)
        close = 10.0 * np.cumprod(1 + ret)
        open_ = close * (1 + rng.normal(0, 0.004, n))
        high = np.maximum(open_, close) * (1 + abs(rng.normal(0, 0.006, n)))
        low = np.minimum(open_, close) * (1 - abs(rng.normal(0, 0.006, n)))
        vol = rng.integers(1_000_000, 10_000_000, n).astype(float)
        return pd.DataFrame({
            "date": dates, "symbol": symbol,
            "open": open_, "high": high, "low": low, "close": close,
            "volume": vol, "source": "SYNTHETIC",
        })

"""CTA 趋势跟踪：双均线 + 动量确认。

仅生成信号与仓位（0/1，无杠杆无做空），不输出买卖点建议。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class CTAStrategy:
    def __init__(self, fast: int = 5, slow: int = 20):
        self.fast = fast
        self.slow = slow

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[["date", "close"]].copy() if "date" in df.columns else df[["close"]].copy()
        ma_fast = df["close"].rolling(self.fast).mean()
        ma_slow = df["close"].rolling(self.slow).mean()
        mom = df["close"].pct_change(self.slow)
        signal = (ma_fast > ma_slow) & (mom > 0)
        out["ma_fast"] = ma_fast
        out["ma_slow"] = ma_slow
        out["momentum"] = mom
        out["signal"] = signal.astype(int)
        out["position"] = out["signal"].fillna(0).astype(int)
        # 位置信号只依赖当期及之前均线，无未来函数
        return out

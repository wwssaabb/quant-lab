"""均值回归：布林带 Z-Score 反转。

价格低于均值 entry_z 个标准差时入场，回归到 exit_z 时离场。仅做多（无做空）。
"""
from __future__ import annotations

import pandas as pd


class MeanReversionStrategy:
    def __init__(self, window: int = 20, entry_z: float = -2.0, exit_z: float = 0.0):
        self.window = window
        self.entry_z = entry_z
        self.exit_z = exit_z

    def signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[["date", "close"]].copy() if "date" in df.columns else df[["close"]].copy()
        ma = df["close"].rolling(self.window).mean()
        std = df["close"].rolling(self.window).std()
        z = (df["close"] - ma) / std.replace(0, float("nan"))
        out["ma"] = ma
        out["zscore"] = z
        # 状态机：超卖入场，回归离场
        position = 0
        positions = []
        for zv in z:
            if pd.isna(zv):
                positions.append(0)
                continue
            if position == 0 and zv <= self.entry_z:
                position = 1
            elif position == 1 and zv >= self.exit_z:
                position = 0
            positions.append(position)
        out["position"] = positions
        return out

"""数据质量自检：防未来函数、停牌识别、交易日对齐。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def check_no_lookahead(df: pd.DataFrame, signal_cols: list[str], price_col: str = "close") -> bool:
    """检测信号列是否引用了未来价格信息。

    稳健判定：逐行比较信号值与"未来第 k 期价格"是否精确匹配。
    未来函数的本质是把未来价格直接当作当期信号（如 close.shift(-1)），
    因此用数值相等（含浮点容差）而非相关系数判定——后者在线性递增
    序列上会给滞后信号制造伪高相关，造成误报。
    """
    if price_col not in df.columns:
        return True
    price = df[price_col]
    for col in signal_cols:
        if col not in df.columns:
            continue
        s = df[col]
        for k in (1, 2, 3, 5):
            future = price.shift(-k)
            valid = s.notna() & future.notna()
            if valid.sum() < 3:
                continue
            # 逐行精确匹配：信号是未来价格的平移副本即为未来函数
            if np.allclose(s[valid].to_numpy(), future[valid].to_numpy(), rtol=1e-9, atol=1e-9):
                return False
    return True


def detect_suspension(df: pd.DataFrame, volume_col: str = "volume") -> list[int]:
    """成交量为0视为停牌，返回行索引列表。"""
    if volume_col not in df.columns:
        return []
    return df.index[df[volume_col] == 0].tolist()


def align_to_trade_dates(df: pd.DataFrame, trade_dates, date_col: str = "date") -> pd.DataFrame:
    """将行情对齐到指定交易日序列（左连接，缺失值保留NaN）。"""
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    trade = pd.DataFrame({date_col: pd.to_datetime(list(trade_dates))})
    return trade.merge(out, on=date_col, how="left")

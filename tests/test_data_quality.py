"""数据质量自检：防未来函数、复权因子、停牌/ST处理。"""
import pandas as pd
import pytest
from quantlab.data.quality import check_no_lookahead, detect_suspension, align_to_trade_dates


def make_prices(n=10):
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({
        "date": dates,
        "open": [10 + i for i in range(n)],
        "close": [10.5 + i for i in range(n)],
        "volume": [1000] * n,
    })


def test_no_lookahead_ok():
    df = make_prices()
    # 信号只用到当日及之前数据，无未来函数
    df["signal"] = df["close"].shift(1)
    assert check_no_lookahead(df, signal_cols=["signal"]) is True


def test_detect_lookahead_fails():
    df = make_prices()
    # 信号错误地引用未来收益（shift -1 = 未来）
    df["signal"] = df["close"].shift(-1)
    assert check_no_lookahead(df, signal_cols=["signal"]) is False


def test_detect_suspension_by_zero_volume():
    df = make_prices()
    df.loc[3, "volume"] = 0
    susp = detect_suspension(df)
    assert 3 in susp


def test_align_to_trade_dates():
    df = make_prices(5)
    trade_dates = pd.date_range("2020-01-01", periods=5, freq="B")
    aligned = align_to_trade_dates(df, trade_dates)
    assert len(aligned) == 5
    assert "date" in aligned.columns

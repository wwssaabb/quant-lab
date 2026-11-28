"""事件驱动回测引擎测试：成本口径、无杠杆无做空、滚动窗口。"""
import pandas as pd
import pytest
from quantlab.engine.backtest import BacktestEngine, rolling_windows


@pytest.fixture
def engine():
    return BacktestEngine(initial_capital=100000.0)


def test_no_leverage_and_no_short(engine):
    # 满仓买入不允许超过可用现金；卖出不允许超过持仓
    assert engine.can_buy(90000.0, price=10.0) is True
    # 满仓买入还需额外手续费，无杠杆下应拒绝
    assert engine.can_buy(100000.0, price=10.0) is False
    assert engine.can_buy(200000.0, price=10.0) is False
    engine.buy(10.0, 1000, date=pd.Timestamp("2020-01-02"))
    assert engine.position == 1000
    assert engine.can_sell(2000) is False
    assert engine.can_sell(500) is True


def test_buy_sell_accounting_and_cost(engine):
    engine.buy(10.0, 1000, date=pd.Timestamp("2020-01-02"))
    # 花费 = 10000 + 佣金(max(10000*0.00025,5)=5) + 滑点(10000*0.0002=2)
    assert engine.cash == pytest.approx(100000 - 10000 - 5 - 2, rel=1e-9)
    engine.sell(11.0, 1000, date=pd.Timestamp("2020-01-03"))
    # 卖出收入 = 11000 - 佣金(max(11000*.00025,5)=5) - 印花税(11000*.0005=5.5) - 滑点(11000*.0002=2.2)
    expected = (100000 - 10000 - 5 - 2) + (11000 - 5 - 5.5 - 2.2)
    assert engine.cash == pytest.approx(expected, rel=1e-9)
    assert engine.position == 0


def test_rolling_windows():
    dates = pd.date_range("2018-01-01", "2025-12-31", freq="YS")
    wins = rolling_windows(dates, train_years=3, test_years=1, step_years=1)
    assert len(wins) >= 3
    first = wins[0]
    assert len(first["train"]) == 3
    assert len(first["test"]) == 1
    # 样本外严格晚于样本内，无重叠
    assert first["train"][-1] < first["test"][0]

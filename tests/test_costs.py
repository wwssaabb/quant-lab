"""成本模型测试：口径必须与 params.json 逐项一致。"""
import pytest
from quantlab.engine.costs import CostModel


@pytest.fixture
def cm():
    return CostModel()


def test_commission_rate_and_floor(cm):
    """佣金万2.5双边，最低5元每笔。"""
    # 小额：触发最低5元
    assert cm.commission(1000.0) == pytest.approx(5.0)
    # 大额：按比例，20万 * 0.00025 = 50元 > 5元
    assert cm.commission(200000.0) == pytest.approx(50.0)
    # 临界点：5/0.00025 = 20000
    assert cm.commission(20000.0) == pytest.approx(5.0)


def test_stamp_tax_sell_only(cm):
    """印花税万5仅卖出。"""
    # 买入不收印花税
    assert cm.stamp_tax(200000.0, is_sell=False) == 0.0
    # 卖出收万5
    assert cm.stamp_tax(200000.0, is_sell=True) == pytest.approx(100.0)


def test_slippage_both_sides(cm):
    """滑点万2，双边都收，冲击成本已并入。"""
    assert cm.slippage_cost(200000.0) == pytest.approx(40.0)


def test_buy_total_cost(cm):
    """买入总成本 = 佣金 + 滑点（无印花税）。"""
    c = cm.total_cost(200000.0, is_sell=False)
    assert c["commission"] == pytest.approx(50.0)
    assert c["stamp_tax"] == 0.0
    assert c["slippage"] == pytest.approx(40.0)
    assert c["total"] == pytest.approx(90.0)


def test_sell_total_cost(cm):
    """卖出总成本 = 佣金 + 印花税 + 滑点。"""
    c = cm.total_cost(200000.0, is_sell=True)
    assert c["commission"] == pytest.approx(50.0)
    assert c["stamp_tax"] == pytest.approx(100.0)
    assert c["slippage"] == pytest.approx(40.0)
    assert c["total"] == pytest.approx(190.0)

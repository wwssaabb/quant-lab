"""资金量参数测试：默认值来自 config、真实影响成本、纳入 hash、规格带定义。"""
import pytest
from quantlab.strategy_params import StrategyParams, PARAM_SPECS
from quantlab.engine.costs import CostModel


def test_default_capital_from_config():
    """默认资金量取自 config/params.json 的 capital.initial。"""
    p = StrategyParams()
    assert p.capital == 100000.0
    assert "100,000" in p.label()


def test_capital_affects_cost_ratio():
    """资金量越小，最低5元佣金折算的等效费率越高 —— 真参数而非显示联动。"""
    cm = CostModel()
    small = cm.commission_ratio(0.02, 100000)   # 2000元换手 -> 触发5元
    large = cm.commission_ratio(0.02, 2000000)  # 4万元换手 -> 按比例万2.5
    assert small > large
    assert small == pytest.approx(5 / 100000)
    assert large == pytest.approx(0.00025 * 0.02)


def test_capital_in_hash():
    """不同资金量产生不同参数 hash，缓存必须隔离。"""
    assert StrategyParams.from_dict({"capital": 100000}).hash() != \
           StrategyParams.from_dict({"capital": 1000000}).hash()


def test_capital_clamped():
    """极端资金量夹到合理范围。"""
    assert StrategyParams.from_dict({"capital": 1}).capital >= 10000
    assert StrategyParams.from_dict({"capital": 1e12}).capital <= 1e8


def test_all_specs_have_desc():
    """每个可调参数都带 desc，供前端鼠标悬停显示定义。"""
    for key, spec in PARAM_SPECS.items():
        assert "desc" in spec and len(spec["desc"]) > 10, key
    assert "capital" in PARAM_SPECS

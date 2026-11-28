"""策略参数测试：序列化/hash/边界/不同参数不同hash。"""
import json

from quantlab.strategy_params import StrategyParams, PARAM_SPECS


def test_defaults():
    p = StrategyParams()
    assert (p.cta_fast, p.cta_slow, p.mr_window, p.mr_entry_z) == (20, 60, 20, -2.0)
    assert (p.factor_reversal, p.factor_lowvol, p.factor_momentum) == (20, 60, 120)
    assert (p.topn, p.rebal, p.auto_select) == (50, 5, True)


def test_hash_differs_by_params():
    a = StrategyParams()
    b = StrategyParams.from_dict({"cta_fast": 10, "cta_slow": 30, "auto_select": False})
    assert a.hash() != b.hash()
    assert len(a.hash()) == 12


def test_from_dict_type_coercion_and_clamp():
    p = StrategyParams.from_dict({"cta_fast": "30", "mr_entry_z": "-1.5", "auto_select": "false",
                                  "topn": 999, "unknown": 1})
    assert p.cta_fast == 30 and abs(p.mr_entry_z + 1.5) < 1e-9
    assert p.auto_select is False
    assert p.topn == 200  # 夹到上限
    assert not hasattr(p, "unknown")


def test_slow_greater_than_fast():
    p = StrategyParams.from_dict({"cta_fast": 100, "cta_slow": 20})
    assert p.cta_slow > p.cta_fast


def test_specs_cover_all_params():
    p = StrategyParams().to_dict()
    assert set(p.keys()) == set(PARAM_SPECS.keys())


def test_label_contains_mode():
    assert "训练窗选参" in StrategyParams().label()
    assert "固定参数" in StrategyParams.from_dict({"auto_select": False}).label()

"""风控与过拟合质量门测试。"""
import numpy as np
import pandas as pd
import pytest
from quantlab.risk.overfit import OverfitChecker
from quantlab.risk.var_model import VarModel
from quantlab.risk.gate import QualityGate, Element


def make_returns(n=500, seed=1, mean=0.0003, std=0.012):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(mean, std, n))


def test_deflated_sharpe_reduces_naive():
    r = make_returns(mean=0.001)
    naive = r.mean() / r.std() * np.sqrt(252)
    checker = OverfitChecker()
    ds = checker.deflated_sharpe(r, n_trials=100)
    assert ds < naive  # 多重尝试后必须折减
    assert np.isfinite(ds)


def test_parameter_sensitivity():
    # 参数邻域绩效稳定 -> 过拟合风险低
    checker = OverfitChecker()
    perf = {"5": 0.8, "10": 0.82, "15": 0.79, "20": 0.81}
    sens = checker.parameter_sensitivity(perf)
    assert 0 <= sens <= 1
    assert sens < 0.2  # 稳定


def test_cost_sensitivity():
    checker = OverfitChecker()
    # 成本上升收益急剧下降 -> 敏感度高
    sharpes = {0.0: 2.0, 0.0002: 1.0, 0.0005: 0.2}
    result = checker.cost_sensitivity(sharpes)
    assert result["degradation"] > 0.5


def test_var_cvar():
    r = make_returns()
    vm = VarModel()
    out = vm.compute(r, confidence=0.95)
    assert "var_95" in out and "cvar_95" in out
    assert out["cvar_95"] <= out["var_95"] < 0  # CVaR 更极端


def test_quality_gate_blocks_missing_if_risk():
    gate = QualityGate()
    els = [
        Element(name="数据口径", verdict="PASS", if_risk="无"),
        Element(name="过拟合", verdict="PASS", if_risk=""),  # 空泛 IF_RISK
    ]
    report = gate.review(els)
    assert report["verdict"] == "不放行"
    assert any("IF_RISK" in x for x in report["issues"])


def test_quality_gate_passes_all():
    gate = QualityGate()
    els = [
        Element(name="数据口径", verdict="PASS", if_risk="样本内数据源已登记"),
        Element(name="过拟合", verdict="PASS", if_risk="样本外 sharpe 衰减 30%，仍需观察"),
    ]
    report = gate.review(els)
    assert report["verdict"] == "可交付"

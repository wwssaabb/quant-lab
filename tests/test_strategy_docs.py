"""策略文档一致性：看板展示的逻辑必须与真实代码逐项对应。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_doc_text() -> str:
    p = ROOT / "dashboard" / "src" / "strategy_docs.js"
    return p.read_text(encoding="utf-8")


def test_docs_match_implemented_parameters():
    """文档里的关键参数必须与实际代码常量一致。"""
    doc = load_doc_text()
    cta = (ROOT / "quantlab/strategies/cta.py").read_text(encoding="utf-8")
    mr = (ROOT / "quantlab/strategies/meanrev.py").read_text(encoding="utf-8")
    uni = (ROOT / "scripts/run_universe_backtest.py").read_text(encoding="utf-8")
    # 默认参数来自 StrategyParams（已参数化），文档值须与默认值一致
    from quantlab.strategy_params import StrategyParams
    dp = StrategyParams()
    assert (dp.cta_fast, dp.cta_slow) == (20, 60)
    assert "['快线 MA', '20 日']" in doc and "['慢线 MA', '60 日']" in doc
    assert (dp.mr_window, dp.mr_entry_z, dp.mr_exit_z) == (20, -2.0, 0.0)
    assert "['入场阈值', 'Z ≤ −2σ']" in doc and "['离场阈值', 'Z ≥ 0σ']" in doc
    # 多因子窗口与 TopN（参数化后从默认值校验）
    assert (dp.factor_reversal, dp.factor_lowvol, dp.factor_momentum) == (20, 60, 120)
    assert (dp.topn, dp.rebal) == (50, 5)
    assert "p.factor_reversal" in uni and "p.topn" in uni and "p.rebal" in uni
    assert "['持仓数 TopN', '50 只']" in doc and "['调仓周期', '5 日']" in doc


def test_docs_cover_both_modes():
    """每个策略都要有全市场与样本池两种模式说明。"""
    doc = load_doc_text()
    for key in ["factor", "cta", "meanrev"]:
        assert f"{key}: {{" in doc
    assert doc.count("universe: {") == 3
    assert doc.count("sample: {") == 3


def test_cost_doc_matches_config():
    """文档里的成本描述必须与口径配置数值一致。"""
    params = json.loads((ROOT / "config/params.json").read_text(encoding="utf-8"))
    cost = params["costs"]
    doc = load_doc_text()
    assert "万2.5" in doc and abs(cost["commission_rate"] - 0.00025) < 1e-12
    assert "万5" in doc and abs(cost["stamp_tax_rate"] - 0.0005) < 1e-12
    assert "万2" in doc and abs(cost["slippage_rate"] - 0.0002) < 1e-12

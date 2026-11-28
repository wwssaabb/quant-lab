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
    # CTA 全市场用 fast=20 slow=60
    assert "CTAStrategy(fast=20, slow=60)" in uni
    assert "['快线 MA', '20 日']" in doc and "['慢线 MA', '60 日']" in doc
    # 均值回归 window=20 entry=-2 exit=0
    assert "MeanReversionStrategy(window=20, entry_z=-2.0, exit_z=0.0)" in uni
    assert "['入场阈值', 'Z ≤ −2σ']" in doc and "['离场阈值', 'Z ≥ 0σ']" in doc
    # 多因子窗口与 TopN
    assert "rolling(20).sum().shift(1)" in uni and "rolling(60).std().shift(1)" in uni and "rolling(120).sum().shift(1)" in uni
    assert "lookback: int = 20, topn: int = 50, rebal: int = 5" in uni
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

"""数据口径完整性测试：禁止把未复权数据误标为前复权。"""
import json
from pathlib import Path


def test_dashboard_data_source_honesty():
    """看板数据必须如实标记复权状态，不准把 UNADJUSTED 写成 PASS。"""
    p = Path(__file__).resolve().parents[1] / "dashboard" / "src" / "data.json"
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    adjust = d["meta"]["adjust_status"]
    assert adjust in {"QFQ", "UNADJUSTED", "SYNTHETIC", "MIXED"}
    # 找到数据源口径要素
    ds = next((e for e in d["risk_elements"] if e["name"] == "数据源口径"), None)
    assert ds is not None
    if adjust == "UNADJUSTED":
        assert ds["verdict"] == "WARN"
        assert "未复权" in ds["if_risk"]
    elif adjust == "QFQ":
        assert ds["verdict"] == "PASS"
    elif adjust == "SYNTHETIC":
        assert ds["verdict"] == "FAIL"


def test_quality_gate_never_allows_unmarked():
    """未复权或合成数据时，质量门不得判定为可交付。"""
    p = Path(__file__).resolve().parents[1] / "dashboard" / "src" / "data.json"
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    if d["meta"]["adjust_status"] in {"UNADJUSTED", "SYNTHETIC", "MIXED"}:
        assert d["quality_gate"]["verdict"] != "可交付"

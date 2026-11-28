"""数据样本说明测试：所有读数必须与真实统计文件一致。"""
import json
from pathlib import Path

from quantlab.data_sample import build_sample_note

ROOT = Path(__file__).resolve().parents[1]


def test_sample_note_matches_stats():
    stats = json.loads((ROOT / "output" / "fetch_stats.json").read_text(encoding="utf-8"))
    uni = json.loads((ROOT / "data_cache" / "universe.json").read_text(encoding="utf-8"))
    note = build_sample_note(selected_n=100)
    ds = note["data_source"]
    universe = note["universe"]
    assert ds["em_qfq_count"] == stats["source"]["EM_QFQ"]
    assert ds["failed_count"] == stats["status"]["failed"]
    assert universe["candidate_count"] == stats["total"]
    assert universe["cleaned_count"] == uni["count"]
    assert universe["selected_count"] == 100


def test_sample_note_has_caveats():
    note = build_sample_note()
    assert any("幸存者偏差" in c for c in note["caveats"])
    assert any("未复权" in c for c in note["caveats"])
    assert "不构成投资建议" in note["compliance"]


def test_sample_note_rules_and_cost():
    note = build_sample_note()
    assert any("ST" in r for r in note["universe"]["clean_rules"])
    cost = note["cost_assumption"]
    assert "万2.5" in cost["commission"]
    assert "万5" in cost["stamp_tax"]
    assert cost["leverage"] == "禁用" and cost["short"] == "禁用"

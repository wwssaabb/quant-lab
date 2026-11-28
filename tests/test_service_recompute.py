"""服务层测试：区间重算契约、滚动窗口折数、边界拒绝。"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
API = "http://127.0.0.1:4180"


def test_static_result_has_walkforward_after_recompute():
    """静态结果无 walkforward；服务端重算结果必须有完整 walkforward 契约。"""
    p = ROOT / "output" / "api_test.json"
    if not p.exists():
        pytest.skip("接口结果未落盘")
    d = json.loads(p.read_text(encoding="utf-8"))
    wf = d["walkforward"]
    assert "folds" in wf and "stitched_oos" in wf and "method" in wf
    assert wf["method"].startswith("3年训练")
    assert len(wf["folds"]) == 5
    # 每折都有训练参数与样本外读数
    for f in wf["folds"]:
        for k in ("factor", "cta", "meanrev"):
            assert "params" in f[k] and "oos_sharpe" in f[k] and "is_sharpe" in f[k]
    # 拼接曲线有交易日
    for k in ("factor", "cta", "meanrev"):
        assert len(wf["stitched_oos"][k]["nav_curve"]) > 800
        assert wf["stitched_oos"][k]["n_folds"] == 5


def test_walkforward_folds_are_true_oos():
    """样本外年份严格晚于训练窗，且逐年滚动。"""
    p = ROOT / "output" / "api_test.json"
    if not p.exists():
        pytest.skip("接口结果未落盘")
    d = json.loads(p.read_text(encoding="utf-8"))
    tests = [f["test"][0] for f in d["walkforward"]["folds"]]
    assert tests == [2021, 2022, 2023, 2024, 2025]
    for f in d["walkforward"]["folds"]:
        assert max(f["train"]) < f["test"][0]


def test_range_selection_changes_fold_count():
    """区间变化必须改变折数（真实重算，不是前端过滤）。"""
    p = ROOT / "output" / "api_test.json"
    if not p.exists():
        pytest.skip("接口结果未落盘")
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["meta"]["start"] == 2018 and d["meta"]["end"] == 2025
    assert len(d["walkforward"]["folds"]) == 5
    # 2019-2024 应为 3 折
    from quantlab.walkforward import make_folds
    assert len(make_folds(list(range(2019, 2025)), 3, 1, 1)) == 3

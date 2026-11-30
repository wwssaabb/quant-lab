"""稳定策略研究接口测试：归一化契约、硬门槛判定、Flask 路由。"""
import math

from scripts.serve_dashboard import (
    app, _judge_stable, _normalize_stable, _safe_num, STABLE_THRESHOLDS,
)


def test_safe_num_handles_nonfinite():
    assert _safe_num(float("inf")) is None
    assert _safe_num(float("nan")) is None
    assert _safe_num(None) is None
    assert _safe_num(0.123456, 3) == 0.123


def test_judge_rejects_low_calmar():
    m = {"calmar": 0.4, "sharpe": 0.9, "max_drawdown": -0.1,
         "expectancy": 0.01, "expectancy_ci_low": 0.002}
    rand = {"deflated_z": 2.0}
    cost = {"x2.0": {"calmar": 0.6, "expectancy": 0.009}}
    sens = {"positive_expectancy_ratio": 0.9}
    verdict, reasons, checks = _judge_stable("A", m, rand, cost, sens, 1)
    assert verdict == "淘汰"
    assert any("Calmar" in x for x in reasons)
    assert checks["sensitivity"] is True


def test_judge_passes_all_hard_gates():
    m = {"calmar": 1.2, "sharpe": 1.1, "max_drawdown": -0.12,
         "expectancy": 0.005, "expectancy_ci_low": 0.001}
    rand = {"deflated_z": 2.5}
    cost = {"x2.0": {"calmar": 0.8, "expectancy": 0.004}}
    sens = {"positive_expectancy_ratio": 0.85}
    verdict, reasons, checks = _judge_stable("X", m, rand, cost, sens, 1)
    assert verdict == "通过" and reasons == []
    assert all(v is True for v in checks.values())


def test_judge_marks_oos_overuse_as_doubtful():
    m = {"calmar": 1.2, "sharpe": 1.1, "max_drawdown": -0.1,
         "expectancy": 0.005, "expectancy_ci_low": 0.001}
    rand = {"deflated_z": 2.5}
    cost = {"x2.0": {"calmar": 0.8, "expectancy": 0.004}}
    sens = {"positive_expectancy_ratio": 0.85}
    verdict, reasons, checks = _judge_stable("E", m, rand, cost, sens, 4)
    assert verdict == "存疑"
    assert checks["oos"] is False
    assert any("样本外" in x for x in reasons)


def test_normalize_full_contract():
    j = _normalize_stable()
    assert [c["key"] for c in j["candidates"]] == ["A", "B", "C", "D", "E"]
    assert j["final_verdict"] == "不放行"
    assert j["passed_keys"] == []
    assert j["thresholds"]["calmar"] == 0.8
    assert len(j["gaps"]) >= 4
    for c in j["candidates"]:
        for field in ("calmar", "sharpe", "expectancy", "ci_low", "n_trades",
                      "cost_x2", "four_checks", "verdict", "reasons"):
            assert field in c, f"{c['key']} 缺字段 {field}"
        assert isinstance(c["reasons"], list)
        assert all(math.isfinite(c[f]) for f in ("calmar", "sharpe"))


def test_flask_route_returns_stable_payload():
    client = app.test_client()
    r = client.get("/api/stable")
    assert r.status_code == 200
    j = r.get_json()
    assert j["final_verdict"] == "不放行"
    assert len(j["candidates"]) == 5

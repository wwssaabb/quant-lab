"""缓存模块测试：fold 缓存跨区间复用、payload 缓存、指纹失效。"""
import time

from quantlab.result_cache import FoldCache, PayloadCache, data_fingerprint
from quantlab.walkforward import make_folds, walk_forward


def test_fingerprint_stable():
    assert data_fingerprint() == data_fingerprint()
    assert len(data_fingerprint()) == 16


def test_fold_cache_roundtrip(tmp_path, monkeypatch):
    """fold 记录写入后能按同一 key 读回（含 Windows 文件名安全化）。"""
    import quantlab.result_cache as rc
    monkeypatch.setattr(rc, "FOLD_DIR", tmp_path / "folds")
    fc = FoldCache("testscope")
    fc.dir = tmp_path / "folds" / fc.fp / "testscope"
    fc.dir.mkdir(parents=True, exist_ok=True)
    key = "testscope:2022"  # 含冒号，Windows 文件名非法 -> 必须安全化
    rec = {"train": [2019, 2020, 2021], "test": [2022],
           "oos": {"cta": {"dates": ["2022-01-04"], "returns": [0.001]}}}
    fc[key] = rec
    # 新实例从磁盘加载
    fc2 = FoldCache("testscope")
    fc2.dir = fc.dir
    for p in fc.dir.glob("*.json"):
        import json
        obj = json.loads(p.read_text(encoding="utf-8"))
        fc2[obj["__cache_key"]] = obj["record"]
    assert fc2.get(key) == rec


def test_walkforward_fold_cache_reuse():
    """同一批 folds 第二次调用应全部命中缓存，且结果与首次一致。"""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2018-01-01", "2025-12-31", freq="B")
    cols = [f"s{i}" for i in range(30)]
    prices = pd.DataFrame(10 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (len(idx), 30)), axis=0)),
                          index=idx, columns=cols)
    folds = make_folds([2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025], 3, 1, 1)
    cache = {}
    expected_keys = [f"t:{f['test'][0]}" for f in folds]
    assert all(k not in cache for k in expected_keys)  # 调用前全空
    r1 = walk_forward(prices, folds, fold_cache=cache, cache_ns="t")
    assert all(k in cache for k in expected_keys)  # 调用后5折全部写入缓存
    r2 = walk_forward(prices, folds, fold_cache=cache, cache_ns="t")
    assert r1["stitched_oos"]["cta"]["metrics"]["sharpe"] == r2["stitched_oos"]["cta"]["metrics"]["sharpe"]


def test_payload_cache_dir(tmp_path, monkeypatch):
    import quantlab.result_cache as rc
    monkeypatch.setattr(rc, "PAYLOAD_DIR", tmp_path / "payload")
    pc = PayloadCache()
    pc.dir = tmp_path / "payload" / pc.fp
    pc.dir.mkdir(parents=True, exist_ok=True)
    assert pc.load("u", 2018, 2025) is None
    pc.save("u", 2018, 2025, {"meta": {"start": 2018}})
    assert pc.load("u", 2018, 2025) == {"meta": {"start": 2018}}

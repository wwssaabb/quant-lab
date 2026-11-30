"""磁盘缓存：fold 级（跨区间复用）+ 整区间 payload 级（同区间秒回）。

缓存失效：以 config/params.json 内容 hash + 行情缓存 parquet 数量为指纹，
口径或数据变了自动失效，不做无脑复用。
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # quant-lab 根目录
CACHE_DIR = ROOT / "output" / "compute_cache"
FOLD_DIR = CACHE_DIR / "folds"
PAYLOAD_DIR = CACHE_DIR / "payload"


def data_fingerprint() -> str:
    """口径参数 + 行情文件数 + 关键代码内容的指纹；任一变化即缓存失效。

    必须把代码纳入指纹：否则改了策略/样本说明/服务逻辑后，旧的 payload 缓存
    仍会命中，导致用户看到的是旧代码的结果（曾发生过：加了 data_sample 字段但
    缓存命中旧 payload，字段缺失）。
    """
    params = (ROOT / "config" / "params.json").read_bytes()
    n_files = len(list((ROOT / "data_cache").glob("*.parquet")))
    code_files = [
        ROOT / "quantlab" / "walkforward.py",
        ROOT / "quantlab" / "picker.py",
        ROOT / "quantlab" / "data_sample.py",
        ROOT / "quantlab" / "strategy_params.py",
        ROOT / "quantlab" / "engine" / "costs.py",
        ROOT / "scripts" / "serve_dashboard.py",
        # 策略核心函数（factor_topn_backtest / single_asset_strategy /
        # compute_universe_returns）定义在此，逻辑变了必须让缓存失效
        ROOT / "scripts" / "run_universe_backtest.py",
    ]
    code_hash = hashlib.sha256()
    for p in code_files:
        if p.exists():
            code_hash.update(p.read_bytes())
    raw = params + f"|{n_files}|".encode() + code_hash.digest()
    return hashlib.sha256(raw).hexdigest()[:16]


class FoldCache(dict):
    """按 (fingerprint, scope, test_year) 持久化的 fold 缓存。"""

    def __init__(self, scope: str):
        super().__init__()
        self.scope = scope
        self.fp = data_fingerprint()
        self.dir = FOLD_DIR / self.fp / scope
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0
        for p in self.dir.glob("*.json"):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                key = obj.get("__cache_key") or p.stem
                # 兼容旧格式：把存储对象还原为 fold 记录
                rec = obj.get("record", obj)
                rec.pop("__cache_key", None)
                super().__setitem__(key, rec)
            except Exception:
                pass

    def get(self, key, default=None):
        v = super().get(key, default)
        if v is not None:
            self.hits += 1
        else:
            self.misses += 1
        return v

    @staticmethod
    def _safe_name(key: str) -> str:
        # Windows 文件名不能含冒号等字符，统一替换为下划线
        return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(key))

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        try:
            with open(self.dir / f"{self._safe_name(key)}.json", "w", encoding="utf-8") as f:
                json.dump({"__cache_key": key, "record": value}, f, ensure_ascii=False)
        except Exception:
            pass


class PayloadCache:
    """整区间结果缓存：key = (fingerprint, scope, start, end)。"""

    def __init__(self):
        self.fp = data_fingerprint()
        self.dir = PAYLOAD_DIR / self.fp
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, scope: str, start: int, end: int, extra: str = "") -> Path:
        suffix = f"_{extra}" if extra else ""
        return self.dir / f"{scope}_{start}_{end}{suffix}.json"

    def load(self, scope: str, start: int, end: int, extra: str = ""):
        p = self._path(scope, start, end, extra)
        if not p.exists():
            return None
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def save(self, scope: str, start: int, end: int, payload: dict, extra: str = ""):
        try:
            with open(self._path(scope, start, end, extra), "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
        except Exception:
            pass

    def stats(self) -> dict:
        return {"fingerprint": self.fp, "n_payloads": len(list(self.dir.glob("*.json")))}

"""策略参数对象：前端可调参数的统一入口。

所有策略参数从硬编码常量迁移到这里，默认值与当前实现完全一致。
参数必须可序列化、可 hash —— 缓存 key 会纳入参数指纹，防止改参后命中旧结果。

注意 walk-forward 的语义：
- auto_select=True（默认）：CTA/均值回归在训练窗内按参数网格选优，样本外用选出的参数；
  此时用户设定的 cta_fast/slow、mr_window/entry_z 作为「固定模式」才生效。
- auto_select=False：直接用用户设定的固定参数跑全区间与样本外，不做训练窗选参。
- 多因子的因子方向始终由训练窗 IC 决定（这是策略定义的一部分，不对外暴露为可关闭项）；
  窗口长度与 TopN/调仓周期可由用户设定。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields


@dataclass
class StrategyParams:
    # CTA 双均线
    cta_fast: int = 20
    cta_slow: int = 60
    # 均值回归
    mr_window: int = 20
    mr_entry_z: float = -2.0
    mr_exit_z: float = 0.0
    # 多因子窗口
    factor_reversal: int = 20
    factor_lowvol: int = 60
    factor_momentum: int = 120
    # 多因子组合
    topn: int = 50
    rebal: int = 5
    # walk-forward 选参模式
    auto_select: bool = True

    @classmethod
    def from_dict(cls, d: dict | None) -> "StrategyParams":
        if not d:
            return cls()
        known = {f.name for f in fields(cls)}
        clean = {}
        for k, v in d.items():
            if k not in known:
                continue
            f = next(f for f in fields(cls) if f.name == k)
            # from __future__ import annotations 下 f.type 是字符串（如 'int'），
            # 不能与类型对象比较，必须按字符串判断
            tname = f.type if isinstance(f.type, str) else getattr(f.type, "__name__", "")
            try:
                if tname == "int":
                    clean[k] = int(v)
                elif tname == "float":
                    clean[k] = float(v)
                elif tname == "bool":
                    clean[k] = bool(v) if not isinstance(v, str) else v.lower() in ("true", "1", "yes")
                else:
                    clean[k] = v
            except (TypeError, ValueError):
                continue
        p = cls(**clean)
        return p.validate()

    def validate(self) -> "StrategyParams":
        """夹到合理范围，防止极端参数导致除零/内存爆炸。"""
        self.cta_fast = max(2, min(200, self.cta_fast))
        self.cta_slow = max(self.cta_fast + 1, min(500, self.cta_slow))
        self.mr_window = max(5, min(250, self.mr_window))
        self.mr_entry_z = max(-5.0, min(-0.5, self.mr_entry_z))
        self.mr_exit_z = max(self.mr_entry_z, min(2.0, self.mr_exit_z))
        self.factor_reversal = max(2, min(250, self.factor_reversal))
        self.factor_lowvol = max(2, min(250, self.factor_lowvol))
        self.factor_momentum = max(2, min(500, self.factor_momentum))
        self.topn = max(5, min(200, self.topn))
        self.rebal = max(1, min(60, self.rebal))
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]

    def label(self) -> str:
        mode = "训练窗选参" if self.auto_select else "固定参数"
        return (f"{mode} | CTA MA{self.cta_fast}/{self.cta_slow} | "
                f"MR W{self.mr_window} Z{self.mr_entry_z} | "
                f"因子 {self.factor_reversal}/{self.factor_lowvol}/{self.factor_momentum} "
                f"Top{self.topn} 每{self.rebal}日")


# 前端可调范围与说明
PARAM_SPECS = {
    "cta_fast": {"label": "CTA 快线", "min": 2, "max": 200, "step": 1, "unit": "日"},
    "cta_slow": {"label": "CTA 慢线", "min": 3, "max": 500, "step": 1, "unit": "日"},
    "mr_window": {"label": "回归窗口", "min": 5, "max": 250, "step": 1, "unit": "日"},
    "mr_entry_z": {"label": "入场Z阈值", "min": -5.0, "max": -0.5, "step": 0.1, "unit": "σ"},
    "mr_exit_z": {"label": "离场Z阈值", "min": -0.5, "max": 2.0, "step": 0.1, "unit": "σ"},
    "factor_reversal": {"label": "反转窗口", "min": 2, "max": 250, "step": 1, "unit": "日"},
    "factor_lowvol": {"label": "低波窗口", "min": 2, "max": 250, "step": 1, "unit": "日"},
    "factor_momentum": {"label": "动量窗口", "min": 2, "max": 500, "step": 1, "unit": "日"},
    "topn": {"label": "持仓数", "min": 5, "max": 200, "step": 1, "unit": "只"},
    "rebal": {"label": "调仓周期", "min": 1, "max": 60, "step": 1, "unit": "日"},
    "auto_select": {"label": "训练窗自动选参", "type": "bool"},
}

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
from pathlib import Path

_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "params.json"


def _default_capital() -> float:
    """资金量默认值取自口径配置，保持单一事实来源。"""
    try:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            return float(json.load(f)["capital"]["initial"])
    except Exception:
        return 100000.0


@dataclass
class StrategyParams:
    # 资金量：影响最低佣金(5元/笔)折算的等效费率，小资金成本占比更高
    capital: float = 0.0  # 0 表示运行时用 _default_capital()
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

    def __post_init__(self):
        # 任何构造路径都归一化（capital=0 时从 config 取默认）
        self.validate()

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
        if not self.capital or self.capital <= 0:
            self.capital = _default_capital()
        self.capital = max(10000.0, min(100000000.0, float(self.capital)))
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
        return (f"¥{self.capital:,.0f} | {mode} | CTA MA{self.cta_fast}/{self.cta_slow} | "
                f"MR W{self.mr_window} Z{self.mr_entry_z} | "
                f"因子 {self.factor_reversal}/{self.factor_lowvol}/{self.factor_momentum} "
                f"Top{self.topn} 每{self.rebal}日")


# 前端可调范围与定义（desc 用于鼠标悬停显示参数含义）
PARAM_SPECS = {
    "capital": {"label": "初始资金", "min": 10000, "max": 10000000, "step": 10000, "unit": "元",
                "desc": "账户初始资金。影响「最低5元佣金」折算的等效费率：资金越小，单笔最低佣金占本金比例越高，交易成本拖累越大。顶部口径条的初始资金与此联动。"},
    "cta_fast": {"label": "CTA 快线", "min": 2, "max": 200, "step": 1, "unit": "日",
                 "desc": "CTA 双均线短周期。快线上穿慢线且动量转正时开仓。auto_select 开启时该值作为固定模式备用，训练窗内仍会在网格中择优。"},
    "cta_slow": {"label": "CTA 慢线", "min": 3, "max": 500, "step": 1, "unit": "日",
                 "desc": "CTA 双均线长周期，代表趋势确认窗口。越长信号越平滑、反应越慢。"},
    "mr_window": {"label": "回归窗口", "min": 5, "max": 250, "step": 1, "unit": "日",
                  "desc": "均值回归用来计算 Z-Score 的滚动窗口：Z=(价格−MA)/价格标准差。"},
    "mr_entry_z": {"label": "入场Z阈值", "min": -5.0, "max": -0.5, "step": 0.1, "unit": "σ",
                   "desc": "价格低于均线多少个标准差时开仓（超卖入场）。越负越严格，交易机会越少。"},
    "mr_exit_z": {"label": "离场Z阈值", "min": -0.5, "max": 2.0, "step": 0.1, "unit": "σ",
                  "desc": "Z-Score 回升到该水平时平仓离场。默认 0σ（回到均线）。"},
    "factor_reversal": {"label": "反转窗口", "min": 2, "max": 250, "step": 1, "unit": "日",
                        "desc": "短期反转因子：过去 N 日累计收益取负。A股短期反转效应较强，是三因子之一。"},
    "factor_lowvol": {"label": "低波窗口", "min": 2, "max": 250, "step": 1, "unit": "日",
                      "desc": "低波动因子：过去 N 日波动率取负。低波异象，偏好波动更小的股票。"},
    "factor_momentum": {"label": "动量窗口", "min": 2, "max": 500, "step": 1, "unit": "日",
                        "desc": "中期动量因子：过去 N 日累计收益。捕捉趋势延续。三因子方向均由训练窗 IC 决定。"},
    "topn": {"label": "持仓数", "min": 5, "max": 200, "step": 1, "unit": "只",
             "desc": "多因子策略每个调仓日等权持有的股票数量。越少集中度越高、个股风险越大。"},
    "rebal": {"label": "调仓周期", "min": 1, "max": 60, "step": 1, "unit": "日",
              "desc": "多因子策略每隔多少个交易日调仓一次。越频繁换手成本越高。"},
    "auto_select": {"label": "训练窗自动选参", "type": "bool",
                    "desc": "开启时 CTA/均值回归在每个训练窗内按网格搜索最优参数，样本外固定使用；关闭则直接用你设定的固定参数。多因子方向始终由训练窗 IC 决定。"},
}

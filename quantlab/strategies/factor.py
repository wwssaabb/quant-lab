"""多因子选股：IC/IR、五分层回测、多重检验校正（Bonferroni）。

因子只做研究与检验，不输出买卖点。合成数据源在 evaluate 入口拦截。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class FactorStrategy:
    def __init__(self, factor_cols: list[str], n_layers: int = 5):
        self.factor_cols = factor_cols
        self.n_layers = n_layers

    def evaluate(self, df: pd.DataFrame) -> dict:
        # 禁止对合成数据下真实结论
        if "source" in df.columns and (df["source"] == "SYNTHETIC").any():
            return {"ic": float("nan"), "icir": float("nan"), "layer_returns": [],
                    "ic_corrected": {}, "data_warning": "SYNTHETIC data: conclusion invalid"}

        future_ret = df["close"].shift(-1) / df["close"] - 1
        ic_by_factor = {}
        for col in self.factor_cols:
            valid = df[col].notna() & future_ret.notna()
            if valid.sum() < 10:
                ic_by_factor[col] = 0.0
                continue
            ic_by_factor[col] = float(df.loc[valid, col].rank().corr(future_ret[valid].rank()))
        # 复合 IC：各因子 IC 均值
        ic = float(np.mean(list(ic_by_factor.values()))) if ic_by_factor else 0.0
        # 滚动 IC 序列 -> 真实 ICIR = mean(IC_rolling) / std(IC_rolling)
        ic_series = self._rolling_ic(df, future_ret) if self.factor_cols else pd.Series(dtype=float)
        if len(ic_series) > 2 and ic_series.std() > 1e-12:
            icir = float(ic_series.mean() / ic_series.std())
        else:
            icir = 0.0
        # Bonferroni 校正
        m = max(len(self.factor_cols), 1)
        ic_corrected = {k: v * m for k, v in ic_by_factor.items()}

        # 五分层回测：按复合因子排序分组，等权持有下一期
        if self.factor_cols:
            score = df[self.factor_cols].rank().mean(axis=1)
            groups = pd.qcut(score, self.n_layers, labels=False, duplicates="drop")
            layer_returns = []
            for g in sorted(groups.dropna().unique()):
                mask = groups == g
                r = future_ret[mask].mean()
                layer_returns.append(float(r) if np.isfinite(r) else 0.0)
        else:
            layer_returns = []
        return {
            "ic": ic, "icir": float(icir),
            "layer_returns": layer_returns,
            "ic_corrected": ic_corrected,
            "elements": {"IC": ic, "ICIR": icir},
        }

    def _rolling_ic(self, df: pd.DataFrame, future_ret: pd.Series, window: int = 60) -> pd.Series:
        """按时间窗口滚动计算复合因子的 Spearman IC 序列。"""
        score = df[self.factor_cols].rank().mean(axis=1)
        ics = []
        for i in range(window, len(df)):
            s = score.iloc[i - window:i]
            r = future_ret.iloc[i - window:i]
            valid = s.notna() & r.notna()
            if valid.sum() < 10:
                ics.append(np.nan)
            else:
                ics.append(s[valid].corr(r[valid], method="spearman"))
        return pd.Series(ics)

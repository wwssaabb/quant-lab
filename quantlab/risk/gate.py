"""质量门（reality-check）：逐条核验，默认不放行。

IF_RISK 契约：重大/较大要素必须有具体非空 IF_RISK，空泛即判不成立。
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Element:
    name: str
    verdict: str  # PASS / WARN / FAIL
    if_risk: str


class QualityGate:
    def review(self, elements: list[Element]) -> dict:
        issues = []
        for e in elements:
            if e.verdict == "FAIL":
                issues.append(f"{e.name}: 判定为 FAIL")
            if e.verdict in ("PASS", "WARN") and (not e.if_risk or not e.if_risk.strip()):
                issues.append(f"{e.name}: IF_RISK 契约缺失或空泛")
        if issues:
            verdict = "不放行"
        elif any(e.verdict == "WARN" for e in elements):
            verdict = "有条件交付"
        else:
            verdict = "可交付"
        return {"verdict": verdict, "issues": issues, "n_elements": len(elements)}

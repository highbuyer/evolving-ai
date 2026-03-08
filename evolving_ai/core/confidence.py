"""置信度评估：审计回答质量，提供元认知能力。"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

@dataclass
class AuditResult:
    passed: bool
    warnings: list[str] = field(default_factory=list)
    confidence: float = 1.0  # 0-1
    suggestion: str = ""

    @property
    def has_issues(self) -> bool:
        return bool(self.warnings)

_HALLUCINATION_PATTERNS: list[tuple[str, list[str]]] = [
    ("fake_citation", [
        r"根据[^，。\n]{1,10}研究",
        r"据[^，。\n]{1,10}报道",
    ]),
    ("overconfident", ["绝对是", "肯定是", "100%", "毫无疑问地", "必然会"]),
    ("placeholder", [r"\[占位", r"\[TODO", r"\[待填", "此处省略"]),
]

_SOURCE_INDICATORS = ("来源", "据", "根据", "参考", "source", "from", "reported")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

_COMPILED = [
    (label, [re.compile(p) for p in patterns])
    for label, patterns in _HALLUCINATION_PATTERNS
]


class ConfidenceEstimator:
    """
    评估回答质量和置信度。
    返回结构化 AuditResult，不再污染输出字符串。
    """

    def audit(
        self,
        response: str,
        *,
        needs_source: bool = False,
        check_hallucination: bool = True,
    ) -> AuditResult:
        """审计回答，返回结构化结果。"""
        # 先去掉 think 块
        clean = _THINK_RE.sub("", response).strip()

        if not clean:
            return AuditResult(
                passed=False,
                warnings=["empty_response"],
                confidence=0.0,
                suggestion="回答为空，需要重新生成。",
            )

        warnings: list[str] = []
        confidence = 1.0

        if check_hallucination:
            for label, regexes in _COMPILED:
                for rx in regexes:
                    if rx.search(clean):
                        warnings.append(label)
                        confidence -= 0.2
                        break

        if needs_source and not any(ind in clean for ind in _SOURCE_INDICATORS):
            warnings.append("missing_source")
            confidence -= 0.3

        confidence = max(0.0, min(1.0, confidence))
        return AuditResult(
            passed=len(warnings) == 0,
            warnings=warnings,
            confidence=confidence,
        )

    def should_search(
        self,
        user_input: str,
        confidence: float,
        *,
        threshold: float = 0.6,
    ) -> bool:
        """判断是否需要搜索以提高置信度。"""
        return confidence < threshold

    def estimate_from_classification(self, classification) -> float:
        """从分类结果估计初始置信度。"""
        if classification.computed_answer:
            return 1.0  # 确定性答案，100%置信
        if classification.complexity == "complex":
            return 0.5
        if classification.intent == "realtime":
            return 0.3  # 实时信息需要搜索
        return 0.8

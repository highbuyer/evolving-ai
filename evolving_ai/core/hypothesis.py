"""主动推理：为复杂问题生成假设并用工具验证，再选最优假设作为回答基础。"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_HYPOTHESIS_SYSTEM = """你是分析专家。对于复杂问题，生成3-5个可能的假设或候选答案。
规则：
1. 每个假设是一个明确的陈述句
2. 假设之间应互斥或覆盖不同角度
3. 每条假设以"- "开头，每行一条
4. 只输出假设列表，不解释

示例：
问题：为什么天空是蓝色的？
- 大气层中的氮气吸收红光，散射蓝光
- 瑞利散射使短波长蓝光比长波长红光散射更强
- 人眼对蓝色波长更敏感，感知天空为蓝色"""

_VERIFY_SYSTEM = """你是事实核查专家。判断一个假设是否与提供的证据相符。
只回答：支持 / 反对 / 无关
不要解释。"""


@dataclass
class Hypothesis:
    statement: str
    verified: bool = False
    confidence: float = 0.0
    evidence: str = ""


@dataclass
class HypothesisResult:
    hypotheses: list[Hypothesis]
    verified: list[Hypothesis] = field(default_factory=list)
    best: Hypothesis | None = None

    def context_for_llm(self) -> str:
        if not self.verified:
            return ""
        lines = ["以下假设已通过工具验证（优先基于此回答）："]
        for h in self.verified:
            lines.append(f"- {h.statement}（置信度 {h.confidence:.0%}）")
        return "\n".join(lines)


class HypothesisEngine:
    """
    主动推理引擎。
    1. 用 LLM 生成候选假设
    2. 用工具（search/knowledge）验证每个假设
    3. 返回已验证假设供 CognitiveLoop 注入 Prompt
    """

    def __init__(self, llm, dispatcher) -> None:
        self._llm = llm
        self._dispatcher = dispatcher

    async def run(self, query: str, *, max_hypotheses: int = 4) -> HypothesisResult:
        hypotheses = await self._generate(query, max_hypotheses)
        if not hypotheses:
            return HypothesisResult(hypotheses=[])

        verified = []
        for h in hypotheses:
            evidence = await self._lookup_evidence(h.statement)
            if evidence:
                verdict = await self._verify(h.statement, evidence)
                h.verified = verdict == "支持"
                h.evidence = evidence
                h.confidence = 0.85 if h.verified else 0.2
                if h.verified:
                    verified.append(h)

        result = HypothesisResult(hypotheses=hypotheses, verified=verified)
        result.best = verified[0] if verified else None
        logger.info("假设推理: 生成%d条，验证通过%d条 (query=%s)", len(hypotheses), len(verified), query[:30])
        return result

    async def _generate(self, query: str, max_hypotheses: int) -> list[Hypothesis]:
        messages = [
            {"role": "system", "content": _HYPOTHESIS_SYSTEM},
            {"role": "user", "content": f"问题：{query}"},
        ]
        try:
            raw = await self._llm.generate(messages, temperature=0.7)
        except Exception as e:
            logger.warning("假设生成失败: %s", e)
            return []
        hypotheses = []
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("- ") and len(line) > 4:
                stmt = line[2:].strip()
                if stmt and len(stmt) > 5:
                    hypotheses.append(Hypothesis(statement=stmt))
                    if len(hypotheses) >= max_hypotheses:
                        break
        return hypotheses

    async def _lookup_evidence(self, statement: str) -> str:
        tool_names = self._dispatcher.tool_names()
        if "knowledge_lookup" in tool_names:
            result = await self._dispatcher.execute("knowledge_lookup", statement)
            if result.success and result.output.strip():
                return result.output.strip()
        if "web_search" in tool_names:
            try:
                result = await self._dispatcher.execute("web_search", statement)
                if result.success and result.output.strip():
                    return result.output.strip()[:300]
            except Exception:
                pass
        return ""

    async def _verify(self, hypothesis: str, evidence: str) -> str:
        messages = [
            {"role": "system", "content": _VERIFY_SYSTEM},
            {"role": "user", "content": f"假设：{hypothesis}\n\n证据：{evidence[:500]}"},
        ]
        try:
            verdict = (await self._llm.generate(messages, temperature=0.0)).strip()
            if "支持" in verdict:
                return "支持"
            if "反对" in verdict:
                return "反对"
            return "无关"
        except Exception as e:
            logger.warning("假设验证失败: %s", e)
            return "无关"

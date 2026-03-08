"""知识蒸馏器：从搜索结果提取结构化事实，存入 LEARNED 记忆。"""
from __future__ import annotations
import asyncio
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

_MIN_SNIPPETS = 2
_DEDUP_THRESHOLD = 0.92

_DISTILLATION_SYSTEM = """你是知识提取专家。从原始文本中提取明确、可验证的事实。
规则：
1. 只提取明确陈述的事实，不推断不猜测
2. 每条事实是独立原子陈述（一句话）
3. 剔除广告、重复、无意义内容
4. 时效性信息（价格、排名、实时数据）不提取
5. 每条事实以"- "开头，每行一条
6. 没有可信事实则输出: 无可提取事实

示例一：
查询：苹果公司历史
内容：
1. 苹果公司由史蒂夫·乔布斯、斯蒂夫·沃兹尼亚克和罗纳德·韦恩于1976年4月1日在美国加利福尼亚州创立。
2. 苹果公司总部位于库比蒂诺，目前是全球市值最高的公司之一。
提取事实（每行- 开头）：
- 苹果公司由史蒂夫·乔布斯、斯蒂夫·沃兹尼亚克和罗纳德·韦恩于1976年创立
- 苹果公司总部位于美国加利福尼亚州库比蒂诺

示例二：
查询：水的沸点
内容：
1. 在标准大气压（1atm）下，纯水的沸点为100摄氏度（212华氏度）。
2. 高海拔地区气压降低，水的沸点会低于100摄氏度。
提取事实（每行- 开头）：
- 在标准大气压下，纯水的沸点为100摄氏度
- 高海拔低气压环境下水的沸点低于100摄氏度"""


@dataclass
class DistillationResult:
    facts: list[str]
    topic: str
    confidence: float
    source_query: str
    stored_ids: list[str] = field(default_factory=list)


class KnowledgeDistiller:
    """
    从原始搜索片段提取结构化事实存入 UnifiedMemory.LEARNED。
    蒸馏在后台 Task 执行（非阻塞）。
    """

    def __init__(self, memory, llm) -> None:
        self._memory = memory
        self._llm = llm

    def schedule(self, snippets: list[str], *, source_query: str) -> asyncio.Task | None:
        """后台安排蒸馏，非阻塞，返回 Task 或 None。"""
        if len(snippets) < _MIN_SNIPPETS or sum(len(s) for s in snippets) < 50:
            return None
        task = asyncio.create_task(
            self._run(snippets, source_query=source_query),
            name=f"distill:{source_query[:20]}",
        )
        task.add_done_callback(self._on_done)
        return task

    async def distill_correction(self, correction: str) -> DistillationResult:
        """用户纠错路径：立即蒸馏（等待完成）。"""
        facts = await self._extract([correction], source_query="user_correction")
        topic = await self._infer_topic(correction)
        result = DistillationResult(facts=facts, topic=topic,
                                    confidence=1.0, source_query="user_correction")
        result.stored_ids = await self._store(result)
        return result

    async def _run(self, snippets: list[str], *, source_query: str) -> DistillationResult:
        try:
            facts = await self._extract(snippets, source_query=source_query)
            if not facts:
                return DistillationResult(facts=[], topic="", confidence=0.0,
                                          source_query=source_query)
            topic = await self._infer_topic(source_query)
            conf = self._score(facts, snippets)
            result = DistillationResult(facts=facts, topic=topic,
                                        confidence=conf, source_query=source_query)
            result.stored_ids = await self._store(result)
            logger.info("蒸馏完成: %s -> %d条事实 conf=%.2f", source_query[:20], len(facts), conf)
            return result
        except Exception as e:
            logger.warning("蒸馏失败 (%s): %s", source_query[:20], e)
            return DistillationResult(facts=[], topic="", confidence=0.0,
                                      source_query=source_query)

    async def _extract(self, snippets: list[str], *, source_query: str) -> list[str]:
        text = "\n".join(f"{i+1}. {s}" for i, s in enumerate(snippets[:5]))
        prompt = f"查询：{source_query}\n\n内容：\n{text}\n\n提取事实（每行- 开头）："
        messages = [{"role": "system", "content": _DISTILLATION_SYSTEM},
                    {"role": "user", "content": prompt}]
        raw = await self._llm.generate(messages, temperature=0.1)
        facts = []
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("- ") and len(line) > 4:
                f = line[2:].strip()
                if f and "无可提取事实" not in f and len(f) > 5:
                    facts.append(f)
        return facts

    async def _infer_topic(self, text: str) -> str:
        messages = [{"role": "system", "content": "用不超过10字概括主题，只输出主题。"},
                    {"role": "user", "content": text[:200]}]
        try:
            return (await self._llm.generate(messages, temperature=0.0)).strip()[:50]
        except Exception:
            return "未分类"

    async def _store(self, result: DistillationResult) -> list[str]:
        from ..core.memory import MemoryType
        stored = []
        for fact in result.facts:
            existing = await self._memory.retrieve(
                fact, top_k=1,
                memory_types={MemoryType.LEARNED},
                min_relevance=_DEDUP_THRESHOLD,
            )
            if existing:
                continue
            rid = await self._memory.store(
                fact,
                memory_type=MemoryType.LEARNED,
                source=f"distilled:{result.source_query[:20]}",
                metadata={"topic": result.topic, "confidence": result.confidence,
                           "source_query": result.source_query, "distilled": True},
            )
            stored.append(rid)
        return stored

    def _score(self, facts: list[str], snippets: list[str]) -> float:
        base = min(0.5 + len(facts) * 0.1, 0.9)
        text = " ".join(snippets).lower()
        supported = sum(1 for f in facts
                        if any(w in text for w in f[:20].lower().split()))
        return round(base * (0.5 + 0.5 * supported / len(facts)), 2)

    def _on_done(self, task: asyncio.Task) -> None:
        if not task.cancelled() and (exc := task.exception()):
            logger.error("蒸馏后台任务异常: %s", exc)

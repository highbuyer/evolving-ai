"""向后兼容：提供 EvolvingAI 风格的接口，内部使用 CognitiveLoop。"""
from __future__ import annotations
import asyncio
from typing import AsyncIterator


class CognitiveAI:
    """
    新一代 AI 接口。
    使用 CognitiveLoop 架构，提供与旧 EvolvingAI 相似的调用方式。
    """

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        max_iterations: int = 5,
        self_review: bool = True,
    ) -> None:
        from ..backends.llm import OllamaBackend
        from ..backends.search import WebSearchBackend
        from ..core.memory import UnifiedMemory
        from ..core.reasoning import ReasoningEngine
        from ..core.confidence import ConfidenceEstimator
        from ..core.dispatcher import build_default_dispatcher
        from ..core.cognitive_loop import CognitiveLoop

        self._llm = OllamaBackend(model=model)
        self._search = WebSearchBackend()
        self._memory = UnifiedMemory(llm_backend=self._llm)
        self._reasoning = ReasoningEngine()
        self._confidence = ConfidenceEstimator()
        self._dispatcher = build_default_dispatcher(
            search_backend=self._search,
            llm_backend=self._llm,
        )
        self._loop = CognitiveLoop(
            memory=self._memory,
            reasoning=self._reasoning,
            dispatcher=self._dispatcher,
            confidence=self._confidence,
            llm=self._llm,
            max_iterations=max_iterations,
            self_review=self_review,
        )
        self._initialized = False

    async def _ensure_init(self) -> None:
        if not self._initialized:
            await self._memory.seed_static_kb()
            self._initialized = True

    async def think(self, user_input: str, session_id: str = "default") -> str:
        """生成完整回复（非流式）。"""
        await self._ensure_init()
        parts = []
        async for token in self._loop.run(user_input, session_id=session_id):
            parts.append(token)
        return "".join(parts)

    async def think_stream(
        self,
        user_input: str,
        session_id: str = "default",
        history: list[dict] | None = None,
    ) -> AsyncIterator[str]:
        """流式生成回复。"""
        await self._ensure_init()
        async for token in self._loop.run(
            user_input, session_id=session_id, history=history
        ):
            yield token

    def think_sync(self, user_input: str, session_id: str = "default") -> str:
        """同步封装（在新事件循环中运行）。"""
        return asyncio.run(self.think(user_input, session_id=session_id))

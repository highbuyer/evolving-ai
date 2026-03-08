"""LLM 后端：Protocol 接口 + Ollama 实现。无 isinstance 检查。"""
from __future__ import annotations

import logging
import re
from typing import AsyncIterator, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think(text: str) -> str:
    """去除 <think>...</think> 块。"""
    return _THINK_RE.sub("", text).strip()


# ── Protocol ─────────────────────────────────────────────────────────────────

@runtime_checkable
class LLMBackend(Protocol):
    """LLM 后端协议。所有实现必须满足此接口。"""

    @property
    def model_name(self) -> str: ...

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
    ) -> str:
        """生成完整回复。"""
        ...

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
    ) -> AsyncIterator[str]:
        """流式生成回复。"""
        ...

    async def embed(self, text: str) -> list[float]:
        """生成文本嵌入向量。"""
        ...


# ── Ollama 实现 ───────────────────────────────────────────────────────────────

class OllamaBackend:
    """基于 Ollama 的 LLM 后端。"""

    def __init__(self, model: str = "qwen2.5:7b") -> None:
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
    ) -> str:
        import asyncio
        import ollama as _ollama

        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(
            None,
            lambda: _ollama.chat(model=self._model, messages=messages),
        )
        content = resp.get("message", {}).get("content", "").strip()
        return strip_think(content)

    async def generate_stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
    ) -> AsyncIterator[str]:
        import ollama as _ollama

        in_think = False
        think_buf: list[str] = []

        import asyncio, queue, threading
        q: queue.Queue = queue.Queue()

        def _stream_thread():
            try:
                for chunk in _ollama.chat(model=self._model, messages=messages, stream=True):
                    q.put(chunk.get("message", {}).get("content", ""))
            finally:
                q.put(None)  # 结束标记

        threading.Thread(target=_stream_thread, daemon=True).start()
        loop = asyncio.get_running_loop()

        while True:
            token = await loop.run_in_executor(None, q.get)
            if token is None:
                break
            if not token:
                continue
            if not in_think:
                if "<think>" in token:
                    before, _, rest = token.partition("<think>")
                    if before:
                        yield before
                    in_think = True
                    think_buf = [rest]
                else:
                    yield token
            else:
                think_buf.append(token)
                joined = "".join(think_buf)
                if "</think>" in joined:
                    _, _, after = joined.partition("</think>")
                    in_think = False
                    think_buf = []
                    if after.strip():
                        yield after

    async def embed(self, text: str) -> list[float]:
        import asyncio
        import ollama as _ollama

        loop = asyncio.get_running_loop()
        resp = await loop.run_in_executor(
            None,
            lambda: _ollama.embeddings(model=self._model, prompt=text),
        )
        return resp["embedding"]

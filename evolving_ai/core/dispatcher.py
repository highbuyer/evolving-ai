"""工具分发器：原生 async，无 sync 桥接。"""
from __future__ import annotations
import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Callable, Coroutine

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    tool_name: str
    tool_input: str
    output: str
    success: bool
    error: str = ""


class ToolDispatcher:
    """
    工具分发器。所有工具均为原生 async 函数。
    不再需要 sync->async 桥接。
    """

    def __init__(self) -> None:
        self._tools: dict[str, Callable[[str], Coroutine[Any, Any, str]]] = {}
        self._descriptions: dict[str, str] = {}

    def register(
        self,
        name: str,
        fn: Callable[[str], Coroutine[Any, Any, str]],
        description: str = "",
    ) -> None:
        self._tools[name] = fn
        self._descriptions[name] = description

    async def execute(self, name: str, tool_input: str) -> ToolResult:
        fn = self._tools.get(name)
        if fn is None:
            return ToolResult(
                tool_name=name,
                tool_input=tool_input,
                output="",
                success=False,
                error=f"未知工具：{name}，可用：{', '.join(self._tools)}",
            )
        try:
            output = await fn(tool_input)
            return ToolResult(
                tool_name=name,
                tool_input=tool_input,
                output=str(output),
                success=True,
            )
        except Exception as exc:
            logger.warning("工具 %s 执行失败: %s", name, exc)
            return ToolResult(
                tool_name=name,
                tool_input=tool_input,
                output="",
                success=False,
                error=str(exc),
            )

    def describe_all(self) -> str:
        return "\n".join(
            f"- {name}: {desc}"
            for name, desc in self._descriptions.items()
        )

    def tool_names(self) -> list[str]:
        return list(self._tools)


def build_default_dispatcher(
    search_backend=None,
    llm_backend=None,
) -> ToolDispatcher:
    """
    构建默认工具分发器，绑定常用工具。
    所有工具均为原生 async。
    """
    disp = ToolDispatcher()

    # 知识库查询
    async def knowledge_lookup(query: str) -> str:
        from ..knowledge.static_kb import lookup
        result = lookup(query)
        return result or "知识库中未找到相关信息"

    disp.register("knowledge_lookup", knowledge_lookup,
                  "查询本地常识知识库（地理/科学/历史/数学/逻辑谜题）")

    # 数学计算
    async def math_compute(query: str) -> str:
        from ..knowledge.compute import try_compute_math
        return try_compute_math(query) or "无法识别数学表达式"

    disp.register("math_compute", math_compute,
                  "计算数学表达式：四则运算、次方、对数、等差数列")

    # 日期计算
    async def date_compute(query: str) -> str:
        from ..knowledge.compute import try_compute_relative_day
        return try_compute_relative_day(query) or "无法识别相对日期表达式"

    disp.register("date_compute", date_compute,
                  "计算相对日期，如'明天是星期三，后天是星期几'")

    # 获取时间
    async def get_time(_: str) -> str:
        from ..backends.search import _get_network_time
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _get_network_time)

    disp.register("get_time", get_time, "获取当前准确时间和日期")

    # 网络搜索
    if search_backend:
        async def web_search(query: str) -> str:
            result = await search_backend.search(query)
            snippets = result.snippets[:3]
            time_info = result.current_time
            parts = []
            if time_info:
                parts.append(f"当前时间：{time_info}")
            parts.extend(snippets)
            return "\n".join(parts) if parts else "无搜索结果"

        disp.register("web_search", web_search,
                      "搜索互联网获取最新信息、新闻、实时数据")

    return disp

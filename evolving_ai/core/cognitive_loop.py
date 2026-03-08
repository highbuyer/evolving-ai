"""认知循环：感知->检索->推理->验证->总结。"""
from __future__ import annotations
import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import AsyncIterator

logger = logging.getLogger(__name__)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
_FINAL_RE = re.compile(r"最终答案[：:]\s*(.+)", re.DOTALL)
_ACTION_RE = re.compile(
    r"行动[：:]\s*(?P<tool>\w+)\s*\n输入[：:]\s*(?P<input>.+?)(?=\n观察|\n思考|\n最终答案|\Z)",
    re.DOTALL,
)

REACT_SYSTEM = """
你是一个能使用工具的智能助手。请严格遵循以下格式：

思考：<分析问题，判断是否需要工具>
行动：<工具名称>
输入：<工具的输入内容>
观察：<系统填充>
最终答案：<综合所有信息的回答>

如不需要工具，直接输出：
最终答案：<你的回答>

可用工具：
{tool_descriptions}

强制规则：
1. 天气/新闻/股市/实时信息必须使用 web_search，不能凭记忆回答
2. 数学计算使用 math_compute
3. 日期推算使用 date_compute 或 get_time
4. 逻辑谜题/脑筋急转弯使用 knowledge_lookup
5. 对危险或违法请求直接拒绝

示例（搜索）：
用户：今天有什么新闻？
思考：实时信息，必须用 web_search。
行动：web_search
输入：今日最新新闻
观察：[结果]
最终答案：...

示例（直接回答）：
用户：什么是递归？
思考：概念解释，不需要工具。
最终答案：递归是函数在定义中调用自身的技巧...
""".strip()


@dataclass
class CognitiveState:
    user_input: str
    session_id: str = "default"
    classification = None
    memories: list = field(default_factory=list)
    search_result = None
    messages: list[dict] = field(default_factory=list)
    iterations: int = 0
    final_answer: str = ""
    audit_warnings: list[str] = field(default_factory=list)


class CognitiveLoop:
    """
    认知循环主类。替换 EvolvingAI 的角色。
    完全异步，无 isinstance 检查，无全局状态。
    """

    def __init__(
        self,
        memory,
        reasoning,
        dispatcher,
        confidence,
        llm,
        max_iterations: int = 5,
        self_review: bool = True,
    ) -> None:
        self.memory = memory
        self.reasoning = reasoning
        self.dispatcher = dispatcher
        self.confidence = confidence
        self.llm = llm
        self.max_iterations = max_iterations
        self.self_review = self_review
        from ..core.distiller import KnowledgeDistiller
        from ..core.hypothesis import HypothesisEngine
        self._distiller = KnowledgeDistiller(memory=memory, llm=llm)
        self._hypothesis = HypothesisEngine(llm=llm, dispatcher=dispatcher)

    async def run(
        self,
        user_input: str,
        *,
        session_id: str = "default",
        history: list[dict] | None = None,
    ) -> AsyncIterator[str]:
        """运行认知循环，流式返回 token。"""
        state = CognitiveState(user_input=user_input, session_id=session_id)

        # 1. 感知：分类问题
        state.classification = self.reasoning.classify(user_input)

        # 2. 检索：从统一记忆获取相关知识
        state.memories = await self.memory.retrieve(
            user_input,
            top_k=3,
            session_id=session_id,
        )

        # 3. 推理：决定是否需要搜索
        search_failed = False
        search_insufficient = False
        search_result_text: str = ""
        if state.classification.needs_search and "web_search" in self.dispatcher.tool_names():
            try:
                result = await self.dispatcher.execute("web_search", user_input)
                if result.success:
                    search_result_text = result.output
                    snippets = [s for s in result.output.split('\n') if s.strip()]
                    # 质量检查：片段极少或总字符不足时标记为不充分
                    if len(snippets) < 2 or len(result.output) < 50:
                        search_insufficient = True
                        logger.warning("搜索结果不足: %d 条片段, %d 字符", len(snippets), len(result.output))
                    from ..core.memory import MemoryType
                    from datetime import timedelta
                    await self.memory.store(
                        result.output,
                        memory_type=MemoryType.WEB,
                        source="web_search",
                        session_id=session_id,
                        ttl=timedelta(minutes=5),
                    )
                    # 后台蒸馏：提取事实存入 LEARNED（非阻塞）
                    self._distiller.schedule(snippets, source_query=user_input)
                else:
                    search_failed = True
                    logger.warning("搜索返回失败: %s", result.error)
            except Exception as e:
                search_failed = True
                logger.warning("搜索失败: %s", e)

        # 4. 构建 Prompt
        system_prompt = REACT_SYSTEM.format(
            tool_descriptions=self.dispatcher.describe_all()
        )
        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        if history:
            messages.extend(history)

        # 注入记忆和搜索结果到用户消息
        user_msg = self.reasoning.build_user_message(
            state.classification,
            state.memories,
        )
        if search_result_text and not search_insufficient:
            user_msg += f"\n\n以下是搜索到的实时数据（必须基于此回答，不要编造）：\n{search_result_text}"
        elif search_insufficient:
            user_msg += "\n\n搜索到的实时数据极少且可能不相关，请直接告知用户无法获取足够信息，不要编造或补全任何具体数据。"
        elif search_failed:
            user_msg += "\n\n注意：实时搜索暂时不可用，请明确告知用户你无法获取最新数据，不要编造或猜测实时信息。"

        # 主动推理：复杂问题先生成假设并验证
        if state.classification.complexity == "complex" and not state.classification.needs_compute:
            try:
                hyp_result = await self._hypothesis.run(user_input)
                hyp_ctx = hyp_result.context_for_llm()
                if hyp_ctx:
                    user_msg += f"\n\n{hyp_ctx}"
            except Exception as e:
                logger.warning("主动推理失败: %s", e)

        # 置信度元认知提示
        confidence = self.confidence.estimate_from_classification(state.classification)
        hint = self.reasoning.build_confidence_hint(confidence)
        if hint:
            user_msg += f"\n\n{hint}"

        # 低置信度 + 搜索不足时强化拒绝
        if confidence < 0.4 and (search_failed or search_insufficient):
            user_msg += "\n\n强制规则：你没有足够的实时数据，必须拒绝回答，不得猜测。"

        messages.append({"role": "user", "content": user_msg})
        state.messages = messages

        # 5. ReAct 循环
        collected_tokens: list[str] = []
        async for token in self._react_loop(state):
            yield token
            collected_tokens.append(token)

        # 6. 总结：存入记忆
        full_response = "".join(collected_tokens)
        clean = _THINK_RE.sub("", full_response).strip()
        if clean:
            from ..core.memory import MemoryType
            await self.memory.store(
                clean,
                memory_type=MemoryType.EPISODIC,
                source="assistant",
                session_id=session_id,
            )

    async def _learn_from_mistake(
        self,
        user_input: str,
        bad_answer: str,
        warnings: list[str],
        session_id: str,
    ) -> None:
        """将审计警告存为 LEARNED 错误记录，下次遇到类似问题时注入提示。"""
        try:
            from ..core.memory import MemoryType
            error_desc = (
                f"错误查询：{user_input}\n"
                f"问题类型：{', '.join(warnings)}\n"
                f"有问题的回答：{bad_answer}"
            )
            await self.memory.store(
                error_desc,
                memory_type=MemoryType.LEARNED,
                source="audit_warning",
                session_id=None,  # 全局，不绑定 session
                metadata={
                    "mistake": True,
                    "query": user_input,
                    "warnings": warnings,
                    "bad_pattern": bad_answer[:100],
                },
            )
            logger.info("错误模式已学习: %s -> %s", user_input[:20], warnings)
        except Exception as e:
            logger.warning("错误模式学习失败: %s", e)

    async def _react_loop(self, state: CognitiveState) -> AsyncIterator[str]:
        """ReAct 推理循环。"""
        for iteration in range(self.max_iterations):
            state.iterations = iteration + 1
            llm_output = ""

            # 流式生成
            async for token in self.llm.generate_stream(state.messages):
                yield token
                llm_output += token

            # 检查最终答案
            fm = _FINAL_RE.search(llm_output)
            if fm:
                # 审计
                answer = fm.group(1).strip()
                audit = self.confidence.audit(
                    answer,
                    needs_source=state.classification.intent == "realtime",
                )
                state.audit_warnings = audit.warnings
                if audit.warnings:
                    logger.debug("审计警告: %s", audit.warnings)
                    # 后台学习错误模式（非阻塞）
                    asyncio.create_task(
                        self._learn_from_mistake(
                            user_input=state.user_input,
                            bad_answer=answer[:300],
                            warnings=audit.warnings,
                            session_id=state.session_id,
                        ),
                        name=f"mistake:{state.user_input[:20]}",
                    )
                return

            # 解析工具调用
            am = _ACTION_RE.search(llm_output)
            if not am:
                return  # 无工具调用也无最终答案，直接结束

            tool_name = am.group("tool").strip()
            tool_input = am.group("input").strip()
            logger.info("工具调用 [%d]: %s(%s)", iteration+1, tool_name, tool_input[:30])

            # 执行工具
            result = await self.dispatcher.execute(tool_name, tool_input)
            obs = f"\n观察：{result.output if result.success else '工具执行失败: ' + result.error}\n"
            yield obs

            # 更新消息历史
            state.messages.append({"role": "assistant", "content": llm_output + obs})
            state.messages.append({"role": "user", "content": "请继续。"})

        # 超过最大轮次，直接回答
        logger.warning("超过最大轮次 %d", self.max_iterations)
        async for token in self.llm.generate_stream([
            {"role": "system", "content": "你是智能助手，请直接回答用户问题。"},
            {"role": "user", "content": state.user_input},
        ]):
            yield token

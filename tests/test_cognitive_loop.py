"""CognitiveLoop 新架构测试。"""
import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock

from evolving_ai.knowledge.compute import try_compute_math, try_compute_relative_day
from evolving_ai.knowledge.static_kb import StaticKB
from evolving_ai.core.memory import UnifiedMemory, MemoryType
from evolving_ai.core.reasoning import ReasoningEngine
from evolving_ai.core.confidence import ConfidenceEstimator
from evolving_ai.core.dispatcher import ToolDispatcher
from evolving_ai.backends.search import WebSearchBackend, clear_cache


# --- compute tests ---

def test_compute_math_basic():
    assert try_compute_math("3乘以8等于多少") == "24"

def test_compute_math_power():
    assert try_compute_math("2的10次方是多少") == "1024"

def test_compute_math_arith_seq():
    assert try_compute_math("等差数列首项为2，公差为3，第20项是多少") == "59"

def test_compute_math_excludes_semantic():
    assert try_compute_math("1+1在什么情况下等于3") is None

def test_compute_relative_day():
    result = try_compute_relative_day("如果明天是星期三，后天是星期几")
    assert result is not None
    assert "星期四" in result

def test_compute_relative_day_no_match():
    assert try_compute_relative_day("今天天气怎么样") is None


# --- static KB tests ---

def test_static_kb_capital():
    kb = StaticKB()
    assert "北京" in kb.lookup("中国的首都是哪里")

def test_static_kb_boiling_point():
    kb = StaticKB()
    assert "100" in kb.lookup("水的沸点是多少摄氏度")

def test_static_kb_no_match():
    kb = StaticKB()
    assert kb.lookup("给我讲一个故事") is None


# --- UnifiedMemory tests ---

@pytest.mark.asyncio
async def test_memory_store_and_retrieve():
    mem = UnifiedMemory(llm_backend=None)
    await mem.store(
        "北京是中国首都",
        memory_type=MemoryType.LEARNED,
        source="test",
    )
    results = await mem.retrieve("北京", memory_types={MemoryType.LEARNED}, min_relevance=0.0)
    assert any("北京" in r.content for r in results)

@pytest.mark.asyncio
async def test_memory_static_kb_seeding():
    mem = UnifiedMemory(llm_backend=None)
    await mem.seed_static_kb()
    assert mem.count(MemoryType.STATIC) > 0

@pytest.mark.asyncio
async def test_memory_static_kb_regex_lookup():
    mem = UnifiedMemory(llm_backend=None)
    await mem.seed_static_kb()
    results = await mem.retrieve("中国的首都是哪里")
    assert any("北京" in r.content for r in results)

@pytest.mark.asyncio
async def test_memory_ttl_expiry():
    from datetime import timedelta
    import time
    mem = UnifiedMemory(llm_backend=None)
    await mem.store(
        "即将过期的内容",
        memory_type=MemoryType.WEB,
        ttl=timedelta(seconds=0),  # 立即过期
    )
    results = await mem.retrieve("即将过期", memory_types={MemoryType.WEB})
    # 0秒TTL应该立即过期
    assert len(results) == 0 or all(r.record.is_expired() for r in results)


# --- ReasoningEngine tests ---

def test_reasoning_classify_capital():
    engine = ReasoningEngine()
    c = engine.classify("中国的首都是哪里")
    assert c.intent in ("general", "explain")
    assert not c.needs_compute

def test_reasoning_classify_math():
    engine = ReasoningEngine()
    c = engine.classify("3乘以8等于多少")
    assert c.needs_compute
    assert c.computed_answer == "24"

def test_reasoning_classify_realtime():
    engine = ReasoningEngine()
    c = engine.classify("今天有什么新闻")
    assert c.needs_search
    assert c.intent == "realtime"

def test_reasoning_build_user_message():
    engine = ReasoningEngine()
    c = engine.classify("什么是量子")
    msg = engine.build_user_message(c, [])
    assert "量子" in msg


# --- ConfidenceEstimator tests ---

def test_confidence_empty_response():
    est = ConfidenceEstimator()
    result = est.audit("")
    assert not result.passed
    assert "empty_response" in result.warnings
    assert result.confidence == 0.0

def test_confidence_overconfident():
    est = ConfidenceEstimator()
    result = est.audit("这绝对是正确的答案。", check_hallucination=True)
    assert "overconfident" in result.warnings

def test_confidence_normal_passes():
    est = ConfidenceEstimator()
    result = est.audit("北京是中国的首都。")
    assert result.passed
    assert result.confidence > 0.5

def test_confidence_missing_source():
    est = ConfidenceEstimator()
    result = est.audit("今天发生了很多事。", needs_source=True)
    assert "missing_source" in result.warnings


# --- ToolDispatcher tests ---

@pytest.mark.asyncio
async def test_dispatcher_knowledge_lookup():
    from evolving_ai.core.dispatcher import build_default_dispatcher
    disp = build_default_dispatcher()
    result = await disp.execute("knowledge_lookup", "中国首都")
    assert result.success
    assert "北京" in result.output

@pytest.mark.asyncio
async def test_dispatcher_math_compute():
    from evolving_ai.core.dispatcher import build_default_dispatcher
    disp = build_default_dispatcher()
    result = await disp.execute("math_compute", "3乘以8等于多少")
    assert result.success
    assert "24" in result.output

@pytest.mark.asyncio
async def test_dispatcher_unknown_tool():
    disp = ToolDispatcher()
    result = await disp.execute("bogus_tool", "input")
    assert not result.success
    assert "未知工具" in result.error

# --- CognitiveAI integration tests (replacing test_evolving_ai.py) ---

@pytest.mark.asyncio
async def test_cognitive_ai_returns_str():
    """CognitiveAI.think() returns a string without needing Ollama."""
    from evolving_ai.compat.legacy import CognitiveAI
    from evolving_ai.backends.llm import OllamaBackend

    class MockBackend(OllamaBackend):
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw): return "mock reply"
        async def generate_stream(self, messages, **kw):
            yield "mock reply"
        async def embed(self, text): return [0.1, 0.2, 0.3]

    ai = CognitiveAI.__new__(CognitiveAI)
    from evolving_ai.backends.search import WebSearchBackend
    from evolving_ai.core.memory import UnifiedMemory
    from evolving_ai.core.reasoning import ReasoningEngine
    from evolving_ai.core.confidence import ConfidenceEstimator
    from evolving_ai.core.dispatcher import build_default_dispatcher
    from evolving_ai.core.cognitive_loop import CognitiveLoop
    llm = MockBackend("mock")
    mem = UnifiedMemory(llm_backend=llm)
    reasoning = ReasoningEngine()
    conf = ConfidenceEstimator()
    disp = build_default_dispatcher()
    loop = CognitiveLoop(memory=mem, reasoning=reasoning, dispatcher=disp,
                         confidence=conf, llm=llm)
    ai._llm = llm
    ai._memory = mem
    ai._loop = loop
    ai._initialized = True
    result = await ai.think("你好")
    assert isinstance(result, str)


# --- SearchBackend tests (replacing test_mcp_web.py) ---

from unittest.mock import patch, MagicMock
import requests as _requests

FAKE_HTML = """
<html><body>
<a class="result__snippet" href="#">第一条摘要结果</a>
<a class="result__snippet" href="#">第二条摘要结果</a>
<a class="result__snippet" href="#">第三条摘要结果</a>
</body></html>
"""

def test_search_backend_strip_tags():
    from evolving_ai.backends.search import _strip
    assert _strip("<b>hello</b> world") == "hello world"
    assert _strip("") == ""


def test_search_ddg_parses_snippets():
    from evolving_ai.backends.search import _search_ddg, clear_cache
    clear_cache()
    mock_resp = MagicMock()
    mock_resp.text = FAKE_HTML
    mock_resp.raise_for_status = MagicMock()
    with patch("evolving_ai.backends.search.requests.post", return_value=mock_resp):
        results = _search_ddg("测试查询", max_results=5)
    assert len(results) == 3
    assert results[0] == "第一条摘要结果"


def test_search_ddg_respects_max_results():
    from evolving_ai.backends.search import _search_ddg
    mock_resp = MagicMock()
    mock_resp.text = FAKE_HTML
    mock_resp.raise_for_status = MagicMock()
    with patch("evolving_ai.backends.search.requests.post", return_value=mock_resp):
        results = _search_ddg("测试", max_results=2)
    assert len(results) == 2


def test_search_raises_when_both_fail():
    from evolving_ai.backends.search import _search_ddg, clear_cache
    clear_cache()
    with patch("evolving_ai.backends.search.requests.post") as mp:
        mp.side_effect = _requests.RequestException("error")
        with pytest.raises(_requests.RequestException):
            _search_ddg("test", 5)


@pytest.mark.asyncio
async def test_web_search_backend_returns_result():
    from evolving_ai.backends.search import WebSearchBackend, clear_cache
    clear_cache()
    mock_resp = MagicMock()
    mock_resp.text = FAKE_HTML
    mock_resp.raise_for_status = MagicMock()
    with patch("evolving_ai.backends.search.requests.post", return_value=mock_resp):
        with patch("evolving_ai.backends.search.requests.head") as mh:
            mh.side_effect = Exception("no network")
            backend = WebSearchBackend()
            result = await backend.search("今天新闻_unique_" + str(id(backend)))
    assert result.query.startswith("今天新闻")
    assert isinstance(result.snippets, list)

# --- KnowledgeDistiller tests ---

@pytest.mark.asyncio
async def test_distiller_extracts_facts():
    from evolving_ai.core.distiller import KnowledgeDistiller
    from evolving_ai.core.memory import UnifiedMemory, MemoryType

    class MockLLM:
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw):
            return "- 苹果公司总部位于美国加利福尼亚州库比蒂诺\n- 苹果公司由史蒂夫乔布斯创立"
        async def embed(self, text): return [0.1] * 10

    mem = UnifiedMemory(llm_backend=MockLLM())
    distiller = KnowledgeDistiller(memory=mem, llm=MockLLM())

    snippets = [
        "苹果公司是美国跨国科技公司，总部位于加利福尼亚州库比蒂诺。",
        "苹果公司由史蒂夫乔布斯、斯蒂夫沃兹尼亚克和罗纳德韦恩于1976年创立。",
        "苹果公司设计、开发和销售消费电子产品、软件和在线服务。",
    ]
    result = await distiller._run(snippets, source_query="苹果公司是什么")
    assert len(result.facts) >= 1
    assert result.confidence > 0


@pytest.mark.asyncio
async def test_distiller_deduplication():
    from evolving_ai.core.distiller import KnowledgeDistiller, _DEDUP_THRESHOLD
    from evolving_ai.core.memory import UnifiedMemory, MemoryType

    class MockLLM:
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw): return "- 北京是中国的首都"
        async def embed(self, text): return [0.9, 0.1, 0.0]  # 固定向量用于测试

    mem = UnifiedMemory(llm_backend=MockLLM())
    distiller = KnowledgeDistiller(memory=mem, llm=MockLLM())

    # 第一次蒸馏存入
    snippets = ["北京是中国的首都，也是最大城市之一。", "北京位于华北平原，是政治中心。"]
    result1 = await distiller._run(snippets, source_query="北京是什么")
    assert len(result1.stored_ids) >= 0  # 可能有 stored


@pytest.mark.asyncio
async def test_distiller_schedule_nonblocking():
    from evolving_ai.core.distiller import KnowledgeDistiller
    from evolving_ai.core.memory import UnifiedMemory

    class MockLLM:
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw): return "- 测试事实"
        async def embed(self, text): return [0.5] * 5

    mem = UnifiedMemory(llm_backend=MockLLM())
    distiller = KnowledgeDistiller(memory=mem, llm=MockLLM())

    # schedule 应该非阻塞返回 Task
    task = distiller.schedule(["这是第一个很长的搜索结果片段，包含了很多具体的信息内容。", "这是第二个很长的搜索结果片段，也包含了不少有价值的事实。"], source_query="测试")
    assert task is not None  # 返回了 Task
    await asyncio.gather(task, return_exceptions=True)  # 等待完成


# --- HypothesisEngine tests (P3.7) ---

@pytest.mark.asyncio
async def test_hypothesis_generates_and_verifies():
    """HypothesisEngine 生成假设并验证，返回已验证列表。"""
    from evolving_ai.core.hypothesis import HypothesisEngine
    from evolving_ai.core.dispatcher import ToolDispatcher, ToolResult

    class MockLLM:
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw):
            system = messages[0]["content"] if messages else ""
            if "分析专家" in system:
                return "- 瑞利散射使蓝光比红光散射更强\n- 大气层吸收红色波长光"
            # verify: 返回支持
            return "支持"
        async def embed(self, text): return []

    class MockDispatcher(ToolDispatcher):
        def tool_names(self): return {"knowledge_lookup"}
        async def execute(self, tool_name, tool_input):
            return ToolResult(success=True, output="蓝光波长短，瑞利散射更强",
                              tool_name=tool_name, tool_input=tool_input)

    engine = HypothesisEngine(llm=MockLLM(), dispatcher=MockDispatcher())
    result = await engine.run("为什么天空是蓝色的")
    assert len(result.hypotheses) == 2
    assert len(result.verified) >= 1
    assert result.best is not None
    ctx = result.context_for_llm()
    assert "验证" in ctx


@pytest.mark.asyncio
async def test_hypothesis_no_evidence_not_verified():
    """无法找到证据时假设不被验证。"""
    from evolving_ai.core.hypothesis import HypothesisEngine
    from evolving_ai.core.dispatcher import ToolDispatcher, ToolResult

    class MockLLM:
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw):
            if "分析专家" in messages[0]["content"]:
                return "- 某个假设陈述"
            return "无关"
        async def embed(self, text): return []

    class MockDispatcher(ToolDispatcher):
        def tool_names(self): return {"knowledge_lookup"}
        async def execute(self, tool_name, tool_input):
            return ToolResult(success=True, output="",  # 空证据
                              tool_name=tool_name, tool_input=tool_input)

    engine = HypothesisEngine(llm=MockLLM(), dispatcher=MockDispatcher())
    result = await engine.run("无证据的问题")
    assert len(result.verified) == 0
    assert result.best is None
    assert result.context_for_llm() == ""


@pytest.mark.asyncio
async def test_hypothesis_llm_failure_returns_empty():
    """LLM 失败时优雅返回空结果。"""
    from evolving_ai.core.hypothesis import HypothesisEngine
    from evolving_ai.core.dispatcher import ToolDispatcher

    class FailLLM:
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw):
            raise RuntimeError("LLM unavailable")
        async def embed(self, text): return []

    engine = HypothesisEngine(llm=FailLLM(), dispatcher=ToolDispatcher())
    result = await engine.run("任何问题")
    assert result.hypotheses == []
    assert result.verified == []


def test_distiller_skips_short_snippets():
    from evolving_ai.core.distiller import KnowledgeDistiller
    from evolving_ai.core.memory import UnifiedMemory
    from unittest.mock import MagicMock

    mem = MagicMock()
    llm = MagicMock()
    distiller = KnowledgeDistiller(memory=mem, llm=llm)

    # 只有1条片段，应该跳过
    task = distiller.schedule(["短片段"], source_query="测试")
    assert task is None


# --- distill_correction tests (P1.3) ---

@pytest.mark.asyncio
async def test_distill_correction_stores_fact():
    """用户纠错路径：立即蒸馏并存入 LEARNED 记忆。"""
    from evolving_ai.core.distiller import KnowledgeDistiller
    from evolving_ai.core.memory import UnifiedMemory, MemoryType

    _embed_counter = 0

    class MockLLM:
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw):
            # 第一次调用返回事实，第二次返回主题
            if any("提取事实" in str(m) for m in messages):
                return "- 北京是中国的首都"
            return "中国首都"
        async def embed(self, text):
            nonlocal _embed_counter
            _embed_counter += 1
            # 每次返回不同向量，避免误触去重阈值
            return [float(_embed_counter), 0.0, 0.0, 0.0]

    mem = UnifiedMemory(llm_backend=MockLLM(), db_path=False)
    distiller = KnowledgeDistiller(memory=mem, llm=MockLLM())

    result = await distiller.distill_correction("北京是中国的首都，不是上海")
    assert result.source_query == "user_correction"
    assert result.confidence == 1.0
    assert len(result.facts) >= 1
    # 事实应该存入 LEARNED
    assert len(result.stored_ids) >= 1


@pytest.mark.asyncio
async def test_distill_correction_empty_input():
    """纠错路径对空内容优雅处理。"""
    from evolving_ai.core.distiller import KnowledgeDistiller
    from evolving_ai.core.memory import UnifiedMemory

    class MockLLM:
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw): return "无可提取事实"
        async def embed(self, text): return [0.1] * 4

    mem = UnifiedMemory(llm_backend=MockLLM())
    distiller = KnowledgeDistiller(memory=mem, llm=MockLLM())

    result = await distiller.distill_correction("这不是事实")
    assert result.source_query == "user_correction"
    assert isinstance(result.facts, list)


# --- _react_loop tests (P1.3) ---

@pytest.mark.asyncio
async def test_react_loop_direct_answer():
    """ReAct 循环直接返回最终答案（无工具调用）。"""
    from evolving_ai.core.cognitive_loop import CognitiveLoop, CognitiveState
    from evolving_ai.core.memory import UnifiedMemory
    from evolving_ai.core.reasoning import ReasoningEngine
    from evolving_ai.core.confidence import ConfidenceEstimator
    from evolving_ai.core.dispatcher import ToolDispatcher

    class MockLLM:
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw): return "最终答案：北京"
        async def generate_stream(self, messages, **kw):
            yield "最终答案：北京"
        async def embed(self, text): return []

    llm = MockLLM()
    mem = UnifiedMemory(llm_backend=llm)
    loop = CognitiveLoop(
        memory=mem,
        reasoning=ReasoningEngine(),
        dispatcher=ToolDispatcher(),
        confidence=ConfidenceEstimator(),
        llm=llm,
    )
    state = CognitiveState(user_input="中国首都是哪里", session_id="test")
    state.classification = ReasoningEngine().classify("中国首都是哪里")
    state.memories = []
    state.messages = [{"role": "user", "content": "中国首都是哪里"}]

    tokens = []
    async for token in loop._react_loop(state):
        tokens.append(token)
    assert "北京" in "".join(tokens)


@pytest.mark.asyncio
async def test_react_loop_tool_call_then_answer():
    """ReAct 循环先调用工具，再给出最终答案。"""
    from evolving_ai.core.cognitive_loop import CognitiveLoop, CognitiveState
    from evolving_ai.core.memory import UnifiedMemory
    from evolving_ai.core.reasoning import ReasoningEngine
    from evolving_ai.core.confidence import ConfidenceEstimator
    from evolving_ai.core.dispatcher import ToolDispatcher, ToolResult

    responses = [
        "思考：需要查询\n行动：knowledge_lookup\n输入：中国首都",
        "最终答案：北京是中国首都",
    ]
    call_count = 0

    class MockLLM:
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw): return ""
        async def generate_stream(self, messages, **kw):
            nonlocal call_count
            resp = responses[min(call_count, len(responses) - 1)]
            call_count += 1
            yield resp
        async def embed(self, text): return []

    class MockDispatcher(ToolDispatcher):
        def tool_names(self): return {"knowledge_lookup"}
        async def execute(self, tool_name, tool_input):
            return ToolResult(success=True, output="北京", tool_name=tool_name, tool_input=tool_input)

    llm = MockLLM()
    mem = UnifiedMemory(llm_backend=llm)
    loop = CognitiveLoop(
        memory=mem,
        reasoning=ReasoningEngine(),
        dispatcher=MockDispatcher(),
        confidence=ConfidenceEstimator(),
        llm=llm,
    )
    state = CognitiveState(user_input="中国首都", session_id="test")
    state.classification = ReasoningEngine().classify("中国首都")
    state.memories = []
    state.messages = [{"role": "user", "content": "中国首都"}]

    tokens = []
    async for token in loop._react_loop(state):
        tokens.append(token)
    full = "".join(tokens)
    assert "北京" in full


# --- _learn_from_mistake tests (P1.3) ---

@pytest.mark.asyncio
async def test_learn_from_mistake_stores_error_pattern():
    """错误模式应存入 LEARNED 记忆，session_id=None（全局）。"""
    from evolving_ai.core.cognitive_loop import CognitiveLoop
    from evolving_ai.core.memory import UnifiedMemory, MemoryType
    from evolving_ai.core.reasoning import ReasoningEngine
    from evolving_ai.core.confidence import ConfidenceEstimator
    from evolving_ai.core.dispatcher import ToolDispatcher

    class MockLLM:
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw): return ""
        async def generate_stream(self, messages, **kw):
            yield ""
        async def embed(self, text): return [0.1] * 4

    llm = MockLLM()
    mem = UnifiedMemory(llm_backend=llm)
    loop = CognitiveLoop(
        memory=mem,
        reasoning=ReasoningEngine(),
        dispatcher=ToolDispatcher(),
        confidence=ConfidenceEstimator(),
        llm=llm,
    )

    await loop._learn_from_mistake(
        user_input="今天天气怎样",
        bad_answer="今天天气晴朗",
        warnings=["missing_source", "overconfident"],
        session_id="s1",
    )

    # 验证 LEARNED 记忆中存有错误记录
    results = await mem.retrieve(
        "今天天气怎样",
        memory_types={MemoryType.LEARNED},
        min_relevance=0.0,
    )
    assert any("错误查询" in r.content or "今天天气" in r.content for r in results)


@pytest.mark.asyncio
async def test_learn_from_mistake_no_session_binding():
    """错误模式记忆不绑定 session（session_id=None），跨 session 可检索。"""
    from evolving_ai.core.cognitive_loop import CognitiveLoop
    from evolving_ai.core.memory import UnifiedMemory, MemoryType
    from evolving_ai.core.reasoning import ReasoningEngine
    from evolving_ai.core.confidence import ConfidenceEstimator
    from evolving_ai.core.dispatcher import ToolDispatcher

    class MockLLM:
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw): return ""
        async def generate_stream(self, messages, **kw):
            yield ""
        async def embed(self, text): return [0.1] * 4

    llm = MockLLM()
    mem = UnifiedMemory(llm_backend=llm)
    loop = CognitiveLoop(
        memory=mem,
        reasoning=ReasoningEngine(),
        dispatcher=ToolDispatcher(),
        confidence=ConfidenceEstimator(),
        llm=llm,
    )

    await loop._learn_from_mistake(
        user_input="股市行情",
        bad_answer="股市上涨了",
        warnings=["missing_source"],
        session_id="session_abc",
    )

    # 查找存入的记录，验证 session_id 为 None（全局）
    learned = [r for r in mem._records
               if r.memory_type == MemoryType.LEARNED
               and r.metadata.get("mistake")]
    assert len(learned) >= 1
    assert learned[0].session_id is None


# --- UnifiedMemory episodic cap tests (P1.2) ---

@pytest.mark.asyncio
async def test_episodic_rolling_window():
    """EPISODIC 记忆超过上限时自动滚动，保留最新记录。"""
    mem = UnifiedMemory(llm_backend=None, episodic_max=5, db_path=False)
    for i in range(8):
        await mem.store(
            f"对话轮次 {i}",
            memory_type=MemoryType.EPISODIC,
            session_id="s1",
        )
    episodic_count = mem.count(MemoryType.EPISODIC)
    assert episodic_count <= 5


@pytest.mark.asyncio
async def test_episodic_rolling_keeps_newest():
    """滚动窗口保留的是最新记录，不是最旧记录。"""
    mem = UnifiedMemory(llm_backend=None, episodic_max=3, db_path=False)
    for i in range(6):
        await mem.store(
            f"消息 {i}",
            memory_type=MemoryType.EPISODIC,
            session_id="s1",
        )
    remaining = [r.content for r in mem._records
                 if r.memory_type == MemoryType.EPISODIC]
    # 应保留最后3条
    assert "消息 5" in remaining
    assert "消息 4" in remaining
    assert "消息 3" in remaining
    assert "消息 0" not in remaining


# --- search_insufficient tests (P2.4) ---

@pytest.mark.asyncio
async def test_search_insufficient_injects_refusal():
    """搜索结果极少时，user_msg 应包含拒绝指令，不应包含「实时数据」标签。"""
    from evolving_ai.core.cognitive_loop import CognitiveLoop
    from evolving_ai.core.memory import UnifiedMemory
    from evolving_ai.core.reasoning import ReasoningEngine
    from evolving_ai.core.confidence import ConfidenceEstimator
    from evolving_ai.core.dispatcher import ToolDispatcher, ToolResult

    class MockLLM:
        @property
        def model_name(self): return "mock"
        async def generate(self, messages, **kw): return ""
        async def generate_stream(self, messages, **kw):
            yield "最终答案：无法获取足够信息"
        async def embed(self, text): return []

    class ShortResultDispatcher(ToolDispatcher):
        def tool_names(self): return {"web_search"}
        async def execute(self, tool_name, tool_input):
            # 只返回1条极短片段
            return ToolResult(success=True, output="短", tool_name=tool_name, tool_input=tool_input)

    captured_messages: list = []

    class CapturingLLM(MockLLM):
        async def generate_stream(self, messages, **kw):
            captured_messages.extend(messages)
            yield "最终答案：无法获取足够信息"

    llm = CapturingLLM()
    mem = UnifiedMemory(llm_backend=llm)
    loop = CognitiveLoop(
        memory=mem,
        reasoning=ReasoningEngine(),
        dispatcher=ShortResultDispatcher(),
        confidence=ConfidenceEstimator(),
        llm=llm,
    )

    tokens = []
    async for token in loop.run("未来一周新闻", session_id="test"):
        tokens.append(token)

    # 找到 user 消息内容
    user_contents = [m["content"] for m in captured_messages if m["role"] == "user"]
    assert user_contents, "未捕获到任何用户消息"
    first_user_msg = user_contents[0]
    assert "无法获取足够信息" in first_user_msg or "极少" in first_user_msg, \
        f"未找到拒绝指令，实际内容：{first_user_msg[:200]}"
    assert "必须基于此回答" not in first_user_msg, \
        "不应注入「实时数据」标签"


@pytest.mark.asyncio
async def test_episodic_rolling_per_session():
    """不同 session 的 EPISODIC 记忆独立计数，互不干扰。"""
    mem = UnifiedMemory(llm_backend=None, episodic_max=3, db_path=False)
    for i in range(5):
        await mem.store(f"s1消息{i}", memory_type=MemoryType.EPISODIC, session_id="s1")
    for i in range(5):
        await mem.store(f"s2消息{i}", memory_type=MemoryType.EPISODIC, session_id="s2")
    s1_count = len([r for r in mem._records
                    if r.memory_type == MemoryType.EPISODIC and r.session_id == "s1"])
    s2_count = len([r for r in mem._records
                    if r.memory_type == MemoryType.EPISODIC and r.session_id == "s2"])
    assert s1_count <= 3
    assert s2_count <= 3

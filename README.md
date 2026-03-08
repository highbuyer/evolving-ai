# EvolvingAI

具认知循环架构的本地 AI 助手框架。

## 架构

- CognitiveLoop: 感知 -> 检索 -> 推理 -> 验证 -> 总结
- UnifiedMemory: 统一知识层（静态KB/对话历史/学习记忆/搜索结果）
- ReasoningEngine: 问题分类、意图识别、计划生成
- ConfidenceEstimator: 置信度评估、幻觉检测
- ToolDispatcher: 原生 async 工具分发
- OllamaBackend: 本地 LLM（qwen2.5:7b 默认）
- WebSearchBackend: DuckDuckGo + Bing 备用搜索

## 前置要求

- Ollama 已安装并运行
- 已拉取模型：ollama pull qwen2.5:7b
- pip install fastapi uvicorn

## 安装

    pip install -e .

## 使用

**后台网关（推荐）：**

    evolving-ai daemon    # 启动后台网关
    evolving-ai chat      # 连接网关对话
    evolving-ai status    # 查看状态
    evolving-ai stop      # 停止网关
    evolving-ai self-eval # 自评并学习

**直接对话：**

    evolving-ai chat      # 本地模式

**HTTP API（网关运行时）：**

    POST http://localhost:18765/chat      发送消息（流式）
    GET  http://localhost:18765/history   获取历史
    GET  http://localhost:18765/status    状态信息
    POST http://localhost:18765/clear     清空历史

**在代码中使用：**

    from evolving_ai import CognitiveAI
    import asyncio

    ai = CognitiveAI(model=qwen2.5:7b)

    # 非流式
    result = asyncio.run(ai.think(中国的首都是哪里？))

    # 流式
    async for token in ai.think_stream(今天有什么新闻？):
        print(token, end=, flush=True)

## 配置（环境变量）

| 变量 | 默认值 | 说明 |
|------|--------|------|
| EVOLVING_AI_OLLAMA_MODEL | qwen2.5:7b | LLM 模型名 |
| EVOLVING_AI_MCP_BACKEND | web | 搜索后端：web/stub |
| EVOLVING_AI_LOG_LEVEL | INFO | 日志级别 |

## 自我进化机制

| 触发 | 行为 |
|------|------|
| 用户打差评并提供正确答案 | 存入 LEARNED 记忆，持久化 |
| evolving-ai self-eval | 自评10道题，错误时自动学习 |

## 项目结构

    evolving_ai/
    ├── core/           # 认知循环核心
    ├── backends/       # LLM + 搜索后端
    ├── knowledge/      # 计算 + 静态知识库
    ├── storage/        # 持久化
    ├── compat/         # 向后兼容层（CognitiveAI）
    ├── cli.py          # CLI 入口
    ├── daemon.py       # HTTP 网关
    ├── config.py       # 配置
    └── exceptions.py   # 异常
    tests/
    └── test_cognitive_loop.py  # 40 条测试

## 测试

    pip install -e .[dev]
    pytest

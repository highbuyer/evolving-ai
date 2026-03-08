# EvolvingAI 项目规则

## 架构概览

evolving_ai/
  core/        认知循环核心
  backends/    外部服务接口
  knowledge/   纯函数知识
  storage/     持久化
  compat/      向后兼容层
  cli.py       CLI 入口
  daemon.py    HTTP 网关

## 强制规则

1. 依赖方向单向：cli/daemon -> compat -> core -> backends/knowledge/storage
   禁止反向引用，禁止跨层

2. 新功能走新架构：
   新工具 -> core/dispatcher.py
   新知识 -> knowledge/static_kb.py
   新计算 -> knowledge/compute.py

3. 禁止打补丁，找根因修复

4. 文件职责边界：
   cli.py    只做参数解析和用户交互
   daemon.py 只做 HTTP 路由
   core/     所有业务逻辑

## 测试要求

- 测试只用新架构接口（CognitiveAI, UnifiedMemory 等）
- 测试必须离线可运行（不依赖 Ollama 或网络）

## 禁止重蹈的错误

1. 搜索逻辑散落多处 -> 全部走 backends/search.py
2. isinstance 类型检查 -> 用 Protocol
3. 同步阻塞异步 -> 全部用 async/await
4. 全局可变状态 -> 用 session_id 隔离
5. daemon.py 里写业务逻辑 -> 业务逻辑放 core/
6. 以后再清理 -> 立即清理，否则变屎山

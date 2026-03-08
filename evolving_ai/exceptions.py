"""自定义异常。"""


class EvolvingAIError(Exception):
    """EvolvingAI 基础异常。"""
    pass


class MCPFetchError(EvolvingAIError):
    """MCP 获取上下文失败。"""
    pass


class GenerationError(EvolvingAIError):
    """LLM 生成失败。"""
    pass


class LogicAuditError(EvolvingAIError):
    """逻辑审计异常。"""
    pass

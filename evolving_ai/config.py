"""配置管理。支持环境变量与默认值。"""
import os
from dataclasses import dataclass, field


@dataclass
class Config:
    """运行时配置。"""
    # 核心配置（有效使用）
    mcp_timeout_sec: float = 10.0
    mcp_max_retries: int = 2
    log_level: str = "INFO"
    ollama_model: str = "qwen2.5:7b"
    mcp_backend: str = "web"
    self_review: bool = True
    agentic_mode: bool = False
    max_react_iterations: int = 5
    fast_model: str = "qwen2.5:7b"
    smart_model: str = ""

    # 向后兼容字段（传入但实际未被读取，保留避免破坏现有调用）
    physics_rules: str = "General_Relativity_and_Quantum"
    mcp_tools: list = field(default_factory=lambda: ["WebSearch", "RealTimeObservation"])
    logic_axioms: str = "Formal_Logic"

    @classmethod
    def from_env(cls) -> "Config":
        """从环境变量加载，缺失则用默认值。"""
        return cls(
            mcp_timeout_sec=float(os.getenv("EVOLVING_AI_MCP_TIMEOUT", "10.0")),
            mcp_max_retries=int(os.getenv("EVOLVING_AI_MCP_MAX_RETRIES", "2")),
            log_level=os.getenv("EVOLVING_AI_LOG_LEVEL", "INFO"),
            ollama_model=os.getenv("EVOLVING_AI_OLLAMA_MODEL", "qwen2.5:7b"),
            mcp_backend=os.getenv("EVOLVING_AI_MCP_BACKEND", "web"),
            self_review=os.getenv("EVOLVING_AI_SELF_REVIEW", "true").lower() == "true",
            agentic_mode=os.getenv("EVOLVING_AI_AGENTIC_MODE", "false").lower() == "true",
            max_react_iterations=int(os.getenv("EVOLVING_AI_MAX_REACT_ITER", "5")),
            fast_model=os.getenv("EVOLVING_AI_FAST_MODEL", "qwen2.5:7b"),
            smart_model=os.getenv("EVOLVING_AI_SMART_MODEL", ""),
        )


def _parse_list(s: str, sep: str = ",") -> list[str]:
    return [x.strip() for x in s.split(sep) if x.strip()]

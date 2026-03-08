"""EvolvingAI - 认知循环 AI 框架。"""

# ── 新架构 ──────────────────────────────────────────────────────────────────
from .compat.legacy import CognitiveAI
from .core.memory import UnifiedMemory, MemoryType
from .core.reasoning import ReasoningEngine
from .core.confidence import ConfidenceEstimator
from .core.dispatcher import ToolDispatcher, build_default_dispatcher
from .core.cognitive_loop import CognitiveLoop
from .backends.llm import OllamaBackend
from .backends.search import WebSearchBackend
from .knowledge.compute import try_compute_math, try_compute_relative_day
from .knowledge.static_kb import StaticKB

# ── 共享组件 ─────────────────────────────────────────────────────────────────
from .config import Config
from .exceptions import EvolvingAIError, MCPFetchError, GenerationError, LogicAuditError
from .storage import Persistence
from .storage.vector_store import VectorStore

__all__ = [
    "CognitiveAI",
    "CognitiveLoop",
    "UnifiedMemory",
    "MemoryType",
    "ReasoningEngine",
    "ConfidenceEstimator",
    "ToolDispatcher",
    "build_default_dispatcher",
    "OllamaBackend",
    "WebSearchBackend",
    "try_compute_math",
    "try_compute_relative_day",
    "StaticKB",
    "Config",
    "EvolvingAIError",
    "MCPFetchError",
    "GenerationError",
    "LogicAuditError",
    "Persistence",
    "VectorStore",
]
__version__ = "2.0.0"

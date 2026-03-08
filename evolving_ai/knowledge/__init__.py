"""知识模块：静态知识库和确定性计算。"""
from .compute import try_compute_math, try_compute_relative_day
from .static_kb import StaticKB, lookup as kb_lookup, KB_ENTRIES

__all__ = [
    "try_compute_math",
    "try_compute_relative_day",
    "StaticKB",
    "kb_lookup",
    "KB_ENTRIES",
]

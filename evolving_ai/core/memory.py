"""统一记忆层：所有知识的单一检索接口。"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import timedelta
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


# ── 类型定义 ──────────────────────────────────────────────────────────────────

class MemoryType(str, Enum):
    STATIC = "static"        # 静态知识库（永久）
    EPISODIC = "episodic"    # 对话历史（按 session 隔离）
    LEARNED = "learned"      # 用户纠错学到的（持久化）
    WEB = "web"              # 搜索结果（有 TTL）
    COMPUTED = "computed"    # 计算结果（永久）


@dataclass
class MemoryRecord:
    content: str
    memory_type: MemoryType
    embedding: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    session_id: str | None = None
    created_at: float = field(default_factory=time.time)
    expires_at: float | None = None  # None = 永不过期

    def is_expired(self) -> bool:
        if self.expires_at is None:
            return False
        return time.time() > self.expires_at


@dataclass
class MemoryResult:
    record: MemoryRecord
    relevance: float  # 0-1

    @property
    def content(self) -> str:
        return self.record.content

    @property
    def memory_type(self) -> MemoryType:
        return self.record.memory_type


# ── 相似度计算 ────────────────────────────────────────────────────────────────

def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# ── UnifiedMemory ─────────────────────────────────────────────────────────────

# 每个 session 最多保留的 EPISODIC 记录数
_EPISODIC_MAX_PER_SESSION = 100


class UnifiedMemory:
    """
    统一记忆层。所有知识（静态KB、对话历史、学习到的事实、搜索结果）
    通过统一接口存取，支持 session 隔离和 TTL。
    """

    def __init__(self, llm_backend=None, db_path=None, episodic_max: int = _EPISODIC_MAX_PER_SESSION) -> None:
        self._records: list[MemoryRecord] = []
        self._llm = llm_backend
        self._seeded = False
        self._episodic_max = episodic_max
        # SQLite 持久化（db_path=False 禁用，用于测试）
        self._db = None
        if db_path is not False:
            from ..storage.memory_db import MemoryDB, DEFAULT_DB_PATH
            self._db = MemoryDB(db_path or DEFAULT_DB_PATH)
            self._load_from_db()

    def _load_from_db(self) -> None:
        """从 SQLite 恢复 LEARNED 和 EPISODIC 记录（启动时调用）。"""
        if not self._db:
            return
        rows = self._db.load_all([MemoryType.LEARNED.value, MemoryType.EPISODIC.value])
        for d in rows:
            rec = MemoryRecord(
                content=d["content"],
                memory_type=MemoryType(d["memory_type"]),
                embedding=d["embedding"],
                metadata=d["metadata"],
                source=d["source"],
                session_id=d["session_id"],
                created_at=d["created_at"],
                expires_at=d["expires_at"],
            )
            self._records.append(rec)
        if rows:
            logger.info("从数据库恢复 %d 条记忆", len(rows))

    async def seed_static_kb(self) -> None:
        """加载静态知识库条目（幂等，只执行一次）。"""
        if self._seeded:
            return
        from ..knowledge.static_kb import KB_ENTRIES
        count = 0
        for patterns, answer, category in KB_ENTRIES:
            # 静态KB用第一个模式作为 key，不做向量化（靠正则匹配）
            rec = MemoryRecord(
                content=answer,
                memory_type=MemoryType.STATIC,
                metadata={"patterns": patterns, "category": category},
                source="static_kb",
            )
            self._records.append(rec)
            count += 1
        self._seeded = True
        logger.info("静态知识库加载完成：%d 条", count)

    async def store(
        self,
        content: str,
        *,
        memory_type: MemoryType,
        metadata: dict[str, Any] | None = None,
        ttl: timedelta | None = None,
        source: str = "",
        session_id: str | None = None,
    ) -> str:
        """存储一条记忆，返回记录 ID。"""
        embedding: list[float] = []
        if self._llm and memory_type != MemoryType.STATIC:
            try:
                embedding = await self._llm.embed(content)
            except Exception as e:
                logger.warning("生成 embedding 失败: %s", e)

        expires_at = None
        if ttl is not None:
            expires_at = time.time() + ttl.total_seconds()

        rec = MemoryRecord(
            content=content,
            memory_type=memory_type,
            embedding=embedding,
            metadata=metadata or {},
            source=source,
            session_id=session_id,
            expires_at=expires_at,
        )
        self._records.append(rec)
        record_id = str(id(rec))
        # EPISODIC 滚动窗口
        if memory_type == MemoryType.EPISODIC:
            self._trim_episodic(session_id)
        # 定期清理过期记录（每 50 次写入触发一次）
        if len(self._records) % 50 == 0:
            self.clear_expired()
        # 持久化 LEARNED 和 EPISODIC 记忆到 SQLite
        if self._db and memory_type in (MemoryType.LEARNED, MemoryType.EPISODIC):
            import asyncio
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(
                None,
                self._db.insert,
                record_id, content, memory_type.value,
                embedding, metadata or {}, source,
                session_id, rec.created_at, expires_at,
            )
        return record_id

    async def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        memory_types: set[MemoryType] | None = None,
        min_relevance: float = 0.85,  # 高阈值避免不相关记忆污染上下文
        session_id: str | None = None,
    ) -> list[MemoryResult]:
        """
        检索最相关的记忆。
        静态KB走正则匹配，其他类型走向量相似度。
        """
        results: list[MemoryResult] = []

        # 1. 静态KB正则匹配
        if memory_types is None or MemoryType.STATIC in memory_types:
            import re
            for rec in self._records:
                if rec.memory_type != MemoryType.STATIC or rec.is_expired():
                    continue
                patterns = rec.metadata.get("patterns", [])
                matched = any(
                    re.search(p, query, re.IGNORECASE)
                    for p in patterns
                )
                if matched:
                    results.append(MemoryResult(record=rec, relevance=1.0))
            if results:
                return results[:top_k]  # 正则命中直接返回

        # 2. 向量相似度检索
        query_emb: list[float] = []
        if self._llm:
            try:
                query_emb = await self._llm.embed(query)
            except Exception as e:
                logger.warning("查询 embedding 失败: %s", e)

        scored: list[MemoryResult] = []
        for rec in self._records:
            if rec.is_expired():
                continue
            if memory_types and rec.memory_type not in memory_types:
                continue
            if rec.memory_type == MemoryType.STATIC:
                continue  # 已在第1步处理
            if session_id and rec.session_id and rec.session_id != session_id:
                continue  # session 隔离
            if rec.embedding and query_emb:
                sim = _cosine(query_emb, rec.embedding)
                if sim >= min_relevance:
                    scored.append(MemoryResult(record=rec, relevance=sim))
            elif min_relevance == 0.0:
                # 明确要求不过滤时，降级为关键词匹配
                sim = 0.3 if query.lower() in rec.content.lower() else 0.0
                if sim > 0:
                    scored.append(MemoryResult(record=rec, relevance=sim))

        scored.sort(key=lambda r: r.relevance, reverse=True)
        results.extend(scored[:top_k])
        return results[:top_k]

    def _trim_episodic(self, session_id: str | None) -> None:
        """保留指定 session 最近 _episodic_max 条 EPISODIC 记录，超出则丢弃旧的。"""
        session_records = [
            r for r in self._records
            if r.memory_type == MemoryType.EPISODIC
            and (session_id is None or r.session_id == session_id)
        ]
        if len(session_records) <= self._episodic_max:
            return
        # 按创建时间排序，保留最新的 _episodic_max 条
        session_records.sort(key=lambda r: r.created_at)
        to_remove = set(id(r) for r in session_records[:-self._episodic_max])
        self._records = [r for r in self._records if id(r) not in to_remove]
        logger.debug("EPISODIC 滚动窗口：清除 %d 条旧记录 (session=%s)", len(to_remove), session_id)

    def count(self, memory_type: MemoryType | None = None) -> int:
        if memory_type is None:
            return len([r for r in self._records if not r.is_expired()])
        return len([r for r in self._records
                    if r.memory_type == memory_type and not r.is_expired()])

    def clear_expired(self) -> int:
        """清理过期记录，返回清理数量。"""
        before = len(self._records)
        self._records = [r for r in self._records if not r.is_expired()]
        return before - len(self._records)

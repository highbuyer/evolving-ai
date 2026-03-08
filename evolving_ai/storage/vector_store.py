"""向量存储：保存好评对话的嵌入向量，支持相似度检索（RAG）。"""
import json
import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_RAG_PATH = Path(".codebuddy/rag_store.json")
_SIMILARITY_THRESHOLD = 0.85


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """纯 Python 余弦相似度。"""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorStore:
    """好评对话向量库，用于 RAG few-shot 召回。"""

    def __init__(self, store_path: str | Path = DEFAULT_RAG_PATH):
        self.store_path = Path(store_path)
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: list[dict[str, Any]] | None = None

    def _load(self) -> list[dict[str, Any]]:
        if self._cache is not None:
            return self._cache
        if not self.store_path.exists():
            self._cache = []
            return self._cache
        try:
            with open(self.store_path, "r", encoding="utf-8") as f:
                self._cache = json.load(f)
        except Exception as e:
            logger.warning("加载向量库失败: %s", e)
            self._cache = []
        return self._cache

    def _save(self, records: list[dict[str, Any]]) -> None:
        try:
            with open(self.store_path, "w", encoding="utf-8") as f:
                json.dump(records, f, ensure_ascii=False)
            self._cache = records
        except Exception as e:
            logger.warning("保存向量库失败: %s", e)

    def add(self, question: str, answer: str, embedding: list[float]) -> None:
        """
        添加一条好评对话到向量库。

        Args:
            question: 用户问题
            answer: 模型回答
            embedding: 问题的嵌入向量
        """
        records = self._load()
        records.append({
            "question": question,
            "answer": answer,
            "embedding": embedding,
            "timestamp": datetime.now().isoformat(),
        })
        self._save(records)
        logger.debug("向量库新增记录，当前共 %d 条", len(records))

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        threshold: float = _SIMILARITY_THRESHOLD,
    ) -> list[dict[str, str]]:
        """
        检索最相似的历史好例子。

        Args:
            query_embedding: 查询向量
            top_k: 返回最多 top_k 条
            threshold: 相似度阈值，低于此值的不返回

        Returns:
            [{"question": ..., "answer": ...}] 列表，按相似度降序
        """
        records = self._load()
        if not records:
            return []

        scored = []
        for rec in records:
            sim = _cosine_similarity(query_embedding, rec["embedding"])
            if sim >= threshold:
                scored.append((sim, rec))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = [
            {"question": rec["question"], "answer": rec["answer"]}
            for _, rec in scored[:top_k]
        ]
        logger.debug("RAG 召回 %d 条相似案例（threshold=%.2f）", len(results), threshold)
        return results

    def __len__(self) -> int:
        return len(self._load())

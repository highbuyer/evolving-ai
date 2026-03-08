"""VectorStore 单元测试。"""
import math
import tempfile
from pathlib import Path

import pytest

from evolving_ai.storage.vector_store import VectorStore, _cosine_similarity


# --- 余弦相似度 ---

def test_cosine_similarity_identical():
    v = [1.0, 0.0, 0.0]
    assert _cosine_similarity(v, v) == pytest.approx(1.0)


def test_cosine_similarity_orthogonal():
    a = [1.0, 0.0]
    b = [0.0, 1.0]
    assert _cosine_similarity(a, b) == pytest.approx(0.0)


def test_cosine_similarity_zero_vector():
    assert _cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


# --- VectorStore ---

@pytest.fixture
def store(tmp_path):
    return VectorStore(store_path=tmp_path / "rag_store.json")


def test_store_empty_initially(store):
    assert len(store) == 0


def test_store_add_and_len(store):
    store.add("问题1", "答案1", [1.0, 0.0, 0.0])
    assert len(store) == 1
    store.add("问题2", "答案2", [0.0, 1.0, 0.0])
    assert len(store) == 2


def test_store_search_returns_similar(store):
    store.add("量子计算机原理", "量子叠加和纠缠", [1.0, 0.0, 0.0])
    store.add("天气预报", "今天晴天", [0.0, 1.0, 0.0])
    # 查询与第一条相似
    results = store.search([0.99, 0.01, 0.0], top_k=1, threshold=0.5)
    assert len(results) == 1
    assert results[0]["question"] == "量子计算机原理"
    assert results[0]["answer"] == "量子叠加和纠缠"


def test_store_search_empty(store):
    results = store.search([1.0, 0.0], top_k=3)
    assert results == []


def test_store_threshold_filters(store):
    store.add("问题", "答案", [1.0, 0.0, 0.0])
    # 正交向量相似度为 0，低于阈值
    results = store.search([0.0, 1.0, 0.0], top_k=3, threshold=0.7)
    assert results == []


def test_store_top_k_limits(store):
    for i in range(5):
        v = [0.0] * 5
        v[i] = 1.0
        store.add(f"问题{i}", f"答案{i}", v)
    # 查询与第0条完全相同
    results = store.search([1.0, 0.0, 0.0, 0.0, 0.0], top_k=2, threshold=0.5)
    assert len(results) <= 2


def test_store_persists_to_disk(tmp_path):
    path = tmp_path / "rag.json"
    s1 = VectorStore(store_path=path)
    s1.add("持久化测试", "答案", [1.0, 0.0])
    # 新实例重新加载
    s2 = VectorStore(store_path=path)
    assert len(s2) == 1
    assert s2._load()[0]["question"] == "持久化测试"

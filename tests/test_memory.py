"""
记忆系统测试：设置/删除记忆、embedding 向量函数
"""
import pytest
from backend.main import (
    _embed_text,
    get_memories,
    build_memory_context,
)
import numpy as np


class TestEmbedding:
    """单元测试：embedding 向量生成"""

    def test_embed_returns_array(self):
        vec = _embed_text("今天天气很好")
        assert isinstance(vec, np.ndarray)

    def test_embed_length_128(self):
        vec = _embed_text("测试文本")
        assert len(vec) == 128

    def test_same_text_same_vector(self):
        v1 = _embed_text("hello world")
        v2 = _embed_text("hello world")
        assert np.allclose(v1, v2)

    def test_different_texts_different_vectors(self):
        v1 = _embed_text("今天很开心")
        v2 = _embed_text("今天很难过")
        # 不同文本大概率向量不同
        assert not np.allclose(v1, v2)


class TestMemoryContext:
    def test_build_memory_context_empty(self):
        assert build_memory_context({}) == ""

    def test_build_memory_context_with_data(self):
        mems = {"name": "小明", "hobby": "打游戏"}
        ctx = build_memory_context(mems)
        assert "小明" in ctx
        assert "打游戏" in ctx
        assert "用户信息" in ctx


class TestMemoryAPI:
    """集成测试：记忆 CRUD 接口"""

    def test_set_and_get_memory(self, client):
        # 先注册
        client.post("/api/register", json={"username": "memuser", "password": "pass1234"})

        # 写入记忆
        r = client.post("/api/memories/set", json={
            "username": "memuser",
            "key": "name",
            "value": "李四",
        })
        assert r.status_code == 200

        # 读取记忆
        r = client.get("/api/memories/memuser")
        assert r.status_code == 200
        data = r.json()
        assert data["memories"].get("name") == "李四"

    def test_delete_memory(self, client):
        client.post("/api/register", json={"username": "deluser", "password": "pass1234"})
        client.post("/api/memories/set", json={
            "username": "deluser",
            "key": "note",
            "value": "测试备注",
        })
        r = client.post("/api/memories/delete", json={
            "username": "deluser",
            "key": "note",
        })
        assert r.status_code == 200

"""
pytest 配置与共享 fixtures
"""
import os
import sys

# 确保 backend 在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# 测试环境变量（不依赖真实 API Key，避免网络调用）
os.environ.setdefault("OPENAI_API_BASE", "https://api-inference.modelscope.cn/v1/")
os.environ.setdefault("OPENAI_API_KEY", "test-key-for-unit-tests")
os.environ.setdefault("CHAT_MODEL", "Qwen/Qwen3.5-35B-A3B")
os.environ.setdefault("DAILY_LIMIT", "1000")

import pytest
from fastapi.testclient import TestClient
from backend.main import app

# 使用独立的测试数据库
os.environ["DB_PATH"] = os.path.join(os.path.dirname(__file__), "test.db")


@pytest.fixture
def client():
    """同步测试客户端"""
    with TestClient(app) as c:
        yield c


@pytest.fixture
def test_user(client):
    """自动创建并返回测试用户，测试结束后清理"""
    username = f"testuser_{pytest.timestamp}" if hasattr(pytest, "timestamp") else "testuser"
    password = "testpass123"
    resp = client.post("/api/register", json={"username": username, "password": password})
    if resp.status_code == 200:
        yield {"username": username, "password": password}
        # 清理：删除测试用户（直接删数据库文件更快）
        import sqlite3
        db_path = os.environ.get("DB_PATH", os.path.join(os.path.dirname(__file__), "..", "data", "companion.db"))
        try:
            conn = sqlite3.connect(db_path)
            conn.execute("DELETE FROM users WHERE username=?", (username,))
            conn.commit()
            conn.close()
        except Exception:
            pass
    else:
        yield None

"""
认证相关测试：注册、登录、密码加密验证
"""
import pytest
from backend.auth import hash_password, verify_password


class TestPasswordHashing:
    """单元测试：不依赖网络，测试密码加密逻辑"""

    def test_hash_password_returns_string(self):
        h = hash_password("mypassword")
        assert isinstance(h, str)
        assert "$" in h  # 格式：salt$hash

    def test_verify_correct_password(self):
        h = hash_password("secure123")
        assert verify_password("secure123", h) is True

    def test_verify_wrong_password(self):
        h = hash_password("secure123")
        assert verify_password("wrongpass", h) is False

    def test_verify_corrupted_hash(self):
        assert verify_password("anypass", "not-a-valid-hash") is False

    def test_different_passwords_different_hashes(self):
        h1 = hash_password("pass1")
        h2 = hash_password("pass2")
        assert h1 != h2


class TestAuthAPI:
    """集成测试：注册 / 登录 API"""

    def test_register_success(self, client):
        resp = client.post("/api/register", json={
            "username": "apiuser",
            "password": "pass1234",
            "nickname": "测试用户",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("ok") is True

    def test_register_duplicate(self, client):
        client.post("/api/register", json={"username": "dupuser", "password": "pass1"})
        resp = client.post("/api/register", json={"username": "dupuser", "password": "pass2"})
        assert resp.status_code == 400

    def test_register_short_password(self, client):
        resp = client.post("/api/register", json={
            "username": "shortpw",
            "password": "123",  # < 4 位
        })
        assert resp.status_code == 422  # pydantic 校验失败

    def test_login_success(self, client):
        client.post("/api/register", json={
            "username": "loginuser",
            "password": "password123",
        })
        resp = client.post("/api/login", json={
            "username": "loginuser",
            "password": "password123",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("ok") is True
        assert "user" in data

    def test_login_wrong_password(self, client):
        client.post("/api/register", json={
            "username": "wrongpw",
            "password": "correct123",
        })
        resp = client.post("/api/login", json={
            "username": "wrongpw",
            "password": "wrongpass",
        })
        assert resp.status_code == 401

    def test_login_nonexistent_user(self, client):
        resp = client.post("/api/login", json={
            "username": "idontexist",
            "password": "anypass",
        })
        assert resp.status_code == 401

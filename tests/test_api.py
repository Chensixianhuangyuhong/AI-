"""
API 集成测试：健康检查、聊天、问候、统计等
"""
import pytest


class TestHealthAndInfo:
    def test_health_endpoint(self, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("status") == "ok"
        assert "time" in data

    def test_docs_accessible(self, client):
        resp = client.get("/docs")
        assert resp.status_code == 200

    def test_redoc_accessible(self, client):
        resp = client.get("/redoc")
        assert resp.status_code == 200


class TestUsage:
    def test_usage_endpoint(self, client):
        client.post("/api/register", json={"username": "usageuser", "password": "pass1234"})
        resp = client.get("/api/usage/usageuser")
        assert resp.status_code == 200
        data = resp.json()
        assert "used" in data
        assert "limit" in data
        assert "remaining" in data


class TestPersonas:
    def test_list_personas(self, client):
        client.post("/api/register", json={"username": "personauser", "password": "pass1234"})
        resp = client.get("/api/personas?username=personauser")
        assert resp.status_code == 200
        data = resp.json()
        assert "personas" in data
        assert len(data["personas"]) >= 2  # 至少内置两个


class TestSettings:
    def test_get_settings_default(self, client):
        client.post("/api/register", json={"username": "setuser", "password": "pass1234"})
        resp = client.get("/api/settings/setuser")
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("ok") is True
        assert "voice_mode" in data

    def test_set_voice_mode(self, client):
        client.post("/api/register", json={"username": "voiceuser", "password": "pass1234"})
        resp = client.post("/api/settings/voice-mode", json={
            "username": "voiceuser",
            "voice_mode": True,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data.get("voice_mode") is True

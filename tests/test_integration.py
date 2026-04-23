import pytest
from httpx import AsyncClient, ASGITransport
from src.api.main import app

@pytest.fixture
def anyio_backend():
    return "asyncio"

@pytest.mark.asyncio
async def test_health_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data

@pytest.mark.asyncio
async def test_token_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/auth/token",
            json={"username": "demo", "password": "demo"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"

@pytest.mark.asyncio
async def test_rag_query_requires_auth():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/rag/query",
            json={"query": "test query"}
        )
        assert response.status_code == 401

@pytest.mark.asyncio
async def test_rag_query_with_auth():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        token_response = await client.post(
            "/auth/token",
            json={"username": "demo", "password": "demo"}
        )
        token = token_response.json()["access_token"]
        
        response = await client.post(
            "/rag/query",
            json={"query": "lead times for electronics"},
            headers={"Authorization": f"Bearer {token}"}
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "sources" in data
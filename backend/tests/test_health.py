import pytest


@pytest.mark.asyncio
async def test_health_check(async_client):
    response = await async_client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["app"] == "SatQuery AI"
    assert "version" in data
    assert "timestamp" in data


@pytest.mark.asyncio
async def test_models_and_tools_list(async_client):
    response = await async_client.get("/api/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert "tools" in data
    tool_names = [t["name"] for t in data["tools"]]
    assert "rsvqa_tool" in tool_names
    assert "change_detection" in tool_names or "change_detection_tool" in tool_names
    assert "optical_sar_tool" in tool_names

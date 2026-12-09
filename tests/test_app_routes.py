"""Integration tests for FastAPI routes (/, /app, /health, /api/metrics, /process)."""
from fastapi.testclient import TestClient

from agent.main import create_app


def test_ui_and_health_routes():
    app = create_app()
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["product"] == "Sentinel"

    r_land = client.get("/")
    assert r_land.status_code == 200
    assert "SENTINEL" in r_land.text

    r_app = client.get("/app")
    assert r_app.status_code == 200
    assert "ADVISOR COCKPIT" in r_app.text

    r_metrics = client.get("/api/metrics")
    assert r_metrics.status_code == 200
    assert "live" in r_metrics.json()

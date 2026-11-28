"""FastAPI workbench API smoke tests (non-GPU endpoints + presets + case lookup)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from aftersales_agent.api import create_app


def test_api_health_presets_and_eval_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert "base" in body["available_variants"]
    assert body["budgets"]["max_steps"] == 12

    r_presets = client.get("/api/presets")
    assert r_presets.status_code == 200
    presets = r_presets.json()["presets"]
    assert len(presets) >= 6
    assert any(p["interactive_hitl"] is True for p in presets)

    r_cases = client.get("/api/eval/cases?split=test&filter_mode=pol_v3&limit=10")
    assert r_cases.status_code == 200
    data = r_cases.json()
    assert data["total"] >= 150
    assert len(data["items"]) == 10
    assert all(it["is_unseen_pol_v3"] is True for it in data["items"])

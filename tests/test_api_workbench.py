"""FastAPI workbench API smoke tests (non-GPU endpoints + SSE streaming + presets)."""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient

from aftersales_agent.agent import GenerationResult
from aftersales_agent.api import create_app
from aftersales_agent.api import server as api_server


class _FakeStreamAdapter:
    def __init__(self, _config: Any) -> None:
        self._variant = "base"
        self._turn = 0

    @property
    def active_variant(self) -> str:
        return self._variant

    def set_variant(self, variant: str) -> None:
        self._variant = variant
        self._turn = 0

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_token: Any | None = None,
    ) -> GenerationResult:
        self._turn += 1
        if self._turn == 1:
            return GenerationResult(
                "",
                [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_order_detail", "arguments": {"order_id": "ORD_DEMO_PP"}},
                    }
                ],
            )
        reply = f"[{self._variant}] 已核实订单 ORD_DEMO_PP。"
        if on_token is not None:
            on_token(reply[:6])
            on_token(reply[6:])
        return GenerationResult(reply)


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


def test_api_compare_sse_streams_live_traces_and_tokens(monkeypatch: Any) -> None:
    monkeypatch.setattr(api_server, "LocalQwenChatAdapter", _FakeStreamAdapter)
    app = create_app()
    client = TestClient(app)

    with client.stream(
        "POST",
        "/api/compare/stream",
        json={
            "user_query": "帮我查一下 ORD_DEMO_PP",
            "left_variant": "base",
            "right_variant": "base",
            "sandbox_source": "demo",
        },
    ) as resp:
        assert resp.status_code == 200
        assert "no-cache" in resp.headers.get("cache-control", "")
        assert resp.headers.get("x-accel-buffering") == "no"
        events: list[tuple[str, dict[str, Any]]] = []
        current_ev = "message"
        for line in resp.iter_lines():
            if line.startswith("event:"):
                current_ev = line[6:].strip()
            elif line.startswith("data:"):
                raw = line[5:].strip()
                if raw:
                    events.append((current_ev, json.loads(raw)))

    event_names = [e[0] for e in events]
    assert "status" in event_names
    assert event_names.count("trace") == 6  # 3 trace events per side x 2 sides
    assert event_names.count("token") == 4  # 2 token chunks per side x 2 sides
    assert event_names.count("side_done") == 2
    assert event_names[-1] == "all_done"
    # Verify left completes cleanly before right starts
    left_done_idx = next(i for i, (n, d) in enumerate(events) if n == "side_done" and d["side"] == "left")
    right_start_idx = next(i for i, (n, d) in enumerate(events) if n == "status" and d["side"] == "right")
    assert left_done_idx < right_start_idx

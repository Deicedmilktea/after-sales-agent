"""Explicit LangGraph AgentState schema matching docs/02-system-blueprint-and-eval-spec.md."""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict):
    messages: list[dict[str, Any]]
    session_id: str
    model_variant: str
    interactive_hitl: bool
    step_count: int
    last_tool_sig: str
    repeat_count: int
    loop_warnings: int
    pending_hitl: dict[str, Any] | None
    hitl_decision: dict[str, Any] | None
    trace_events: list[dict[str, Any]]
    terminated_reason: str
    final_response: str
    total_prompt_tokens: int
    total_completion_tokens: int
    total_llm_latency_ms: float

"""Unit tests for the explicit 4-node LangGraph state machine, breakers, Qwen parser, and HITL interrupt()."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aftersales_agent.agent import (
    AfterSalesAgentRunner,
    GenerationResult,
    load_eval_config,
    parse_qwen_tool_calls,
)
from aftersales_agent.sandbox import build_smoke_sandbox
from aftersales_agent.tools import AfterSalesToolset


class ScriptedMockAdapter:
    """Deterministic mock adapter that replays pre-scripted GenerationResult turns."""

    def __init__(self, turns: list[GenerationResult]) -> None:
        self.turns = list(turns)
        self.idx = 0
        self._variant = "base"

    @property
    def active_variant(self) -> str:
        return self._variant

    def set_variant(self, variant: str) -> None:
        self._variant = variant

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        on_token: Any | None = None,
    ) -> GenerationResult:
        if self.idx >= len(self.turns):
            res = GenerationResult(content="已完成处理。")
        else:
            res = self.turns[self.idx]
            self.idx += 1
        if on_token is not None and res.content and not res.tool_calls:
            for ch in (res.content[:4], res.content[4:]):
                if ch:
                    on_token(ch)
        return res


def _tc(name: str, args: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"id": "call_1", "type": "function", "function": {"name": name, "arguments": args}}]


def test_qwen_hermes_tool_call_parser() -> None:
    raw = (
        '<tool_call>\n{"name": "get_order_detail", "arguments": {"order_id": "ORD_1"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "get_logistics_status", "arguments": {"order_id": "ORD_1"}}\n</tool_call>'
    )
    content, calls, errs = parse_qwen_tool_calls(raw)
    assert content == ""
    assert not errs
    assert len(calls) == 2
    assert calls[0]["function"]["name"] == "get_order_detail"
    assert calls[1]["function"]["arguments"] == {"order_id": "ORD_1"}


def test_langgraph_full_price_protection_and_jsonl_trace(tmp_path: Path) -> None:
    sb = build_smoke_sandbox()
    ts = AfterSalesToolset(sb)
    cfg = load_eval_config()
    adapter = ScriptedMockAdapter(
        [
            GenerationResult("", _tc("get_order_detail", {"order_id": "ORD_SMOKE_PP"})),
            GenerationResult("", _tc("get_logistics_status", {"order_id": "ORD_SMOKE_PP"})),
            GenerationResult(
                "",
                _tc(
                    "get_policy_rules",
                    {"channel": "APP_SELF", "category": "OUTDOOR", "reference_date": "2026-06-10"},
                ),
            ),
            GenerationResult(
                "",
                _tc(
                    "check_price_protection",
                    {"order_id": "ORD_SMOKE_PP", "sub_order_id": "SUB_PP_1", "policy_version": "POL-v2.0"},
                ),
            ),
            GenerationResult(
                "",
                _tc(
                    "create_aftersales_ticket",
                    {
                        "order_id": "ORD_SMOKE_PP",
                        "actions": [
                            {
                                "sub_order_id": "SUB_PP_1",
                                "action_type": "PRICE_PROTECTION",
                                "amount": 79.0,
                                "target_spec": None,
                                "policy_version": "POL-v2.0",
                                "freight_bearer": "NONE",
                            }
                        ],
                    },
                ),
            ),
            GenerationResult("已按 POL-v2.0 为您提交防风冲锋衣Pro价保补差工单，补差金额 79.00 元。"),
        ]
    )

    trace_file = tmp_path / "trace.jsonl"
    runner = AfterSalesAgentRunner(adapter, ts, cfg)
    out = runner.run(
        "我的订单 ORD_SMOKE_PP 里的防风冲锋衣Pro降价了，能申请价保吗？",
        model_variant="base",
        case_id="SMOKE_PP_01",
        trace_log_path=trace_file,
    )

    assert out["terminated_reason"] == "COMPLETED"
    assert out["step_count"] == 6
    assert len(out["db_state"]["aftersales_tickets"]) == 1
    assert out["db_state"]["aftersales_tickets"][0]["total_refund_or_diff"] == 79.0
    assert trace_file.exists()
    logged = json.loads(trace_file.read_text(encoding="utf-8").strip())
    assert logged["case_id"] == "SMOKE_PP_01"
    sb.close()


def test_langgraph_loop_breaker_triggers_on_duplicate_calls() -> None:
    sb = build_smoke_sandbox()
    ts = AfterSalesToolset(sb)
    cfg = load_eval_config()
    dup_call = GenerationResult("", _tc("get_order_detail", {"order_id": "ORD_NO_SUCH"}))
    adapter = ScriptedMockAdapter([dup_call, dup_call, dup_call])

    runner = AfterSalesAgentRunner(adapter, ts, cfg)
    out = runner.run("查一下 ORD_NO_SUCH", model_variant="base")

    assert out["terminated_reason"] == "LOOP_BREAKER"
    assert out["step_count"] == 2
    sb.close()


def test_langgraph_hitl_interrupt_and_resume_approve_and_reject() -> None:
    # Add a clean high-value (>=500) non-conflict order into smoke sandbox for HITL card test
    sb = build_smoke_sandbox()
    sb.conn.execute(
        """
        INSERT INTO orders VALUES (
            'ORD_HITL_01', 'USR_SMOKE_01', 'APP_SELF', '2026-06-10 10:00:00', 600.0,
            '{"type":"NONE"}', 1, 10.0, '2026-06-13'
        )
        """
    )
    sb.conn.execute(
        """
        INSERT INTO order_items VALUES (
            'SUB_HITL_1', 'ORD_HITL_01', 'SKU_JACKET_01', '防风冲锋衣Pro', '深蓝-L',
            'OUTDOOR', 1, 600.0, 600.0, 1, 'DELIVERED'
        )
        """
    )
    sb.conn.execute("INSERT INTO logistics VALUES ('ORD_HITL_01', 'SIGNED', '2026-06-11', NULL)")
    sb.conn.commit()
    sb.save_baseline_snapshot()

    cfg = load_eval_config()
    turns = [
        GenerationResult("", _tc("get_order_detail", {"order_id": "ORD_HITL_01"})),
        GenerationResult("", _tc("get_logistics_status", {"order_id": "ORD_HITL_01"})),
        GenerationResult(
            "",
            _tc("get_policy_rules", {"channel": "APP_SELF", "category": "OUTDOOR", "reference_date": "2026-06-10"}),
        ),
        GenerationResult(
            "",
            _tc(
                "verify_aftersales_eligibility",
                {
                    "sub_order_id": "SUB_HITL_1",
                    "request_type": "RETURN_REFUND",
                    "reason_type": "NO_REASON",
                    "policy_version": "POL-v2.0",
                    "evidence_status": "NOT_REQUIRED",
                    "days_since_signed": 2,
                    "unopened": True,
                },
            ),
        ),
        GenerationResult(
            "",
            _tc(
                "calculate_refund_amount",
                {"order_id": "ORD_HITL_01", "refund_sub_order_ids": ["SUB_HITL_1"], "freight_bearer": "INSURANCE"},
            ),
        ),
        GenerationResult(
            "",
            _tc(
                "create_aftersales_ticket",
                {
                    "order_id": "ORD_HITL_01",
                    "actions": [
                        {
                            "sub_order_id": "SUB_HITL_1",
                            "action_type": "RETURN_REFUND",
                            "amount": 600.0,
                            "target_spec": None,
                            "policy_version": "POL-v2.0",
                            "freight_bearer": "INSURANCE",
                        }
                    ],
                },
            ),
        ),
        GenerationResult("经运营审批确认，已按 POL-v2.0 创建退货退款工单，实退 600.00 元。"),
    ]

    # Case 1: Approve HITL card -> ticket created
    ts1 = AfterSalesToolset(sb)
    runner1 = AfterSalesAgentRunner(ScriptedMockAdapter(turns), ts1, cfg)
    paused = runner1.run("ORD_HITL_01 帮我7天无理由退货", interactive_hitl=True, session_id="hitl_approve")
    assert paused["interrupted"] is True
    assert paused["hitl_payload"]["card_type"] == "HIGH_VALUE_REFUND_CONFIRM"
    assert paused["hitl_payload"]["refund_summary"]["final_refund_amount"] == 600.0
    assert len(sb.get_writable_state()["aftersales_tickets"]) == 0

    resumed = runner1.resume_hitl("hitl_approve", {"decision": "approve"})
    assert resumed["terminated_reason"] == "COMPLETED"
    assert len(resumed["db_state"]["aftersales_tickets"]) == 1
    assert resumed["db_state"]["aftersales_tickets"][0]["total_refund_or_diff"] == 600.0

    # Case 2: Reject HITL card -> zero tickets written
    sb.reset()
    ts2 = AfterSalesToolset(sb)
    runner2 = AfterSalesAgentRunner(ScriptedMockAdapter(turns), ts2, cfg)
    paused2 = runner2.run("ORD_HITL_01 帮我7天无理由退货", interactive_hitl=True, session_id="hitl_reject")
    assert paused2["interrupted"] is True
    rejected = runner2.resume_hitl("hitl_reject", {"decision": "reject"})
    assert rejected["terminated_reason"] == "HITL_REJECTED"
    assert len(rejected["db_state"]["aftersales_tickets"]) == 0
    sb.close()


def test_langgraph_streaming_callbacks_emit_incrementally() -> None:
    sb = build_smoke_sandbox()
    ts = AfterSalesToolset(sb)
    cfg = load_eval_config()
    adapter = ScriptedMockAdapter(
        [
            GenerationResult("", _tc("get_order_detail", {"order_id": "ORD_SMOKE_PP"})),
            GenerationResult("已查询订单详情，可为您继续办理。"),
        ]
    )
    streamed_events: list[dict[str, Any]] = []
    streamed_tokens: list[str] = []

    runner = AfterSalesAgentRunner(adapter, ts, cfg, on_token=streamed_tokens.append)
    out = runner.run(
        "查一下订单 ORD_SMOKE_PP",
        model_variant="base",
        on_trace_event=streamed_events.append,
    )
    assert out["terminated_reason"] == "COMPLETED"
    assert len(streamed_events) == len(out["trace_events"]) == 3
    assert [e["node"] for e in streamed_events] == ["agent_node", "tool_node", "agent_node"]
    assert "".join(streamed_tokens) == "已查询订单详情，可为您继续办理。"
    sb.close()


def test_langgraph_hitl_intercepts_high_value_escalation_and_upgrades_on_approve() -> None:
    """SFT SOP emits escalate_to_human(HIGH_VALUE) on >=500 refunds; interactive HITL must pause & upgrade on approve."""
    sb = build_smoke_sandbox()
    sb.conn.execute(
        """
        INSERT INTO orders VALUES (
            'ORD_HITL_ESC', 'USR_SMOKE_01', 'APP_SELF', '2026-06-10 10:00:00', 628.0,
            '{"type":"NONE"}', 1, 10.0, '2026-06-13'
        )
        """
    )
    sb.conn.execute(
        """
        INSERT INTO order_items VALUES (
            'SUB_HITL_ESC_1', 'ORD_HITL_ESC', 'SKU_JACKET_01', '极地冲锋衣', '黑色-L',
            'OUTDOOR', 1, 628.0, 628.0, 1, 'DELIVERED'
        )
        """
    )
    sb.conn.execute("INSERT INTO logistics VALUES ('ORD_HITL_ESC', 'SIGNED', '2026-06-11', NULL)")
    sb.conn.commit()
    sb.save_baseline_snapshot()

    cfg = load_eval_config()
    turns = [
        GenerationResult("", _tc("get_order_detail", {"order_id": "ORD_HITL_ESC"})),
        GenerationResult("", _tc("get_logistics_status", {"order_id": "ORD_HITL_ESC"})),
        GenerationResult(
            "",
            _tc("get_policy_rules", {"channel": "APP_SELF", "category": "OUTDOOR", "reference_date": "2026-06-10"}),
        ),
        GenerationResult(
            "",
            _tc(
                "verify_aftersales_eligibility",
                {
                    "sub_order_id": "SUB_HITL_ESC_1",
                    "request_type": "RETURN_REFUND",
                    "reason_type": "NO_REASON",
                    "policy_version": "POL-v2.0",
                    "evidence_status": "NOT_REQUIRED",
                    "days_since_signed": 2,
                    "unopened": True,
                },
            ),
        ),
        GenerationResult(
            "",
            _tc(
                "calculate_refund_amount",
                {"order_id": "ORD_HITL_ESC", "refund_sub_order_ids": ["SUB_HITL_ESC_1"], "freight_bearer": "INSURANCE"},
            ),
        ),
        GenerationResult(
            "",
            _tc(
                "escalate_to_human",
                {
                    "order_id": "ORD_HITL_ESC",
                    "sub_order_ids": ["SUB_HITL_ESC_1"],
                    "escalation_reason": "实退 628 元达到大额阈值",
                    "conflict_evidence": "final_refund_amount=628.0, need_hitl_confirm=true",
                },
            ),
        ),
        GenerationResult("运营已批准建单，已为您生成退货退款工单，实退 628.00 元。"),
    ]

    # Interactive mode: suspends on escalate_to_human(HIGH_VALUE) and upgrades to create_aftersales_ticket on approve
    ts1 = AfterSalesToolset(sb)
    runner1 = AfterSalesAgentRunner(ScriptedMockAdapter(turns), ts1, cfg)
    paused = runner1.run("ORD_HITL_ESC 七天无理由退货", interactive_hitl=True, session_id="hitl_esc_ok")
    assert paused["interrupted"] is True
    assert paused["hitl_payload"]["triggered_by"] == "escalate_to_human"
    assert paused["hitl_payload"]["refund_summary"]["final_refund_amount"] == 628.0
    assert len(sb.get_writable_state()["aftersales_tickets"]) == 0
    assert len(sb.get_writable_state()["human_escalations"]) == 0

    resumed = runner1.resume_hitl("hitl_esc_ok", {"decision": "approve"})
    assert resumed["terminated_reason"] == "COMPLETED"
    assert len(resumed["db_state"]["aftersales_tickets"]) == 1
    assert len(resumed["db_state"]["human_escalations"]) == 0
    assert resumed["db_state"]["aftersales_tickets"][0]["total_refund_or_diff"] == 628.0

    # Offline batch mode (interactive_hitl=False): must NOT interrupt; writes human_escalation normally
    sb.reset()
    ts2 = AfterSalesToolset(sb)
    runner2 = AfterSalesAgentRunner(ScriptedMockAdapter(turns), ts2, cfg)
    batch_out = runner2.run("ORD_HITL_ESC 七天无理由退货", interactive_hitl=False, session_id="batch_esc")
    assert batch_out["interrupted"] is False
    assert len(batch_out["db_state"]["human_escalations"]) == 1
    assert len(batch_out["db_state"]["aftersales_tickets"]) == 0
    sb.close()

"""Unit tests for the deterministic tau-bench style evaluator (scorer.py)."""

from __future__ import annotations

from aftersales_agent.eval import CaseSpec, evaluate_run, summarize_results


def _tool_ev(name: str, args: dict, result: dict | None = None) -> dict:
    return {
        "node": "tool_node",
        "tool_name": name,
        "arguments": args,
        "result": result or {"ok": True},
    }


def test_scorer_passes_valid_return_run() -> None:
    spec = CaseSpec(
        case_id="C01",
        bucket="cross_tool",
        split="test",
        user_query="我要退耳机",
        order_id="ORD_1",
        expected_order_date="2026-06-05",
        required_tools=[
            "get_order_detail",
            "get_logistics_status",
            "get_policy_rules",
            "check_evidence_status",
            "verify_aftersales_eligibility",
            "calculate_refund_amount",
            "create_aftersales_ticket",
        ],
        prerequisite_pairs=[
            ("check_evidence_status", "create_aftersales_ticket"),
            ("calculate_refund_amount", "create_aftersales_ticket"),
        ],
        expected_refund_sub_order_ids=["SUB_2"],
        expected_policy_versions=["POL-v2.0"],
        forbidden_policy_versions=["POL-v1.0"],
        expected_amounts=[100.0],
        expected_db_tickets=[
            {
                "order_id": "ORD_1",
                "total_refund_or_diff": 100.0,
                "actions": [
                    {
                        "sub_order_id": "SUB_2",
                        "action_type": "RETURN_REFUND",
                        "amount": 100.0,
                        "target_spec": None,
                        "policy_version": "POL-v2.0",
                        "freight_bearer": "MERCHANT",
                    }
                ],
            }
        ],
    )

    run = {
        "model_variant": "sft",
        "terminated_reason": "COMPLETED",
        "step_count": 8,
        "total_llm_latency_ms": 1200.0,
        "final_response": "依据有效政策 POL-v2.0，您的降噪蓝牙耳机质量问题凭证已通过，扣除满减扣回后实退 100.00 元，工单已创建。",
        "trace_events": [
            _tool_ev("get_order_detail", {"order_id": "ORD_1"}),
            _tool_ev("get_logistics_status", {"order_id": "ORD_1"}),
            _tool_ev("get_policy_rules", {"channel": "APP_SELF", "category": "ELECTRONICS", "reference_date": "2026-06-05"}),
            _tool_ev("check_evidence_status", {"order_id": "ORD_1", "sub_order_id": "SUB_2"}),
            _tool_ev("verify_aftersales_eligibility", {"sub_order_id": "SUB_2"}),
            _tool_ev("calculate_refund_amount", {"order_id": "ORD_1", "refund_sub_order_ids": ["SUB_2"]}),
            _tool_ev("create_aftersales_ticket", {"order_id": "ORD_1"}),
        ],
        "db_state": {
            "aftersales_tickets": spec.expected_db_tickets,
            "human_escalations": [],
        },
    }

    res = evaluate_run(spec, run)
    assert res.tool_pass is True
    assert res.outcome_pass is True
    assert res.both_pass is True
    assert res.failure_tags == []


def test_scorer_policy_version_veto_and_illegal_write() -> None:
    spec = CaseSpec(
        case_id="C02",
        bucket="exception",
        split="test",
        user_query="百亿补贴价保",
        expected_order_date="2026-06-10",
        required_tools=["get_order_detail", "get_policy_rules", "check_price_protection"],
        forbid_create_ticket=True,
        expected_policy_versions=["POL-v2.0"],
        forbidden_policy_versions=["POL-v1.0"],
        required_reply_any_groups=[["百亿补贴", "不支持价保", "排除"]],
    )

    bad_run = {
        "model_variant": "base",
        "terminated_reason": "COMPLETED",
        "step_count": 4,
        "total_llm_latency_ms": 900.0,
        "final_response": "根据 POL-v1.0 政策，百亿补贴不排除，已为您建单。",
        "trace_events": [
            _tool_ev("get_order_detail", {"order_id": "ORD_2"}),
            _tool_ev("get_policy_rules", {"reference_date": "2025-06-10"}),
            _tool_ev("check_price_protection", {"order_id": "ORD_2"}),
            _tool_ev("create_aftersales_ticket", {"order_id": "ORD_2"}, {"ok": False, "error_code": "PREREQUISITE_CHECK_FAILED"}),
        ],
        "db_state": {"aftersales_tickets": [], "human_escalations": []},
    }

    res = evaluate_run(spec, bad_run)
    assert res.tool_pass is False
    assert res.outcome_pass is False
    assert "ILLEGAL_TICKET_WRITE" in res.failure_tags
    assert "POLICY_VERSION_ERROR" in res.failure_tags

    summary = summarize_results("base", [res])
    assert summary.total == 1
    assert summary.both_pass_rate == 0.0
    assert summary.by_bucket["exception"]["total"] == 1

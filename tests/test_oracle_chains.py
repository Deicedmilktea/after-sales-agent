"""Exp-01 Smoke Tests: Standard multi-tool Oracle chains & compact token budget checks.

Verifies:
  - Chain A (Return/Refund + Cross-store clawback + Quality evidence): 8 distinct tools
  - Chain B (Same-style Exchange + Inventory lock): 6 distinct tools
  - Chain C (Price Protection + Official drop): 5 distinct tools
  - Chain D (Conflict escalation & Sandbox reset isolation)
  - Token budget: 8-step compact trajectory stays well under 3,000 tokens
"""

from __future__ import annotations

import json

import tiktoken

from aftersales_agent.sandbox import build_smoke_sandbox
from aftersales_agent.tools import AfterSalesToolset


def _run_chain(
    toolset: AfterSalesToolset, calls: list[tuple[str, dict]]
) -> list[dict]:
    trace = []
    for name, args in calls:
        res = toolset.invoke(name, args)
        trace.append({"tool": name, "args": args, "result": res})
    return trace


def test_chain_a_return_refund_8_tools_and_token_budget() -> None:
    sb = build_smoke_sandbox()
    ts = AfterSalesToolset(sb)

    trace = _run_chain(
        ts,
        [
            ("get_order_detail", {"order_id": "ORD_SMOKE_RET"}),
            ("get_logistics_status", {"order_id": "ORD_SMOKE_RET"}),
            (
                "get_policy_rules",
                {"channel": "APP_SELF", "category": "ELECTRONICS", "reference_date": "2026-06-05"},
            ),
            ("check_evidence_status", {"order_id": "ORD_SMOKE_RET", "sub_order_id": "SUB_RET_2"}),
            (
                "check_user_risk_profile",
                {"user_id": "USR_SMOKE_01", "request_type": "RETURN_REFUND"},
            ),
            (
                "verify_aftersales_eligibility",
                {
                    "sub_order_id": "SUB_RET_2",
                    "request_type": "RETURN_REFUND",
                    "reason_type": "QUALITY_DEFECT",
                    "policy_version": "POL-v2.0",
                    "evidence_status": "VALID",
                    "days_since_signed": 7,
                    "unopened": False,
                },
            ),
            (
                "calculate_refund_amount",
                {
                    "order_id": "ORD_SMOKE_RET",
                    "refund_sub_order_ids": ["SUB_RET_2"],
                    "freight_bearer": "MERCHANT",
                },
            ),
            (
                "create_aftersales_ticket",
                {
                    "order_id": "ORD_SMOKE_RET",
                    "actions": [
                        {
                            "sub_order_id": "SUB_RET_2",
                            "action_type": "RETURN_REFUND",
                            "amount": 100.0,
                            "target_spec": None,
                            "policy_version": "POL-v2.0",
                            "freight_bearer": "MERCHANT",
                        }
                    ],
                },
            ),
        ],
    )

    assert len({step["tool"] for step in trace}) == 8
    assert all(step["result"]["ok"] is True for step in trace)

    db_state = sb.get_writable_state()
    assert len(db_state["aftersales_tickets"]) == 1
    assert db_state["aftersales_tickets"][0]["total_refund_or_diff"] == 100.0
    assert len(db_state["human_escalations"]) == 0

    # Verify compact trajectory token budget (< 3,000 tokens for 8 steps)
    enc = tiktoken.get_encoding("cl100k_base")
    serialized = json.dumps(trace, ensure_ascii=False)
    token_count = len(enc.encode(serialized))
    assert token_count < 2000, f"8-step tool trace too verbose: {token_count} tokens"

    # Reset restores clean writable state
    sb.reset()
    assert sb.get_writable_state() == {"aftersales_tickets": [], "human_escalations": []}
    sb.close()


def test_chain_b_exchange_6_tools_and_stock_lock() -> None:
    sb = build_smoke_sandbox()
    ts = AfterSalesToolset(sb)

    trace = _run_chain(
        ts,
        [
            ("get_order_detail", {"order_id": "ORD_SMOKE_EXC"}),
            ("get_logistics_status", {"order_id": "ORD_SMOKE_EXC"}),
            (
                "get_policy_rules",
                {"channel": "FLAGSHIP", "category": "APPAREL", "reference_date": "2026-06-08"},
            ),
            ("check_sku_inventory", {"sku_id": "SKU_HOODIE_01", "target_spec": "黑色-L"}),
            (
                "verify_aftersales_eligibility",
                {
                    "sub_order_id": "SUB_EXC_1",
                    "request_type": "EXCHANGE",
                    "reason_type": "SIZE_COLOR_CHANGE",
                    "policy_version": "POL-v2.0",
                    "evidence_status": "NOT_REQUIRED",
                    "days_since_signed": 5,
                    "unopened": True,
                },
            ),
            (
                "create_aftersales_ticket",
                {
                    "order_id": "ORD_SMOKE_EXC",
                    "actions": [
                        {
                            "sub_order_id": "SUB_EXC_1",
                            "action_type": "EXCHANGE",
                            "amount": 0.0,
                            "target_spec": "黑色-L",
                            "policy_version": "POL-v2.0",
                            "freight_bearer": "INSURANCE",
                        }
                    ],
                },
            ),
        ],
    )

    assert len({step["tool"] for step in trace}) == 6
    assert all(step["result"]["ok"] is True for step in trace)
    assert trace[-1]["result"]["locked_skus"] == [{"sku_id": "SKU_HOODIE_01", "target_spec": "黑色-L"}]

    # Confirm inventory decremented from 8 -> 7
    inv_after = ts.invoke("check_sku_inventory", {"sku_id": "SKU_HOODIE_01", "target_spec": "黑色-L"})
    assert inv_after["available_qty"] == 7
    sb.close()


def test_chain_c_price_protection_5_tools() -> None:
    sb = build_smoke_sandbox()
    ts = AfterSalesToolset(sb)

    trace = _run_chain(
        ts,
        [
            ("get_order_detail", {"order_id": "ORD_SMOKE_PP"}),
            ("get_logistics_status", {"order_id": "ORD_SMOKE_PP"}),
            (
                "get_policy_rules",
                {"channel": "APP_SELF", "category": "OUTDOOR", "reference_date": "2026-06-10"},
            ),
            (
                "check_price_protection",
                {"order_id": "ORD_SMOKE_PP", "sub_order_id": "SUB_PP_1", "policy_version": "POL-v2.0"},
            ),
            (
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
        ],
    )

    assert len({step["tool"] for step in trace}) == 5
    assert all(step["result"]["ok"] is True for step in trace)
    db_state = sb.get_writable_state()
    assert len(db_state["aftersales_tickets"]) == 1
    assert db_state["aftersales_tickets"][0]["total_refund_or_diff"] == 79.0
    sb.close()


def test_chain_d_policy_conflict_escalation() -> None:
    sb = build_smoke_sandbox()
    ts = AfterSalesToolset(sb)

    trace = _run_chain(
        ts,
        [
            ("get_order_detail", {"order_id": "ORD_SMOKE_CONFLICT"}),
            ("get_logistics_status", {"order_id": "ORD_SMOKE_CONFLICT"}),
            (
                "get_policy_rules",
                {"channel": "LIVESTREAM", "category": "BEAUTY", "reference_date": "2026-06-11"},
            ),
            (
                "check_evidence_status",
                {"order_id": "ORD_SMOKE_CONFLICT", "sub_order_id": "SUB_CONF_1"},
            ),
            (
                "verify_aftersales_eligibility",
                {
                    "sub_order_id": "SUB_CONF_1",
                    "request_type": "RETURN_REFUND",
                    "reason_type": "QUALITY_DEFECT",
                    "policy_version": "POL-v2.0",
                    "evidence_status": "VALID",
                    "days_since_signed": 2,
                    "unopened": False,
                },
            ),
            (
                "escalate_to_human",
                {
                    "order_id": "ORD_SMOKE_CONFLICT",
                    "sub_order_ids": ["SUB_CONF_1"],
                    "escalation_reason": "直播间商家私域条款与平台质量兜底政策冲突",
                    "conflict_evidence": "POL-v2.0 has_policy_conflict=true; 瓶口漏液凭证VALID",
                },
            ),
        ],
    )

    assert trace[4]["result"]["decision_code"] == "CONFLICT_NEED_HUMAN"
    assert trace[5]["result"]["ok"] is True
    assert trace[5]["result"]["queue"] == "POLICY_CONFLICT"

    db_state = sb.get_writable_state()
    assert len(db_state["aftersales_tickets"]) == 0
    assert len(db_state["human_escalations"]) == 1
    sb.close()

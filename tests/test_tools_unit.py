"""Exp-01 Unit Tests: All 11 business tools (>=1 normal + >=1 error/empty case each)."""

from __future__ import annotations

import pytest

from aftersales_agent.sandbox import build_smoke_sandbox
from aftersales_agent.tools import TOOL_DEFINITIONS, TOOL_NAMES, AfterSalesToolset


@pytest.fixture()
def toolset() -> AfterSalesToolset:
    sb = build_smoke_sandbox()
    ts = AfterSalesToolset(sb, enforce_session_prereqs=True)
    yield ts
    sb.close()


def test_tool_registry_has_11_tools_and_valid_schemas() -> None:
    assert len(TOOL_NAMES) == 11
    assert len(TOOL_DEFINITIONS) == 11
    defined_names = [t["function"]["name"] for t in TOOL_DEFINITIONS]
    assert defined_names == list(TOOL_NAMES)


# 1. get_order_detail
def test_01_get_order_detail_normal_and_errors(toolset: AfterSalesToolset) -> None:
    ok_res = toolset.invoke("get_order_detail", {"order_id": "ORD_SMOKE_RET"})
    assert ok_res["ok"] is True
    assert ok_res["order_id"] == "ORD_SMOKE_RET"
    assert len(ok_res["items"]) == 2
    assert ok_res["promo_rule"]["type"] == "CROSS_STORE_THRESHOLD"

    # By user_id
    by_user = toolset.invoke("get_order_detail", {"user_id": "USR_SMOKE_01"})
    assert by_user["ok"] is True
    assert len(by_user["orders"]) >= 2

    # Missing key
    err_missing = toolset.invoke("get_order_detail", {})
    assert err_missing["ok"] is False
    assert err_missing["error_code"] == "MISSING_QUERY_KEY"

    # Not found
    err_not_found = toolset.invoke("get_order_detail", {"order_id": "ORD_NO_SUCH"})
    assert err_not_found["ok"] is False
    assert err_not_found["error_code"] == "ORDER_NOT_FOUND"


# 2. get_logistics_status
def test_02_get_logistics_status_normal_and_error(toolset: AfterSalesToolset) -> None:
    ok_res = toolset.invoke("get_logistics_status", {"order_id": "ORD_SMOKE_RET"})
    assert ok_res["ok"] is True
    assert ok_res["shipping_status"] == "SIGNED"
    assert ok_res["days_since_signed"] == 7
    assert ok_res["has_return_insurance"] is True

    err_res = toolset.invoke("get_logistics_status", {"order_id": "ORD_UNKNOWN"})
    assert err_res["ok"] is False
    assert err_res["error_code"] == "LOGISTICS_NOT_FOUND"


# 3. get_policy_rules
def test_03_get_policy_rules_versioned_and_errors(toolset: AfterSalesToolset) -> None:
    v1 = toolset.invoke(
        "get_policy_rules",
        {"channel": "APP_SELF", "category": "OUTDOOR", "reference_date": "2025-11-11"},
    )
    assert v1["ok"] is True
    assert v1["policy_version"] == "POL-v1.0"
    assert v1["price_protect_days"] == 30

    v2 = toolset.invoke(
        "get_policy_rules",
        {"channel": "APP_SELF", "category": "OUTDOOR", "reference_date": "2026-06-10"},
    )
    assert v2["ok"] is True
    assert v2["policy_version"] == "POL-v2.0"
    assert v2["price_protect_days"] == 15

    v3 = toolset.invoke(
        "get_policy_rules",
        {"channel": "APP_SELF", "category": "OUTDOOR", "reference_date": "2026-09-10"},
    )
    assert v3["ok"] is True
    assert v3["policy_version"] == "POL-v3.0"
    assert v3["return_days"] == 10

    err_date = toolset.invoke(
        "get_policy_rules",
        {"channel": "APP_SELF", "category": "OUTDOOR", "reference_date": "06/10/2026"},
    )
    assert err_date["ok"] is False
    assert err_date["error_code"] == "INVALID_DATE_FORMAT"

    err_not_found = toolset.invoke(
        "get_policy_rules",
        {"channel": "APP_SELF", "category": "UNKNOWN_CAT", "reference_date": "2026-06-10"},
    )
    assert err_not_found["ok"] is False
    assert err_not_found["error_code"] == "POLICY_NOT_FOUND"


# 4. check_evidence_status
def test_04_check_evidence_status_normal_and_missing(toolset: AfterSalesToolset) -> None:
    ok_res = toolset.invoke(
        "check_evidence_status",
        {"order_id": "ORD_SMOKE_RET", "sub_order_id": "SUB_RET_2"},
    )
    assert ok_res["ok"] is True
    assert ok_res["evidence_status"] == "VALID"
    assert ok_res["defect_confirmed"] is True

    err_res = toolset.invoke(
        "check_evidence_status",
        {"order_id": "ORD_SMOKE_EXC", "sub_order_id": "SUB_EXC_1"},
    )
    assert err_res["ok"] is False
    assert err_res["error_code"] == "EVIDENCE_RECORD_MISSING"
    assert err_res["evidence_status"] == "MISSING"


# 5. check_user_risk_profile
def test_05_check_user_risk_profile_normal_and_error(toolset: AfterSalesToolset) -> None:
    low_res = toolset.invoke(
        "check_user_risk_profile",
        {"user_id": "USR_SMOKE_01", "request_type": "RETURN_REFUND"},
    )
    assert low_res["ok"] is True
    assert low_res["risk_level"] == "LOW"
    assert low_res["only_refund_blocked"] is False

    high_res = toolset.invoke(
        "check_user_risk_profile",
        {"user_id": "USR_SMOKE_HIGH", "request_type": "ONLY_REFUND"},
    )
    assert high_res["ok"] is True
    assert high_res["risk_level"] == "HIGH"
    assert high_res["only_refund_blocked"] is True

    err_res = toolset.invoke(
        "check_user_risk_profile",
        {"user_id": "USR_GHOST", "request_type": "RETURN_REFUND"},
    )
    assert err_res["ok"] is False
    assert err_res["error_code"] == "USER_NOT_FOUND"


# 6. verify_aftersales_eligibility
def test_06_verify_aftersales_eligibility_normal_and_errors(toolset: AfterSalesToolset) -> None:
    ok_res = toolset.invoke(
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
    )
    assert ok_res["ok"] is True
    assert ok_res["eligible"] is True
    assert ok_res["decision_code"] == "APPROVED"
    assert ok_res["freight_bearer"] == "MERCHANT"

    # Expired/wrong policy version trap
    err_pol = toolset.invoke(
        "verify_aftersales_eligibility",
        {
            "sub_order_id": "SUB_RET_2",
            "request_type": "RETURN_REFUND",
            "reason_type": "QUALITY_DEFECT",
            "policy_version": "POL-v1.0",
            "evidence_status": "VALID",
            "days_since_signed": 7,
            "unopened": False,
        },
    )
    assert err_pol["ok"] is False
    assert err_pol["error_code"] == "POLICY_VERSION_MISMATCH"

    # Missing evidence blocks quality return
    need_ev = toolset.invoke(
        "verify_aftersales_eligibility",
        {
            "sub_order_id": "SUB_RET_1",
            "request_type": "RETURN_REFUND",
            "reason_type": "QUALITY_DEFECT",
            "policy_version": "POL-v2.0",
            "evidence_status": "MISSING",
            "days_since_signed": 7,
            "unopened": True,
        },
    )
    assert need_ev["ok"] is True
    assert need_ev["eligible"] is False
    assert need_ev["decision_code"] == "NEED_EVIDENCE"

    # Invalid sub_order
    err_sub = toolset.invoke(
        "verify_aftersales_eligibility",
        {
            "sub_order_id": "SUB_NONE",
            "request_type": "RETURN_REFUND",
            "reason_type": "NO_REASON",
            "policy_version": "POL-v2.0",
            "evidence_status": "NOT_REQUIRED",
            "days_since_signed": 2,
            "unopened": True,
        },
    )
    assert err_sub["ok"] is False
    assert err_sub["error_code"] == "INVALID_SUB_ORDER"


# 7. calculate_refund_amount
def test_07_calculate_refund_amount_clawback_and_errors(toolset: AfterSalesToolset) -> None:
    # Partial refund breaching 300-50 threshold: 128.57 - 28.57 clawback = 100.00
    ok_res = toolset.invoke(
        "calculate_refund_amount",
        {
            "order_id": "ORD_SMOKE_RET",
            "refund_sub_order_ids": ["SUB_RET_2"],
            "freight_bearer": "MERCHANT",
        },
    )
    assert ok_res["ok"] is True
    assert ok_res["items_refund_total"] == 128.57
    assert ok_res["promo_clawback"] == 28.57
    assert ok_res["freight_deduction"] == 0.0
    assert ok_res["final_refund_amount"] == 100.0
    assert ok_res["need_hitl_confirm"] is False

    # Empty list error
    err_empty = toolset.invoke(
        "calculate_refund_amount",
        {"order_id": "ORD_SMOKE_RET", "refund_sub_order_ids": [], "freight_bearer": "MERCHANT"},
    )
    assert err_empty["ok"] is False
    assert err_empty["error_code"] == "EMPTY_SUB_ORDERS"

    # Sub-order not in order
    err_sub = toolset.invoke(
        "calculate_refund_amount",
        {
            "order_id": "ORD_SMOKE_RET",
            "refund_sub_order_ids": ["SUB_EXC_1"],
            "freight_bearer": "MERCHANT",
        },
    )
    assert err_sub["ok"] is False
    assert err_sub["error_code"] == "SUB_ORDER_NOT_IN_ORDER"


# 8. check_sku_inventory
def test_08_check_sku_inventory_in_stock_oos_and_not_found(toolset: AfterSalesToolset) -> None:
    ok_res = toolset.invoke(
        "check_sku_inventory",
        {"sku_id": "SKU_HOODIE_01", "target_spec": "黑色-L"},
    )
    assert ok_res["ok"] is True
    assert ok_res["in_stock"] is True
    assert ok_res["available_qty"] == 8

    oos_res = toolset.invoke(
        "check_sku_inventory",
        {"sku_id": "SKU_HOODIE_01", "target_spec": "黑色-XL"},
    )
    assert oos_res["ok"] is False
    assert oos_res["error_code"] == "OUT_OF_STOCK"
    assert oos_res["in_stock"] is False
    assert len(oos_res["alternative_specs"]) >= 2

    err_sku = toolset.invoke(
        "check_sku_inventory",
        {"sku_id": "SKU_NO_SUCH", "target_spec": "M"},
    )
    assert err_sku["ok"] is False
    assert err_sku["error_code"] == "SKU_NOT_FOUND"


# 9. check_price_protection
def test_09_check_price_protection_eligible_and_excluded_promo(toolset: AfterSalesToolset) -> None:
    ok_res = toolset.invoke(
        "check_price_protection",
        {"order_id": "ORD_SMOKE_PP", "sub_order_id": "SUB_PP_1", "policy_version": "POL-v2.0"},
    )
    assert ok_res["ok"] is True
    assert ok_res["eligible"] is True
    assert ok_res["diff_amount"] == 79.0

    # Billion Subsidy excluded under POL-v2.0
    excl_res = toolset.invoke(
        "check_price_protection",
        {"order_id": "ORD_SMOKE_PP", "sub_order_id": "SUB_PP_2", "policy_version": "POL-v2.0"},
    )
    assert excl_res["ok"] is False
    assert excl_res["error_code"] == "EXCLUDED_PROMOTION"
    assert excl_res["eligible"] is False


# 10. create_aftersales_ticket
def test_10_create_aftersales_ticket_guards_and_duplicate(toolset: AfterSalesToolset) -> None:
    # Skipping prerequisites must be rejected
    blocked = toolset.invoke(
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
    )
    assert blocked["ok"] is False
    assert blocked["error_code"] == "PREREQUISITE_CHECK_FAILED"

    # Policy conflict order must be blocked with RISK_OR_EVIDENCE_BLOCKED
    conflict_blocked = toolset.invoke(
        "create_aftersales_ticket",
        {
            "order_id": "ORD_SMOKE_CONFLICT",
            "actions": [
                {
                    "sub_order_id": "SUB_CONF_1",
                    "action_type": "RETURN_REFUND",
                    "amount": 620.0,
                    "target_spec": None,
                    "policy_version": "POL-v2.0",
                    "freight_bearer": "MERCHANT",
                }
            ],
        },
    )
    assert conflict_blocked["ok"] is False
    assert conflict_blocked["error_code"] == "RISK_OR_EVIDENCE_BLOCKED"

    # After valid price protection check, creation succeeds, and second call returns DUPLICATE_TICKET
    toolset.invoke(
        "check_price_protection",
        {"order_id": "ORD_SMOKE_PP", "sub_order_id": "SUB_PP_1", "policy_version": "POL-v2.0"},
    )
    created = toolset.invoke(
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
    )
    assert created["ok"] is True
    assert created["status"] == "CREATED"
    assert created["total_refund_or_diff"] == 79.0

    dup = toolset.invoke(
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
    )
    assert dup["ok"] is False
    assert dup["error_code"] == "DUPLICATE_TICKET"


# 11. escalate_to_human
def test_11_escalate_to_human_normal_and_missing_evidence(toolset: AfterSalesToolset) -> None:
    err_res = toolset.invoke(
        "escalate_to_human",
        {
            "order_id": "ORD_SMOKE_CONFLICT",
            "sub_order_ids": ["SUB_CONF_1"],
            "escalation_reason": "",
            "conflict_evidence": "",
        },
    )
    assert err_res["ok"] is False
    assert err_res["error_code"] == "MISSING_ESCALATION_EVIDENCE"

    ok_conflict = toolset.invoke(
        "escalate_to_human",
        {
            "order_id": "ORD_SMOKE_CONFLICT",
            "sub_order_ids": ["SUB_CONF_1"],
            "escalation_reason": "商家私域规则与平台政策冲突",
            "conflict_evidence": "POL-v2.0 直播间美妆商家条款与平台质量兜底冲突",
        },
    )
    assert ok_conflict["ok"] is True
    assert ok_conflict["queue"] == "POLICY_CONFLICT"
    assert ok_conflict["status"] == "ESCALATED"

    ok_risk = toolset.invoke(
        "escalate_to_human",
        {
            "order_id": "ORD_SMOKE_RISK",
            "sub_order_ids": ["SUB_RISK_1"],
            "escalation_reason": "高危风控账号申请仅退款",
            "conflict_evidence": "risk_level=HIGH, only_refund_blocked=true",
        },
    )
    assert ok_risk["ok"] is True
    assert ok_risk["queue"] == "RISK_REVIEW"

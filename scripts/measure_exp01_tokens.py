"""Measure exact compact trajectory token counts for Exp-01 across Chains A/B/C."""

from __future__ import annotations

import json

import tiktoken

from aftersales_agent.agent import load_eval_config
from aftersales_agent.sandbox import build_smoke_sandbox
from aftersales_agent.tools import TOOL_DEFINITIONS, AfterSalesToolset


def _run_and_measure(name: str, calls: list[tuple[str, dict]], user_query: str, final_reply: str) -> dict:
    sb = build_smoke_sandbox()
    ts = AfterSalesToolset(sb)
    cfg = load_eval_config()

    messages: list[dict] = [
        {"role": "system", "content": cfg.system_prompt},
        {"role": "user", "content": user_query},
    ]
    tool_only = []
    for tool_name, args in calls:
        res = ts.invoke(tool_name, args)
        assert res["ok"] is True, f"{name} failed at {tool_name}: {res}"
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": tool_name, "arguments": args}}],
            }
        )
        messages.append({"role": "tool", "name": tool_name, "content": json.dumps(res, ensure_ascii=False)})
        tool_only.append({"tool": tool_name, "args": args, "result": res})
    messages.append({"role": "assistant", "content": final_reply})
    sb.close()

    enc = tiktoken.get_encoding("cl100k_base")
    tool_trace_tokens = len(enc.encode(json.dumps(tool_only, ensure_ascii=False)))
    full_conv_tokens = len(enc.encode(json.dumps(messages, ensure_ascii=False)))
    schema_tokens = len(enc.encode(json.dumps(TOOL_DEFINITIONS, ensure_ascii=False)))
    return {
        "chain": name,
        "distinct_tools": len({c[0] for c in calls}),
        "tool_trace_tokens_cl100k": tool_trace_tokens,
        "full_conversation_tokens_cl100k": full_conv_tokens,
        "tool_schemas_tokens_cl100k": schema_tokens,
        "total_context_tokens_cl100k": full_conv_tokens + schema_tokens,
    }


def main() -> None:
    results = [
        _run_and_measure(
            "Chain A (8-step Return/Refund + Cross-store Clawback)",
            [
                ("get_order_detail", {"order_id": "ORD_SMOKE_RET"}),
                ("get_logistics_status", {"order_id": "ORD_SMOKE_RET"}),
                ("get_policy_rules", {"channel": "APP_SELF", "category": "ELECTRONICS", "reference_date": "2026-06-05"}),
                ("check_evidence_status", {"order_id": "ORD_SMOKE_RET", "sub_order_id": "SUB_RET_2"}),
                ("check_user_risk_profile", {"user_id": "USR_SMOKE_01", "request_type": "RETURN_REFUND"}),
                ("verify_aftersales_eligibility", {"sub_order_id": "SUB_RET_2", "request_type": "RETURN_REFUND", "reason_type": "QUALITY_DEFECT", "policy_version": "POL-v2.0", "evidence_status": "VALID", "days_since_signed": 7, "unopened": False}),
                ("calculate_refund_amount", {"order_id": "ORD_SMOKE_RET", "refund_sub_order_ids": ["SUB_RET_2"], "freight_bearer": "MERCHANT"}),
                ("create_aftersales_ticket", {"order_id": "ORD_SMOKE_RET", "actions": [{"sub_order_id": "SUB_RET_2", "action_type": "RETURN_REFUND", "amount": 100.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "MERCHANT"}]}),
            ],
            "订单 ORD_SMOKE_RET 里的降噪蓝牙耳机左耳没声音，已传开箱视频，帮我按质量问题退货退款。",
            "依据有效政策 POL-v2.0，您的降噪蓝牙耳机质量凭证核验通过，商家承担运费。因该单享受跨店满300减50优惠，部分退货后剩余商品不满门槛需扣回 28.57 元，实退金额 100.00 元，工单已创建。",
        ),
        _run_and_measure(
            "Chain B (6-step Same-style Exchange + Stock Lock)",
            [
                ("get_order_detail", {"order_id": "ORD_SMOKE_EXC"}),
                ("get_logistics_status", {"order_id": "ORD_SMOKE_EXC"}),
                ("get_policy_rules", {"channel": "FLAGSHIP", "category": "APPAREL", "reference_date": "2026-06-08"}),
                ("check_sku_inventory", {"sku_id": "SKU_HOODIE_01", "target_spec": "黑色-L"}),
                ("verify_aftersales_eligibility", {"sub_order_id": "SUB_EXC_1", "request_type": "EXCHANGE", "reason_type": "SIZE_COLOR_CHANGE", "policy_version": "POL-v2.0", "evidence_status": "NOT_REQUIRED", "days_since_signed": 5, "unopened": True}),
                ("create_aftersales_ticket", {"order_id": "ORD_SMOKE_EXC", "actions": [{"sub_order_id": "SUB_EXC_1", "action_type": "EXCHANGE", "amount": 0.0, "target_spec": "黑色-L", "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}]}),
            ],
            "订单 ORD_SMOKE_EXC 里的纯棉连帽卫衣黑色-M偏小，帮我换成同款黑色-L。",
            "依据有效政策 POL-v2.0，纯棉连帽卫衣 黑色-L 当前有货，已为您锁定库存并创建换货工单，退回运费由运费险承担。",
        ),
        _run_and_measure(
            "Chain C (5-step Price Protection)",
            [
                ("get_order_detail", {"order_id": "ORD_SMOKE_PP"}),
                ("get_logistics_status", {"order_id": "ORD_SMOKE_PP"}),
                ("get_policy_rules", {"channel": "APP_SELF", "category": "OUTDOOR", "reference_date": "2026-06-10"}),
                ("check_price_protection", {"order_id": "ORD_SMOKE_PP", "sub_order_id": "SUB_PP_1", "policy_version": "POL-v2.0"}),
                ("create_aftersales_ticket", {"order_id": "ORD_SMOKE_PP", "actions": [{"sub_order_id": "SUB_PP_1", "action_type": "PRICE_PROTECTION", "amount": 79.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "NONE"}]}),
            ],
            "订单 ORD_SMOKE_PP 里的防风冲锋衣Pro降价了，帮我看看能不能申请大促价保。",
            "依据有效政策 POL-v2.0，防风冲锋衣Pro在15天价保期内且属于官方降价，已为您创建价保补差工单，应补差额 79.00 元。",
        ),
    ]
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

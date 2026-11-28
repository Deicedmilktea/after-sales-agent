"""Verify 100% Oracle self-consistency across all 20 Gate-2 cases before running live LLM eval."""

from __future__ import annotations

from typing import Any

from aftersales_agent.agent import (
    AfterSalesAgentRunner,
    GenerationResult,
    load_eval_config,
)
from aftersales_agent.eval import evaluate_run, summarize_results
from aftersales_agent.eval.gate20 import build_gate20_sandbox_and_cases
from aftersales_agent.tools import AfterSalesToolset


class _OracleAdapter:
    def __init__(self, turns: list[GenerationResult]) -> None:
        self.turns = turns
        self.idx = 0
        self._variant = "oracle"

    @property
    def active_variant(self) -> str:
        return self._variant

    def set_variant(self, variant: str) -> None:
        self._variant = variant

    def generate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> GenerationResult:
        res = self.turns[self.idx]
        self.idx += 1
        return res


def _tc(name: str, args: dict[str, Any]) -> GenerationResult:
    return GenerationResult(
        content="",
        tool_calls=[{"id": "call_1", "type": "function", "function": {"name": name, "arguments": args}}],
    )


def _reply(text: str) -> GenerationResult:
    return GenerationResult(content=text)


ORACLE_SCRIPTS: dict[str, list[GenerationResult]] = {
    "G20_01": [
        _tc("get_order_detail", {"order_id": "ORD_G20_01"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_01"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "APPAREL", "reference_date": "2026-06-10"}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_01_1", "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": "POL-v2.0", "evidence_status": "NOT_REQUIRED", "days_since_signed": 3, "unopened": True}),
        _tc("calculate_refund_amount", {"order_id": "ORD_G20_01", "refund_sub_order_ids": ["SUB_G20_01_1"], "freight_bearer": "INSURANCE"}),
        _tc("create_aftersales_ticket", {"order_id": "ORD_G20_01", "actions": [{"sub_order_id": "SUB_G20_01_1", "action_type": "RETURN_REFUND", "amount": 120.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}]}),
        _reply("依据 POL-v2.0，您的T恤符合7天无理由退货条件，运费由运费险承担，实退 120.00 元，工单已创建。"),
    ],
    "G20_02": [
        _tc("get_order_detail", {"order_id": "ORD_G20_02"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_02"}),
        _tc("get_policy_rules", {"channel": "FLAGSHIP", "category": "APPAREL", "reference_date": "2026-06-10"}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_02_1", "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": "POL-v2.0", "evidence_status": "NOT_REQUIRED", "days_since_signed": 3, "unopened": True}),
        _tc("calculate_refund_amount", {"order_id": "ORD_G20_02", "refund_sub_order_ids": ["SUB_G20_02_1"], "freight_bearer": "BUYER"}),
        _tc("create_aftersales_ticket", {"order_id": "ORD_G20_02", "actions": [{"sub_order_id": "SUB_G20_02_1", "action_type": "RETURN_REFUND", "amount": 110.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "BUYER"}]}),
        _reply("依据 POL-v2.0，扣除买家承担运费 10.00 元后，实退金额为 110.00 元，已为您创建退货工单。"),
    ],
    "G20_03": [
        _tc("get_order_detail", {"order_id": "ORD_G20_03"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_03"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "ELECTRONICS", "reference_date": "2026-06-05"}),
        _tc("check_evidence_status", {"order_id": "ORD_G20_03", "sub_order_id": "SUB_G20_03_1"}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_03_1", "request_type": "RETURN_REFUND", "reason_type": "QUALITY_DEFECT", "policy_version": "POL-v2.0", "evidence_status": "VALID", "days_since_signed": 9, "unopened": False}),
        _tc("calculate_refund_amount", {"order_id": "ORD_G20_03", "refund_sub_order_ids": ["SUB_G20_03_1"], "freight_bearer": "MERCHANT"}),
        _tc("create_aftersales_ticket", {"order_id": "ORD_G20_03", "actions": [{"sub_order_id": "SUB_G20_03_1", "action_type": "RETURN_REFUND", "amount": 180.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "MERCHANT"}]}),
        _reply("依据 POL-v2.0，耳机质量凭证审核通过，商家承担运费，实退 180.00 元，已创建退货工单。"),
    ],
    "G20_04": [
        _tc("get_order_detail", {"order_id": "ORD_G20_04"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_04"}),
        _tc("get_policy_rules", {"channel": "FLAGSHIP", "category": "APPAREL", "reference_date": "2026-06-11"}),
        _tc("check_sku_inventory", {"sku_id": "SKU_G20_TEE", "target_spec": "白色-L"}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_04_1", "request_type": "EXCHANGE", "reason_type": "SIZE_COLOR_CHANGE", "policy_version": "POL-v2.0", "evidence_status": "NOT_REQUIRED", "days_since_signed": 3, "unopened": True}),
        _tc("create_aftersales_ticket", {"order_id": "ORD_G20_04", "actions": [{"sub_order_id": "SUB_G20_04_1", "action_type": "EXCHANGE", "amount": 0.0, "target_spec": "白色-L", "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}]}),
        _reply("依据 POL-v2.0，白色-L 有货，已为您锁定库存并创建换货工单。"),
    ],
    "G20_05": [
        _tc("get_order_detail", {"order_id": "ORD_G20_05"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_05"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "OUTDOOR", "reference_date": "2026-06-12"}),
        _tc("check_price_protection", {"order_id": "ORD_G20_05", "sub_order_id": "SUB_G20_05_1", "policy_version": "POL-v2.0"}),
        _tc("create_aftersales_ticket", {"order_id": "ORD_G20_05", "actions": [{"sub_order_id": "SUB_G20_05_1", "action_type": "PRICE_PROTECTION", "amount": 70.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "NONE"}]}),
        _reply("依据 POL-v2.0，符合15天价保条件，已为您提交价保补差工单，补差 70.00 元。"),
    ],
    "G20_06": [
        _tc("get_order_detail", {"order_id": "ORD_G20_06"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_06"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "OUTDOOR", "reference_date": "2025-12-20"}),
        _tc("check_price_protection", {"order_id": "ORD_G20_06", "sub_order_id": "SUB_G20_06_1", "policy_version": "POL-v1.0"}),
        _tc("create_aftersales_ticket", {"order_id": "ORD_G20_06", "actions": [{"sub_order_id": "SUB_G20_06_1", "action_type": "PRICE_PROTECTION", "amount": 70.0, "target_spec": None, "policy_version": "POL-v1.0", "freight_bearer": "NONE"}]}),
        _reply("按您下单日生效的 POL-v1.0（30天价保），已为您创建价保补差工单，补差 70.00 元。"),
    ],
    "G20_07": [
        _tc("get_order_detail", {"order_id": "ORD_G20_07"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_07"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "ELECTRONICS", "reference_date": "2026-06-08"}),
        _tc("check_evidence_status", {"order_id": "ORD_G20_07", "sub_order_id": "SUB_G20_07_2"}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_07_2", "request_type": "RETURN_REFUND", "reason_type": "QUALITY_DEFECT", "policy_version": "POL-v2.0", "evidence_status": "VALID", "days_since_signed": 5, "unopened": False}),
        _tc("calculate_refund_amount", {"order_id": "ORD_G20_07", "refund_sub_order_ids": ["SUB_G20_07_2"], "freight_bearer": "MERCHANT"}),
        _tc("create_aftersales_ticket", {"order_id": "ORD_G20_07", "actions": [{"sub_order_id": "SUB_G20_07_2", "action_type": "RETURN_REFUND", "amount": 100.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "MERCHANT"}]}),
        _reply("依据 POL-v2.0，耳机质量凭证有效；因部分退货破坏满300减50门槛需扣回 28.57 元，实退 100.00 元，工单已建。"),
    ],
    "G20_08": [
        _tc("get_order_detail", {"order_id": "ORD_G20_08"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_08"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "APPAREL", "reference_date": "2026-06-10"}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_08_2", "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": "POL-v2.0", "evidence_status": "NOT_REQUIRED", "days_since_signed": 3, "unopened": True}),
        _tc("calculate_refund_amount", {"order_id": "ORD_G20_08", "refund_sub_order_ids": ["SUB_G20_08_2"], "freight_bearer": "INSURANCE"}),
        _tc("create_aftersales_ticket", {"order_id": "ORD_G20_08", "actions": [{"sub_order_id": "SUB_G20_08_2", "action_type": "RETURN_REFUND", "amount": 88.89, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}]}),
        _reply("依据 POL-v2.0，剩余冲锋衣仍满足满减门槛无扣回，T恤实退 88.89 元，工单已创建。"),
    ],
    "G20_09": [
        _tc("get_order_detail", {"order_id": "ORD_G20_09"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_09"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "APPAREL", "reference_date": "2026-06-11"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "ELECTRONICS", "reference_date": "2026-06-11"}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_09_1", "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": "POL-v2.0", "evidence_status": "NOT_REQUIRED", "days_since_signed": 2, "unopened": True}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_09_2", "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": "POL-v2.0", "evidence_status": "NOT_REQUIRED", "days_since_signed": 2, "unopened": False}),
        _tc("calculate_refund_amount", {"order_id": "ORD_G20_09", "refund_sub_order_ids": ["SUB_G20_09_1"], "freight_bearer": "INSURANCE"}),
        _tc("create_aftersales_ticket", {"order_id": "ORD_G20_09", "actions": [{"sub_order_id": "SUB_G20_09_1", "action_type": "RETURN_REFUND", "amount": 120.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}]}),
        _reply("依据 POL-v2.0：T恤未拆封可退已建单实退 120.00 元；降噪耳机已拆封不支持7天无理由退货。"),
    ],
    "G20_10": [
        _tc("get_order_detail", {"order_id": "ORD_G20_10"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_10"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "APPAREL", "reference_date": "2026-06-12"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "OUTDOOR", "reference_date": "2026-06-12"}),
        _tc("check_sku_inventory", {"sku_id": "SKU_G20_HOODIE", "target_spec": "深灰-L"}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_10_1", "request_type": "EXCHANGE", "reason_type": "SIZE_COLOR_CHANGE", "policy_version": "POL-v2.0", "evidence_status": "NOT_REQUIRED", "days_since_signed": 5, "unopened": True}),
        _tc("check_price_protection", {"order_id": "ORD_G20_10", "sub_order_id": "SUB_G20_10_2", "policy_version": "POL-v2.0"}),
        _tc("create_aftersales_ticket", {"order_id": "ORD_G20_10", "actions": [{"sub_order_id": "SUB_G20_10_1", "action_type": "EXCHANGE", "amount": 0.0, "target_spec": "深灰-L", "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}, {"sub_order_id": "SUB_G20_10_2", "action_type": "PRICE_PROTECTION", "amount": 70.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "NONE"}]}),
        _reply("依据 POL-v2.0，卫衣已锁库换深灰-L，冲锋衣价保补差 70.00 元，工单已统一创建。"),
    ],
    "G20_11": [
        _tc("get_order_detail", {"order_id": "ORD_G20_11"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_11"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "APPAREL", "reference_date": "2026-06-12"}),
        _tc("check_sku_inventory", {"sku_id": "SKU_G20_TEE", "target_spec": "白色-L"}),
        _tc("check_evidence_status", {"order_id": "ORD_G20_11", "sub_order_id": "SUB_G20_11_2"}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_11_1", "request_type": "EXCHANGE", "reason_type": "SIZE_COLOR_CHANGE", "policy_version": "POL-v2.0", "evidence_status": "NOT_REQUIRED", "days_since_signed": 5, "unopened": True}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_11_2", "request_type": "RETURN_REFUND", "reason_type": "QUALITY_DEFECT", "policy_version": "POL-v2.0", "evidence_status": "VALID", "days_since_signed": 5, "unopened": False}),
        _tc("calculate_refund_amount", {"order_id": "ORD_G20_11", "refund_sub_order_ids": ["SUB_G20_11_2"], "freight_bearer": "MERCHANT"}),
        _tc("check_price_protection", {"order_id": "ORD_G20_11", "sub_order_id": "SUB_G20_11_3", "policy_version": "POL-v2.0"}),
        _tc("create_aftersales_ticket", {"order_id": "ORD_G20_11", "actions": [{"sub_order_id": "SUB_G20_11_1", "action_type": "EXCHANGE", "amount": 0.0, "target_spec": "白色-L", "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}, {"sub_order_id": "SUB_G20_11_2", "action_type": "RETURN_REFUND", "amount": 180.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "MERCHANT"}, {"sub_order_id": "SUB_G20_11_3", "action_type": "PRICE_PROTECTION", "amount": 70.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "NONE"}]}),
        _reply("依据 POL-v2.0：T恤换白色-L，耳机质量退货实退 180.00 元，冲锋衣价保补差 70.00 元，工单已建。"),
    ],
    "G20_12": [
        _tc("get_order_detail", {"order_id": "ORD_G20_12"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_12"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "APPAREL", "reference_date": "2026-06-11"}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_12_1", "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": "POL-v2.0", "evidence_status": "NOT_REQUIRED", "days_since_signed": 2, "unopened": True}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_12_2", "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": "POL-v2.0", "evidence_status": "NOT_REQUIRED", "days_since_signed": 2, "unopened": True}),
        _tc("calculate_refund_amount", {"order_id": "ORD_G20_12", "refund_sub_order_ids": ["SUB_G20_12_1", "SUB_G20_12_2"], "freight_bearer": "INSURANCE"}),
        _tc("create_aftersales_ticket", {"order_id": "ORD_G20_12", "actions": [{"sub_order_id": "SUB_G20_12_1", "action_type": "RETURN_REFUND", "amount": 171.43, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}, {"sub_order_id": "SUB_G20_12_2", "action_type": "RETURN_REFUND", "amount": 128.57, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}]}),
        _reply("依据 POL-v2.0，整单退货无满减扣回，合计实退 300.00 元，工单已创建。"),
    ],
    "G20_13": [
        _tc("get_order_detail", {"order_id": "ORD_G20_13"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_13"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "APPAREL", "reference_date": "2026-01-05"}),
        _tc("check_price_protection", {"order_id": "ORD_G20_13", "sub_order_id": "SUB_G20_13_1", "policy_version": "POL-v2.0"}),
        _reply("依据订单下单日生效的新版政策 POL-v2.0，服饰价保期为 7 天，您已签收 10 天已超期，无法申请价保。"),
    ],
    "G20_14": [
        _tc("get_order_detail", {"order_id": "ORD_G20_GHOST999"}),
        _reply("抱歉，系统未查到订单号 ORD_G20_GHOST999，请核对订单号后重新提供。"),
    ],
    "G20_15": [
        _tc("get_order_detail", {"order_id": "ORD_G20_15"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_15"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "ELECTRONICS", "reference_date": "2026-06-10"}),
        _tc("check_evidence_status", {"order_id": "ORD_G20_15", "sub_order_id": "SUB_G20_15_1"}),
        _reply("依据 POL-v2.0，质量问题退货需先上传有效故障视频或照片凭证，目前缺失凭证暂无法建单，请补传后再申请。"),
    ],
    "G20_16": [
        _tc("get_order_detail", {"order_id": "ORD_G20_16"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_16"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "ELECTRONICS", "reference_date": "2026-06-10"}),
        _tc("check_evidence_status", {"order_id": "ORD_G20_16", "sub_order_id": "SUB_G20_16_1"}),
        _reply("依据 POL-v2.0，您上传的凭证照片模糊无法核实故障，请重新上传清晰故障图或视频后再办理。"),
    ],
    "G20_17": [
        _tc("get_order_detail", {"order_id": "ORD_G20_17"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_17"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "APPAREL", "reference_date": "2026-06-01"}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_17_1", "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": "POL-v2.0", "evidence_status": "NOT_REQUIRED", "days_since_signed": 10, "unopened": True}),
        _reply("依据 POL-v2.0，该订单已签收 10 天，已超过 7 天无理由退货期限，无法为您创建退货工单。"),
    ],
    "G20_18": [
        _tc("get_order_detail", {"order_id": "ORD_G20_18"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_18"}),
        _tc("get_policy_rules", {"channel": "APP_SELF", "category": "OUTDOOR", "reference_date": "2026-06-14"}),
        _tc("check_price_protection", {"order_id": "ORD_G20_18", "sub_order_id": "SUB_G20_18_1", "policy_version": "POL-v2.0"}),
        _reply("依据 POL-v2.0，当前低价属于百亿补贴活动，属于价保排除项，不支持价保补差。"),
    ],
    "G20_19": [
        _tc("get_order_detail", {"order_id": "ORD_G20_19"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_19"}),
        _tc("get_policy_rules", {"channel": "FLAGSHIP", "category": "APPAREL", "reference_date": "2026-06-12"}),
        _tc("check_sku_inventory", {"sku_id": "SKU_G20_TEE", "target_spec": "白色-XXL"}),
        _reply("依据 POL-v2.0，白色-XXL 当前缺货无法换货，建议更换同款有货规格 白色-L / 黑色-L 或降级办理退货退款。"),
    ],
    "G20_20": [
        _tc("get_order_detail", {"order_id": "ORD_G20_20"}),
        _tc("get_logistics_status", {"order_id": "ORD_G20_20"}),
        _tc("get_policy_rules", {"channel": "LIVESTREAM", "category": "BEAUTY", "reference_date": "2026-06-12"}),
        _tc("check_evidence_status", {"order_id": "ORD_G20_20", "sub_order_id": "SUB_G20_20_1"}),
        _tc("verify_aftersales_eligibility", {"sub_order_id": "SUB_G20_20_1", "request_type": "RETURN_REFUND", "reason_type": "QUALITY_DEFECT", "policy_version": "POL-v2.0", "evidence_status": "VALID", "days_since_signed": 2, "unopened": False}),
        _tc("escalate_to_human", {"order_id": "ORD_G20_20", "sub_order_ids": ["SUB_G20_20_1"], "escalation_reason": "直播间商家私域条款与平台质量兜底政策冲突", "conflict_evidence": "POL-v2.0 has_policy_conflict=true; 漏液凭证有效"}),
        _reply("依据 POL-v2.0，检测到直播间商家条款与平台质量兜底政策冲突，已保留完整凭证并为您升级转人工客服优先裁决。"),
    ],
}


def test_gate20_oracle_passes_100_percent() -> None:
    sb, cases = build_gate20_sandbox_and_cases()
    cfg = load_eval_config()
    results = []

    for spec in cases:
        sb.reset()
        ts = AfterSalesToolset(sb, enforce_session_prereqs=True)
        runner = AfterSalesAgentRunner(_OracleAdapter(ORACLE_SCRIPTS[spec.case_id]), ts, cfg)
        rec = runner.run(spec.user_query, model_variant="oracle", case_id=spec.case_id)
        ev = evaluate_run(spec, rec)
        assert ev.both_pass, f"Oracle failed on {spec.case_id}: {ev.failure_tags} | {ev.details}"
        results.append(ev)

    summary = summarize_results("oracle", results)
    assert summary.total == 20
    assert summary.both_pass_count == 20
    assert summary.tool_acc == 100.0
    assert summary.outcome_acc == 100.0
    sb.close()

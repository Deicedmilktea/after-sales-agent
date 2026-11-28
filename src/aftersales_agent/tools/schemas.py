"""Pydantic input validation models and compact OpenAI/Qwen tool JSON schemas for all 11 tools."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class GetOrderDetailInput(BaseModel):
    order_id: str | None = Field(default=None, description="订单号，例如 ORD10023")
    user_id: str | None = Field(default=None, description="用户ID，未提供订单号时可查询近期订单")


class GetLogisticsStatusInput(BaseModel):
    order_id: str = Field(..., description="订单号")


class GetPolicyRulesInput(BaseModel):
    channel: str = Field(..., description="订单购买渠道，如 APP_SELF / FLAGSHIP / LIVESTREAM / MARKETPLACE")
    category: str = Field(..., description="商品类目，如 APPAREL / ELECTRONICS / OUTDOOR / FRESH_FOOD / BEAUTY")
    reference_date: str = Field(..., description="政策匹配基准日，必须使用订单下单日期 YYYY-MM-DD（order_time 前 10 位）")


class CheckEvidenceStatusInput(BaseModel):
    order_id: str = Field(..., description="订单号")
    sub_order_id: str = Field(..., description="子商品单号")


class CheckUserRiskProfileInput(BaseModel):
    user_id: str = Field(..., description="用户ID")
    request_type: Literal["RETURN_REFUND", "ONLY_REFUND", "EXCHANGE", "PRICE_PROTECTION"] = Field(
        ..., description="售后诉求类型"
    )


class VerifyAftersalesEligibilityInput(BaseModel):
    sub_order_id: str = Field(..., description="子商品单号")
    request_type: Literal["RETURN_REFUND", "ONLY_REFUND", "EXCHANGE"] = Field(..., description="退货退款/仅退款/换货")
    reason_type: Literal["NO_REASON", "QUALITY_DEFECT", "WRONG_ITEM", "SIZE_COLOR_CHANGE"] = Field(
        ..., description="售后原因类型"
    )
    policy_version: str = Field(..., description="get_policy_rules 返回的有效政策版本号，如 POL-v2.0")
    evidence_status: Literal["VALID", "MISSING", "BLURRY", "MISMATCH", "NOT_REQUIRED"] = Field(
        ..., description="质量/错发问题填 check_evidence_status 返回值；无理由/换尺码填 NOT_REQUIRED"
    )
    days_since_signed: int = Field(..., ge=0, description="get_logistics_status 返回的签收天数")
    unopened: bool = Field(..., description="商品是否未拆封/不影响二次销售（取自订单子商品 unopened 字段）")


class CalculateRefundAmountInput(BaseModel):
    order_id: str = Field(..., description="订单号")
    refund_sub_order_ids: list[str] = Field(..., description="待退货退款的子商品单号列表")
    freight_bearer: Literal["MERCHANT", "INSURANCE", "BUYER"] = Field(
        ..., description="verify_aftersales_eligibility 返回的运费承担方"
    )


class CheckSkuInventoryInput(BaseModel):
    sku_id: str = Field(..., description="商品 SKU 编码")
    target_spec: str = Field(..., description="买家希望更换的目标规格，如 黑色-L")


class CheckPriceProtectionInput(BaseModel):
    order_id: str = Field(..., description="订单号")
    sub_order_id: str = Field(..., description="子商品单号")
    policy_version: str = Field(..., description="get_policy_rules 返回的有效政策版本号")


class TicketActionInput(BaseModel):
    sub_order_id: str = Field(..., description="子商品单号")
    action_type: Literal["RETURN_REFUND", "EXCHANGE", "PRICE_PROTECTION"] = Field(..., description="工单处置类型")
    amount: float = Field(default=0.0, ge=0.0, description="实退金额或价保补差金额；换货填 0.0")
    target_spec: str | None = Field(default=None, description="换货目标规格；非换货填 null")
    policy_version: str = Field(..., description="生效政策版本号")
    freight_bearer: Literal["MERCHANT", "INSURANCE", "BUYER", "NONE"] = Field(
        default="NONE", description="运费承担方；价保填 NONE"
    )


class CreateAftersalesTicketInput(BaseModel):
    order_id: str = Field(..., description="订单号")
    actions: list[TicketActionInput] = Field(..., description="逐件合规处置动作列表")


class EscalateToHumanInput(BaseModel):
    order_id: str = Field(..., description="订单号")
    sub_order_ids: list[str] = Field(..., description="涉及转人工的子商品单号列表")
    escalation_reason: str = Field(..., description="转人工原因摘要（如政策冲突/高危风控仅退款/超阈值大额退款）")
    conflict_evidence: str = Field(..., description="从工具回执提取的冲突条款、风控原因或金额证据")


TOOL_INPUT_MODELS: dict[str, type[BaseModel]] = {
    "get_order_detail": GetOrderDetailInput,
    "get_logistics_status": GetLogisticsStatusInput,
    "get_policy_rules": GetPolicyRulesInput,
    "check_evidence_status": CheckEvidenceStatusInput,
    "check_user_risk_profile": CheckUserRiskProfileInput,
    "verify_aftersales_eligibility": VerifyAftersalesEligibilityInput,
    "calculate_refund_amount": CalculateRefundAmountInput,
    "check_sku_inventory": CheckSkuInventoryInput,
    "check_price_protection": CheckPriceProtectionInput,
    "create_aftersales_ticket": CreateAftersalesTicketInput,
    "escalate_to_human": EscalateToHumanInput,
}

TOOL_DESCRIPTIONS: dict[str, str] = {
    "get_order_detail": "查询订单与子商品拆单明细、实付分摊、满减规则及拆封状态。",
    "get_logistics_status": "查询订单物流节点（UNSHIPPED/IN_TRANSIT/SIGNED）、签收日期、距签收天数及运费险。",
    "get_policy_rules": "按渠道、商品类目和订单下单日期（YYYY-MM-DD）查询当时生效的版本化售后政策。",
    "check_evidence_status": "核查质量问题/破损/错发子商品的买家凭证质检状态（VALID/MISSING/BLURRY/MISMATCH）。",
    "check_user_risk_profile": "查询买家风控等级、近90天退货率、仅退款拦截标记及大额确认阈值。",
    "verify_aftersales_eligibility": "基于有效政策版本、凭证状态、签收天数与拆封情况，确定性判定单件商品退换资格与运费归属。",
    "calculate_refund_amount": "精确计算部分或整单退货的跨店满减扣回、运费扣减、实退总额及是否触发大额确认。",
    "check_sku_inventory": "查询换货目标 SKU 规格库存，缺货时返回同款可换备选规格。",
    "check_price_protection": "核验商品是否在价保期内、排除不可价保活动并精确计算官方降价应补差额。",
    "create_aftersales_ticket": "在所有前置核验通过且无风控/冲突拦截后，创建逆向售后工单并锁定换货库存。",
    "escalate_to_human": "遇到高危风控仅退款、商家与平台政策冲突或超阈值大额退款时，停单并保留完整证据转人工队列。",
}

TOOL_NAMES: tuple[str, ...] = tuple(TOOL_INPUT_MODELS.keys())


def _strip_titles(node: Any) -> Any:
    """Recursively remove redundant Pydantic 'title' metadata to shrink tool prompt tokens."""
    if isinstance(node, dict):
        return {k: _strip_titles(v) for k, v in node.items() if k != "title"}
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


def _clean_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Build a compact JSON Schema without redundant Pydantic title clutter."""
    raw = _strip_titles(model_cls.model_json_schema())
    schema: dict[str, Any] = {
        "type": "object",
        "properties": raw.get("properties", {}),
        "required": raw.get("required", []),
    }
    if "$defs" in raw:
        schema["$defs"] = raw["$defs"]
    return schema


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": TOOL_DESCRIPTIONS[name],
            "parameters": _clean_json_schema(model_cls),
        },
    }
    for name, model_cls in TOOL_INPUT_MODELS.items()
]

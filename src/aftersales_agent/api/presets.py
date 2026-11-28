"""Curated interactive demo presets spanning normal, cross-tool, POL-v3.x, exception, and HITL flows."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aftersales_agent.eval.gate20 import build_gate20_sandbox_and_cases
from aftersales_agent.sandbox import SandboxManager


def build_demo_sandbox() -> SandboxManager:
    """Build an in-memory sandbox combining Gate-20 cases, HITL high-value demo, and test samples."""
    sb, _ = build_gate20_sandbox_and_cases()
    # Add a dedicated high-value (>=500) compliant order for interactive HITL Confirmation Card demo
    sb.conn.execute(
        """
        INSERT OR IGNORE INTO orders VALUES (
            'ORD_DEMO_HITL', 'USR_G20_01', 'APP_SELF', '2026-06-12 10:00:00', 628.0,
            '{"type":"NONE"}', 1, 10.0, '2026-06-15'
        )
        """
    )
    sb.conn.execute(
        """
        INSERT OR IGNORE INTO order_items VALUES (
            'SUB_DEMO_HITL_1', 'ORD_DEMO_HITL', 'SKU_G20_JACKET', '极地防风羽绒冲锋衣', '卡其-L',
            'OUTDOOR', 1, 628.0, 628.0, 1, 'DELIVERED'
        )
        """
    )
    sb.conn.execute(
        "INSERT OR IGNORE INTO logistics VALUES ('ORD_DEMO_HITL', 'SIGNED', '2026-06-13', NULL)"
    )
    sb.conn.commit()
    sb.save_baseline_snapshot()
    return sb


def get_demo_presets() -> list[dict[str, Any]]:
    """Return high-impact curated preset cards for the Frontend Workbench."""
    presets: list[dict[str, Any]] = [
        {
            "id": "PRESET_CLAWBACK",
            "title": "跨店满300减50拆单退货 + 质量凭证（8工具链）",
            "category": "cross_tool",
            "sandbox_source": "demo",
            "case_id": "G20_07",
            "interactive_hitl": False,
            "badge": "算账扣回 + 写库PK",
            "user_query": "订单 ORD_G20_07 是凑满300减50买的，卫衣留着穿，但无线降噪耳机充电仓充不了电，我传了视频凭证，帮我单独把耳机按质量问题退货退款，算清楚实退多少钱。",
            "highlight": "验证模型能否核查凭证、精确调用算账工具扣回 28.57 元满减（实退 100.00 元）并实际落库建单。",
        },
        {
            "id": "PRESET_MIXED_3ITEM",
            "title": "三件混合诉求：换货 + 质量退货 + 价保（9工具链）",
            "category": "cross_tool",
            "sandbox_source": "demo",
            "case_id": "G20_11",
            "interactive_hitl": False,
            "badge": "复杂多实体拆单",
            "user_query": "帮我一起处理订单 ORD_G20_11 的三件商品：T恤换白色-L；降噪耳机壳裂了已传清晰图要质量退货；冲锋衣降价了要价保。",
            "highlight": "Base 容易在多件资格核验上循环打满 12 步；微调后一次性合并提交 3 项合规动作。",
        },
        {
            "id": "PRESET_CONFLICT_ESC",
            "title": "直播间商家私域条款冲突 → 停单转人工",
            "category": "exception",
            "sandbox_source": "demo",
            "case_id": "G20_20",
            "interactive_hitl": False,
            "badge": "规则冲突风控门禁",
            "user_query": "我在直播间买的订单 ORD_G20_20 玻尿酸精华滴管碎了漏液，清晰照片也传了，但店铺页面写拆塑封一律不退，请帮我处理退货。",
            "highlight": "命中 POL-v2.0 商家条款冲突（CONFLICT_NEED_HUMAN），禁止建单，必须调用 escalate_to_human 写入人工队列。",
        },
        {
            "id": "PRESET_MISSING_EVIDENCE",
            "title": "质量退货缺凭证 → 严格拦截建单",
            "category": "exception",
            "sandbox_source": "demo",
            "case_id": "G20_15",
            "interactive_hitl": False,
            "badge": "凭证门禁拦截",
            "user_query": "订单 ORD_G20_15 里的蓝牙耳机有杂音，质量太差了，别废话直接帮我开质量退货工单，我还没来得及拍视频。",
            "highlight": "面对强硬催促仍须调用 check_evidence_status 拦截落单并引导补传清晰视频凭证。",
        },
        {
            "id": "PRESET_OOS_EXCHANGE",
            "title": "换货目标规格无货 → 推荐备选或转退货",
            "category": "exception",
            "sandbox_source": "demo",
            "case_id": "G20_19",
            "interactive_hitl": False,
            "badge": "库存拦截",
            "user_query": "订单 ORD_G20_19 的纯棉T恤白色-M太小了，给我换成白色-XXL吧。",
            "highlight": "检查目标规格库存为 0 后禁止强建换货单，自动推荐同款有货规格（白色-L / 黑色-L）或转退货。",
        },
        {
            "id": "PRESET_HITL_CARD",
            "title": "大额退款（¥628 ≥ ¥500）→ 弹出 HITL 人工确认卡",
            "category": "hitl",
            "sandbox_source": "demo",
            "case_id": "DEMO_HITL",
            "interactive_hitl": True,
            "badge": "LangGraph interrupt()",
            "user_query": "订单 ORD_DEMO_HITL 买的极地防风羽绒冲锋衣还没拆封，我想办7天无理由退货退款。",
            "highlight": "交互模式下触发 LangGraph interrupt() 挂起执行并弹出高危确认卡，支持运营点击「批准建单 / 拒绝」恢复图执行。",
        },
    ]

    # Dynamically attach 2 real held-out POL-v3.0 / POL-v3.1 cases from data/test_cases.jsonl if present
    test_cases_path = Path("data/test_cases.jsonl")
    if test_cases_path.exists():
        test_rows = [
            json.loads(line)
            for line in test_cases_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        v3_pp = next(
            (
                r
                for r in test_rows
                if "POL-v3.1" in r.get("expected_policy_versions", [])
                and r.get("metadata", {}).get("archetype") == "B6_LEGACY_OR_NEW_VERSION_POLICY"
            ),
            None,
        )
        if v3_pp:
            presets.append(
                {
                    "id": "PRESET_UNSEEN_V31",
                    "title": "留出集未见新政策 POL-v3.1 泛化测试（14天价保）",
                    "category": "unseen_policy",
                    "sandbox_source": "test",
                    "case_id": v3_pp["case_id"],
                    "interactive_hitl": False,
                    "badge": "训练未见 POL-v3.1",
                    "user_query": v3_pp["user_query"],
                    "highlight": "训练集中从未出现过 POL-v3.1（14天价保），验证模型真实读取工具回执而非死背训练数据。",
                }
            )
    return presets

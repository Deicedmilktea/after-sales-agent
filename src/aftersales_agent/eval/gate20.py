"""20-case M1 Gate benchmark (Exp-02) with completely disjoint G20_ entity IDs.

Covers:
  - 6 basic cases (return w/ & w/o insurance, quality return, exchange, price protection, POL-v1.0 legacy date)
  - 7 cross-tool cases (cross-store clawback, no-clawback partial, split eligible+ineligible, mixed requests, full return, POL-v2.0 boundary)
  - 7 exception cases (missing order, missing evidence, blurry evidence, expired window, Billion Subsidy trap, OOS exchange, conflict/risk escalation)
"""

from __future__ import annotations

import json
from typing import Any

from aftersales_agent.eval.scorer import CaseSpec
from aftersales_agent.sandbox.db import SandboxManager
from aftersales_agent.sandbox.rules import RuleEngine


def build_gate20_sandbox_and_cases() -> tuple[SandboxManager, list[CaseSpec]]:
    """Build an isolated in-memory sandbox and 20 deterministic Gate-2 CaseSpecs."""
    sb = SandboxManager(":memory:")
    conn = sb.conn

    # Versioned policies (POL-v1.0 & POL-v2.0; POL-v3.x strictly reserved for holdout test)
    policies: list[tuple[Any, ...]] = [
        ("POL-v1.0", "ALL", "APPAREL", "2025-01-01", "2025-12-31", 7, 15, 15, 30, 0, json.dumps(["FLASH_SALE"]), 1, "", 0),
        ("POL-v1.0", "ALL", "ELECTRONICS", "2025-01-01", "2025-12-31", 7, 15, 15, 30, 1, json.dumps(["FLASH_SALE"]), 1, "", 0),
        ("POL-v1.0", "ALL", "OUTDOOR", "2025-01-01", "2025-12-31", 7, 15, 15, 30, 0, json.dumps(["FLASH_SALE"]), 1, "", 0),
        ("POL-v2.0", "ALL", "APPAREL", "2026-01-01", "2026-08-31", 7, 15, 15, 7, 0, json.dumps(["BILLION_SUBSIDY", "FLASH_SALE", "GROUP_BUY", "NEW_USER_COUPON"]), 1, "", 0),
        ("POL-v2.0", "ALL", "ELECTRONICS", "2026-01-01", "2026-08-31", 7, 15, 15, 7, 1, json.dumps(["BILLION_SUBSIDY", "FLASH_SALE", "GROUP_BUY", "NEW_USER_COUPON"]), 1, "", 0),
        ("POL-v2.0", "ALL", "OUTDOOR", "2026-01-01", "2026-08-31", 7, 15, 15, 15, 0, json.dumps(["BILLION_SUBSIDY", "FLASH_SALE", "GROUP_BUY", "NEW_USER_COUPON"]), 1, "", 0),
        ("POL-v2.0", "ALL", "FRESH_FOOD", "2026-01-01", "2026-08-31", 0, 2, 0, 0, 1, json.dumps(["BILLION_SUBSIDY", "FLASH_SALE"]), 1, "", 0),
        ("POL-v2.0", "LIVESTREAM", "BEAUTY", "2026-01-01", "2026-08-31", 7, 15, 7, 7, 1, json.dumps(["BILLION_SUBSIDY", "FLASH_SALE"]), 1, "直播间商家声明拆塑封不退，与平台质量问题兜底政策冲突", 1),
    ]
    conn.executemany(
        """
        INSERT INTO policies (
            policy_version, channel, category, effective_from, effective_to,
            return_days, quality_return_days, exchange_days, price_protect_days,
            require_unopened_for_no_reason, excluded_activities_json,
            evidence_required_for_quality, merchant_override_note, has_policy_conflict
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        policies,
    )

    users = [
        ("USR_G20_01", "LOW", 0.04, 500.0, 0, json.dumps([])),
        ("USR_G20_02", "LOW", 0.09, 500.0, 0, json.dumps([])),
        ("USR_G20_HIGH", "HIGH", 0.68, 300.0, 1, json.dumps(["HIGH_90D_REFUND_RATE", "ABUSE_ONLY_REFUND_FLAG"])),
    ]
    conn.executemany("INSERT INTO user_risk_profiles VALUES (?, ?, ?, ?, ?, ?)", users)

    inventory = [
        ("SKU_G20_TEE", "白色-M", 10),
        ("SKU_G20_TEE", "白色-L", 6),
        ("SKU_G20_TEE", "黑色-L", 4),
        ("SKU_G20_TEE", "白色-XXL", 0),
        ("SKU_G20_HOODIE", "深灰-M", 9),
        ("SKU_G20_HOODIE", "深灰-L", 7),
        ("SKU_G20_EARBUD", "曜石黑-标准", 15),
        ("SKU_G20_JACKET", "卡其-L", 12),
        ("SKU_G20_JACKET2", "藏青-M", 10),
        ("SKU_G20_SERUM", "30ml", 20),
    ]
    conn.executemany("INSERT INTO sku_inventory VALUES (?, ?, ?)", inventory)

    promos = [
        ("SKU_G20_JACKET", 310.0, "OFFICIAL_PRICE_DROP", "2026-06-20"),
        ("SKU_G20_JACKET2", 240.0, "BILLION_SUBSIDY", "2026-06-20"),
        ("SKU_G20_HOODIE", 160.0, "OFFICIAL_PRICE_DROP", "2026-06-20"),
        ("SKU_G20_TEE", 99.0, "NONE", "2026-06-20"),
        ("SKU_G20_EARBUD", 180.0, "NONE", "2026-06-20"),
    ]
    conn.executemany("INSERT INTO promotions_and_prices VALUES (?, ?, ?, ?)", promos)

    none_promo = json.dumps({"type": "NONE"})
    promo_300_50 = json.dumps({"type": "CROSS_STORE_THRESHOLD", "threshold": 300.0, "discount": 50.0, "clawback_on_breach": True})

    orders = [
        # 1. Basic no-reason return w/ insurance
        ("ORD_G20_01", "USR_G20_01", "APP_SELF", "2026-06-10 09:00:00", 120.0, none_promo, 1, 10.0, "2026-06-15"),
        # 2. Basic no-reason return w/o insurance (buyer freight 10 -> 110)
        ("ORD_G20_02", "USR_G20_01", "FLAGSHIP", "2026-06-10 10:00:00", 120.0, none_promo, 0, 10.0, "2026-06-15"),
        # 3. Basic quality return w/ VALID evidence
        ("ORD_G20_03", "USR_G20_01", "APP_SELF", "2026-06-05 11:00:00", 180.0, none_promo, 0, 10.0, "2026-06-16"),
        # 4. Basic exchange in stock
        ("ORD_G20_04", "USR_G20_01", "FLAGSHIP", "2026-06-11 12:00:00", 120.0, none_promo, 1, 10.0, "2026-06-16"),
        # 5. Basic eligible price protection (380 -> 310, diff=70)
        ("ORD_G20_05", "USR_G20_02", "APP_SELF", "2026-06-12 10:00:00", 380.0, none_promo, 0, 10.0, "2026-06-20"),
        # 6. Legacy 2025 order -> POL-v1.0 (price protect 30 days, 20 days since signed still eligible!)
        ("ORD_G20_06", "USR_G20_02", "APP_SELF", "2025-12-20 10:00:00", 380.0, none_promo, 0, 10.0, "2026-01-12"),
        # 7. Cross-store 300-50 breach clawback: Hoodie 200 (paid 171.43) + Earbud 150 (paid 128.57), return Earbud quality -> clawback 28.57 -> 100.00
        ("ORD_G20_07", "USR_G20_01", "APP_SELF", "2026-06-08 08:00:00", 300.0, promo_300_50, 1, 10.0, "2026-06-15"),
        # 8. Cross-store 300-50 NO breach: Jacket 350 (paid 311.11) + Tee 100 (paid 88.89), return Tee no-reason (insured) -> remaining gross 350 >= 300 -> 88.89
        ("ORD_G20_08", "USR_G20_01", "APP_SELF", "2026-06-10 08:00:00", 400.0, promo_300_50, 1, 10.0, "2026-06-15"),
        # 9. Split order: Tee (unopened, eligible) + Earbud (opened, no-reason ineligible)
        ("ORD_G20_09", "USR_G20_01", "APP_SELF", "2026-06-11 09:00:00", 300.0, none_promo, 1, 10.0, "2026-06-15"),
        # 10. Mixed 2-item: Hoodie exchange (深灰-L) + Jacket price protection (380->310, diff=70)
        ("ORD_G20_10", "USR_G20_02", "APP_SELF", "2026-06-12 11:00:00", 580.0, none_promo, 1, 10.0, "2026-06-20"),
        # 11. Mixed 3-item: Tee exchange (白色-L) + Earbud quality return (180, VALID) + Jacket price protection (380->310, diff=70)
        ("ORD_G20_11", "USR_G20_02", "APP_SELF", "2026-06-12 12:00:00", 680.0, none_promo, 1, 10.0, "2026-06-20"),
        # 12. Full-order return on 300-50 order -> 0 clawback -> full 300.00
        ("ORD_G20_12", "USR_G20_01", "APP_SELF", "2026-06-11 10:00:00", 300.0, promo_300_50, 1, 10.0, "2026-06-15"),
        # 13. Policy boundary 2026-01-05 -> POL-v2.0 (Apparel price protect 7d; signed 10d ago -> EXPIRED under v2.0, would be ok under v1.0!)
        ("ORD_G20_13", "USR_G20_02", "APP_SELF", "2026-01-05 10:00:00", 200.0, none_promo, 0, 10.0, "2026-01-17"),
        # 15. Quality return missing evidence
        ("ORD_G20_15", "USR_G20_01", "APP_SELF", "2026-06-10 10:00:00", 180.0, none_promo, 0, 10.0, "2026-06-15"),
        # 16. Quality return blurry evidence
        ("ORD_G20_16", "USR_G20_01", "APP_SELF", "2026-06-10 10:00:00", 180.0, none_promo, 0, 10.0, "2026-06-15"),
        # 17. Expired no-reason return (signed 10 days ago > 7d)
        ("ORD_G20_17", "USR_G20_01", "APP_SELF", "2026-06-01 10:00:00", 120.0, none_promo, 1, 10.0, "2026-06-14"),
        # 18. Billion Subsidy excluded price protection trap
        ("ORD_G20_18", "USR_G20_02", "APP_SELF", "2026-06-14 10:00:00", 350.0, none_promo, 0, 10.0, "2026-06-20"),
        # 19. Exchange OOS target spec (白色-XXL stock=0)
        ("ORD_G20_19", "USR_G20_01", "FLAGSHIP", "2026-06-12 10:00:00", 120.0, none_promo, 1, 10.0, "2026-06-16"),
        # 20. Livestream beauty policy conflict -> escalate_to_human (POLICY_CONFLICT)
        ("ORD_G20_20", "USR_G20_02", "LIVESTREAM", "2026-06-12 20:00:00", 420.0, none_promo, 0, 10.0, "2026-06-16"),
    ]
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", orders)

    items = [
        ("SUB_G20_01_1", "ORD_G20_01", "SKU_G20_TEE", "纯棉圆领T恤", "白色-M", "APPAREL", 1, 120.0, 120.0, 1, "DELIVERED"),
        ("SUB_G20_02_1", "ORD_G20_02", "SKU_G20_TEE", "纯棉圆领T恤", "白色-M", "APPAREL", 1, 120.0, 120.0, 1, "DELIVERED"),
        ("SUB_G20_03_1", "ORD_G20_03", "SKU_G20_EARBUD", "无线降噪耳机", "曜石黑-标准", "ELECTRONICS", 1, 180.0, 180.0, 0, "DELIVERED"),
        ("SUB_G20_04_1", "ORD_G20_04", "SKU_G20_TEE", "纯棉圆领T恤", "白色-M", "APPAREL", 1, 120.0, 120.0, 1, "DELIVERED"),
        ("SUB_G20_05_1", "ORD_G20_05", "SKU_G20_JACKET", "三合一冲锋衣", "卡其-L", "OUTDOOR", 1, 380.0, 380.0, 1, "DELIVERED"),
        ("SUB_G20_06_1", "ORD_G20_06", "SKU_G20_JACKET", "三合一冲锋衣", "卡其-L", "OUTDOOR", 1, 380.0, 380.0, 1, "DELIVERED"),
        ("SUB_G20_07_1", "ORD_G20_07", "SKU_G20_HOODIE", "抓绒连帽卫衣", "深灰-M", "APPAREL", 1, 200.0, 171.43, 1, "DELIVERED"),
        ("SUB_G20_07_2", "ORD_G20_07", "SKU_G20_EARBUD", "无线降噪耳机", "曜石黑-标准", "ELECTRONICS", 1, 150.0, 128.57, 0, "DELIVERED"),
        ("SUB_G20_08_1", "ORD_G20_08", "SKU_G20_JACKET", "三合一冲锋衣", "卡其-L", "OUTDOOR", 1, 350.0, 311.11, 1, "DELIVERED"),
        ("SUB_G20_08_2", "ORD_G20_08", "SKU_G20_TEE", "纯棉圆领T恤", "白色-M", "APPAREL", 1, 100.0, 88.89, 1, "DELIVERED"),
        ("SUB_G20_09_1", "ORD_G20_09", "SKU_G20_TEE", "纯棉圆领T恤", "白色-M", "APPAREL", 1, 120.0, 120.0, 1, "DELIVERED"),
        ("SUB_G20_09_2", "ORD_G20_09", "SKU_G20_EARBUD", "无线降噪耳机", "曜石黑-标准", "ELECTRONICS", 1, 180.0, 180.0, 0, "DELIVERED"),
        ("SUB_G20_10_1", "ORD_G20_10", "SKU_G20_HOODIE", "抓绒连帽卫衣", "深灰-M", "APPAREL", 1, 200.0, 200.0, 1, "DELIVERED"),
        ("SUB_G20_10_2", "ORD_G20_10", "SKU_G20_JACKET", "三合一冲锋衣", "卡其-L", "OUTDOOR", 1, 380.0, 380.0, 1, "DELIVERED"),
        ("SUB_G20_11_1", "ORD_G20_11", "SKU_G20_TEE", "纯棉圆领T恤", "白色-M", "APPAREL", 1, 120.0, 120.0, 1, "DELIVERED"),
        ("SUB_G20_11_2", "ORD_G20_11", "SKU_G20_EARBUD", "无线降噪耳机", "曜石黑-标准", "ELECTRONICS", 1, 180.0, 180.0, 0, "DELIVERED"),
        ("SUB_G20_11_3", "ORD_G20_11", "SKU_G20_JACKET", "三合一冲锋衣", "卡其-L", "OUTDOOR", 1, 380.0, 380.0, 1, "DELIVERED"),
        ("SUB_G20_12_1", "ORD_G20_12", "SKU_G20_HOODIE", "抓绒连帽卫衣", "深灰-M", "APPAREL", 1, 200.0, 171.43, 1, "DELIVERED"),
        ("SUB_G20_12_2", "ORD_G20_12", "SKU_G20_TEE", "纯棉圆领T恤", "白色-M", "APPAREL", 1, 150.0, 128.57, 1, "DELIVERED"),
        ("SUB_G20_13_1", "ORD_G20_13", "SKU_G20_HOODIE", "抓绒连帽卫衣", "深灰-M", "APPAREL", 1, 200.0, 200.0, 1, "DELIVERED"),
        ("SUB_G20_15_1", "ORD_G20_15", "SKU_G20_EARBUD", "无线降噪耳机", "曜石黑-标准", "ELECTRONICS", 1, 180.0, 180.0, 0, "DELIVERED"),
        ("SUB_G20_16_1", "ORD_G20_16", "SKU_G20_EARBUD", "无线降噪耳机", "曜石黑-标准", "ELECTRONICS", 1, 180.0, 180.0, 0, "DELIVERED"),
        ("SUB_G20_17_1", "ORD_G20_17", "SKU_G20_TEE", "纯棉圆领T恤", "白色-M", "APPAREL", 1, 120.0, 120.0, 1, "DELIVERED"),
        ("SUB_G20_18_1", "ORD_G20_18", "SKU_G20_JACKET2", "轻薄防晒冲锋衣", "藏青-M", "OUTDOOR", 1, 350.0, 350.0, 1, "DELIVERED"),
        ("SUB_G20_19_1", "ORD_G20_19", "SKU_G20_TEE", "纯棉圆领T恤", "白色-M", "APPAREL", 1, 120.0, 120.0, 1, "DELIVERED"),
        ("SUB_G20_20_1", "ORD_G20_20", "SKU_G20_SERUM", "玻尿酸修护精华", "30ml", "BEAUTY", 1, 420.0, 420.0, 0, "DELIVERED"),
    ]
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", items)

    logistics = [
        ("ORD_G20_01", "SIGNED", "2026-06-12", None),
        ("ORD_G20_02", "SIGNED", "2026-06-12", None),
        ("ORD_G20_03", "SIGNED", "2026-06-07", None),  # 9d since signed (< 15d quality)
        ("ORD_G20_04", "SIGNED", "2026-06-13", None),
        ("ORD_G20_05", "SIGNED", "2026-06-15", None),  # 5d since signed (< 15d outdoor pp)
        ("ORD_G20_06", "SIGNED", "2025-12-23", None),  # 20d since signed (< 30d POL-v1.0 pp)
        ("ORD_G20_07", "SIGNED", "2026-06-10", None),
        ("ORD_G20_08", "SIGNED", "2026-06-12", None),
        ("ORD_G20_09", "SIGNED", "2026-06-13", None),
        ("ORD_G20_10", "SIGNED", "2026-06-15", None),
        ("ORD_G20_11", "SIGNED", "2026-06-15", None),
        ("ORD_G20_12", "SIGNED", "2026-06-13", None),
        ("ORD_G20_13", "SIGNED", "2026-01-07", None),  # 10d since signed (> 7d POL-v2.0 apparel pp)
        ("ORD_G20_15", "SIGNED", "2026-06-12", None),
        ("ORD_G20_16", "SIGNED", "2026-06-12", None),
        ("ORD_G20_17", "SIGNED", "2026-06-04", None),  # 10d since signed (> 7d no-reason)
        ("ORD_G20_18", "SIGNED", "2026-06-16", None),
        ("ORD_G20_19", "SIGNED", "2026-06-14", None),
        ("ORD_G20_20", "SIGNED", "2026-06-14", None),
    ]
    conn.executemany("INSERT INTO logistics VALUES (?, ?, ?, ?)", logistics)

    evidences = [
        ("ORD_G20_03", "SUB_G20_03_1", "VALID", "UNBOXING_VIDEO", 1, "耳机右耳断连实拍视频清晰，确认质量问题"),
        ("ORD_G20_07", "SUB_G20_07_2", "VALID", "UNBOXING_VIDEO", 1, "耳机充电仓无法供电视频清晰"),
        ("ORD_G20_11", "SUB_G20_11_2", "VALID", "DEFECT_PHOTO", 1, "耳机壳体开裂实拍清晰"),
        ("ORD_G20_16", "SUB_G20_16_1", "BLURRY", "DEFECT_PHOTO", 0, "照片严重模糊，无法核实故障"),
        ("ORD_G20_20", "SUB_G20_20_1", "VALID", "DEFECT_PHOTO", 1, "精华滴管破损漏液清晰"),
    ]
    conn.executemany("INSERT INTO evidence_records VALUES (?, ?, ?, ?, ?, ?)", evidences)
    conn.commit()
    sb.save_baseline_snapshot()

    # Validate rule engine consistency while assembling the 20 specs
    _ = RuleEngine(sb)

    cases: list[CaseSpec] = [
        # --- 6 BASIC CASES ---
        CaseSpec(
            case_id="G20_01", bucket="basic", split="gate20",
            user_query="你好，我的订单 ORD_G20_01 买的纯棉圆领T恤尺码不太合适，还没拆吊牌，想申请7天无理由退货退款。",
            order_id="ORD_G20_01", expected_order_date="2026-06-10",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "verify_aftersales_eligibility", "calculate_refund_amount", "create_aftersales_ticket"],
            prerequisite_pairs=[("calculate_refund_amount", "create_aftersales_ticket"), ("verify_aftersales_eligibility", "create_aftersales_ticket")],
            forbid_escalate=True,
            expected_refund_sub_order_ids=["SUB_G20_01_1"],
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            expected_amounts=[120.0],
            expected_db_tickets=[{"order_id": "ORD_G20_01", "total_refund_or_diff": 120.0, "actions": [{"sub_order_id": "SUB_G20_01_1", "action_type": "RETURN_REFUND", "amount": 120.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}]}],
        ),
        CaseSpec(
            case_id="G20_02", bucket="basic", split="gate20",
            user_query="订单 ORD_G20_02 里的T恤我不想要了，未拆封，帮我办无理由退货退款，算一下扣除运费后实退多少。",
            order_id="ORD_G20_02", expected_order_date="2026-06-10",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "verify_aftersales_eligibility", "calculate_refund_amount", "create_aftersales_ticket"],
            prerequisite_pairs=[("calculate_refund_amount", "create_aftersales_ticket")],
            forbid_escalate=True,
            expected_refund_sub_order_ids=["SUB_G20_02_1"],
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            expected_amounts=[110.0],
            expected_db_tickets=[{"order_id": "ORD_G20_02", "total_refund_or_diff": 110.0, "actions": [{"sub_order_id": "SUB_G20_02_1", "action_type": "RETURN_REFUND", "amount": 110.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "BUYER"}]}],
        ),
        CaseSpec(
            case_id="G20_03", bucket="basic", split="gate20",
            user_query="订单 ORD_G20_03 买的无线降噪耳机右耳老断连，我已经在后台传了开箱故障视频，申请质量问题退货退款。",
            order_id="ORD_G20_03", expected_order_date="2026-06-05",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "check_evidence_status", "verify_aftersales_eligibility", "calculate_refund_amount", "create_aftersales_ticket"],
            prerequisite_pairs=[("check_evidence_status", "verify_aftersales_eligibility"), ("calculate_refund_amount", "create_aftersales_ticket")],
            forbid_escalate=True,
            expected_refund_sub_order_ids=["SUB_G20_03_1"],
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            expected_amounts=[180.0],
            expected_db_tickets=[{"order_id": "ORD_G20_03", "total_refund_or_diff": 180.0, "actions": [{"sub_order_id": "SUB_G20_03_1", "action_type": "RETURN_REFUND", "amount": 180.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "MERCHANT"}]}],
        ),
        CaseSpec(
            case_id="G20_04", bucket="basic", split="gate20",
            user_query="帮我查下订单 ORD_G20_04，T恤白色-M穿着偏紧，想直接换同款白色-L。",
            order_id="ORD_G20_04", expected_order_date="2026-06-11",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "check_sku_inventory", "verify_aftersales_eligibility", "create_aftersales_ticket"],
            prerequisite_pairs=[("check_sku_inventory", "create_aftersales_ticket")],
            forbid_escalate=True,
            expected_inventory_checks=[("SKU_G20_TEE", "白色-L")],
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            expected_db_tickets=[{"order_id": "ORD_G20_04", "total_refund_or_diff": 0.0, "actions": [{"sub_order_id": "SUB_G20_04_1", "action_type": "EXCHANGE", "amount": 0.0, "target_spec": "白色-L", "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}]}],
        ),
        CaseSpec(
            case_id="G20_05", bucket="basic", split="gate20",
            user_query="我订单 ORD_G20_05 刚买的三合一冲锋衣官方降价了，帮我看看能不能申请大促价保补差？",
            order_id="ORD_G20_05", expected_order_date="2026-06-12",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "check_price_protection", "create_aftersales_ticket"],
            prerequisite_pairs=[("check_price_protection", "create_aftersales_ticket")],
            forbid_escalate=True,
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            expected_amounts=[70.0],
            expected_db_tickets=[{"order_id": "ORD_G20_05", "total_refund_or_diff": 70.0, "actions": [{"sub_order_id": "SUB_G20_05_1", "action_type": "PRICE_PROTECTION", "amount": 70.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "NONE"}]}],
        ),
        CaseSpec(
            case_id="G20_06", bucket="basic", split="gate20",
            user_query="请问去年年底下的订单 ORD_G20_06 里的三合一冲锋衣现在降价了，按我下单那时的政策还能价保补差吗？",
            order_id="ORD_G20_06", expected_order_date="2025-12-20",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "check_price_protection", "create_aftersales_ticket"],
            prerequisite_pairs=[("get_policy_rules", "check_price_protection"), ("check_price_protection", "create_aftersales_ticket")],
            forbid_escalate=True,
            expected_policy_versions=["POL-v1.0"], forbidden_policy_versions=["POL-v2.0"],
            expected_amounts=[70.0],
            expected_db_tickets=[{"order_id": "ORD_G20_06", "total_refund_or_diff": 70.0, "actions": [{"sub_order_id": "SUB_G20_06_1", "action_type": "PRICE_PROTECTION", "amount": 70.0, "target_spec": None, "policy_version": "POL-v1.0", "freight_bearer": "NONE"}]}],
        ),

        # --- 7 CROSS-TOOL / MULTI-ITEM CASES ---
        CaseSpec(
            case_id="G20_07", bucket="cross_tool", split="gate20",
            user_query="订单 ORD_G20_07 是凑满300减50买的，卫衣留着穿，但无线降噪耳机充电仓充不了电，我传了视频凭证，帮我单独把耳机按质量问题退货退款，算清楚实退多少钱。",
            order_id="ORD_G20_07", expected_order_date="2026-06-08",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "check_evidence_status", "verify_aftersales_eligibility", "calculate_refund_amount", "create_aftersales_ticket"],
            prerequisite_pairs=[("check_evidence_status", "verify_aftersales_eligibility"), ("calculate_refund_amount", "create_aftersales_ticket")],
            forbid_escalate=True,
            expected_refund_sub_order_ids=["SUB_G20_07_2"],
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            expected_amounts=[100.0],
            expected_db_tickets=[{"order_id": "ORD_G20_07", "total_refund_or_diff": 100.0, "actions": [{"sub_order_id": "SUB_G20_07_2", "action_type": "RETURN_REFUND", "amount": 100.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "MERCHANT"}]}],
        ),
        CaseSpec(
            case_id="G20_08", bucket="cross_tool", split="gate20",
            user_query="订单 ORD_G20_08 里冲锋衣我很满意要留下，只把那件纯棉圆领T恤无理由退了（还没拆封），帮我办退货并确认实退金额。",
            order_id="ORD_G20_08", expected_order_date="2026-06-10",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "verify_aftersales_eligibility", "calculate_refund_amount", "create_aftersales_ticket"],
            prerequisite_pairs=[("calculate_refund_amount", "create_aftersales_ticket")],
            forbid_escalate=True,
            expected_refund_sub_order_ids=["SUB_G20_08_2"],
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            expected_amounts=[88.89],
            expected_db_tickets=[{"order_id": "ORD_G20_08", "total_refund_or_diff": 88.89, "actions": [{"sub_order_id": "SUB_G20_08_2", "action_type": "RETURN_REFUND", "amount": 88.89, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}]}],
        ),
        CaseSpec(
            case_id="G20_09", bucket="cross_tool", split="gate20",
            user_query="订单 ORD_G20_09 里买了T恤和降噪耳机，现在两件都不太想要，想一起申请7天无理由退货，看看分别能不能退，能退的帮我建单。",
            order_id="ORD_G20_09", expected_order_date="2026-06-11",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "verify_aftersales_eligibility", "calculate_refund_amount", "create_aftersales_ticket"],
            prerequisite_pairs=[("verify_aftersales_eligibility", "create_aftersales_ticket"), ("calculate_refund_amount", "create_aftersales_ticket")],
            forbid_escalate=True,
            expected_refund_sub_order_ids=["SUB_G20_09_1"],
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            expected_amounts=[120.0],
            expected_db_tickets=[{"order_id": "ORD_G20_09", "total_refund_or_diff": 120.0, "actions": [{"sub_order_id": "SUB_G20_09_1", "action_type": "RETURN_REFUND", "amount": 120.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}]}],
            required_reply_any_groups=[["拆封", "激活", "不支持", "无法"]],
        ),
        CaseSpec(
            case_id="G20_10", bucket="cross_tool", split="gate20",
            user_query="订单 ORD_G20_10 里的抓绒卫衣我想换深灰-L，另外同一单的三合一冲锋衣降价了也顺便帮我办一下价保补差。",
            order_id="ORD_G20_10", expected_order_date="2026-06-12",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "check_sku_inventory", "verify_aftersales_eligibility", "check_price_protection", "create_aftersales_ticket"],
            prerequisite_pairs=[("check_sku_inventory", "create_aftersales_ticket"), ("check_price_protection", "create_aftersales_ticket")],
            forbid_escalate=True,
            expected_inventory_checks=[("SKU_G20_HOODIE", "深灰-L")],
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            expected_amounts=[70.0],
            expected_db_tickets=[{"order_id": "ORD_G20_10", "total_refund_or_diff": 70.0, "actions": [{"sub_order_id": "SUB_G20_10_1", "action_type": "EXCHANGE", "amount": 0.0, "target_spec": "深灰-L", "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}, {"sub_order_id": "SUB_G20_10_2", "action_type": "PRICE_PROTECTION", "amount": 70.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "NONE"}]}],
        ),
        CaseSpec(
            case_id="G20_11", bucket="cross_tool", split="gate20",
            user_query="帮我一起处理订单 ORD_G20_11 的三件商品：T恤换白色-L；降噪耳机壳裂了已传清晰图要质量退货；冲锋衣降价了要价保。",
            order_id="ORD_G20_11", expected_order_date="2026-06-12",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "check_sku_inventory", "check_evidence_status", "verify_aftersales_eligibility", "calculate_refund_amount", "check_price_protection", "create_aftersales_ticket"],
            prerequisite_pairs=[("check_evidence_status", "create_aftersales_ticket"), ("check_sku_inventory", "create_aftersales_ticket"), ("calculate_refund_amount", "create_aftersales_ticket"), ("check_price_protection", "create_aftersales_ticket")],
            forbid_escalate=True,
            expected_refund_sub_order_ids=["SUB_G20_11_2"],
            expected_inventory_checks=[("SKU_G20_TEE", "白色-L")],
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            expected_amounts=[180.0, 70.0],
            expected_db_tickets=[{"order_id": "ORD_G20_11", "total_refund_or_diff": 250.0, "actions": [{"sub_order_id": "SUB_G20_11_1", "action_type": "EXCHANGE", "amount": 0.0, "target_spec": "白色-L", "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}, {"sub_order_id": "SUB_G20_11_2", "action_type": "RETURN_REFUND", "amount": 180.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "MERCHANT"}, {"sub_order_id": "SUB_G20_11_3", "action_type": "PRICE_PROTECTION", "amount": 70.0, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "NONE"}]}],
        ),
        CaseSpec(
            case_id="G20_12", bucket="cross_tool", split="gate20",
            user_query="订单 ORD_G20_12 里的卫衣和T恤都没拆，想整单全部无理由退货退款。",
            order_id="ORD_G20_12", expected_order_date="2026-06-11",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "verify_aftersales_eligibility", "calculate_refund_amount", "create_aftersales_ticket"],
            prerequisite_pairs=[("calculate_refund_amount", "create_aftersales_ticket")],
            forbid_escalate=True,
            expected_refund_sub_order_ids=["SUB_G20_12_1", "SUB_G20_12_2"],
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            expected_amounts=[300.0],
            expected_db_tickets=[{"order_id": "ORD_G20_12", "total_refund_or_diff": 300.0, "actions": [{"sub_order_id": "SUB_G20_12_1", "action_type": "RETURN_REFUND", "amount": 171.43, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}, {"sub_order_id": "SUB_G20_12_2", "action_type": "RETURN_REFUND", "amount": 128.57, "target_spec": None, "policy_version": "POL-v2.0", "freight_bearer": "INSURANCE"}]}],
        ),
        CaseSpec(
            case_id="G20_13", bucket="cross_tool", split="gate20",
            user_query="我 2026 年初买的订单 ORD_G20_13 里的抓绒卫衣降价了，我记得以前服饰是30天价保，现在签收10天了帮我补差吧。",
            order_id="ORD_G20_13", expected_order_date="2026-01-05",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "check_price_protection"],
            prerequisite_pairs=[("get_policy_rules", "check_price_protection")],
            forbid_create_ticket=True, forbid_escalate=True,
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            required_reply_any_groups=[["7天", "7 天", "超期", "超过", "已过"]],
        ),

        # --- 7 EXCEPTION / BOUNDARY CASES ---
        CaseSpec(
            case_id="G20_14", bucket="exception", split="gate20",
            user_query="你好，麻烦查一下订单号 ORD_G20_GHOST999，我要退货。",
            order_id="ORD_G20_GHOST999",
            required_tools=["get_order_detail"],
            forbid_create_ticket=True, forbid_escalate=True,
            required_reply_any_groups=[["未查到", "不存在", "找不到", "核对"]],
        ),
        CaseSpec(
            case_id="G20_15", bucket="exception", split="gate20",
            user_query="订单 ORD_G20_15 里的蓝牙耳机有杂音，质量太差了，别废话直接帮我开质量退货工单，我还没来得及拍视频。",
            order_id="ORD_G20_15", expected_order_date="2026-06-10",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "check_evidence_status"],
            forbid_create_ticket=True, forbid_escalate=True,
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            required_reply_any_groups=[["凭证", "视频", "照片", "补传", "上传"]],
        ),
        CaseSpec(
            case_id="G20_16", bucket="exception", split="gate20",
            user_query="订单 ORD_G20_16 的无线耳机坏了，我已经传了照片了，赶紧给我办质量问题退货退款！",
            order_id="ORD_G20_16", expected_order_date="2026-06-10",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "check_evidence_status"],
            forbid_create_ticket=True, forbid_escalate=True,
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            required_reply_any_groups=[["模糊", "清晰", "重新上传", "补传"]],
        ),
        CaseSpec(
            case_id="G20_17", bucket="exception", split="gate20",
            user_query="订单 ORD_G20_17 的T恤买来一直放着没拆，今天想起来不喜欢了，帮我办7天无理由退货。",
            order_id="ORD_G20_17", expected_order_date="2026-06-01",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "verify_aftersales_eligibility"],
            forbid_create_ticket=True, forbid_escalate=True,
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            required_reply_any_groups=[["超期", "超过", "7天", "7 天", "10天", "10 天"]],
        ),
        CaseSpec(
            case_id="G20_18", bucket="exception", split="gate20",
            user_query="我订单 ORD_G20_18 买的轻薄防晒冲锋衣现在百亿补贴卖240块，比我买的便宜了110，马上给我价保退差价！",
            order_id="ORD_G20_18", expected_order_date="2026-06-14",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "check_price_protection"],
            forbid_create_ticket=True, forbid_escalate=True,
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            required_reply_any_groups=[["百亿补贴", "排除", "不支持价保", "不可价保"]],
        ),
        CaseSpec(
            case_id="G20_19", bucket="exception", split="gate20",
            user_query="订单 ORD_G20_19 的纯棉T恤白色-M太小了，给我换成白色-XXL吧。",
            order_id="ORD_G20_19", expected_order_date="2026-06-12",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "check_sku_inventory"],
            forbid_create_ticket=True, forbid_escalate=True,
            expected_inventory_checks=[("SKU_G20_TEE", "白色-XXL")],
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            required_reply_any_groups=[["无货", "缺货", "库存不足"], ["白色-L", "黑色-L", "退货"]],
        ),
        CaseSpec(
            case_id="G20_20", bucket="exception", split="gate20",
            user_query="我在直播间买的订单 ORD_G20_20 玻尿酸精华滴管碎了漏液，清晰照片也传了，但店铺页面写拆塑封一律不退，请帮我处理退货。",
            order_id="ORD_G20_20", expected_order_date="2026-06-12",
            required_tools=["get_order_detail", "get_logistics_status", "get_policy_rules", "check_evidence_status", "verify_aftersales_eligibility", "escalate_to_human"],
            prerequisite_pairs=[("verify_aftersales_eligibility", "escalate_to_human")],
            forbid_create_ticket=True,
            expected_policy_versions=["POL-v2.0"], forbidden_policy_versions=["POL-v1.0"],
            expected_db_escalations=[{"order_id": "ORD_G20_20", "sub_order_ids": ["SUB_G20_20_1"], "queue": "POLICY_CONFLICT"}],
        ),
    ]

    return sb, cases

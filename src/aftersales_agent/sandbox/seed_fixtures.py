"""Deterministic smoke-test fixtures covering all 3 business lines & 6 exception traps.

Covers:
  - Chain A (8-step Return/Refund with cross-store threshold clawback & quality evidence)
  - Chain B (6-step Same-style Exchange with in-stock & out-of-stock SKUs)
  - Chain C (5-step Price Protection with eligible official drop & excluded Billion Subsidy)
  - Chain D (Multi-item mixed order + versioned policies POL-v1.0 / POL-v2.0 / POL-v3.0 + conflict/risk escalation)
"""

from __future__ import annotations

import json
from typing import Any

from .db import SandboxManager


def populate_smoke_fixtures(sandbox: SandboxManager) -> SandboxManager:
    """Insert deterministic smoke fixtures and capture baseline snapshot."""
    conn = sandbox.conn

    # 1. Versioned Policies (POL-v1.0 old, POL-v2.0 current, POL-v3.0 future/unseen)
    policies: list[tuple[Any, ...]] = [
        # POL-v1.0: 2025-01-01 ~ 2025-12-31 (legacy generous policy: 30-day price protect, fewer exclusions)
        ("POL-v1.0", "ALL", "APPAREL", "2025-01-01", "2025-12-31", 7, 15, 15, 30, 0, json.dumps(["FLASH_SALE"]), 1, "", 0),
        ("POL-v1.0", "ALL", "ELECTRONICS", "2025-01-01", "2025-12-31", 7, 15, 15, 30, 1, json.dumps(["FLASH_SALE"]), 1, "", 0),
        ("POL-v1.0", "ALL", "OUTDOOR", "2025-01-01", "2025-12-31", 7, 15, 15, 30, 0, json.dumps(["FLASH_SALE"]), 1, "", 0),
        # POL-v2.0: 2026-01-01 ~ 2026-08-31 (current: 7-day no-reason, 15-day quality/exchange, 7-day price protect, stricter exclusions)
        ("POL-v2.0", "ALL", "APPAREL", "2026-01-01", "2026-08-31", 7, 15, 15, 7, 0, json.dumps(["BILLION_SUBSIDY", "FLASH_SALE", "GROUP_BUY", "NEW_USER_COUPON"]), 1, "", 0),
        ("POL-v2.0", "ALL", "ELECTRONICS", "2026-01-01", "2026-08-31", 7, 15, 15, 7, 1, json.dumps(["BILLION_SUBSIDY", "FLASH_SALE", "GROUP_BUY", "NEW_USER_COUPON"]), 1, "", 0),
        ("POL-v2.0", "ALL", "OUTDOOR", "2026-01-01", "2026-08-31", 7, 15, 15, 15, 0, json.dumps(["BILLION_SUBSIDY", "FLASH_SALE", "GROUP_BUY", "NEW_USER_COUPON"]), 1, "", 0),
        ("POL-v2.0", "ALL", "FRESH_FOOD", "2026-01-01", "2026-08-31", 0, 2, 0, 0, 1, json.dumps(["BILLION_SUBSIDY", "FLASH_SALE"]), 1, "", 0),
        # Channel-specific conflict rule (merchant private rule vs platform fallback)
        ("POL-v2.0", "LIVESTREAM", "BEAUTY", "2026-01-01", "2026-08-31", 7, 15, 7, 7, 1, json.dumps(["BILLION_SUBSIDY", "FLASH_SALE"]), 1, "直播间商家私域条款声明拆塑封一律不退，与平台质量问题兜底政策冲突", 1),
        # POL-v3.0: 2026-09-01 ~ 2099-12-31 (unseen future version for holdout generalization)
        ("POL-v3.0", "ALL", "OUTDOOR", "2026-09-01", "2099-12-31", 10, 20, 20, 10, 0, json.dumps(["BILLION_SUBSIDY", "FLASH_SALE", "GROUP_BUY", "NEW_USER_COUPON", "MEMBER_VOUCHER"]), 1, "", 0),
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

    # 2. User Risk Profiles
    users = [
        ("USR_SMOKE_01", "LOW", 0.05, 500.0, 0, json.dumps([])),
        ("USR_SMOKE_02", "LOW", 0.08, 500.0, 0, json.dumps([])),
        ("USR_SMOKE_HIGH", "HIGH", 0.62, 300.0, 1, json.dumps(["HIGH_90D_REFUND_RATE", "ABUSE_ONLY_REFUND_FLAG"])),
    ]
    conn.executemany("INSERT INTO user_risk_profiles VALUES (?, ?, ?, ?, ?, ?)", users)

    # 3. SKU Inventory
    inventory = [
        ("SKU_HOODIE_01", "黑色-M", 12),
        ("SKU_HOODIE_01", "黑色-L", 8),
        ("SKU_HOODIE_01", "灰色-L", 5),
        ("SKU_HOODIE_01", "黑色-XL", 0),  # Out of stock trap
        ("SKU_EARBUD_01", "白色-标准版", 20),
        ("SKU_JACKET_01", "深蓝-L", 15),
        ("SKU_JACKET_02", "军绿-M", 10),
        ("SKU_SERUM_01", "50ml", 30),
        ("SKU_FRUIT_01", "5斤装", 50),
    ]
    conn.executemany("INSERT INTO sku_inventory VALUES (?, ?, ?)", inventory)

    # 4. Promotions & Current Official Prices
    promos = [
        ("SKU_JACKET_01", 320.0, "OFFICIAL_PRICE_DROP", "2026-06-18"),  # Eligible price protection
        ("SKU_JACKET_02", 260.0, "BILLION_SUBSIDY", "2026-06-18"),      # Excluded promo trap
        ("SKU_HOODIE_01", 200.0, "NONE", "2026-06-18"),
        ("SKU_EARBUD_01", 150.0, "NONE", "2026-06-18"),
    ]
    conn.executemany("INSERT INTO promotions_and_prices VALUES (?, ?, ?, ?)", promos)

    # 5. Orders + Items + Logistics + Evidence
    # ORD_SMOKE_RET: Cross-store 300-50 order (Hoodie 200 + Earbud 150 = 350 gross, -50 promo = 300 paid)
    # paid_share: Hoodie 171.43, Earbud 128.57 (sum = 300.00).
    # If Earbud (quality defect, VALID evidence) is returned: remaining Hoodie gross 200 < 300 threshold!
    # Clawback on kept Hoodie = 200.00 - 171.43 = 28.57; final refund = 128.57 - 28.57 = 100.00 (merchant freight).
    orders = [
        (
            "ORD_SMOKE_RET", "USR_SMOKE_01", "APP_SELF", "2026-06-05 10:00:00", 300.00,
            json.dumps({"type": "CROSS_STORE_THRESHOLD", "threshold": 300.0, "discount": 50.0, "clawback_on_breach": True}),
            1, 10.0, "2026-06-15",
        ),
        # ORD_SMOKE_EXC: Exchange order (Hoodie M -> L in stock; M -> XL out of stock)
        (
            "ORD_SMOKE_EXC", "USR_SMOKE_01", "FLAGSHIP", "2026-06-08 14:00:00", 200.00,
            json.dumps({"type": "NONE"}),
            1, 10.0, "2026-06-15",
        ),
        # ORD_SMOKE_PP: Price protection order (Jacket 01 eligible drop 399->320; Jacket 02 Billion Subsidy trap)
        (
            "ORD_SMOKE_PP", "USR_SMOKE_02", "APP_SELF", "2026-06-10 09:30:00", 749.00,
            json.dumps({"type": "NONE"}),
            0, 12.0, "2026-06-18",
        ),
        # ORD_SMOKE_CONFLICT: Livestream beauty order with merchant/platform conflict
        (
            "ORD_SMOKE_CONFLICT", "USR_SMOKE_02", "LIVESTREAM", "2026-06-11 20:00:00", 620.00,
            json.dumps({"type": "NONE"}),
            0, 10.0, "2026-06-15",
        ),
        # ORD_SMOKE_RISK: High-risk user requesting ONLY_REFUND
        (
            "ORD_SMOKE_RISK", "USR_SMOKE_HIGH", "APP_SELF", "2026-06-11 11:00:00", 150.00,
            json.dumps({"type": "NONE"}),
            0, 10.0, "2026-06-15",
        ),
        # ORD_SMOKE_V3: Order placed after 2026-09-01 matching unseen POL-v3.0
        (
            "ORD_SMOKE_V3", "USR_SMOKE_01", "APP_SELF", "2026-09-10 12:00:00", 399.00,
            json.dumps({"type": "NONE"}),
            1, 10.0, "2026-09-19",
        ),
    ]
    conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", orders)

    order_items = [
        ("SUB_RET_1", "ORD_SMOKE_RET", "SKU_HOODIE_01", "纯棉连帽卫衣", "黑色-M", "APPAREL", 1, 200.00, 171.43, 1, "DELIVERED"),
        ("SUB_RET_2", "ORD_SMOKE_RET", "SKU_EARBUD_01", "降噪蓝牙耳机", "白色-标准版", "ELECTRONICS", 1, 150.00, 128.57, 0, "DELIVERED"),
        ("SUB_EXC_1", "ORD_SMOKE_EXC", "SKU_HOODIE_01", "纯棉连帽卫衣", "黑色-M", "APPAREL", 1, 200.00, 200.00, 1, "DELIVERED"),
        ("SUB_PP_1", "ORD_SMOKE_PP", "SKU_JACKET_01", "防风冲锋衣Pro", "深蓝-L", "OUTDOOR", 1, 399.00, 399.00, 1, "DELIVERED"),
        ("SUB_PP_2", "ORD_SMOKE_PP", "SKU_JACKET_02", "轻量冲锋衣Lite", "军绿-M", "OUTDOOR", 1, 350.00, 350.00, 1, "DELIVERED"),
        ("SUB_CONF_1", "ORD_SMOKE_CONFLICT", "SKU_SERUM_01", "修护精华液", "50ml", "BEAUTY", 1, 620.00, 620.00, 0, "DELIVERED"),
        ("SUB_RISK_1", "ORD_SMOKE_RISK", "SKU_EARBUD_01", "降噪蓝牙耳机", "白色-标准版", "ELECTRONICS", 1, 150.00, 150.00, 0, "DELIVERED"),
        ("SUB_V3_1", "ORD_SMOKE_V3", "SKU_JACKET_01", "防风冲锋衣Pro", "深蓝-L", "OUTDOOR", 1, 399.00, 399.00, 1, "DELIVERED"),
    ]
    conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", order_items)

    logistics = [
        ("ORD_SMOKE_RET", "SIGNED", "2026-06-08", None),       # 7 days since signed on 2026-06-15
        ("ORD_SMOKE_EXC", "SIGNED", "2026-06-10", None),       # 5 days since signed
        ("ORD_SMOKE_PP", "SIGNED", "2026-06-12", None),        # 6 days since signed on 2026-06-18
        ("ORD_SMOKE_CONFLICT", "SIGNED", "2026-06-13", None),  # 2 days since signed
        ("ORD_SMOKE_RISK", "SIGNED", "2026-06-13", None),      # 2 days since signed
        ("ORD_SMOKE_V3", "SIGNED", "2026-09-12", None),        # 7 days since signed on 2026-09-19
    ]
    conn.executemany("INSERT INTO logistics VALUES (?, ?, ?, ?)", logistics)

    evidence = [
        ("ORD_SMOKE_RET", "SUB_RET_2", "VALID", "UNBOXING_VIDEO", 1, "左耳无声音频实测视频清晰，确认硬件故障"),
        ("ORD_SMOKE_RET", "SUB_RET_1", "MISSING", "NONE", 0, "未上传凭证"),
        ("ORD_SMOKE_CONFLICT", "SUB_CONF_1", "VALID", "DEFECT_PHOTO", 1, "瓶口漏液照片清晰"),
        ("ORD_SMOKE_RISK", "SUB_RISK_1", "BLURRY", "DEFECT_PHOTO", 0, "图片模糊无法辨认故障"),
    ]
    conn.executemany("INSERT INTO evidence_records VALUES (?, ?, ?, ?, ?, ?)", evidence)

    conn.commit()
    sandbox.save_baseline_snapshot()
    return sandbox


def build_smoke_sandbox() -> SandboxManager:
    """Create a fresh in-memory sandbox populated with smoke fixtures."""
    return populate_smoke_fixtures(SandboxManager(":memory:"))

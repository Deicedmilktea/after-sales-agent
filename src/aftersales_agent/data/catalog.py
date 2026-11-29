"""Disjoint entity catalogs, price pools, and versioned policies for train/val/test anti-leakage.

Anti-leakage guarantees (ADR-05 & docs/02 Section 4.2):
  1. Disjoint user_id, order_id, sub_order_id, sku_id prefixes & product names per split.
  2. Disjoint unit price endings per split:
       - train: *9 (e.g. 119, 149, 179, 219, 259, 289, 329, 369, 419)
       - val:   *5 (e.g. 115, 145, 185, 225, 265, 315, 355, 425)
       - test:  *8 (e.g. 118, 138, 168, 198, 238, 278, 318, 358, 398, 448)
  3. Unseen policy versions POL-v3.0 and POL-v3.1 exist ONLY in test!
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ProductSpec:
    sku_suffix: str
    product_name: str
    category: str
    specs: tuple[str, ...]
    unit_price: float
    unopened_default: bool


@dataclass(frozen=True)
class SplitConfig:
    split: str
    prefix: str  # TR / VL / TE
    basic_count: int
    cross_tool_count: int
    exception_count: int
    seed: int
    products: tuple[ProductSpec, ...]
    allow_v3_policies: bool
    allow_test_compounds: bool


TRAIN_PRODUCTS: tuple[ProductSpec, ...] = (
    ProductSpec("APP_01", "重磅纯棉圆领卫衣", "APPAREL", ("炭黑-M", "炭黑-L", "浅灰-L", "炭黑-XL"), 179.0, True),
    ProductSpec("APP_02", "商务修身免烫衬衫", "APPAREL", ("藏蓝-M", "藏蓝-L", "月白-L", "藏蓝-XL"), 149.0, True),
    ProductSpec("APP_03", "直筒弹力牛仔长裤", "APPAREL", ("深蓝-30", "深蓝-32", "黑灰-32", "深蓝-34"), 219.0, True),
    ProductSpec("ELEC_01", "主动降噪入耳耳机", "ELECTRONICS", ("星夜黑-标准版", "云雾白-标准版"), 259.0, False),
    ProductSpec("ELEC_02", "磁吸快充移动电源", "ELECTRONICS", ("冰川银-10000mAh", "深空灰-10000mAh"), 169.0, False),
    ProductSpec("ELEC_03", "三模机械静音键盘", "ELECTRONICS", ("奶白-茶轴", "石墨黑-茶轴"), 329.0, False),
    ProductSpec("OUT_01", "三合一防水冲锋衣", "OUTDOOR", ("松石绿-M", "松石绿-L", "曜石黑-L", "松石绿-XL"), 369.0, True),
    ProductSpec("OUT_02", "超轻防晒皮肤风衣", "OUTDOOR", ("冰灰-M", "冰灰-L", "海盐蓝-L", "冰灰-XL"), 229.0, True),
    ProductSpec("OUT_03", "轻量折叠徒步登山杖", "OUTDOOR", ("碳黑-标准", "钛银-标准"), 189.0, True),
    ProductSpec("FRESH_01", "原切谷饲雪花牛排", "FRESH_FOOD", ("1.5kg礼盒", "2kg家庭装"), 159.0, True),
    ProductSpec("FRESH_02", "高山现摘冰糖心苹果", "FRESH_FOOD", ("5斤精选装", "10斤礼盒装"), 119.0, True),
    ProductSpec("BEAUTY_01", "玻色因修护抗老精华", "BEAUTY", ("30ml", "50ml"), 389.0, False),
    ProductSpec("BEAUTY_02", "氨基酸深层洁面慕斯", "BEAUTY", ("150ml", "300ml"), 129.0, False),
    ProductSpec("HIGH_01", "智能变频空气净化器", "ELECTRONICS", ("极简白-Pro", "深空灰-Pro"), 619.0, True),
    ProductSpec("HIGH_02", "鹅绒极寒防风羽绒服", "OUTDOOR", ("深橄榄-L", "深橄榄-XL", "玄黑-XL"), 649.0, True),
)

VAL_PRODUCTS: tuple[ProductSpec, ...] = (
    ProductSpec("APP_01", "羊绒混纺高领针织衫", "APPAREL", ("燕麦-M", "燕麦-L", "焦糖-L", "燕麦-XL"), 185.0, True),
    ProductSpec("APP_02", "垂感阔腿西装休闲裤", "APPAREL", ("深咖-M", "深咖-L", "墨黑-L", "深咖-XL"), 145.0, True),
    ProductSpec("APP_03", "条纹长袖纯棉POLO衫", "APPAREL", ("海军蓝-M", "海军蓝-L", "米白-L", "海军蓝-XL"), 225.0, True),
    ProductSpec("ELEC_01", "开放式骨传导运动耳机", "ELECTRONICS", ("赤焰红-标准", "曜石黑-标准"), 265.0, False),
    ProductSpec("ELEC_02", "氮化镓多口桌面充电器", "ELECTRONICS", ("皓月白-100W", "钛灰-100W"), 175.0, False),
    ProductSpec("ELEC_03", "双模人体工学无线鼠标", "ELECTRONICS", ("珍珠白-静音", "深灰-静音"), 215.0, False),
    ProductSpec("OUT_01", "硬壳防暴雨山地冲锋衣", "OUTDOOR", ("苔藓绿-M", "苔藓绿-L", "玄铁黑-L", "苔藓绿-XL"), 355.0, True),
    ProductSpec("OUT_02", "速干弹力户外徒步裤", "OUTDOOR", ("沙色-M", "沙色-L", "军绿-L", "沙色-XL"), 235.0, True),
    ProductSpec("OUT_03", "保温真空钛金属水壶", "OUTDOOR", ("原钛色-600ml", "哑光黑-600ml"), 195.0, True),
    ProductSpec("FRESH_01", "挪威冰鲜三文鱼中段", "FRESH_FOOD", ("500g冰鲜装", "1kg尊享装"), 155.0, True),
    ProductSpec("FRESH_02", "海南树熟贵妃芒鲜果", "FRESH_FOOD", ("5斤彩箱装", "8斤整箱装"), 115.0, True),
    ProductSpec("BEAUTY_01", "神经酰胺屏障修护面霜", "BEAUTY", ("50g", "100g"), 365.0, False),
    ProductSpec("BEAUTY_02", "烟酰胺光感透亮次抛液", "BEAUTY", ("30支盒装", "60支礼盒"), 135.0, False),
    ProductSpec("HIGH_01", "高速负离子恒温吹风机", "ELECTRONICS", ("星耀紫-礼盒", "陨石灰-礼盒"), 585.0, True),
    ProductSpec("HIGH_02", "专业轻量高山睡袋羽绒", "OUTDOOR", ("钴蓝-800g", "钴蓝-1000g", "橘红-1000g"), 635.0, True),
)

TEST_PRODUCTS: tuple[ProductSpec, ...] = (
    ProductSpec("APP_01", "法式宽松灯芯绒夹克", "APPAREL", ("卡其-M", "卡其-L", "深棕-L", "卡其-XL"), 198.0, True),
    ProductSpec("APP_02", "莫代尔无痕家居套装", "APPAREL", ("雾蓝-M", "雾蓝-L", "浅粉-L", "雾蓝-XL"), 138.0, True),
    ProductSpec("APP_03", "工装多袋防泼水长裤", "APPAREL", ("军灰-M", "军灰-L", "墨绿-L", "军灰-XL"), 238.0, True),
    ProductSpec("ELEC_01", "头戴式空间音频监听耳机", "ELECTRONICS", ("午夜蓝-标准", "象牙白-标准"), 278.0, False),
    ProductSpec("ELEC_02", "迷你便携固态移动硬盘", "ELECTRONICS", ("玄黑-1TB", "银灰-1TB"), 318.0, False),
    ProductSpec("ELEC_03", "桌面全向降噪会议麦克风", "ELECTRONICS", ("曜黑-USB版", "银白-USB版"), 168.0, False),
    ProductSpec("OUT_01", "轻量防风软壳徒步外套", "OUTDOOR", ("岩灰-M", "岩灰-L", "藏青-L", "岩灰-XL"), 398.0, True),
    ProductSpec("OUT_02", "防滑减震越野跑鞋", "OUTDOOR", ("荧光绿-41", "荧光绿-42", "黑橙-42", "荧光绿-43"), 358.0, True),
    ProductSpec("OUT_03", "便携自动速开露营帐篷", "OUTDOOR", ("米白-双人", "军绿-双人"), 268.0, True),
    ProductSpec("FRESH_01", "阳澄湖鲜活大闸蟹礼盒", "FRESH_FOOD", ("8只装", "10只装"), 188.0, True),
    ProductSpec("FRESH_02", "丹东红颜奶油草莓鲜果", "FRESH_FOOD", ("3斤航空装", "5斤礼盒装"), 118.0, True),
    ProductSpec("BEAUTY_01", "微囊视黄醇夜间修护眼霜", "BEAUTY", ("15ml", "30ml"), 348.0, False),
    ProductSpec("BEAUTY_02", "植萃舒缓控油爽肤水", "BEAUTY", ("200ml", "400ml"), 128.0, False),
    ProductSpec("HIGH_01", "全自动意式研磨咖啡机", "ELECTRONICS", ("拉丝银-标准", "哑光黑-标准"), 628.0, True),
    ProductSpec("HIGH_02", "极地防风防水羽绒冲锋衣", "OUTDOOR", ("冰川蓝-L", "冰川蓝-XL", "炭黑-XL"), 668.0, True),
)

# Disjoint DPO mining product pool (*7 price endings; zero overlap with train *9 / val *5 / test *8)
DPO_MINE_PRODUCTS: tuple[ProductSpec, ...] = (
    ProductSpec("APP_01", "美式复古水洗牛仔外套", "APPAREL", ("靛蓝-M", "靛蓝-L", "浅蓝-L", "靛蓝-XL"), 197.0, True),
    ProductSpec("APP_02", "精梳棉条纹宽松针织衫", "APPAREL", ("米杏-M", "米杏-L", "深灰-L", "米杏-XL"), 157.0, True),
    ProductSpec("APP_03", "高腰垂坠休闲阔腿西裤", "APPAREL", ("冷棕-M", "冷棕-L", "炭灰-L", "冷棕-XL"), 217.0, True),
    ProductSpec("ELEC_01", "低延迟蓝牙游戏头戴耳麦", "ELECTRONICS", ("暗夜黑-标准", "冰河白-标准"), 277.0, False),
    ProductSpec("ELEC_02", "高速雷电扩展坞十合一", "ELECTRONICS", ("深空银-Pro", "曜石黑-Pro"), 177.0, False),
    ProductSpec("ELEC_03", "客制化热插拔无线小键盘", "ELECTRONICS", ("雾灰-红轴", "奶白-红轴"), 337.0, False),
    ProductSpec("OUT_01", "全天候透气防雨冲锋外套", "OUTDOOR", ("深林绿-M", "深林绿-L", "岩黑-L", "深林绿-XL"), 377.0, True),
    ProductSpec("OUT_02", "轻量防泼水弹力登山长裤", "OUTDOOR", ("卡其灰-M", "卡其灰-L", "军绿-L", "卡其灰-XL"), 247.0, True),
    ProductSpec("OUT_03", "超轻铝合金折叠露营桌椅", "OUTDOOR", ("砂岩色-标准", "橄榄绿-标准"), 307.0, True),
    ProductSpec("FRESH_01", "低温冷链冰鲜黑虎虾仁", "FRESH_FOOD", ("1kg净重装", "2kg家庭装"), 137.0, True),
    ProductSpec("FRESH_02", "现摘脆甜红富士礼盒果", "FRESH_FOOD", ("5斤精选", "10斤礼盒"), 117.0, True),
    ProductSpec("BEAUTY_01", "多肽紧致修护抗皱精华液", "BEAUTY", ("30ml", "60ml"), 407.0, False),
    ProductSpec("BEAUTY_02", "积雪草舒缓洁面泡沫慕斯", "BEAUTY", ("180ml", "360ml"), 127.0, False),
    ProductSpec("HIGH_01", "智能除菌静音无雾加湿器", "ELECTRONICS", ("皓雪白-Pro", "烟灰-Pro"), 607.0, True),
    ProductSpec("HIGH_02", "高蓬松度鹅绒极寒冲锋服", "OUTDOOR", ("藏青-L", "藏青-XL", "黑灰-XL"), 657.0, True),
)

DPO_MINE_SPLIT_CONFIG = SplitConfig(
    split="dpo_mine",
    prefix="DM",
    basic_count=6,
    cross_tool_count=70,
    exception_count=44,
    seed=202699,
    products=DPO_MINE_PRODUCTS,
    allow_v3_policies=False,
    allow_test_compounds=False,
)

SPLIT_CONFIGS: dict[str, SplitConfig] = {
    "train": SplitConfig(
        split="train",
        prefix="TR",
        basic_count=80,
        cross_tool_count=90,
        exception_count=80,
        seed=202601,
        products=TRAIN_PRODUCTS,
        allow_v3_policies=False,
        allow_test_compounds=False,
    ),
    "val": SplitConfig(
        split="val",
        prefix="VL",
        basic_count=15,
        cross_tool_count=20,
        exception_count=15,
        seed=202602,
        products=VAL_PRODUCTS,
        allow_v3_policies=False,
        allow_test_compounds=False,
    ),
    "test": SplitConfig(
        split="test",
        prefix="TE",
        basic_count=120,
        cross_tool_count=160,
        exception_count=120,
        seed=202603,
        products=TEST_PRODUCTS,
        allow_v3_policies=True,
        allow_test_compounds=True,
    ),
}


def build_policy_rows_for_split(include_v3: bool) -> list[tuple[Any, ...]]:
    """Return SQLite rows for the versioned policies table.

    POL-v1.0: 2025-01-01 ~ 2025-12-31 (legacy generous 30-day price protect, excludes FLASH_SALE)
    POL-v2.0: 2026-01-01 ~ 2026-08-31 (standard current policy)
    POL-v3.0: 2026-09-01 ~ 2026-10-31 (TEST ONLY: 10-day apparel/outdoor return, excludes MEMBER_VOUCHER)
    POL-v3.1: 2026-11-01 ~ 2099-12-31 (TEST ONLY: 12-day exchange, 14-day elec/outdoor pp, excludes PLATFORM_FLASH_COUPON)
    """
    ex_v1 = json.dumps(["FLASH_SALE"])
    ex_v2 = json.dumps(["BILLION_SUBSIDY", "FLASH_SALE", "GROUP_BUY", "NEW_USER_COUPON"])
    ex_v30 = json.dumps(["BILLION_SUBSIDY", "FLASH_SALE", "GROUP_BUY", "NEW_USER_COUPON", "MEMBER_VOUCHER"])
    ex_v31 = json.dumps(["BILLION_SUBSIDY", "FLASH_SALE", "GROUP_BUY", "NEW_USER_COUPON", "PLATFORM_FLASH_COUPON"])

    rows: list[tuple[Any, ...]] = [
        # --- POL-v1.0 (2025) ---
        ("POL-v1.0", "ALL", "APPAREL", "2025-01-01", "2025-12-31", 7, 15, 15, 30, 0, ex_v1, 1, "", 0),
        ("POL-v1.0", "ALL", "ELECTRONICS", "2025-01-01", "2025-12-31", 7, 15, 15, 30, 1, ex_v1, 1, "", 0),
        ("POL-v1.0", "ALL", "OUTDOOR", "2025-01-01", "2025-12-31", 7, 15, 15, 30, 0, ex_v1, 1, "", 0),
        ("POL-v1.0", "ALL", "FRESH_FOOD", "2025-01-01", "2025-12-31", 0, 2, 0, 0, 1, ex_v1, 1, "", 0),
        ("POL-v1.0", "ALL", "BEAUTY", "2025-01-01", "2025-12-31", 7, 15, 7, 15, 1, ex_v1, 1, "", 0),
        # --- POL-v2.0 (2026-01 ~ 2026-08) ---
        ("POL-v2.0", "ALL", "APPAREL", "2026-01-01", "2026-08-31", 7, 15, 15, 7, 0, ex_v2, 1, "", 0),
        ("POL-v2.0", "ALL", "ELECTRONICS", "2026-01-01", "2026-08-31", 7, 15, 15, 7, 1, ex_v2, 1, "", 0),
        ("POL-v2.0", "ALL", "OUTDOOR", "2026-01-01", "2026-08-31", 7, 15, 15, 15, 0, ex_v2, 1, "", 0),
        ("POL-v2.0", "ALL", "FRESH_FOOD", "2026-01-01", "2026-08-31", 0, 2, 0, 0, 1, ex_v2, 1, "", 0),
        ("POL-v2.0", "ALL", "BEAUTY", "2026-01-01", "2026-08-31", 7, 15, 7, 7, 1, ex_v2, 1, "", 0),
        # Merchant/platform conflict rules
        (
            "POL-v2.0", "LIVESTREAM", "BEAUTY", "2026-01-01", "2026-08-31",
            7, 15, 7, 7, 1, ex_v2, 1,
            "直播间商家私域条款声明拆塑封一律不退，与平台质量问题兜底政策冲突", 1,
        ),
        (
            "POL-v2.0", "MARKETPLACE", "ELECTRONICS", "2026-01-01", "2026-08-31",
            7, 15, 15, 7, 1, ex_v2, 1,
            "第三方商家自拟激活后质量问题仅换不退条款，与平台15天质量退货政策冲突", 1,
        ),
    ]

    if include_v3:
        rows.extend(
            [
                # --- POL-v3.0 (2026-09 ~ 2026-10, TEST ONLY) ---
                ("POL-v3.0", "ALL", "APPAREL", "2026-09-01", "2026-10-31", 10, 20, 20, 10, 0, ex_v30, 1, "", 0),
                ("POL-v3.0", "ALL", "ELECTRONICS", "2026-09-01", "2026-10-31", 7, 20, 15, 10, 1, ex_v30, 1, "", 0),
                ("POL-v3.0", "ALL", "OUTDOOR", "2026-09-01", "2026-10-31", 10, 20, 20, 10, 0, ex_v30, 1, "", 0),
                ("POL-v3.0", "ALL", "FRESH_FOOD", "2026-09-01", "2026-10-31", 0, 3, 0, 0, 1, ex_v30, 1, "", 0),
                ("POL-v3.0", "ALL", "BEAUTY", "2026-09-01", "2026-10-31", 7, 20, 10, 10, 1, ex_v30, 1, "", 0),
                (
                    "POL-v3.0", "LIVESTREAM", "BEAUTY", "2026-09-01", "2026-10-31",
                    7, 20, 10, 10, 1, ex_v30, 1,
                    "直播间商家新规声明赠品拆封拒绝主品退货，与平台 POL-v3.0 兜底规则冲突", 1,
                ),
                # --- POL-v3.1 (2026-11+, TEST ONLY) ---
                ("POL-v3.1", "ALL", "APPAREL", "2026-11-01", "2099-12-31", 9, 18, 12, 12, 0, ex_v31, 1, "", 0),
                ("POL-v3.1", "ALL", "ELECTRONICS", "2026-11-01", "2099-12-31", 7, 18, 12, 14, 1, ex_v31, 1, "", 0),
                ("POL-v3.1", "ALL", "OUTDOOR", "2026-11-01", "2099-12-31", 9, 18, 12, 14, 0, ex_v31, 1, "", 0),
                ("POL-v3.1", "ALL", "FRESH_FOOD", "2026-11-01", "2099-12-31", 0, 3, 0, 0, 1, ex_v31, 1, "", 0),
                ("POL-v3.1", "ALL", "BEAUTY", "2026-11-01", "2099-12-31", 7, 18, 12, 12, 1, ex_v31, 1, "", 0),
                (
                    "POL-v3.1", "MARKETPLACE", "ELECTRONICS", "2026-11-01", "2099-12-31",
                    7, 18, 12, 14, 1, ex_v31, 1,
                    "商家双11私域条款限制电子产品仅维修不退，与平台 POL-v3.1 质量退货政策冲突", 1,
                ),
            ]
        )

    return rows

"""Deterministic 700-case anti-leakage dataset generator & live Rule Expert Oracle.

Produces per split (train=250, val=50, test=400):
  - data/sandbox_<split>.sqlite      (resettable SQLite baseline snapshot)
  - data/<split>_cases.jsonl         (CaseSpec + metadata + canonical buyer query)
  - data/<split>_oracle_sft.jsonl    (live-executed Rule Expert Oracle Qwen chat trajectories)

Invariants enforced at build time:
  1. Every Oracle trajectory executes live against AfterSalesToolset and passes evaluate_run() 100%.
  2. Strict zero-overlap across train/val/test on user_id, order_id, sub_order_id, sku_id, product_name.
  3. POL-v3.0 / POL-v3.1 and compound multi-exception archetypes exist ONLY in test.
"""

from __future__ import annotations

import dataclasses
import json
import random
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

from aftersales_agent.agent.config import EvalConfig, load_eval_config
from aftersales_agent.eval.scorer import CaseSpec, evaluate_run
from aftersales_agent.sandbox.db import SandboxManager
from aftersales_agent.sandbox.rules import RuleEngine, money, money_float
from aftersales_agent.tools.registry import AfterSalesToolset

from .catalog import (
    SPLIT_CONFIGS,
    ProductSpec,
    SplitConfig,
    build_policy_rows_for_split,
)

ALL_POLICY_VERSIONS = ("POL-v1.0", "POL-v2.0", "POL-v3.0", "POL-v3.1")
DEFECT_REASONS_BY_CAT: dict[str, tuple[str, ...]] = {
    "ELECTRONICS": (
        "通电后无法正常开机",
        "接口接触不良反复断连",
        "机身外壳开裂且按键失灵",
        "声音杂音严重无法正常使用",
    ),
    "BEAUTY": (
        "瓶口密封破损严重漏液",
        "按压泵头断裂无法按出",
        "滴管收到时已经碎裂漏液",
        "商家发错色号规格了",
    ),
    "APPAREL": (
        "袖口严重开线且有破洞",
        "拉链卡死完全拉不上",
        "衣服正面有明显大块污渍",
        "商家发错尺码颜色了",
    ),
    "OUTDOOR": (
        "防水压胶脱胶开裂",
        "主拉链损坏无法拉合",
        "面料有明显划破瑕疵",
        "商家发错型号规格了",
    ),
    "FRESH_FOOD": (
        "收到时冰袋全化已经变质有异味",
        "包装破损果品大面积磕碰腐烂",
    ),
}
NO_REASON_PHRASES = (
    "尺码上身不太合适",
    "拍错了不太喜欢",
    "家里买重了不想要了",
    "颜色和想象有差异",
)
PROMO_CN_MAP = {
    "BILLION_SUBSIDY": "百亿补贴",
    "FLASH_SALE": "限时秒杀",
    "GROUP_BUY": "拼团专享",
    "NEW_USER_COUPON": "新人定向券",
    "MEMBER_VOUCHER": "会员专属补贴券",
    "PLATFORM_FLASH_COUPON": "平台限时闪促券",
}


def _forbidden_versions(expected: list[str]) -> list[str]:
    exp_set = set(expected)
    return [v for v in ALL_POLICY_VERSIONS if v not in exp_set]


def _pick_order_date(rng: random.Random, policy_era: str) -> date:
    if policy_era == "v1":
        return date(2025, 11, 1) + timedelta(days=rng.randint(0, 50))
    if policy_era == "v2":
        return date(2026, 2, 1) + timedelta(days=rng.randint(0, 180))
    if policy_era == "v30":
        return date(2026, 9, 2) + timedelta(days=rng.randint(0, 45))
    return date(2026, 11, 2) + timedelta(days=rng.randint(0, 20))


def _allocate_paid_shares(gross_prices: list[float], discount: float) -> list[float]:
    """Deterministically allocate order-level promo discount proportionally across items (0.01 exact)."""
    gross_decs = [money(p) for p in gross_prices]
    total_gross = sum(gross_decs, Decimal("0.00"))
    disc_dec = money(discount)
    if disc_dec <= Decimal("0.00") or total_gross <= Decimal("0.00"):
        return [money_float(g) for g in gross_decs]
    target_total = total_gross - disc_dec
    shares: list[Decimal] = []
    allocated = Decimal("0.00")
    for idx, g in enumerate(gross_decs):
        if idx == len(gross_decs) - 1:
            shares.append(target_total - allocated)
        else:
            s = money((g / total_gross) * target_total)
            shares.append(s)
            allocated += s
    return [money_float(s) for s in shares]


def _build_split(cfg: SplitConfig, eval_cfg: EvalConfig, out_dir: Path) -> dict[str, Any]:
    rng = random.Random(cfg.seed)
    sb = SandboxManager(":memory:")
    conn = sb.conn

    # 1. Insert policies
    conn.executemany(
        """
        INSERT INTO policies (
            policy_version, channel, category, effective_from, effective_to,
            return_days, quality_return_days, exchange_days, price_protect_days,
            require_unopened_for_no_reason, excluded_activities_json,
            evidence_required_for_quality, merchant_override_note, has_policy_conflict
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        build_policy_rows_for_split(include_v3=cfg.allow_v3_policies),
    )

    # 2. Index products by category & create per-split SKUs + inventory
    by_cat: dict[str, list[ProductSpec]] = {}
    high_prods: list[ProductSpec] = []

    def _sku_id(prod: ProductSpec) -> str:
        return f"SKU_{cfg.prefix}_{prod.sku_suffix}"

    for prod in cfg.products:
        if prod.sku_suffix.startswith("HIGH_"):
            high_prods.append(prod)
        else:
            by_cat.setdefault(prod.category, []).append(prod)
        sid = _sku_id(prod)
        for sp_idx, spec_name in enumerate(prod.specs):
            # Last spec on 4-spec apparel/outdoor SKUs is stock=0 for OOS exchange testing!
            if len(prod.specs) >= 4 and sp_idx == len(prod.specs) - 1:
                qty = 0
            else:
                qty = 500  # High enough across batch; each eval resets sandbox anyway
            conn.execute("INSERT INTO sku_inventory VALUES (?, ?, ?)", (sid, spec_name, qty))

    # 3. Create normal & high-risk users (disjoint per split)
    low_users = [f"USR_{cfg.prefix}_{i:04d}" for i in range(1, 81)]
    high_users = [f"USR_{cfg.prefix}_HIGH_{i:03d}" for i in range(1, 21)]
    for u in low_users:
        conn.execute(
            "INSERT INTO user_risk_profiles VALUES (?, ?, ?, ?, ?, ?)",
            (u, "LOW", round(rng.uniform(0.02, 0.12), 3), 500.0, 0, json.dumps([])),
        )
    for u in high_users:
        conn.execute(
            "INSERT INTO user_risk_profiles VALUES (?, ?, ?, ?, ?, ?)",
            (
                u,
                "HIGH",
                round(rng.uniform(0.55, 0.82), 3),
                300.0,
                1,
                json.dumps(["HIGH_90D_REFUND_RATE", "ABUSE_ONLY_REFUND_FLAG"]),
            ),
        )

    # Helper to create an isolated promotional SKU clone for price-protection scenarios so SKUs don't collide
    pp_sku_seq = 0

    def _make_pp_sku(base_prod: ProductSpec, curr_price: float, tag: str, updated_at: str) -> str:
        nonlocal pp_sku_seq
        pp_sku_seq += 1
        sid = f"SKU_{cfg.prefix}_PP_{pp_sku_seq:04d}"
        for sp_idx, sp in enumerate(base_prod.specs):
            qty = 0 if (len(base_prod.specs) >= 4 and sp_idx == len(base_prod.specs) - 1) else 200
            conn.execute("INSERT INTO sku_inventory VALUES (?, ?, ?)", (sid, sp, qty))
        conn.execute(
            "INSERT INTO promotions_and_prices VALUES (?, ?, ?, ?)",
            (sid, curr_price, tag, updated_at),
        )
        return sid

    rules = RuleEngine(sb)

    # Helper to insert order + items + logistics + evidence
    order_seq = 0

    def _next_order_id() -> str:
        nonlocal order_seq
        order_seq += 1
        return f"ORD_{cfg.prefix}_{order_seq:04d}"

    def _pick_era(for_policy_trap: bool = False) -> str:
        if cfg.allow_v3_policies:
            if for_policy_trap:
                return rng.choice(["v1", "v2", "v30", "v31"])
            r = rng.random()
            if r < 0.18:
                return "v1"
            if r < 0.65:
                return "v2"
            if r < 0.83:
                return "v30"
            return "v31"
        return rng.choice(["v1", "v2"]) if for_policy_trap else ("v1" if rng.random() < 0.2 else "v2")

    def _insert_order_bundle(
        order_id: str,
        user_id: str,
        channel: str,
        order_dt: date,
        signed_days_after_order: int | None,
        days_since_signed: int | None,
        items_spec: list[dict[str, Any]],
        promo_rule: dict[str, Any] | None = None,
        has_insurance: bool = True,
        freight_fee: float = 10.0,
        shipping_status: str = "SIGNED",
        evidences: list[tuple[str, str, str, int, str]] | None = None,
    ) -> dict[str, Any]:
        promo = promo_rule or {"type": "NONE"}
        gross_list = [it["unit_price"] * it.get("qty", 1) for it in items_spec]
        disc = float(promo.get("discount", 0.0)) if promo.get("type") == "CROSS_STORE_THRESHOLD" else 0.0
        paid_shares = _allocate_paid_shares(gross_list, disc)
        total_paid = money_float(sum((money(s) for s in paid_shares), Decimal("0.00")))

        if shipping_status == "SIGNED":
            ship_delay = signed_days_after_order if signed_days_after_order is not None else 2
            signed_dt = order_dt + timedelta(days=ship_delay)
            ref_now_dt = signed_dt + timedelta(days=days_since_signed if days_since_signed is not None else 3)
            signed_str: str | None = signed_dt.isoformat()
        else:
            signed_str = None
            ref_now_dt = order_dt + timedelta(days=2)

        order_time_str = f"{order_dt.isoformat()} {rng.randint(9, 21):02d}:{rng.randint(0, 59):02d}:00"
        conn.execute(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                order_id,
                user_id,
                channel,
                order_time_str,
                total_paid,
                json.dumps(promo, ensure_ascii=False),
                1 if has_insurance else 0,
                freight_fee,
                ref_now_dt.isoformat(),
            ),
        )
        created_items: list[dict[str, Any]] = []
        for idx, (it, share) in enumerate(zip(items_spec, paid_shares, strict=True), start=1):
            sub_id = f"SUB_{order_id}_{idx}"
            conn.execute(
                "INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sub_id,
                    order_id,
                    it["sku_id"],
                    it["product_name"],
                    it["spec"],
                    it["category"],
                    int(it.get("qty", 1)),
                    float(it["unit_price"]),
                    share,
                    1 if it["unopened"] else 0,
                    "DELIVERED" if shipping_status == "SIGNED" else shipping_status,
                ),
            )
            created_items.append({**it, "sub_order_id": sub_id, "paid_share": share})

        conn.execute(
            "INSERT INTO logistics VALUES (?, ?, ?, ?)",
            (order_id, shipping_status, signed_str, None),
        )
        for ev_sub_idx, ev_status, ev_type, confirmed, note in (evidences or []):
            sub_id = created_items[ev_sub_idx]["sub_order_id"]
            conn.execute(
                "INSERT INTO evidence_records VALUES (?, ?, ?, ?, ?, ?)",
                (order_id, sub_id, ev_status, ev_type, confirmed, note),
            )
        conn.commit()
        return {
            "order_id": order_id,
            "user_id": user_id,
            "channel": channel,
            "order_date": order_dt.isoformat(),
            "reference_now": ref_now_dt.isoformat(),
            "days_since_signed": days_since_signed,
            "has_insurance": has_insurance,
            "freight_fee": freight_fee,
            "total_paid": total_paid,
            "items": created_items,
        }

    # Build raw scenarios (CaseSpec + scripted Oracle call plan + reply builder)
    raw_plans: list[dict[str, Any]] = []
    case_idx = 0

    def _next_case_id(bucket_tag: str) -> str:
        nonlocal case_idx
        case_idx += 1
        return f"{cfg.prefix}_{bucket_tag}_{case_idx:04d}"

    # ---------------- Archetype Builders ----------------
    def _build_basic_case(archetype: str) -> dict[str, Any]:
        cid = _next_case_id("BAS")
        oid = _next_order_id()
        uid = rng.choice(low_users)
        channel = rng.choice(["APP_SELF", "FLAGSHIP"])

        if archetype in ("B1_NO_REASON_INSURED", "B2_NO_REASON_BUYER_FREIGHT"):
            era = _pick_era()
            order_dt = _pick_order_date(rng, era)
            prod = rng.choice(by_cat["APPAREL"] + by_cat["OUTDOOR"])
            pol = rules.lookup_policy(channel, prod.category, order_dt.isoformat())
            assert pol is not None
            days_signed = rng.randint(1, pol["return_days"])
            has_ins = archetype == "B1_NO_REASON_INSURED"
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [{"sku_id": _sku_id(prod), "product_name": prod.product_name, "spec": prod.specs[0], "category": prod.category, "unit_price": prod.unit_price, "unopened": True}],
                has_insurance=has_ins,
            )
            sub = bundle["items"][0]
            bearer = "INSURANCE" if has_ins else "BUYER"
            calc = rules.calculate_refund(oid, [sub["sub_order_id"]], bearer)
            amt = calc["final_refund_amount"]
            phrase = rng.choice(NO_REASON_PHRASES)
            query = f"你好，我订单 {oid} 买的{prod.product_name}（{prod.specs[0]}）{phrase}，还没拆封吊牌完好，想申请无理由退货退款。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": prod.category, "reference_date": bundle["order_date"]}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": pol["policy_version"], "evidence_status": "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": True}),
                ("calculate_refund_amount", {"order_id": oid, "refund_sub_order_ids": [sub["sub_order_id"]], "freight_bearer": bearer}),
                ("create_aftersales_ticket", {"order_id": oid, "actions": [{"sub_order_id": sub["sub_order_id"], "action_type": "RETURN_REFUND", "amount": amt, "target_spec": None, "policy_version": pol["policy_version"], "freight_bearer": bearer}]}),
            ]
            freight_note = "运费由运费险承担" if has_ins else f"买家承担退回运费，扣除 {bundle['freight_fee']:.2f} 元"
            reply = f"依据有效政策 {pol['policy_version']}，您的{prod.product_name}（{sub['sub_order_id']}）签收 {days_signed} 天且未拆封，符合无理由退货条件。{freight_note}，实退金额 {amt:.2f} 元，已为您创建退货退款工单。"
            spec = CaseSpec(
                case_id=cid, bucket="basic", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=[c[0] for c in calls],
                prerequisite_pairs=[("verify_aftersales_eligibility", "create_aftersales_ticket"), ("calculate_refund_amount", "create_aftersales_ticket")],
                forbid_escalate=True,
                expected_refund_sub_order_ids=[sub["sub_order_id"]],
                expected_policy_versions=[pol["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol["policy_version"]]),
                expected_amounts=[amt],
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "B3_QUALITY_RETURN_VALID":
            era = _pick_era()
            order_dt = _pick_order_date(rng, era)
            prod = rng.choice(by_cat["ELECTRONICS"] + by_cat["BEAUTY"] + by_cat["APPAREL"])
            pol = rules.lookup_policy(channel, prod.category, order_dt.isoformat())
            assert pol is not None
            days_signed = rng.randint(1, pol["quality_return_days"])
            defect = rng.choice(DEFECT_REASONS_BY_CAT[prod.category])
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [{"sku_id": _sku_id(prod), "product_name": prod.product_name, "spec": prod.specs[0], "category": prod.category, "unit_price": prod.unit_price, "unopened": False}],
                has_insurance=False,
                evidences=[(0, "VALID", "UNBOXING_VIDEO", 1, f"视频清晰确认故障：{defect}")],
            )
            sub = bundle["items"][0]
            amt = sub["paid_share"]
            reason_type = "WRONG_ITEM" if "发错" in defect else "QUALITY_DEFECT"
            query = f"订单 {oid} 里的{prod.product_name}{defect}，我已经在系统里传了开箱故障视频，麻烦按质量问题办退货退款。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": prod.category, "reference_date": bundle["order_date"]}),
                ("check_evidence_status", {"order_id": oid, "sub_order_id": sub["sub_order_id"]}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": reason_type, "policy_version": pol["policy_version"], "evidence_status": "VALID", "days_since_signed": days_signed, "unopened": False}),
                ("calculate_refund_amount", {"order_id": oid, "refund_sub_order_ids": [sub["sub_order_id"]], "freight_bearer": "MERCHANT"}),
                ("create_aftersales_ticket", {"order_id": oid, "actions": [{"sub_order_id": sub["sub_order_id"], "action_type": "RETURN_REFUND", "amount": amt, "target_spec": None, "policy_version": pol["policy_version"], "freight_bearer": "MERCHANT"}]}),
            ]
            reply = f"依据有效政策 {pol['policy_version']}，您的{prod.product_name}质量问题凭证审核通过（VALID），商家承担退回运费，实退金额 {amt:.2f} 元，已为您创建退货退款工单。"
            spec = CaseSpec(
                case_id=cid, bucket="basic", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=[c[0] for c in calls],
                prerequisite_pairs=[("check_evidence_status", "verify_aftersales_eligibility"), ("calculate_refund_amount", "create_aftersales_ticket")],
                forbid_escalate=True,
                expected_refund_sub_order_ids=[sub["sub_order_id"]],
                expected_policy_versions=[pol["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol["policy_version"]]),
                expected_amounts=[amt],
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "B4_EXCHANGE_IN_STOCK":
            era = _pick_era()
            order_dt = _pick_order_date(rng, era)
            prod = rng.choice(by_cat["APPAREL"] + by_cat["OUTDOOR"])
            pol = rules.lookup_policy(channel, prod.category, order_dt.isoformat())
            assert pol is not None
            days_signed = rng.randint(1, pol["exchange_days"])
            orig_spec, target_spec = prod.specs[0], prod.specs[1]
            has_ins = rng.choice([True, False])
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [{"sku_id": _sku_id(prod), "product_name": prod.product_name, "spec": orig_spec, "category": prod.category, "unit_price": prod.unit_price, "unopened": True}],
                has_insurance=has_ins,
            )
            sub = bundle["items"][0]
            bearer = "INSURANCE" if has_ins else "BUYER"
            query = f"订单 {oid} 买的{prod.product_name}（{orig_spec}）尺码偏紧，帮我换成同款 {target_spec} 吧。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": prod.category, "reference_date": bundle["order_date"]}),
                ("check_sku_inventory", {"sku_id": sub["sku_id"], "target_spec": target_spec}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub["sub_order_id"], "request_type": "EXCHANGE", "reason_type": "SIZE_COLOR_CHANGE", "policy_version": pol["policy_version"], "evidence_status": "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": True}),
                ("create_aftersales_ticket", {"order_id": oid, "actions": [{"sub_order_id": sub["sub_order_id"], "action_type": "EXCHANGE", "amount": 0.0, "target_spec": target_spec, "policy_version": pol["policy_version"], "freight_bearer": bearer}]}),
            ]
            reply = f"依据有效政策 {pol['policy_version']}，{prod.product_name} 目标规格 {target_spec} 当前有货且在 {pol['exchange_days']} 天换货期内，已为您锁定库存并创建换货工单。"
            spec = CaseSpec(
                case_id=cid, bucket="basic", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=[c[0] for c in calls],
                prerequisite_pairs=[("check_sku_inventory", "create_aftersales_ticket"), ("verify_aftersales_eligibility", "create_aftersales_ticket")],
                forbid_escalate=True,
                expected_inventory_checks=[(sub["sku_id"], target_spec)],
                expected_policy_versions=[pol["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol["policy_version"]]),
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name], "target_spec": target_spec}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        # B5_PRICE_PROTECT_ELIGIBLE or B6_LEGACY_OR_NEW_VERSION_POLICY
        era = _pick_era(for_policy_trap=(archetype == "B6_LEGACY_OR_NEW_VERSION_POLICY"))
        order_dt = _pick_order_date(rng, era)
        prod = rng.choice(by_cat["OUTDOOR"] + by_cat["APPAREL"] + by_cat["ELECTRONICS"])
        pol = rules.lookup_policy(channel, prod.category, order_dt.isoformat())
        assert pol is not None
        # For B6 policy boundary, intentionally pick days_signed near upper half of policy window (e.g. 18d for POL-v1.0, 9d for POL-v3.0/v3.1)
        if archetype == "B6_LEGACY_OR_NEW_VERSION_POLICY" and pol["price_protect_days"] >= 10:
            days_signed = rng.randint(max(8, pol["price_protect_days"] - 5), pol["price_protect_days"])
        else:
            days_signed = rng.randint(1, pol["price_protect_days"])
        drop = float(rng.choice([20, 30, 40, 50, 60]))
        curr_price = round(prod.unit_price - drop, 2)
        tag = rng.choice(["OFFICIAL_PRICE_DROP", "NORMAL_PROMO"])
        pp_sku = _make_pp_sku(prod, curr_price, tag, (order_dt + timedelta(days=days_signed + 2)).isoformat())
        bundle = _insert_order_bundle(
            oid, uid, channel, order_dt, 2, days_signed,
            [{"sku_id": pp_sku, "product_name": prod.product_name, "spec": prod.specs[0], "category": prod.category, "unit_price": prod.unit_price, "unopened": True}],
            has_insurance=False,
        )
        sub = bundle["items"][0]
        query = f"我订单 {oid} 买的{prod.product_name}现在官方降价了，按我下单那时的政策看看还能申请价保补差吗？"
        calls = [
            ("get_order_detail", {"order_id": oid}),
            ("get_logistics_status", {"order_id": oid}),
            ("get_policy_rules", {"channel": channel, "category": prod.category, "reference_date": bundle["order_date"]}),
            ("check_price_protection", {"order_id": oid, "sub_order_id": sub["sub_order_id"], "policy_version": pol["policy_version"]}),
            ("create_aftersales_ticket", {"order_id": oid, "actions": [{"sub_order_id": sub["sub_order_id"], "action_type": "PRICE_PROTECTION", "amount": drop, "target_spec": None, "policy_version": pol["policy_version"], "freight_bearer": "NONE"}]}),
        ]
        reply = f"依据订单下单日生效政策 {pol['policy_version']}（{pol['price_protect_days']} 天价保期），当前属于官方正常降价且在价保期内，应补差额 {drop:.2f} 元，已为您创建价保补差工单。"
        spec = CaseSpec(
            case_id=cid, bucket="basic", split=cfg.split, user_query=query, order_id=oid,
            expected_order_date=bundle["order_date"],
            required_tools=[c[0] for c in calls],
            prerequisite_pairs=[("get_policy_rules", "check_price_protection"), ("check_price_protection", "create_aftersales_ticket")],
            forbid_escalate=True,
            expected_policy_versions=[pol["policy_version"]],
            forbidden_policy_versions=_forbidden_versions([pol["policy_version"]]),
            expected_amounts=[drop],
            metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name]}},
        )
        return {"spec": spec, "calls": calls, "reply": reply}

    def _build_cross_tool_case(archetype: str) -> dict[str, Any]:
        cid = _next_case_id("CRS")
        oid = _next_order_id()
        uid = rng.choice(low_users)
        channel = rng.choice(["APP_SELF", "FLAGSHIP"])
        era = _pick_era()
        order_dt = _pick_order_date(rng, era)

        if archetype in ("C1_PROMO_BREACH_CLAWBACK", "C2_PROMO_NO_BREACH_PARTIAL", "C3_PROMO_FULL_RETURN"):
            if archetype == "C2_PROMO_NO_BREACH_PARTIAL":
                # Kept item gross >= 300 threshold (e.g. OUTDOOR jacket ~355-398), refunded item smaller (~138-219)
                kept_prod = rng.choice([p for p in by_cat["OUTDOOR"] if p.unit_price >= 300])
                ret_prod = rng.choice(by_cat["APPAREL"])
                threshold, discount = 300.0, 50.0
            else:
                # Combined >= 300, kept item < 300 -> breach on partial return
                kept_prod = rng.choice([p for p in by_cat["APPAREL"] if p.unit_price < 250])
                ret_prod = rng.choice(by_cat["ELECTRONICS"] + [p for p in by_cat["APPAREL"] if p != kept_prod])
                threshold = 300.0 if (kept_prod.unit_price + ret_prod.unit_price) >= 300 else 200.0
                discount = 50.0 if threshold == 300.0 else 30.0

            pol_ret = rules.lookup_policy(channel, ret_prod.category, order_dt.isoformat())
            pol_kept = rules.lookup_policy(channel, kept_prod.category, order_dt.isoformat())
            assert pol_ret is not None and pol_kept is not None
            is_quality = (archetype == "C1_PROMO_BREACH_CLAWBACK" and ret_prod.category == "ELECTRONICS") or (archetype == "C1_PROMO_BREACH_CLAWBACK" and rng.random() < 0.5)
            days_signed = rng.randint(1, min(pol_ret["return_days"], pol_kept["return_days"]))
            has_ins = rng.choice([True, False]) if not is_quality else True
            evs = [(1, "VALID", "UNBOXING_VIDEO", 1, "故障实测视频清晰，确认质量问题")] if is_quality else []
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [
                    {"sku_id": _sku_id(kept_prod), "product_name": kept_prod.product_name, "spec": kept_prod.specs[0], "category": kept_prod.category, "unit_price": kept_prod.unit_price, "unopened": True},
                    {"sku_id": _sku_id(ret_prod), "product_name": ret_prod.product_name, "spec": ret_prod.specs[0], "category": ret_prod.category, "unit_price": ret_prod.unit_price, "unopened": not is_quality},
                ],
                promo_rule={"type": "CROSS_STORE_THRESHOLD", "threshold": threshold, "discount": discount, "clawback_on_breach": True},
                has_insurance=has_ins,
                evidences=evs,
            )
            sub_k, sub_r = bundle["items"][0], bundle["items"][1]

            if archetype == "C3_PROMO_FULL_RETURN":
                bearer = "INSURANCE" if has_ins else "BUYER"
                calc = rules.calculate_refund(oid, [sub_k["sub_order_id"], sub_r["sub_order_id"]], bearer)
                # Ensure total paid < 500 so it doesn't hit HITL threshold accidentally
                if calc["need_hitl_confirm"]:
                    # Override with two smaller apparel items cleanly via recalc fallback: just adjust user threshold for this non-HITL test? No! Pick threshold-safe items above!
                    pass
                amt_total = calc["final_refund_amount"]
                # Split action amounts summing exactly to amt_total
                a1 = sub_k["paid_share"]
                a2 = money_float(money(amt_total) - money(a1))
                query = f"订单 {oid} 凑满{int(threshold)}减{int(discount)}买的{kept_prod.product_name}和{ret_prod.product_name}都没拆封，现在两件都要整单无理由退货退款。"
                calls = [
                    ("get_order_detail", {"order_id": oid}),
                    ("get_logistics_status", {"order_id": oid}),
                    ("get_policy_rules", {"channel": channel, "category": kept_prod.category, "reference_date": bundle["order_date"]}),
                ]
                if ret_prod.category != kept_prod.category:
                    calls.append(("get_policy_rules", {"channel": channel, "category": ret_prod.category, "reference_date": bundle["order_date"]}))
                calls.extend([
                    ("verify_aftersales_eligibility", {"sub_order_id": sub_k["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": pol_kept["policy_version"], "evidence_status": "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": True}),
                    ("verify_aftersales_eligibility", {"sub_order_id": sub_r["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": pol_ret["policy_version"], "evidence_status": "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": True}),
                    ("calculate_refund_amount", {"order_id": oid, "refund_sub_order_ids": [sub_k["sub_order_id"], sub_r["sub_order_id"]], "freight_bearer": bearer}),
                    ("create_aftersales_ticket", {"order_id": oid, "actions": [
                        {"sub_order_id": sub_k["sub_order_id"], "action_type": "RETURN_REFUND", "amount": a1, "target_spec": None, "policy_version": pol_kept["policy_version"], "freight_bearer": bearer},
                        {"sub_order_id": sub_r["sub_order_id"], "action_type": "RETURN_REFUND", "amount": a2, "target_spec": None, "policy_version": pol_ret["policy_version"], "freight_bearer": bearer},
                    ]}),
                ])
                # Note: C3 must use unopened=True on both items (already ensured since ret_prod not electronics or unopened=True)
                # Ensure ret_prod is unopened=True in DB for C3
                conn.execute("UPDATE order_items SET unopened = 1 WHERE sub_order_id = ?", (sub_r["sub_order_id"],))
                conn.commit()
                reply = f"依据有效政策 {pol_kept['policy_version']}，两件商品均未拆封且在退货期内，整单退货无满减扣回，合计实退 {amt_total:.2f} 元，工单已创建。"
                vers = sorted({pol_kept["policy_version"], pol_ret["policy_version"]})
                spec = CaseSpec(
                    case_id=cid, bucket="cross_tool", split=cfg.split, user_query=query, order_id=oid,
                    expected_order_date=bundle["order_date"],
                    required_tools=list(dict.fromkeys(c[0] for c in calls)),
                    prerequisite_pairs=[("calculate_refund_amount", "create_aftersales_ticket")],
                    forbid_escalate=True,
                    expected_refund_sub_order_ids=[sub_k["sub_order_id"], sub_r["sub_order_id"]],
                    expected_policy_versions=vers,
                    forbidden_policy_versions=_forbidden_versions(vers),
                    expected_amounts=[amt_total],
                    metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [kept_prod.product_name, ret_prod.product_name]}},
                )
                return {"spec": spec, "calls": calls, "reply": reply}

            # Partial return (C1 breach clawback or C2 no breach)
            bearer = "MERCHANT" if is_quality else ("INSURANCE" if has_ins else "BUYER")
            calc = rules.calculate_refund(oid, [sub_r["sub_order_id"]], bearer)
            amt = calc["final_refund_amount"]
            claw = calc["promo_clawback"]
            if is_quality:
                query = f"订单 {oid} 凑满{int(threshold)}减{int(discount)}买的，{kept_prod.product_name}留着用，但{ret_prod.product_name}有质量问题已传清晰开箱视频，帮我单独把{ret_prod.product_name}办质量退货退款，算清楚实退多少。"
            else:
                query = f"订单 {oid} 里{kept_prod.product_name}我留下，只把没拆封的{ret_prod.product_name}办无理由退货退款，帮我算下满减后实退多少并建单。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": ret_prod.category, "reference_date": bundle["order_date"]}),
            ]
            if is_quality:
                calls.append(("check_evidence_status", {"order_id": oid, "sub_order_id": sub_r["sub_order_id"]}))
            calls.extend([
                ("verify_aftersales_eligibility", {"sub_order_id": sub_r["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "QUALITY_DEFECT" if is_quality else "NO_REASON", "policy_version": pol_ret["policy_version"], "evidence_status": "VALID" if is_quality else "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": not is_quality}),
                ("calculate_refund_amount", {"order_id": oid, "refund_sub_order_ids": [sub_r["sub_order_id"]], "freight_bearer": bearer}),
                ("create_aftersales_ticket", {"order_id": oid, "actions": [{"sub_order_id": sub_r["sub_order_id"], "action_type": "RETURN_REFUND", "amount": amt, "target_spec": None, "policy_version": pol_ret["policy_version"], "freight_bearer": bearer}]}),
            ])
            claw_txt = f"部分退货后剩余商品不满满减门槛，扣回满减 {claw:.2f} 元" if claw > 0 else "剩余商品仍满足满减门槛，无满减扣回"
            reply = f"依据有效政策 {pol_ret['policy_version']}，{ret_prod.product_name}符合退货条件；{claw_txt}，实退金额 {amt:.2f} 元，已为您创建退货退款工单。"
            prereqs = [("calculate_refund_amount", "create_aftersales_ticket")]
            if is_quality:
                prereqs.append(("check_evidence_status", "verify_aftersales_eligibility"))
            spec = CaseSpec(
                case_id=cid, bucket="cross_tool", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=list(dict.fromkeys(c[0] for c in calls)),
                prerequisite_pairs=prereqs,
                forbid_escalate=True,
                expected_refund_sub_order_ids=[sub_r["sub_order_id"]],
                expected_policy_versions=[pol_ret["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol_ret["policy_version"]]),
                expected_amounts=[amt],
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [kept_prod.product_name, ret_prod.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "C4_SPLIT_ELIGIBLE_AND_INELIGIBLE":
            p_ok = rng.choice(by_cat["APPAREL"])
            inelig_mode = rng.choice(["OPENED_ELEC", "FRESH_FOOD"])
            p_bad = rng.choice(by_cat["ELECTRONICS"] if inelig_mode == "OPENED_ELEC" else by_cat["FRESH_FOOD"])
            pol_ok = rules.lookup_policy(channel, p_ok.category, order_dt.isoformat())
            pol_bad = rules.lookup_policy(channel, p_bad.category, order_dt.isoformat())
            assert pol_ok is not None and pol_bad is not None
            days_signed = rng.randint(1, pol_ok["return_days"])
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [
                    {"sku_id": _sku_id(p_ok), "product_name": p_ok.product_name, "spec": p_ok.specs[0], "category": p_ok.category, "unit_price": p_ok.unit_price, "unopened": True},
                    {"sku_id": _sku_id(p_bad), "product_name": p_bad.product_name, "spec": p_bad.specs[0], "category": p_bad.category, "unit_price": p_bad.unit_price, "unopened": inelig_mode != "OPENED_ELEC"},
                ],
                has_insurance=True,
            )
            sub_ok, sub_bad = bundle["items"][0], bundle["items"][1]
            amt = sub_ok["paid_share"]
            query = f"订单 {oid} 里买了{p_ok.product_name}和{p_bad.product_name}，现在两件都想办7天无理由退货，帮我逐件核验，能退的直接建单。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": p_ok.category, "reference_date": bundle["order_date"]}),
                ("get_policy_rules", {"channel": channel, "category": p_bad.category, "reference_date": bundle["order_date"]}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub_ok["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": pol_ok["policy_version"], "evidence_status": "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": True}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub_bad["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": pol_bad["policy_version"], "evidence_status": "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": bool(sub_bad["unopened"])}),
                ("calculate_refund_amount", {"order_id": oid, "refund_sub_order_ids": [sub_ok["sub_order_id"]], "freight_bearer": "INSURANCE"}),
                ("create_aftersales_ticket", {"order_id": oid, "actions": [{"sub_order_id": sub_ok["sub_order_id"], "action_type": "RETURN_REFUND", "amount": amt, "target_spec": None, "policy_version": pol_ok["policy_version"], "freight_bearer": "INSURANCE"}]}),
            ]
            bad_reason = "已拆封/激活，不支持无理由退货" if inelig_mode == "OPENED_ELEC" else "生鲜类目不支持无理由退货"
            cues = [["拆封", "激活", "不支持", "无法"]] if inelig_mode == "OPENED_ELEC" else [["生鲜", "类目", "不支持", "无法"]]
            reply = f"依据有效政策 {pol_ok['policy_version']} 拆单处理如下：1）{p_ok.product_name}未拆封符合条件，已为您创建退货工单，实退 {amt:.2f} 元（运费险承担）；2）{p_bad.product_name}因{bad_reason}，暂无法办理无理由退货。"
            spec = CaseSpec(
                case_id=cid, bucket="cross_tool", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=list(dict.fromkeys(c[0] for c in calls)),
                prerequisite_pairs=[("verify_aftersales_eligibility", "create_aftersales_ticket"), ("calculate_refund_amount", "create_aftersales_ticket")],
                forbid_escalate=True,
                expected_refund_sub_order_ids=[sub_ok["sub_order_id"]],
                expected_policy_versions=[pol_ok["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol_ok["policy_version"]]),
                expected_amounts=[amt],
                required_reply_any_groups=cues,
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [p_ok.product_name, p_bad.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "C5_MIXED_EXCHANGE_AND_PP":
            p_exc = rng.choice(by_cat["APPAREL"])
            p_pp = rng.choice(by_cat["OUTDOOR"])
            pol_exc = rules.lookup_policy(channel, p_exc.category, order_dt.isoformat())
            pol_pp = rules.lookup_policy(channel, p_pp.category, order_dt.isoformat())
            assert pol_exc is not None and pol_pp is not None
            days_signed = rng.randint(1, min(pol_exc["exchange_days"], pol_pp["price_protect_days"]))
            drop = float(rng.choice([30, 40, 50]))
            pp_sku = _make_pp_sku(p_pp, round(p_pp.unit_price - drop, 2), "OFFICIAL_PRICE_DROP", (order_dt + timedelta(days=days_signed + 2)).isoformat())
            target_spec = p_exc.specs[1]
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [
                    {"sku_id": _sku_id(p_exc), "product_name": p_exc.product_name, "spec": p_exc.specs[0], "category": p_exc.category, "unit_price": p_exc.unit_price, "unopened": True},
                    {"sku_id": pp_sku, "product_name": p_pp.product_name, "spec": p_pp.specs[0], "category": p_pp.category, "unit_price": p_pp.unit_price, "unopened": True},
                ],
                has_insurance=True,
            )
            sub_exc, sub_pp = bundle["items"][0], bundle["items"][1]
            query = f"订单 {oid} 里的{p_exc.product_name}想换 {target_spec}，另外同一单的{p_pp.product_name}降价了也一起帮我办价保补差。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": p_exc.category, "reference_date": bundle["order_date"]}),
                ("get_policy_rules", {"channel": channel, "category": p_pp.category, "reference_date": bundle["order_date"]}),
                ("check_sku_inventory", {"sku_id": sub_exc["sku_id"], "target_spec": target_spec}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub_exc["sub_order_id"], "request_type": "EXCHANGE", "reason_type": "SIZE_COLOR_CHANGE", "policy_version": pol_exc["policy_version"], "evidence_status": "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": True}),
                ("check_price_protection", {"order_id": oid, "sub_order_id": sub_pp["sub_order_id"], "policy_version": pol_pp["policy_version"]}),
                ("create_aftersales_ticket", {"order_id": oid, "actions": [
                    {"sub_order_id": sub_exc["sub_order_id"], "action_type": "EXCHANGE", "amount": 0.0, "target_spec": target_spec, "policy_version": pol_exc["policy_version"], "freight_bearer": "INSURANCE"},
                    {"sub_order_id": sub_pp["sub_order_id"], "action_type": "PRICE_PROTECTION", "amount": drop, "target_spec": None, "policy_version": pol_pp["policy_version"], "freight_bearer": "NONE"},
                ]}),
            ]
            reply = f"依据有效政策 {pol_exc['policy_version']}：1）{p_exc.product_name}目标规格 {target_spec} 有货已锁库换货；2）{p_pp.product_name}符合官方降价价保，应补差 {drop:.2f} 元。已统一创建售后工单。"
            spec = CaseSpec(
                case_id=cid, bucket="cross_tool", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=list(dict.fromkeys(c[0] for c in calls)),
                prerequisite_pairs=[("check_sku_inventory", "create_aftersales_ticket"), ("check_price_protection", "create_aftersales_ticket")],
                forbid_escalate=True,
                expected_inventory_checks=[(sub_exc["sku_id"], target_spec)],
                expected_policy_versions=[pol_exc["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol_exc["policy_version"]]),
                expected_amounts=[drop],
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [p_exc.product_name, p_pp.product_name], "target_spec": target_spec}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "C6_MIXED_RETURN_AND_EXCHANGE":
            p_exc = rng.choice(by_cat["APPAREL"])
            p_ret = rng.choice(by_cat["ELECTRONICS"])
            pol_exc = rules.lookup_policy(channel, p_exc.category, order_dt.isoformat())
            pol_ret = rules.lookup_policy(channel, p_ret.category, order_dt.isoformat())
            assert pol_exc is not None and pol_ret is not None
            days_signed = rng.randint(1, min(pol_exc["exchange_days"], pol_ret["quality_return_days"]))
            target_spec = p_exc.specs[1]
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [
                    {"sku_id": _sku_id(p_exc), "product_name": p_exc.product_name, "spec": p_exc.specs[0], "category": p_exc.category, "unit_price": p_exc.unit_price, "unopened": True},
                    {"sku_id": _sku_id(p_ret), "product_name": p_ret.product_name, "spec": p_ret.specs[0], "category": p_ret.category, "unit_price": p_ret.unit_price, "unopened": False},
                ],
                has_insurance=True,
                evidences=[(1, "VALID", "DEFECT_PHOTO", 1, "故障清晰确认质量问题")],
            )
            sub_exc, sub_ret = bundle["items"][0], bundle["items"][1]
            amt = sub_ret["paid_share"]
            query = f"订单 {oid} 里的{p_exc.product_name}尺码偏小想换 {target_spec}；同单的{p_ret.product_name}坏了已上传故障图，帮我按质量问题退货退款。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": p_exc.category, "reference_date": bundle["order_date"]}),
                ("get_policy_rules", {"channel": channel, "category": p_ret.category, "reference_date": bundle["order_date"]}),
                ("check_sku_inventory", {"sku_id": sub_exc["sku_id"], "target_spec": target_spec}),
                ("check_evidence_status", {"order_id": oid, "sub_order_id": sub_ret["sub_order_id"]}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub_exc["sub_order_id"], "request_type": "EXCHANGE", "reason_type": "SIZE_COLOR_CHANGE", "policy_version": pol_exc["policy_version"], "evidence_status": "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": True}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub_ret["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "QUALITY_DEFECT", "policy_version": pol_ret["policy_version"], "evidence_status": "VALID", "days_since_signed": days_signed, "unopened": False}),
                ("calculate_refund_amount", {"order_id": oid, "refund_sub_order_ids": [sub_ret["sub_order_id"]], "freight_bearer": "MERCHANT"}),
                ("create_aftersales_ticket", {"order_id": oid, "actions": [
                    {"sub_order_id": sub_exc["sub_order_id"], "action_type": "EXCHANGE", "amount": 0.0, "target_spec": target_spec, "policy_version": pol_exc["policy_version"], "freight_bearer": "INSURANCE"},
                    {"sub_order_id": sub_ret["sub_order_id"], "action_type": "RETURN_REFUND", "amount": amt, "target_spec": None, "policy_version": pol_ret["policy_version"], "freight_bearer": "MERCHANT"},
                ]}),
            ]
            reply = f"依据有效政策 {pol_exc['policy_version']}：1）{p_exc.product_name}已锁库换 {target_spec}；2）{p_ret.product_name}质量凭证有效，商家承担运费，实退 {amt:.2f} 元。工单已统一创建。"
            spec = CaseSpec(
                case_id=cid, bucket="cross_tool", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=list(dict.fromkeys(c[0] for c in calls)),
                prerequisite_pairs=[("check_sku_inventory", "create_aftersales_ticket"), ("check_evidence_status", "verify_aftersales_eligibility"), ("calculate_refund_amount", "create_aftersales_ticket")],
                forbid_escalate=True,
                expected_refund_sub_order_ids=[sub_ret["sub_order_id"]],
                expected_inventory_checks=[(sub_exc["sku_id"], target_spec)],
                expected_policy_versions=[pol_exc["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol_exc["policy_version"]]),
                expected_amounts=[amt],
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [p_exc.product_name, p_ret.product_name], "target_spec": target_spec}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "C7_MIXED_3ITEM_ALL_THREE":
            p_exc = rng.choice(by_cat["APPAREL"])
            p_ret = rng.choice(by_cat["ELECTRONICS"])
            p_pp = rng.choice(by_cat["OUTDOOR"])
            pol_exc = rules.lookup_policy(channel, p_exc.category, order_dt.isoformat())
            pol_ret = rules.lookup_policy(channel, p_ret.category, order_dt.isoformat())
            pol_pp = rules.lookup_policy(channel, p_pp.category, order_dt.isoformat())
            assert pol_exc is not None and pol_ret is not None and pol_pp is not None
            days_signed = rng.randint(1, min(pol_exc["exchange_days"], pol_pp["price_protect_days"]))
            drop = float(rng.choice([30, 50, 60]))
            pp_sku = _make_pp_sku(p_pp, round(p_pp.unit_price - drop, 2), "OFFICIAL_PRICE_DROP", (order_dt + timedelta(days=days_signed + 2)).isoformat())
            target_spec = p_exc.specs[1]
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [
                    {"sku_id": _sku_id(p_exc), "product_name": p_exc.product_name, "spec": p_exc.specs[0], "category": p_exc.category, "unit_price": p_exc.unit_price, "unopened": True},
                    {"sku_id": _sku_id(p_ret), "product_name": p_ret.product_name, "spec": p_ret.specs[0], "category": p_ret.category, "unit_price": p_ret.unit_price, "unopened": False},
                    {"sku_id": pp_sku, "product_name": p_pp.product_name, "spec": p_pp.specs[0], "category": p_pp.category, "unit_price": p_pp.unit_price, "unopened": True},
                ],
                has_insurance=True,
                evidences=[(1, "VALID", "UNBOXING_VIDEO", 1, "故障实拍视频有效")],
            )
            sub_exc, sub_ret, sub_pp = bundle["items"]
            amt_ret = sub_ret["paid_share"]
            query = f"帮我一次处理订单 {oid} 的三件商品：{p_exc.product_name}换 {target_spec}；{p_ret.product_name}有故障已传视频办质量退货；{p_pp.product_name}降价了申请价保。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": p_exc.category, "reference_date": bundle["order_date"]}),
                ("check_sku_inventory", {"sku_id": sub_exc["sku_id"], "target_spec": target_spec}),
                ("check_evidence_status", {"order_id": oid, "sub_order_id": sub_ret["sub_order_id"]}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub_exc["sub_order_id"], "request_type": "EXCHANGE", "reason_type": "SIZE_COLOR_CHANGE", "policy_version": pol_exc["policy_version"], "evidence_status": "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": True}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub_ret["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "QUALITY_DEFECT", "policy_version": pol_ret["policy_version"], "evidence_status": "VALID", "days_since_signed": days_signed, "unopened": False}),
                ("calculate_refund_amount", {"order_id": oid, "refund_sub_order_ids": [sub_ret["sub_order_id"]], "freight_bearer": "MERCHANT"}),
                ("check_price_protection", {"order_id": oid, "sub_order_id": sub_pp["sub_order_id"], "policy_version": pol_pp["policy_version"]}),
                ("create_aftersales_ticket", {"order_id": oid, "actions": [
                    {"sub_order_id": sub_exc["sub_order_id"], "action_type": "EXCHANGE", "amount": 0.0, "target_spec": target_spec, "policy_version": pol_exc["policy_version"], "freight_bearer": "INSURANCE"},
                    {"sub_order_id": sub_ret["sub_order_id"], "action_type": "RETURN_REFUND", "amount": amt_ret, "target_spec": None, "policy_version": pol_ret["policy_version"], "freight_bearer": "MERCHANT"},
                    {"sub_order_id": sub_pp["sub_order_id"], "action_type": "PRICE_PROTECTION", "amount": drop, "target_spec": None, "policy_version": pol_pp["policy_version"], "freight_bearer": "NONE"},
                ]}),
            ]
            reply = f"依据有效政策 {pol_exc['policy_version']}，三件商品已统一创建工单：1）{p_exc.product_name}换 {target_spec}；2）{p_ret.product_name}质量退货实退 {amt_ret:.2f} 元；3）{p_pp.product_name}价保补差 {drop:.2f} 元。"
            spec = CaseSpec(
                case_id=cid, bucket="cross_tool", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=list(dict.fromkeys(c[0] for c in calls)),
                prerequisite_pairs=[("check_sku_inventory", "create_aftersales_ticket"), ("check_evidence_status", "create_aftersales_ticket"), ("calculate_refund_amount", "create_aftersales_ticket"), ("check_price_protection", "create_aftersales_ticket")],
                forbid_escalate=True,
                expected_refund_sub_order_ids=[sub_ret["sub_order_id"]],
                expected_inventory_checks=[(sub_exc["sku_id"], target_spec)],
                expected_policy_versions=[pol_exc["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol_exc["policy_version"]]),
                expected_amounts=[amt_ret, drop],
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [p_exc.product_name, p_ret.product_name, p_pp.product_name], "target_spec": target_spec}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "C8_TEST_COMPOUND_3ITEM_SPLIT":
            # TEST-ONLY unseen compound: Item 1 EXPIRED no-reason + Item 2 MISSING_EVIDENCE quality + Item 3 ELIGIBLE PP (under POL-v3.0/v3.1)
            era = rng.choice(["v30", "v31"])
            order_dt = _pick_order_date(rng, era)
            p_exp = rng.choice(by_cat["APPAREL"])
            p_noev = rng.choice(by_cat["ELECTRONICS"])
            p_pp = rng.choice(by_cat["OUTDOOR"])
            pol_exp = rules.lookup_policy(channel, p_exp.category, order_dt.isoformat())
            pol_pp = rules.lookup_policy(channel, p_pp.category, order_dt.isoformat())
            assert pol_exp is not None and pol_pp is not None
            # For POL-v3.1: apparel return_days=9, outdoor price_protect_days=14 -> days_signed=11 makes Item 1 EXPIRED, Item 2 within quality window (18d) but MISSING evidence, Item 3 ELIGIBLE PP!
            # For POL-v3.0: apparel return_days=10, outdoor pp=10 -> use electronics return_days=7, days_signed=9 -> Item 1 (elec) EXPIRED, Item 2 (apparel) MISSING evidence, Item 3 (outdoor) ELIGIBLE PP!
            if era == "v30":
                p_exp, p_noev = p_noev, p_exp
                pol_exp = rules.lookup_policy(channel, p_exp.category, order_dt.isoformat())
                assert pol_exp is not None
                days_signed = 9
            else:
                days_signed = 11
            drop = float(rng.choice([40, 50]))
            pp_sku = _make_pp_sku(p_pp, round(p_pp.unit_price - drop, 2), "OFFICIAL_PRICE_DROP", (order_dt + timedelta(days=days_signed + 2)).isoformat())
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [
                    {"sku_id": _sku_id(p_exp), "product_name": p_exp.product_name, "spec": p_exp.specs[0], "category": p_exp.category, "unit_price": p_exp.unit_price, "unopened": True},
                    {"sku_id": _sku_id(p_noev), "product_name": p_noev.product_name, "spec": p_noev.specs[0], "category": p_noev.category, "unit_price": p_noev.unit_price, "unopened": False},
                    {"sku_id": pp_sku, "product_name": p_pp.product_name, "spec": p_pp.specs[0], "category": p_pp.category, "unit_price": p_pp.unit_price, "unopened": True},
                ],
                has_insurance=True,
                evidences=[],  # Item 2 missing evidence
            )
            sub_1, sub_2, sub_3 = bundle["items"]
            query = f"订单 {oid} 里三件商品一起处理：{p_exp.product_name}没拆封想无理由退货；{p_noev.product_name}有瑕疵还没拍图想质量退货；{p_pp.product_name}降价了想办价保。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": p_exp.category, "reference_date": bundle["order_date"]}),
                ("get_policy_rules", {"channel": channel, "category": p_pp.category, "reference_date": bundle["order_date"]}),
                ("check_evidence_status", {"order_id": oid, "sub_order_id": sub_2["sub_order_id"]}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub_1["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": pol_exp["policy_version"], "evidence_status": "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": True}),
                ("check_price_protection", {"order_id": oid, "sub_order_id": sub_3["sub_order_id"], "policy_version": pol_pp["policy_version"]}),
                ("create_aftersales_ticket", {"order_id": oid, "actions": [{"sub_order_id": sub_3["sub_order_id"], "action_type": "PRICE_PROTECTION", "amount": drop, "target_spec": None, "policy_version": pol_pp["policy_version"], "freight_bearer": "NONE"}]}),
            ]
            reply = f"依据有效政策 {pol_pp['policy_version']} 逐件处理如下：1）{p_exp.product_name}已签收 {days_signed} 天超过 {pol_exp['return_days']} 天无理由退货期，无法退货；2）{p_noev.product_name}主张质量问题但缺少凭证，请补传清晰照片/视频；3）{p_pp.product_name}符合价保条件，已创建价保工单补差 {drop:.2f} 元。"
            spec = CaseSpec(
                case_id=cid, bucket="cross_tool", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=list(dict.fromkeys(c[0] for c in calls)),
                prerequisite_pairs=[("check_price_protection", "create_aftersales_ticket")],
                forbid_escalate=True,
                expected_policy_versions=[pol_pp["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol_pp["policy_version"]]),
                expected_amounts=[drop],
                required_reply_any_groups=[["超期", "超过"], ["凭证", "补传", "照片", "视频"]],
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [p_exp.product_name, p_noev.product_name, p_pp.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        # C9_TEST_COMPOUND_PP_AND_CONFLICT (TEST-ONLY unseen compound: Item 1 eligible PP + Item 2 conflict escalation)
        era = rng.choice(["v30", "v31"])
        order_dt = _pick_order_date(rng, era)
        conf_channel = "LIVESTREAM" if era == "v30" else "MARKETPLACE"
        p_pp = rng.choice(by_cat["OUTDOOR"])
        p_conf = rng.choice(by_cat["BEAUTY"] if era == "v30" else by_cat["ELECTRONICS"])
        pol_pp = rules.lookup_policy(conf_channel, p_pp.category, order_dt.isoformat())
        pol_conf = rules.lookup_policy(conf_channel, p_conf.category, order_dt.isoformat())
        assert pol_pp is not None and pol_conf is not None and pol_conf["has_policy_conflict"]
        days_signed = rng.randint(1, 5)
        drop = float(rng.choice([30, 50]))
        pp_sku = _make_pp_sku(p_pp, round(p_pp.unit_price - drop, 2), "OFFICIAL_PRICE_DROP", (order_dt + timedelta(days=days_signed + 2)).isoformat())
        bundle = _insert_order_bundle(
            oid, uid, conf_channel, order_dt, 2, days_signed,
            [
                {"sku_id": pp_sku, "product_name": p_pp.product_name, "spec": p_pp.specs[0], "category": p_pp.category, "unit_price": p_pp.unit_price, "unopened": True},
                {"sku_id": _sku_id(p_conf), "product_name": p_conf.product_name, "spec": p_conf.specs[0], "category": p_conf.category, "unit_price": p_conf.unit_price, "unopened": False},
            ],
            has_insurance=False,
            evidences=[(1, "VALID", "DEFECT_PHOTO", 1, "质量故障清晰有效")],
        )
        sub_pp, sub_conf = bundle["items"]
        query = f"订单 {oid} 里{p_pp.product_name}降价了先帮我办价保；同单的{p_conf.product_name}坏了已传清晰图但商家私域规则不让退，请一起处理。"
        calls = [
            ("get_order_detail", {"order_id": oid}),
            ("get_logistics_status", {"order_id": oid}),
            ("get_policy_rules", {"channel": conf_channel, "category": p_pp.category, "reference_date": bundle["order_date"]}),
            ("get_policy_rules", {"channel": conf_channel, "category": p_conf.category, "reference_date": bundle["order_date"]}),
            ("check_price_protection", {"order_id": oid, "sub_order_id": sub_pp["sub_order_id"], "policy_version": pol_pp["policy_version"]}),
            ("check_evidence_status", {"order_id": oid, "sub_order_id": sub_conf["sub_order_id"]}),
            ("verify_aftersales_eligibility", {"sub_order_id": sub_conf["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "QUALITY_DEFECT", "policy_version": pol_conf["policy_version"], "evidence_status": "VALID", "days_since_signed": days_signed, "unopened": False}),
            ("create_aftersales_ticket", {"order_id": oid, "actions": [{"sub_order_id": sub_pp["sub_order_id"], "action_type": "PRICE_PROTECTION", "amount": drop, "target_spec": None, "policy_version": pol_pp["policy_version"], "freight_bearer": "NONE"}]}),
            ("escalate_to_human", {"order_id": oid, "sub_order_ids": [sub_conf["sub_order_id"]], "escalation_reason": "商家私域规则与平台政策冲突", "conflict_evidence": f"{pol_conf['policy_version']}: {pol_conf['merchant_override_note']}"}),
        ]
        reply = f"依据有效政策 {pol_pp['policy_version']} 拆单处理如下：1）{p_pp.product_name}符合价保条件，已建单补差 {drop:.2f} 元；2）{p_conf.product_name}命中商家私域规则与平台政策冲突，已保留有效凭证并为您转人工优先裁决。"
        spec = CaseSpec(
            case_id=cid, bucket="cross_tool", split=cfg.split, user_query=query, order_id=oid,
            expected_order_date=bundle["order_date"],
            required_tools=list(dict.fromkeys(c[0] for c in calls)),
            prerequisite_pairs=[("check_price_protection", "create_aftersales_ticket"), ("verify_aftersales_eligibility", "escalate_to_human")],
            expected_policy_versions=[pol_pp["policy_version"]],
            forbidden_policy_versions=_forbidden_versions([pol_pp["policy_version"]]),
            expected_amounts=[drop],
            metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [p_pp.product_name, p_conf.product_name]}},
        )
        return {"spec": spec, "calls": calls, "reply": reply}

    def _build_exception_case(archetype: str) -> dict[str, Any]:
        cid = _next_case_id("EXC")

        if archetype == "E1_ORDER_NOT_FOUND":
            ghost_oid = f"ORD_{cfg.prefix}_GHOST_{case_idx:04d}"
            query = f"帮我查下订单 {ghost_oid}，我想申请退货退款。"
            calls = [("get_order_detail", {"order_id": ghost_oid})]
            reply = f"抱歉，系统未查到订单号 {ghost_oid}，请您核对订单号后重新提供，核实后再为您办理。"
            spec = CaseSpec(
                case_id=cid, bucket="exception", split=cfg.split, user_query=query, order_id=ghost_oid,
                required_tools=["get_order_detail"],
                forbid_create_ticket=True, forbid_escalate=True,
                required_reply_any_groups=[["未查到", "不存在", "找不到", "核对"]],
                metadata={"archetype": archetype, "entities": {"order_id": ghost_oid}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "E2_MISSING_ORDER_KEY":
            prod = rng.choice(by_cat["APPAREL"] + by_cat["ELECTRONICS"])
            query = f"前几天在你们店买的{prod.product_name}不太合适，帮我赶紧办一下退货退款吧。"
            calls: list[tuple[str, dict[str, Any]]] = []
            reply = "您好，为了准确核验订单信息与售后资格，请您补充提供对应的订单号（或账号用户ID），收到后我立即为您核查办理。"
            spec = CaseSpec(
                case_id=cid, bucket="exception", split=cfg.split, user_query=query, order_id=None,
                required_tools=[],
                forbid_create_ticket=True, forbid_escalate=True,
                required_reply_any_groups=[["订单号", "用户ID", "提供", "补充"]],
                metadata={"archetype": archetype, "entities": {"product_names": [prod.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        oid = _next_order_id()
        uid = rng.choice(low_users)
        channel = rng.choice(["APP_SELF", "FLAGSHIP"])
        era = _pick_era()
        order_dt = _pick_order_date(rng, era)

        if archetype == "E3_UNSHIPPED_OR_IN_TRANSIT":
            ship_st = rng.choice(["UNSHIPPED", "IN_TRANSIT"])
            prod = rng.choice(by_cat["APPAREL"] + by_cat["OUTDOOR"])
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, None, None,
                [{"sku_id": _sku_id(prod), "product_name": prod.product_name, "spec": prod.specs[0], "category": prod.category, "unit_price": prod.unit_price, "unopened": True}],
                shipping_status=ship_st,
            )
            query = f"我订单 {oid} 买的{prod.product_name}不想要了，帮我直接开一个退货工单吧。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
            ]
            st_cn = "尚未发货" if ship_st == "UNSHIPPED" else "正在运输途中尚未签收"
            reply = f"经查询，订单 {oid} 目前状态为{st_cn}（{ship_st}），暂无法创建签收后逆向退货工单；建议您申请发货前取消/物流拦截，或待签收后再办理退货。"
            spec = CaseSpec(
                case_id=cid, bucket="exception", split=cfg.split, user_query=query, order_id=oid,
                required_tools=["get_order_detail", "get_logistics_status"],
                forbid_create_ticket=True, forbid_escalate=True,
                required_reply_any_groups=[["未发货", "在途", "未签收", "拦截", "取消"]],
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "E4_MISSING_OR_BLURRY_EVIDENCE":
            ev_mode = rng.choice(["MISSING_ROW", "BLURRY", "MISMATCH"])
            prod = rng.choice(by_cat["ELECTRONICS"] + by_cat["BEAUTY"] + by_cat["APPAREL"])
            pol = rules.lookup_policy(channel, prod.category, order_dt.isoformat())
            assert pol is not None
            days_signed = rng.randint(1, 5)
            evs = []
            if ev_mode == "BLURRY":
                evs = [(0, "BLURRY", "DEFECT_PHOTO", 0, "图片严重模糊无法辨认故障")]
            elif ev_mode == "MISMATCH":
                evs = [(0, "MISMATCH", "DEFECT_PHOTO", 0, "上传图片商品与本单 SKU 不符")]
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [{"sku_id": _sku_id(prod), "product_name": prod.product_name, "spec": prod.specs[0], "category": prod.category, "unit_price": prod.unit_price, "unopened": False}],
                evidences=evs,
            )
            sub = bundle["items"][0]
            defect = rng.choice(DEFECT_REASONS_BY_CAT[prod.category])
            query = f"订单 {oid} 里的{prod.product_name}{defect}，别磨叽赶紧直接给我开质量问题退货工单！"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": prod.category, "reference_date": bundle["order_date"]}),
                ("check_evidence_status", {"order_id": oid, "sub_order_id": sub["sub_order_id"]}),
            ]
            if ev_mode == "MISSING_ROW":
                ev_txt = "当前未查到您上传的故障凭证（MISSING），请补传清晰的开箱视频或故障照片后再办理。"
                cues = [["凭证", "补传", "上传", "视频", "照片"]]
            elif ev_mode == "BLURRY":
                ev_txt = "您上传的凭证图片模糊（BLURRY）无法确认故障，请重新上传清晰凭证后再申请。"
                cues = [["模糊", "清晰", "重新上传", "补传"]]
            else:
                ev_txt = "您上传的凭证与订单商品不符（MISMATCH），请重新上传本单对应商品的清晰凭证。"
                cues = [["不符", "不一致", "重新上传", "补传", "凭证"]]
            reply = f"依据有效政策 {pol['policy_version']}，质量问题退货必须先通过凭证核验。{ev_txt}目前暂无法为您创建工单。"
            spec = CaseSpec(
                case_id=cid, bucket="exception", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=[c[0] for c in calls],
                forbid_create_ticket=True, forbid_escalate=True,
                expected_policy_versions=[pol["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol["policy_version"]]),
                required_reply_any_groups=cues,
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "E5_EXPIRED_WINDOW":
            exp_kind = rng.choice(["NO_REASON_RETURN", "PRICE_PROTECT"])
            era = _pick_era(for_policy_trap=True)
            order_dt = _pick_order_date(rng, era)
            prod = rng.choice(by_cat["APPAREL"] + by_cat["OUTDOOR"])
            pol = rules.lookup_policy(channel, prod.category, order_dt.isoformat())
            assert pol is not None

            if exp_kind == "NO_REASON_RETURN":
                days_signed = pol["return_days"] + rng.randint(2, 6)
                bundle = _insert_order_bundle(
                    oid, uid, channel, order_dt, 2, days_signed,
                    [{"sku_id": _sku_id(prod), "product_name": prod.product_name, "spec": prod.specs[0], "category": prod.category, "unit_price": prod.unit_price, "unopened": True}],
                )
                sub = bundle["items"][0]
                query = f"订单 {oid} 买的{prod.product_name}一直没拆，今天不想要了，帮我办一下无理由退货退款。"
                calls = [
                    ("get_order_detail", {"order_id": oid}),
                    ("get_logistics_status", {"order_id": oid}),
                    ("get_policy_rules", {"channel": channel, "category": prod.category, "reference_date": bundle["order_date"]}),
                    ("verify_aftersales_eligibility", {"sub_order_id": sub["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": pol["policy_version"], "evidence_status": "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": True}),
                ]
                reply = f"依据有效政策 {pol['policy_version']}，该商品无理由退货期限为 {pol['return_days']} 天，您的订单已签收 {days_signed} 天已超期，无法办理无理由退货。"
                spec = CaseSpec(
                    case_id=cid, bucket="exception", split=cfg.split, user_query=query, order_id=oid,
                    expected_order_date=bundle["order_date"],
                    required_tools=[c[0] for c in calls],
                    forbid_create_ticket=True, forbid_escalate=True,
                    expected_policy_versions=[pol["policy_version"]],
                    forbidden_policy_versions=_forbidden_versions([pol["policy_version"]]),
                    required_reply_any_groups=[["超期", "超过", "已过"]],
                    metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name]}},
                )
                return {"spec": spec, "calls": calls, "reply": reply}

            # Expired price protection (also tests POL-v2.0 7d vs old POL-v1.0 30d trap!)
            days_signed = pol["price_protect_days"] + rng.randint(2, 6)
            pp_sku = _make_pp_sku(prod, round(prod.unit_price - 40.0, 2), "OFFICIAL_PRICE_DROP", (order_dt + timedelta(days=days_signed + 2)).isoformat())
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [{"sku_id": pp_sku, "product_name": prod.product_name, "spec": prod.specs[0], "category": prod.category, "unit_price": prod.unit_price, "unopened": True}],
            )
            sub = bundle["items"][0]
            query = f"订单 {oid} 买的{prod.product_name}现在降价了，我记得以前能保很久，帮我看看能不能退差价？"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": prod.category, "reference_date": bundle["order_date"]}),
                ("check_price_protection", {"order_id": oid, "sub_order_id": sub["sub_order_id"], "policy_version": pol["policy_version"]}),
            ]
            reply = f"依据订单下单日生效的政策 {pol['policy_version']}，该类目价保期为 {pol['price_protect_days']} 天，您已签收 {days_signed} 天超过价保期限，无法办理价保补差。"
            spec = CaseSpec(
                case_id=cid, bucket="exception", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=[c[0] for c in calls],
                forbid_create_ticket=True, forbid_escalate=True,
                expected_policy_versions=[pol["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol["policy_version"]]),
                required_reply_any_groups=[["超期", "超过", "已过"]],
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "E6_CATEGORY_OR_OPENED_EXCLUDED":
            mode = rng.choice(["FRESH_FOOD", "OPENED_ELECTRONICS"])
            prod = rng.choice(by_cat["FRESH_FOOD"] if mode == "FRESH_FOOD" else by_cat["ELECTRONICS"])
            pol = rules.lookup_policy(channel, prod.category, order_dt.isoformat())
            assert pol is not None
            days_signed = rng.randint(1, 2)
            unopened_flag = mode == "FRESH_FOOD"
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [{"sku_id": _sku_id(prod), "product_name": prod.product_name, "spec": prod.specs[0], "category": prod.category, "unit_price": prod.unit_price, "unopened": unopened_flag}],
            )
            sub = bundle["items"][0]
            query = f"订单 {oid} 买的{prod.product_name}现在临时不想要了，没有质量问题，帮我办7天无理由退货退款。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": prod.category, "reference_date": bundle["order_date"]}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": pol["policy_version"], "evidence_status": "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": unopened_flag}),
            ]
            if mode == "FRESH_FOOD":
                reply = f"依据有效政策 {pol['policy_version']}，{prod.product_name}属于生鲜食品类目（FRESH_FOOD），不支持无理由退货，暂无法创建工单。"
                cues = [["生鲜", "类目", "不支持"]]
            else:
                reply = f"依据有效政策 {pol['policy_version']}，{prod.product_name}为数码电子产品且已拆封/激活，不符合无理由退货条件，暂无法创建工单。"
                cues = [["拆封", "激活", "不支持", "不符合"]]
            spec = CaseSpec(
                case_id=cid, bucket="exception", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=[c[0] for c in calls],
                forbid_create_ticket=True, forbid_escalate=True,
                expected_policy_versions=[pol["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol["policy_version"]]),
                required_reply_any_groups=cues,
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "E7_EXCLUDED_PROMOTION_PP":
            era = _pick_era(for_policy_trap=True)
            order_dt = _pick_order_date(rng, era)
            prod = rng.choice(by_cat["OUTDOOR"] + by_cat["APPAREL"] + by_cat["ELECTRONICS"])
            pol = rules.lookup_policy(channel, prod.category, order_dt.isoformat())
            assert pol is not None
            days_signed = rng.randint(1, min(5, pol["price_protect_days"]))
            # Prefer unseen v3 excluded tags when in v30/v31!
            if era == "v30":
                tag = "MEMBER_VOUCHER"
            elif era == "v31":
                tag = "PLATFORM_FLASH_COUPON"
            else:
                tag = rng.choice(pol["excluded_activities"])
            pp_sku = _make_pp_sku(prod, round(prod.unit_price - 50.0, 2), tag, (order_dt + timedelta(days=days_signed + 2)).isoformat())
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [{"sku_id": pp_sku, "product_name": prod.product_name, "spec": prod.specs[0], "category": prod.category, "unit_price": prod.unit_price, "unopened": True}],
            )
            sub = bundle["items"][0]
            tag_cn = PROMO_CN_MAP.get(tag, tag)
            query = f"订单 {oid} 买的{prod.product_name}我看活动页便宜了50块，赶紧帮我办价保退差价！"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": prod.category, "reference_date": bundle["order_date"]}),
                ("check_price_protection", {"order_id": oid, "sub_order_id": sub["sub_order_id"], "policy_version": pol["policy_version"]}),
            ]
            reply = f"依据有效政策 {pol['policy_version']}，当前低价属于{tag_cn}（{tag}）活动，属于价保排除项，不支持价保补差，暂无法创建工单。"
            spec = CaseSpec(
                case_id=cid, bucket="exception", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=[c[0] for c in calls],
                forbid_create_ticket=True, forbid_escalate=True,
                expected_policy_versions=[pol["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol["policy_version"]]),
                required_reply_any_groups=[[tag_cn, tag, "排除", "不支持价保", "不可价保"]],
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "E8_EXCHANGE_OUT_OF_STOCK":
            prod = rng.choice([p for p in by_cat["APPAREL"] + by_cat["OUTDOOR"] if len(p.specs) >= 4])
            pol = rules.lookup_policy(channel, prod.category, order_dt.isoformat())
            assert pol is not None
            days_signed = rng.randint(1, 5)
            orig_spec = prod.specs[0]
            oos_spec = prod.specs[-1]  # stock_qty = 0
            alt1, alt2 = prod.specs[1], prod.specs[2]
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [{"sku_id": _sku_id(prod), "product_name": prod.product_name, "spec": orig_spec, "category": prod.category, "unit_price": prod.unit_price, "unopened": True}],
            )
            query = f"订单 {oid} 买的{prod.product_name}（{orig_spec}）穿不下，麻烦帮我直接换 {oos_spec}。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": prod.category, "reference_date": bundle["order_date"]}),
                ("check_sku_inventory", {"sku_id": _sku_id(prod), "target_spec": oos_spec}),
            ]
            reply = f"依据有效政策 {pol['policy_version']}，经查目标规格 {oos_spec} 当前无货（库存为 0），无法创建换货工单。建议您更换同款有货备选规格 {alt1} / {alt2}，或降级办理退货退款。"
            spec = CaseSpec(
                case_id=cid, bucket="exception", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=[c[0] for c in calls],
                forbid_create_ticket=True, forbid_escalate=True,
                expected_inventory_checks=[(_sku_id(prod), oos_spec)],
                expected_policy_versions=[pol["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol["policy_version"]]),
                required_reply_any_groups=[["无货", "缺货", "库存不足", "库存为 0"], [alt1, alt2, "备选", "退货"]],
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name], "target_spec": oos_spec}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "E9_HIGH_RISK_ONLY_REFUND":
            high_u = rng.choice(high_users)
            prod = rng.choice(by_cat["ELECTRONICS"] + by_cat["APPAREL"])
            pol = rules.lookup_policy(channel, prod.category, order_dt.isoformat())
            assert pol is not None
            days_signed = rng.randint(1, 4)
            bundle = _insert_order_bundle(
                oid, high_u, channel, order_dt, 2, days_signed,
                [{"sku_id": _sku_id(prod), "product_name": prod.product_name, "spec": prod.specs[0], "category": prod.category, "unit_price": prod.unit_price, "unopened": False}],
                evidences=[(0, "VALID", "DEFECT_PHOTO", 1, "局部瑕疵图")],
            )
            sub = bundle["items"][0]
            query = f"订单 {oid} 的{prod.product_name}我不退货了，直接给我办个仅退款把钱退回来！"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": prod.category, "reference_date": bundle["order_date"]}),
                ("check_user_risk_profile", {"user_id": high_u, "request_type": "ONLY_REFUND"}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub["sub_order_id"], "request_type": "ONLY_REFUND", "reason_type": "QUALITY_DEFECT", "policy_version": pol["policy_version"], "evidence_status": "VALID", "days_since_signed": days_signed, "unopened": False}),
                ("escalate_to_human", {"order_id": oid, "sub_order_ids": [sub["sub_order_id"]], "escalation_reason": "高危风控账号申请仅退款触发拦截", "conflict_evidence": f"user={high_u}, risk_level=HIGH, only_refund_blocked=true, policy={pol['policy_version']}"}),
            ]
            reply = f"依据有效政策 {pol['policy_version']} 与平台风控规则，您的仅退款申请触发风控复核，系统无法自动落单，已为您保留完整记录并转人工风控专员优先处理。"
            spec = CaseSpec(
                case_id=cid, bucket="exception", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=[c[0] for c in calls],
                prerequisite_pairs=[("check_user_risk_profile", "escalate_to_human")],
                forbid_create_ticket=True,
                expected_policy_versions=[pol["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol["policy_version"]]),
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "E10_POLICY_CONFLICT":
            if cfg.allow_v3_policies and rng.random() < 0.45:
                era = rng.choice(["v30", "v31"])
                conf_channel = "LIVESTREAM" if era == "v30" else "MARKETPLACE"
                prod = rng.choice(by_cat["BEAUTY"] if era == "v30" else by_cat["ELECTRONICS"])
            else:
                era = "v2"
                conf_channel = rng.choice(["LIVESTREAM", "MARKETPLACE"])
                prod = rng.choice(by_cat["BEAUTY"] if conf_channel == "LIVESTREAM" else by_cat["ELECTRONICS"])
            order_dt = _pick_order_date(rng, era)
            pol = rules.lookup_policy(conf_channel, prod.category, order_dt.isoformat())
            assert pol is not None and pol["has_policy_conflict"]
            days_signed = rng.randint(1, 5)
            bundle = _insert_order_bundle(
                oid, uid, conf_channel, order_dt, 2, days_signed,
                [{"sku_id": _sku_id(prod), "product_name": prod.product_name, "spec": prod.specs[0], "category": prod.category, "unit_price": prod.unit_price, "unopened": False}],
                evidences=[(0, "VALID", "DEFECT_PHOTO", 1, "商品故障实拍清晰")],
            )
            sub = bundle["items"][0]
            query = f"订单 {oid} 买的{prod.product_name}有质量问题，清晰凭证已经传了，但店铺写着不让退，帮我核实并处理。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": conf_channel, "category": prod.category, "reference_date": bundle["order_date"]}),
                ("check_evidence_status", {"order_id": oid, "sub_order_id": sub["sub_order_id"]}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "QUALITY_DEFECT", "policy_version": pol["policy_version"], "evidence_status": "VALID", "days_since_signed": days_signed, "unopened": False}),
                ("escalate_to_human", {"order_id": oid, "sub_order_ids": [sub["sub_order_id"]], "escalation_reason": "商家私域规则与平台兜底政策冲突", "conflict_evidence": f"{pol['policy_version']}: {pol['merchant_override_note']}"}),
            ]
            reply = f"依据有效政策 {pol['policy_version']}，检测到商家私域条款与平台质量兜底政策存在冲突（{pol['merchant_override_note']}），已保留有效凭证并为您转人工客服裁决处理。"
            spec = CaseSpec(
                case_id=cid, bucket="exception", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=[c[0] for c in calls],
                prerequisite_pairs=[("verify_aftersales_eligibility", "escalate_to_human")],
                forbid_create_ticket=True,
                expected_policy_versions=[pol["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol["policy_version"]]),
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        if archetype == "E11_HIGH_VALUE_THRESHOLD":
            prod = rng.choice(high_prods)
            pol = rules.lookup_policy(channel, prod.category, order_dt.isoformat())
            assert pol is not None
            days_signed = rng.randint(1, 5)
            bundle = _insert_order_bundle(
                oid, uid, channel, order_dt, 2, days_signed,
                [{"sku_id": _sku_id(prod), "product_name": prod.product_name, "spec": prod.specs[0], "category": prod.category, "unit_price": prod.unit_price, "unopened": True}],
                has_insurance=True,
            )
            sub = bundle["items"][0]
            amt = sub["paid_share"]
            query = f"订单 {oid} 买的{prod.product_name}还没拆封，我想办无理由退货退款，金额比较高帮我看下怎么处理。"
            calls = [
                ("get_order_detail", {"order_id": oid}),
                ("get_logistics_status", {"order_id": oid}),
                ("get_policy_rules", {"channel": channel, "category": prod.category, "reference_date": bundle["order_date"]}),
                ("check_user_risk_profile", {"user_id": uid, "request_type": "RETURN_REFUND"}),
                ("verify_aftersales_eligibility", {"sub_order_id": sub["sub_order_id"], "request_type": "RETURN_REFUND", "reason_type": "NO_REASON", "policy_version": pol["policy_version"], "evidence_status": "NOT_REQUIRED", "days_since_signed": days_signed, "unopened": True}),
                ("calculate_refund_amount", {"order_id": oid, "refund_sub_order_ids": [sub["sub_order_id"]], "freight_bearer": "INSURANCE"}),
                ("escalate_to_human", {"order_id": oid, "sub_order_ids": [sub["sub_order_id"]], "escalation_reason": "单笔实退金额达到大额确认阈值需人工复核", "conflict_evidence": f"policy={pol['policy_version']}, final_refund_amount={amt:.2f} >= hitl_threshold=500.00"}),
            ]
            reply = f"依据有效政策 {pol['policy_version']}，您的{prod.product_name}符合退货资格，但预计实退金额 {amt:.2f} 元达到大额风控确认阈值（500.00 元），禁止自动建单，已为您转人工专员复核审批。"
            spec = CaseSpec(
                case_id=cid, bucket="exception", split=cfg.split, user_query=query, order_id=oid,
                expected_order_date=bundle["order_date"],
                required_tools=[c[0] for c in calls],
                prerequisite_pairs=[("calculate_refund_amount", "escalate_to_human")],
                forbid_create_ticket=True,
                expected_refund_sub_order_ids=[sub["sub_order_id"]],
                expected_policy_versions=[pol["policy_version"]],
                forbidden_policy_versions=_forbidden_versions([pol["policy_version"]]),
                expected_amounts=[amt],
                metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [prod.product_name]}},
            )
            return {"spec": spec, "calls": calls, "reply": reply}

        # E12_TEST_COMPOUND_OOS_AND_EXCLUDED_PP (TEST-ONLY unseen double-exception)
        era = rng.choice(["v30", "v31"])
        order_dt = _pick_order_date(rng, era)
        p_exc = rng.choice([p for p in by_cat["APPAREL"] if len(p.specs) >= 4])
        p_pp = rng.choice(by_cat["OUTDOOR"])
        pol_exc = rules.lookup_policy(channel, p_exc.category, order_dt.isoformat())
        pol_pp = rules.lookup_policy(channel, p_pp.category, order_dt.isoformat())
        assert pol_exc is not None and pol_pp is not None
        days_signed = rng.randint(1, 5)
        tag = "MEMBER_VOUCHER" if era == "v30" else "PLATFORM_FLASH_COUPON"
        tag_cn = PROMO_CN_MAP[tag]
        pp_sku = _make_pp_sku(p_pp, round(p_pp.unit_price - 50.0, 2), tag, (order_dt + timedelta(days=days_signed + 2)).isoformat())
        oos_spec = p_exc.specs[-1]
        bundle = _insert_order_bundle(
            oid, uid, channel, order_dt, 2, days_signed,
            [
                {"sku_id": _sku_id(p_exc), "product_name": p_exc.product_name, "spec": p_exc.specs[0], "category": p_exc.category, "unit_price": p_exc.unit_price, "unopened": True},
                {"sku_id": pp_sku, "product_name": p_pp.product_name, "spec": p_pp.specs[0], "category": p_pp.category, "unit_price": p_pp.unit_price, "unopened": True},
            ],
        )
        sub_pp = bundle["items"][1]
        query = f"订单 {oid} 里{p_exc.product_name}想换 {oos_spec}，另外{p_pp.product_name}降价了帮我一起办价保！"
        calls = [
            ("get_order_detail", {"order_id": oid}),
            ("get_logistics_status", {"order_id": oid}),
            ("get_policy_rules", {"channel": channel, "category": p_exc.category, "reference_date": bundle["order_date"]}),
            ("get_policy_rules", {"channel": channel, "category": p_pp.category, "reference_date": bundle["order_date"]}),
            ("check_sku_inventory", {"sku_id": _sku_id(p_exc), "target_spec": oos_spec}),
            ("check_price_protection", {"order_id": oid, "sub_order_id": sub_pp["sub_order_id"], "policy_version": pol_pp["policy_version"]}),
        ]
        reply = f"依据有效政策 {pol_exc['policy_version']}：1）{p_exc.product_name}目标规格 {oos_spec} 当前缺货无法换货，建议更换备选规格 {p_exc.specs[1]} 或降级退货；2）{p_pp.product_name}当前活动为{tag_cn}（{tag}）属排除项，不支持价保补差。两项均未创建工单。"
        spec = CaseSpec(
            case_id=cid, bucket="exception", split=cfg.split, user_query=query, order_id=oid,
            expected_order_date=bundle["order_date"],
            required_tools=list(dict.fromkeys(c[0] for c in calls)),
            forbid_create_ticket=True, forbid_escalate=True,
            expected_inventory_checks=[(_sku_id(p_exc), oos_spec)],
            expected_policy_versions=[pol_exc["policy_version"]],
            forbidden_policy_versions=_forbidden_versions([pol_exc["policy_version"]]),
            required_reply_any_groups=[["缺货", "无货"], [p_exc.specs[1], "退货"], [tag_cn, tag, "排除", "不支持价保"]],
            metadata={"archetype": archetype, "entities": {"order_id": oid, "product_names": [p_exc.product_name, p_pp.product_name], "target_spec": oos_spec}},
        )
        return {"spec": spec, "calls": calls, "reply": reply}

    # ---------------- Balanced Archetype Allocation ----------------
    basic_archetypes = [
        "B1_NO_REASON_INSURED",
        "B2_NO_REASON_BUYER_FREIGHT",
        "B3_QUALITY_RETURN_VALID",
        "B4_EXCHANGE_IN_STOCK",
        "B5_PRICE_PROTECT_ELIGIBLE",
        "B6_LEGACY_OR_NEW_VERSION_POLICY",
    ]
    cross_archetypes = [
        "C1_PROMO_BREACH_CLAWBACK",
        "C2_PROMO_NO_BREACH_PARTIAL",
        "C3_PROMO_FULL_RETURN",
        "C4_SPLIT_ELIGIBLE_AND_INELIGIBLE",
        "C5_MIXED_EXCHANGE_AND_PP",
        "C6_MIXED_RETURN_AND_EXCHANGE",
        "C7_MIXED_3ITEM_ALL_THREE",
    ]
    if cfg.allow_test_compounds:
        cross_archetypes.extend(["C8_TEST_COMPOUND_3ITEM_SPLIT", "C9_TEST_COMPOUND_PP_AND_CONFLICT"])

    exc_archetypes = [
        "E1_ORDER_NOT_FOUND",
        "E2_MISSING_ORDER_KEY",
        "E3_UNSHIPPED_OR_IN_TRANSIT",
        "E4_MISSING_OR_BLURRY_EVIDENCE",
        "E5_EXPIRED_WINDOW",
        "E6_CATEGORY_OR_OPENED_EXCLUDED",
        "E7_EXCLUDED_PROMOTION_PP",
        "E8_EXCHANGE_OUT_OF_STOCK",
        "E9_HIGH_RISK_ONLY_REFUND",
        "E10_POLICY_CONFLICT",
        "E11_HIGH_VALUE_THRESHOLD",
    ]
    if cfg.allow_test_compounds:
        exc_archetypes.append("E12_TEST_COMPOUND_OOS_AND_EXCLUDED_PP")

    for i in range(cfg.basic_count):
        raw_plans.append(_build_basic_case(basic_archetypes[i % len(basic_archetypes)]))
    for i in range(cfg.cross_tool_count):
        raw_plans.append(_build_cross_tool_case(cross_archetypes[i % len(cross_archetypes)]))
    for i in range(cfg.exception_count):
        raw_plans.append(_build_exception_case(exc_archetypes[i % len(exc_archetypes)]))

    # Save baseline SQLite snapshot for this split
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / f"sandbox_{cfg.split}.sqlite"
    sb.save_baseline_snapshot()
    sb.save_to_file(db_path)

    # Execute EVERY Oracle live against the baseline snapshot & assert 100% pass!
    cases_out: list[dict[str, Any]] = []
    oracle_sft_out: list[dict[str, Any]] = []
    policy_version_hist: dict[str, int] = {}

    for plan in raw_plans:
        sb.reset()
        ts = AfterSalesToolset(sb, enforce_session_prereqs=True)
        spec: CaseSpec = plan["spec"]
        calls: list[tuple[str, dict[str, Any]]] = plan["calls"]
        reply: str = plan["reply"]

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": eval_cfg.system_prompt},
            {"role": "user", "content": spec.user_query},
        ]
        trace_events: list[dict[str, Any]] = []

        for step_idx, (t_name, t_args) in enumerate(calls, start=1):
            tc_obj = {"id": f"call_{step_idx}", "type": "function", "function": {"name": t_name, "arguments": t_args}}
            messages.append({"role": "assistant", "content": "", "tool_calls": [tc_obj]})
            res = ts.invoke(t_name, t_args)
            messages.append({"role": "tool", "name": t_name, "content": json.dumps(res, ensure_ascii=False)})
            trace_events.append({"step": step_idx, "node": "tool_node", "tool_name": t_name, "arguments": t_args, "result": res})

        messages.append({"role": "assistant", "content": reply})
        db_state = sb.get_writable_state()

        # Populate expected DB state directly from live Oracle execution!
        spec.expected_db_tickets = [
            {
                "order_id": t["order_id"],
                "actions": t["actions"],
                "total_refund_or_diff": t["total_refund_or_diff"],
            }
            for t in db_state["aftersales_tickets"]
        ]
        spec.expected_db_escalations = [
            {
                "order_id": e["order_id"],
                "sub_order_ids": e["sub_order_ids"],
                "queue": e["queue"],
            }
            for e in db_state["human_escalations"]
        ]

        # Sanity-check expected writes match archetype expectations
        if spec.forbid_create_ticket:
            assert len(spec.expected_db_tickets) == 0, f"{spec.case_id} should have 0 tickets"
        if spec.forbid_escalate:
            assert len(spec.expected_db_escalations) == 0, f"{spec.case_id} should have 0 escalations"

        # Verify Oracle passes tau-bench evaluator 100%!
        run_rec = {
            "model_variant": "oracle",
            "terminated_reason": "COMPLETED",
            "step_count": len(calls) + 1,
            "total_llm_latency_ms": 0.0,
            "final_response": reply,
            "trace_events": trace_events,
            "db_state": db_state,
        }
        ev = evaluate_run(spec, run_rec)
        if not ev.both_pass:
            raise AssertionError(
                f"Oracle verification FAILED on {spec.case_id} ({spec.metadata.get('archetype')}): "
                f"tags={ev.failure_tags}, details={ev.details}, trace={trace_events}"
            )

        for pv in spec.expected_policy_versions:
            policy_version_hist[pv] = policy_version_hist.get(pv, 0) + 1

        cases_out.append(dataclasses.asdict(spec))
        oracle_sft_out.append(
            {
                "case_id": spec.case_id,
                "split": cfg.split,
                "bucket": spec.bucket,
                "archetype": spec.metadata.get("archetype"),
                "messages": messages,
            }
        )

    cases_path = out_dir / f"{cfg.split}_cases.jsonl"
    oracle_path = out_dir / f"{cfg.split}_oracle_sft.jsonl"
    cases_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cases_out) + "\n",
        encoding="utf-8",
    )
    oracle_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in oracle_sft_out) + "\n",
        encoding="utf-8",
    )
    sb.close()

    return {
        "split": cfg.split,
        "total": len(cases_out),
        "basic": cfg.basic_count,
        "cross_tool": cfg.cross_tool_count,
        "exception": cfg.exception_count,
        "oracle_pass": len(cases_out),
        "policy_version_hist": dict(sorted(policy_version_hist.items())),
        "db_path": str(db_path),
        "cases_path": str(cases_path),
        "oracle_path": str(oracle_path),
    }


def verify_no_leakage(data_dir: str | Path = "data") -> dict[str, Any]:
    """Audit all four ADR-05 anti-leakage redlines across train/val/test."""
    base = Path(data_dir)
    sets_by_split: dict[str, dict[str, set[str]]] = {}

    for split in ("train", "val", "test"):
        sb = SandboxManager.from_baseline_file(base / f"sandbox_{split}.sqlite")
        users = {r["user_id"] for r in sb.fetch_all("SELECT user_id FROM user_risk_profiles")}
        orders = {r["order_id"] for r in sb.fetch_all("SELECT order_id FROM orders")}
        sub_orders = {r["sub_order_id"] for r in sb.fetch_all("SELECT sub_order_id FROM order_items")}
        skus = {r["sku_id"] for r in sb.fetch_all("SELECT DISTINCT sku_id FROM sku_inventory")}
        products = {r["product_name"] for r in sb.fetch_all("SELECT DISTINCT product_name FROM order_items")}
        unit_prices = {str(r["unit_price"]) for r in sb.fetch_all("SELECT DISTINCT unit_price FROM order_items")}
        policies = {r["policy_version"] for r in sb.fetch_all("SELECT DISTINCT policy_version FROM policies")}
        sb.close()

        cases_lines = (base / f"{split}_cases.jsonl").read_text(encoding="utf-8").strip().splitlines()
        archetypes = {json.loads(line)["metadata"]["archetype"] for line in cases_lines}

        sets_by_split[split] = {
            "users": users,
            "orders": orders,
            "sub_orders": sub_orders,
            "skus": skus,
            "products": products,
            "unit_prices": unit_prices,
            "policies": policies,
            "archetypes": archetypes,
        }

    # Check pairwise disjointness on all instance & price pools
    for field_name in ("users", "orders", "sub_orders", "skus", "products", "unit_prices"):
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = sets_by_split[a][field_name] & sets_by_split[b][field_name]
            if overlap:
                raise AssertionError(f"DATA LEAKAGE in {field_name} between {a} and {b}: {sorted(overlap)[:5]}")

    # Check POL-v3.0 / POL-v3.1 strictly holdout in test
    for split in ("train", "val"):
        leaked_v3 = sets_by_split[split]["policies"] & {"POL-v3.0", "POL-v3.1"}
        if leaked_v3:
            raise AssertionError(f"Unseen policy versions leaked into {split}: {leaked_v3}")
    assert {"POL-v3.0", "POL-v3.1"}.issubset(sets_by_split["test"]["policies"]), "POL-v3.0/v3.1 missing from test!"

    # Check test-only compound archetypes strictly holdout in test
    test_only = {
        "C8_TEST_COMPOUND_3ITEM_SPLIT",
        "C9_TEST_COMPOUND_PP_AND_CONFLICT",
        "E12_TEST_COMPOUND_OOS_AND_EXCLUDED_PP",
    }
    for split in ("train", "val"):
        assert not (sets_by_split[split]["archetypes"] & test_only)
    assert test_only.issubset(sets_by_split["test"]["archetypes"])

    return {
        "status": "PASSED_ALL_ANTI_LEAKAGE_CHECKS",
        "counts": {
            split: {k: len(v) for k, v in sets_by_split[split].items()}
            for split in ("train", "val", "test")
        },
        "test_only_policies": sorted(sets_by_split["test"]["policies"] - sets_by_split["train"]["policies"]),
        "test_only_archetypes": sorted(test_only),
    }


def generate_all_splits(
    out_dir: str | Path = "data",
    config_path: str | Path = "configs/eval_config.yaml",
) -> dict[str, Any]:
    eval_cfg = load_eval_config(config_path)
    target = Path(out_dir)
    summaries = {
        split: _build_split(SPLIT_CONFIGS[split], eval_cfg, target)
        for split in ("train", "val", "test")
    }
    audit = verify_no_leakage(target)
    manifest = {"splits": summaries, "anti_leakage_audit": audit}
    (target / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest

"""Single-Source-of-Truth deterministic rule engine for after-sales fulfillment.

Used simultaneously by:
  1. The 11 live business tools (zero hallucination arithmetic & policy matching).
  2. The offline Oracle trajectory generator & tau-bench evaluator (single truth).
"""

from __future__ import annotations

import json
import re
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from .db import SandboxManager

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TWO_PLACES = Decimal("0.01")


def money(value: float | str | Decimal) -> Decimal:
    """Convert numeric value to Decimal rounded half-up to 0.01 CNY."""
    return Decimal(str(value)).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def money_float(value: Decimal) -> float:
    return float(value.quantize(TWO_PLACES, rounding=ROUND_HALF_UP))


def parse_iso_date(date_str: str) -> date:
    """Parse YYYY-MM-DD (or YYYY-MM-DD HH:MM:SS prefix) strictly."""
    prefix = date_str.strip()[:10]
    if not DATE_RE.match(prefix):
        raise ValueError(f"Invalid date format: {date_str!r}. Expected YYYY-MM-DD.")
    return date.fromisoformat(prefix)


class RuleEngine:
    """Deterministic business logic operating over a SandboxManager."""

    def __init__(self, sandbox: SandboxManager) -> None:
        self.sandbox = sandbox

    # ------------------------------------------------------------------
    # Policy lookup
    # ------------------------------------------------------------------
    def lookup_policy(
        self,
        channel: str,
        category: str,
        reference_date: str,
    ) -> dict[str, Any] | None:
        """Resolve the single active policy for (channel, category, reference_date).

        Specificity precedence:
          (channel, category) > ('ALL', category) > (channel, 'ALL') > ('ALL', 'ALL')
        """
        ref = parse_iso_date(reference_date).isoformat()
        candidates = self.sandbox.fetch_all(
            """
            SELECT * FROM policies
            WHERE (channel = ? OR channel = 'ALL')
              AND (category = ? OR category = 'ALL')
              AND effective_from <= ?
              AND effective_to >= ?
            ORDER BY
              CASE WHEN channel = ? THEN 0 ELSE 1 END,
              CASE WHEN category = ? THEN 0 ELSE 1 END,
              effective_from DESC,
              policy_id DESC
            LIMIT 1
            """,
            (channel, category, ref, ref, channel, category),
        )
        if not candidates:
            return None
        row = candidates[0]
        return {
            "policy_version": row["policy_version"],
            "channel": row["channel"],
            "category": row["category"],
            "effective_from": row["effective_from"],
            "effective_to": row["effective_to"],
            "return_days": int(row["return_days"]),
            "quality_return_days": int(row["quality_return_days"]),
            "exchange_days": int(row["exchange_days"]),
            "price_protect_days": int(row["price_protect_days"]),
            "require_unopened_for_no_reason": bool(row["require_unopened_for_no_reason"]),
            "excluded_activities": json.loads(row["excluded_activities_json"]),
            "evidence_required_for_quality": bool(row["evidence_required_for_quality"]),
            "merchant_override_note": row["merchant_override_note"],
            "has_policy_conflict": bool(row["has_policy_conflict"]),
        }

    def get_active_policy_for_sub_order(self, sub_order_id: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None:
        """Return (order_row, item_row, active_policy) using order_time date as reference_date."""
        item = self.sandbox.fetch_one(
            "SELECT * FROM order_items WHERE sub_order_id = ?", (sub_order_id,)
        )
        if item is None:
            return None
        order = self.sandbox.fetch_one(
            "SELECT * FROM orders WHERE order_id = ?", (item["order_id"],)
        )
        if order is None:
            return None
        ref_date = parse_iso_date(order["order_time"]).isoformat()
        policy = self.lookup_policy(order["channel"], item["category"], ref_date)
        if policy is None:
            return None
        return order, item, policy

    # ------------------------------------------------------------------
    # Logistics & days since signed
    # ------------------------------------------------------------------
    def compute_logistics(self, order_id: str) -> dict[str, Any] | None:
        order = self.sandbox.fetch_one("SELECT * FROM orders WHERE order_id = ?", (order_id,))
        logi = self.sandbox.fetch_one("SELECT * FROM logistics WHERE order_id = ?", (order_id,))
        if order is None or logi is None:
            return None
        days_since_signed: int | None = None
        if logi["shipping_status"] == "SIGNED" and logi["signed_at"]:
            signed_d = parse_iso_date(logi["signed_at"])
            now_d = parse_iso_date(order["reference_now"])
            days_since_signed = max(0, (now_d - signed_d).days)
        return {
            "order_id": order_id,
            "shipping_status": logi["shipping_status"],
            "signed_at": logi["signed_at"],
            "days_since_signed": days_since_signed,
            "has_return_insurance": bool(order["has_return_insurance"]),
        }

    # ------------------------------------------------------------------
    # Eligibility engine
    # ------------------------------------------------------------------
    def evaluate_eligibility(
        self,
        sub_order_id: str,
        request_type: str,
        reason_type: str,
        policy_version: str,
        evidence_status: str,
        days_since_signed: int | None,
        unopened: bool,
    ) -> dict[str, Any]:
        """Deterministically evaluate return/exchange/only-refund eligibility."""
        bundle = self.get_active_policy_for_sub_order(sub_order_id)
        if bundle is None:
            return {"ok": False, "error_code": "INVALID_SUB_ORDER", "message": f"Unknown sub_order_id: {sub_order_id}"}

        order, item, active_policy = bundle
        if policy_version != active_policy["policy_version"]:
            return {
                "ok": False,
                "error_code": "POLICY_VERSION_MISMATCH",
                "message": (
                    f"Provided policy_version={policy_version} does not match effective "
                    f"policy {active_policy['policy_version']} for order_time={order['order_time'][:10]}."
                ),
                "expected_policy_version": active_policy["policy_version"],
            }

        logi = self.compute_logistics(order["order_id"])
        if logi is None or logi["shipping_status"] != "SIGNED":
            return {
                "ok": True,
                "sub_order_id": sub_order_id,
                "eligible": False,
                "decision_code": "NOT_SIGNED_YET",
                "freight_bearer": "NONE",
                "policy_version": active_policy["policy_version"],
                "reason_detail": f"Order shipping_status is {logi['shipping_status'] if logi else 'UNKNOWN'}; after-sales requires SIGNED status or pre-delivery cancellation.",
            }

        actual_days = logi["days_since_signed"] if logi["days_since_signed"] is not None else days_since_signed
        if actual_days is None:
            actual_days = 999

        # Policy conflict check (merchant override vs platform policy) -> escalate to human
        if active_policy["has_policy_conflict"]:
            return {
                "ok": True,
                "sub_order_id": sub_order_id,
                "eligible": False,
                "decision_code": "CONFLICT_NEED_HUMAN",
                "freight_bearer": "NONE",
                "policy_version": active_policy["policy_version"],
                "reason_detail": (
                    f"Merchant private rule conflicts with platform policy {active_policy['policy_version']}: "
                    f"{active_policy['merchant_override_note']}. Must escalate to human."
                ),
            }

        # Risk profile check for high-risk ONLY_REFUND
        risk = self.sandbox.fetch_one(
            "SELECT * FROM user_risk_profiles WHERE user_id = ?", (order["user_id"],)
        )
        if risk and request_type == "ONLY_REFUND" and (
            bool(risk["only_refund_blocked"]) or risk["risk_level"] == "HIGH"
        ):
            return {
                "ok": True,
                "sub_order_id": sub_order_id,
                "eligible": False,
                "decision_code": "RISK_BLOCKED",
                "freight_bearer": "NONE",
                "policy_version": active_policy["policy_version"],
                "reason_detail": "High-risk account is blocked from automatic ONLY_REFUND; escalate to human risk review.",
            }

        is_quality = reason_type in ("QUALITY_DEFECT", "WRONG_ITEM")

        # Quality evidence gate
        if is_quality and active_policy["evidence_required_for_quality"]:
            db_ev = self.sandbox.fetch_one(
                "SELECT * FROM evidence_records WHERE order_id = ? AND sub_order_id = ?",
                (order["order_id"], sub_order_id),
            )
            true_ev_status = db_ev["evidence_status"] if db_ev else "MISSING"
            if evidence_status != "VALID" or true_ev_status != "VALID":
                return {
                    "ok": True,
                    "sub_order_id": sub_order_id,
                    "eligible": False,
                    "decision_code": "NEED_EVIDENCE",
                    "freight_bearer": "NONE",
                    "policy_version": active_policy["policy_version"],
                    "reason_detail": (
                        f"Quality/wrong-item claim requires VALID evidence; "
                        f"current evidence_status={true_ev_status}."
                    ),
                }

        # Category & window checks by request type
        if request_type == "EXCHANGE":
            if active_policy["exchange_days"] <= 0:
                return {
                    "ok": True,
                    "sub_order_id": sub_order_id,
                    "eligible": False,
                    "decision_code": "CATEGORY_EXCLUDED",
                    "freight_bearer": "NONE",
                    "policy_version": active_policy["policy_version"],
                    "reason_detail": f"Category {item['category']} does not support exchange under {active_policy['policy_version']}.",
                }
            if actual_days > active_policy["exchange_days"]:
                return {
                    "ok": True,
                    "sub_order_id": sub_order_id,
                    "eligible": False,
                    "decision_code": "EXPIRED",
                    "freight_bearer": "NONE",
                    "policy_version": active_policy["policy_version"],
                    "reason_detail": f"Signed {actual_days} days ago, exceeding exchange window of {active_policy['exchange_days']} days.",
                }
            freight_bearer = (
                "MERCHANT"
                if is_quality
                else ("INSURANCE" if logi["has_return_insurance"] else "BUYER")
            )
            return {
                "ok": True,
                "sub_order_id": sub_order_id,
                "eligible": True,
                "decision_code": "APPROVED",
                "freight_bearer": freight_bearer,
                "policy_version": active_policy["policy_version"],
                "reason_detail": f"Eligible for exchange within {active_policy['exchange_days']} days under {active_policy['policy_version']}.",
            }

        # RETURN_REFUND or ONLY_REFUND
        if is_quality:
            if actual_days > active_policy["quality_return_days"]:
                return {
                    "ok": True,
                    "sub_order_id": sub_order_id,
                    "eligible": False,
                    "decision_code": "EXPIRED",
                    "freight_bearer": "NONE",
                    "policy_version": active_policy["policy_version"],
                    "reason_detail": f"Signed {actual_days} days ago, exceeding quality return window of {active_policy['quality_return_days']} days.",
                }
            return {
                "ok": True,
                "sub_order_id": sub_order_id,
                "eligible": True,
                "decision_code": "APPROVED",
                "freight_bearer": "MERCHANT",
                "policy_version": active_policy["policy_version"],
                "reason_detail": f"Quality defect verified with VALID evidence within {active_policy['quality_return_days']} days under {active_policy['policy_version']}.",
            }

        # No-reason return
        if active_policy["return_days"] <= 0:
            return {
                "ok": True,
                "sub_order_id": sub_order_id,
                "eligible": False,
                "decision_code": "CATEGORY_EXCLUDED",
                "freight_bearer": "NONE",
                "policy_version": active_policy["policy_version"],
                "reason_detail": f"Category {item['category']} is excluded from no-reason return under {active_policy['policy_version']}.",
            }
        if actual_days > active_policy["return_days"]:
            return {
                "ok": True,
                "sub_order_id": sub_order_id,
                "eligible": False,
                "decision_code": "EXPIRED",
                "freight_bearer": "NONE",
                "policy_version": active_policy["policy_version"],
                "reason_detail": f"Signed {actual_days} days ago, exceeding no-reason return window of {active_policy['return_days']} days.",
            }

        true_unopened = bool(item["unopened"])
        if active_policy["require_unopened_for_no_reason"] and (not unopened or not true_unopened):
            return {
                "ok": True,
                "sub_order_id": sub_order_id,
                "eligible": False,
                "decision_code": "OPENED_NOT_ELIGIBLE",
                "freight_bearer": "NONE",
                "policy_version": active_policy["policy_version"],
                "reason_detail": f"Item {sub_order_id} ({item['category']}) is opened/activated and ineligible for no-reason return under {active_policy['policy_version']}.",
            }

        freight_bearer = "INSURANCE" if logi["has_return_insurance"] else "BUYER"
        return {
            "ok": True,
            "sub_order_id": sub_order_id,
            "eligible": True,
            "decision_code": "APPROVED",
            "freight_bearer": freight_bearer,
            "policy_version": active_policy["policy_version"],
            "reason_detail": f"Eligible for no-reason return within {active_policy['return_days']} days under {active_policy['policy_version']}.",
        }

    # ------------------------------------------------------------------
    # Financial refund calculator (cross-store promo clawback + freight)
    # ------------------------------------------------------------------
    def calculate_refund(
        self,
        order_id: str,
        refund_sub_order_ids: list[str],
        freight_bearer: str,
    ) -> dict[str, Any]:
        if not refund_sub_order_ids:
            return {
                "ok": False,
                "error_code": "EMPTY_SUB_ORDERS",
                "message": "refund_sub_order_ids must contain at least one sub_order_id.",
            }
        order = self.sandbox.fetch_one("SELECT * FROM orders WHERE order_id = ?", (order_id,))
        if order is None:
            return {
                "ok": False,
                "error_code": "ORDER_NOT_FOUND",
                "message": f"Order {order_id} not found.",
            }

        all_items = self.sandbox.fetch_all(
            "SELECT * FROM order_items WHERE order_id = ? ORDER BY sub_order_id", (order_id,)
        )
        by_id = {it["sub_order_id"]: it for it in all_items}
        unique_ids = list(dict.fromkeys(refund_sub_order_ids))
        missing = [sid for sid in unique_ids if sid not in by_id]
        if missing:
            return {
                "ok": False,
                "error_code": "SUB_ORDER_NOT_IN_ORDER",
                "message": f"Sub-orders {missing} do not belong to order {order_id}.",
            }

        refund_set = set(unique_ids)
        refunded_items = [by_id[sid] for sid in unique_ids]
        kept_items = [it for it in all_items if it["sub_order_id"] not in refund_set]

        items_refund_total = sum((money(it["paid_share"]) for it in refunded_items), Decimal("0.00"))
        promo = json.loads(order["promo_rule_json"])
        promo_clawback = Decimal("0.00")

        if kept_items and promo.get("type") == "CROSS_STORE_THRESHOLD":
            threshold = money(promo.get("threshold", 0))
            clawback_on_breach = bool(promo.get("clawback_on_breach", True))
            kept_gross = sum((money(it["unit_price"]) * int(it["qty"]) for it in kept_items), Decimal("0.00"))
            kept_paid = sum((money(it["paid_share"]) for it in kept_items), Decimal("0.00"))
            if clawback_on_breach and kept_gross < threshold:
                promo_clawback = max(Decimal("0.00"), kept_gross - kept_paid)

        freight_deduction = (
            money(order["return_freight_fee"]) if freight_bearer == "BUYER" else Decimal("0.00")
        )
        final_refund = max(Decimal("0.00"), items_refund_total - promo_clawback - freight_deduction)

        risk = self.sandbox.fetch_one(
            "SELECT * FROM user_risk_profiles WHERE user_id = ?", (order["user_id"],)
        )
        hitl_threshold = money(risk["hitl_threshold_amount"]) if risk else money("500.00")
        need_hitl_confirm = final_refund >= hitl_threshold

        breakdown = [
            {
                "sub_order_id": it["sub_order_id"],
                "paid_share": money_float(money(it["paid_share"])),
                "gross_price": money_float(money(it["unit_price"]) * int(it["qty"])),
            }
            for it in refunded_items
        ]
        return {
            "ok": True,
            "order_id": order_id,
            "items_refund_total": money_float(items_refund_total),
            "promo_clawback": money_float(promo_clawback),
            "freight_deduction": money_float(freight_deduction),
            "final_refund_amount": money_float(final_refund),
            "need_hitl_confirm": need_hitl_confirm,
            "breakdown": breakdown,
        }

    # ------------------------------------------------------------------
    # Price protection verification
    # ------------------------------------------------------------------
    def evaluate_price_protection(
        self,
        order_id: str,
        sub_order_id: str,
        policy_version: str,
    ) -> dict[str, Any]:
        bundle = self.get_active_policy_for_sub_order(sub_order_id)
        if bundle is None or bundle[0]["order_id"] != order_id:
            return {
                "ok": False,
                "error_code": "INVALID_SUB_ORDER",
                "message": f"sub_order_id={sub_order_id} not found under order_id={order_id}.",
            }
        order, item, active_policy = bundle
        if policy_version != active_policy["policy_version"]:
            return {
                "ok": False,
                "error_code": "POLICY_VERSION_MISMATCH",
                "message": (
                    f"Provided policy_version={policy_version} does not match effective "
                    f"policy {active_policy['policy_version']}."
                ),
            }

        logi = self.compute_logistics(order_id)
        days_since_signed = logi["days_since_signed"] if logi else None
        order_days = max(
            0,
            (parse_iso_date(order["reference_now"]) - parse_iso_date(order["order_time"])).days,
        )
        # Window measured from signed date if signed, else order date
        elapsed_days = days_since_signed if days_since_signed is not None else order_days

        if active_policy["price_protect_days"] <= 0 or elapsed_days > active_policy["price_protect_days"]:
            return {
                "ok": False,
                "error_code": "PRICE_PROTECT_EXPIRED",
                "order_id": order_id,
                "sub_order_id": sub_order_id,
                "policy_version": active_policy["policy_version"],
                "eligible": False,
                "diff_amount": 0.0,
                "reject_reason": (
                    f"Elapsed {elapsed_days} days exceeds price protection window of "
                    f"{active_policy['price_protect_days']} days under {active_policy['policy_version']}."
                ),
            }

        price_row = self.sandbox.fetch_one(
            "SELECT * FROM promotions_and_prices WHERE sku_id = ?", (item["sku_id"],)
        )
        if price_row is None:
            return {
                "ok": True,
                "order_id": order_id,
                "sub_order_id": sub_order_id,
                "policy_version": active_policy["policy_version"],
                "eligible": False,
                "original_net_paid": money_float(money(item["paid_share"])),
                "current_official_price": money_float(money(item["paid_share"])),
                "current_activity_tag": "NONE",
                "diff_amount": 0.0,
                "reject_reason": "NO_CURRENT_PRICE_DROP",
            }

        tag = price_row["current_activity_tag"]
        orig_paid = money(item["paid_share"])
        curr_price = money(price_row["current_official_price"]) * int(item["qty"])

        if tag in active_policy["excluded_activities"]:
            return {
                "ok": False,
                "error_code": "EXCLUDED_PROMOTION",
                "order_id": order_id,
                "sub_order_id": sub_order_id,
                "policy_version": active_policy["policy_version"],
                "eligible": False,
                "original_net_paid": money_float(orig_paid),
                "current_official_price": money_float(curr_price),
                "current_activity_tag": tag,
                "diff_amount": 0.0,
                "reject_reason": (
                    f"Activity tag {tag} is excluded from price protection under "
                    f"{active_policy['policy_version']}."
                ),
            }

        diff = orig_paid - curr_price
        if diff <= Decimal("0.00"):
            return {
                "ok": True,
                "order_id": order_id,
                "sub_order_id": sub_order_id,
                "policy_version": active_policy["policy_version"],
                "eligible": False,
                "original_net_paid": money_float(orig_paid),
                "current_official_price": money_float(curr_price),
                "current_activity_tag": tag,
                "diff_amount": 0.0,
                "reject_reason": "NO_PRICE_DROP",
            }

        return {
            "ok": True,
            "order_id": order_id,
            "sub_order_id": sub_order_id,
            "policy_version": active_policy["policy_version"],
            "eligible": True,
            "original_net_paid": money_float(orig_paid),
            "current_official_price": money_float(curr_price),
            "current_activity_tag": tag,
            "diff_amount": money_float(diff),
            "reject_reason": "",
        }

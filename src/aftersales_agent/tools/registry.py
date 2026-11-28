"""Implementation of all 11 deterministic e-commerce after-sales business tools.

Design guarantees (ADR-04 & Eval Spec):
  - Compact JSON responses to stay within 2,000-3,000 tokens per 8-step trajectory.
  - Explicit standardized error codes for every invalid / missing / blocked case.
  - Deterministic write guards on create_aftersales_ticket that block missing evidence,
    expired windows, out-of-stock exchanges, excluded promotions, policy conflicts,
    high-risk accounts, amount tampering, and skipped prerequisite checks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from pydantic import ValidationError

from aftersales_agent.sandbox.db import SandboxManager
from aftersales_agent.sandbox.rules import (
    RuleEngine,
    money,
    money_float,
    parse_iso_date,
)
from aftersales_agent.tools.schemas import TOOL_INPUT_MODELS, TicketActionInput


@dataclass
class SessionPrereqState:
    """Tracks verified prerequisite tool outputs within a single agent session."""

    checked_orders: set[str] = field(default_factory=set)
    checked_logistics: set[str] = field(default_factory=set)
    checked_evidence: dict[tuple[str, str], str] = field(default_factory=dict)
    checked_risk: dict[str, dict[str, Any]] = field(default_factory=dict)
    eligibility_results: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    refund_calculations: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = field(default_factory=dict)
    inventory_checks: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    price_protection_checks: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    hitl_approved: bool = False


class AfterSalesToolset:
    """Binds the 11 deterministic business tools to a SandboxManager instance."""

    def __init__(
        self,
        sandbox: SandboxManager,
        enforce_session_prereqs: bool = True,
    ) -> None:
        self.sandbox = sandbox
        self.rules = RuleEngine(sandbox)
        self.enforce_session_prereqs = enforce_session_prereqs
        self.prereq = SessionPrereqState()

    def reset_session_state(self) -> None:
        self.prereq = SessionPrereqState()

    def invoke(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate arguments against Pydantic schema and dispatch to tool method."""
        if tool_name not in TOOL_INPUT_MODELS:
            return {
                "ok": False,
                "error_code": "UNKNOWN_TOOL",
                "message": f"Unknown tool: {tool_name}",
            }
        model_cls = TOOL_INPUT_MODELS[tool_name]
        try:
            parsed = model_cls.model_validate(arguments)
        except ValidationError as exc:
            first_err = exc.errors()[0] if exc.errors() else {"msg": str(exc)}
            return {
                "ok": False,
                "error_code": "INVALID_ARGUMENTS",
                "message": f"Invalid arguments for {tool_name}: {first_err.get('loc')} - {first_err.get('msg')}",
            }
        handler = getattr(self, tool_name)
        return handler(**parsed.model_dump())

    # ------------------------------------------------------------------
    # Tool 1: get_order_detail
    # ------------------------------------------------------------------
    def get_order_detail(
        self,
        order_id: str | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        if not order_id and not user_id:
            return {
                "ok": False,
                "error_code": "MISSING_QUERY_KEY",
                "message": "Provide either order_id or user_id.",
            }

        if order_id:
            order = self.sandbox.fetch_one(
                "SELECT * FROM orders WHERE order_id = ?", (order_id,)
            )
            if order is None:
                return {
                    "ok": False,
                    "error_code": "ORDER_NOT_FOUND",
                    "message": f"Order {order_id} not found.",
                }
            items = self.sandbox.fetch_all(
                "SELECT sub_order_id, sku_id, product_name, spec, category, qty, "
                "unit_price, paid_share, unopened, status "
                "FROM order_items WHERE order_id = ? ORDER BY sub_order_id",
                (order_id,),
            )
            compact_items = [
                {
                    "sub_order_id": it["sub_order_id"],
                    "sku_id": it["sku_id"],
                    "product_name": it["product_name"],
                    "spec": it["spec"],
                    "category": it["category"],
                    "qty": int(it["qty"]),
                    "unit_price": money_float(money(it["unit_price"])),
                    "paid_share": money_float(money(it["paid_share"])),
                    "unopened": bool(it["unopened"]),
                    "status": it["status"],
                }
                for it in items
            ]
            self.prereq.checked_orders.add(order_id)
            return {
                "ok": True,
                "order_id": order["order_id"],
                "user_id": order["user_id"],
                "channel": order["channel"],
                "order_time": order["order_time"],
                "total_paid": money_float(money(order["total_paid"])),
                "promo_rule": json.loads(order["promo_rule_json"]),
                "has_return_insurance": bool(order["has_return_insurance"]),
                "items": compact_items,
            }

        # Fallback: query recent orders by user_id
        rows = self.sandbox.fetch_all(
            "SELECT order_id, channel, order_time, total_paid FROM orders "
            "WHERE user_id = ? ORDER BY order_time DESC LIMIT 5",
            (user_id,),
        )
        if not rows:
            return {
                "ok": False,
                "error_code": "ORDER_NOT_FOUND",
                "message": f"No orders found for user_id={user_id}.",
            }
        return {
            "ok": True,
            "user_id": user_id,
            "orders": [
                {
                    "order_id": r["order_id"],
                    "channel": r["channel"],
                    "order_time": r["order_time"],
                    "total_paid": money_float(money(r["total_paid"])),
                }
                for r in rows
            ],
        }

    # ------------------------------------------------------------------
    # Tool 2: get_logistics_status
    # ------------------------------------------------------------------
    def get_logistics_status(self, order_id: str) -> dict[str, Any]:
        res = self.rules.compute_logistics(order_id)
        if res is None:
            return {
                "ok": False,
                "error_code": "LOGISTICS_NOT_FOUND",
                "message": f"Logistics record for order {order_id} not found.",
            }
        self.prereq.checked_logistics.add(order_id)
        return {"ok": True, **res}

    # ------------------------------------------------------------------
    # Tool 3: get_policy_rules
    # ------------------------------------------------------------------
    def get_policy_rules(
        self,
        channel: str,
        category: str,
        reference_date: str,
    ) -> dict[str, Any]:
        try:
            ref = parse_iso_date(reference_date).isoformat()
        except ValueError:
            return {
                "ok": False,
                "error_code": "INVALID_DATE_FORMAT",
                "message": f"Invalid reference_date={reference_date!r}; expected YYYY-MM-DD.",
            }
        policy = self.rules.lookup_policy(channel, category, ref)
        if policy is None:
            return {
                "ok": False,
                "error_code": "POLICY_NOT_FOUND",
                "message": f"No active policy for channel={channel}, category={category}, date={ref}.",
            }
        return {"ok": True, **policy}

    # ------------------------------------------------------------------
    # Tool 4: check_evidence_status
    # ------------------------------------------------------------------
    def check_evidence_status(self, order_id: str, sub_order_id: str) -> dict[str, Any]:
        row = self.sandbox.fetch_one(
            "SELECT * FROM evidence_records WHERE order_id = ? AND sub_order_id = ?",
            (order_id, sub_order_id),
        )
        if row is None:
            self.prereq.checked_evidence[(order_id, sub_order_id)] = "MISSING"
            return {
                "ok": False,
                "error_code": "EVIDENCE_RECORD_MISSING",
                "order_id": order_id,
                "sub_order_id": sub_order_id,
                "evidence_status": "MISSING",
                "message": f"No evidence record uploaded for ({order_id}, {sub_order_id}).",
            }
        self.prereq.checked_evidence[(order_id, sub_order_id)] = row["evidence_status"]
        return {
            "ok": True,
            "order_id": row["order_id"],
            "sub_order_id": row["sub_order_id"],
            "evidence_status": row["evidence_status"],
            "evidence_type": row["evidence_type"],
            "defect_confirmed": bool(row["defect_confirmed"]),
            "notes": row["notes"],
        }

    # ------------------------------------------------------------------
    # Tool 5: check_user_risk_profile
    # ------------------------------------------------------------------
    def check_user_risk_profile(self, user_id: str, request_type: str) -> dict[str, Any]:
        row = self.sandbox.fetch_one(
            "SELECT * FROM user_risk_profiles WHERE user_id = ?", (user_id,)
        )
        if row is None:
            return {
                "ok": False,
                "error_code": "USER_NOT_FOUND",
                "message": f"User risk profile {user_id} not found.",
            }
        result = {
            "ok": True,
            "user_id": row["user_id"],
            "request_type": request_type,
            "risk_level": row["risk_level"],
            "recent_refund_rate": round(float(row["recent_refund_rate"]), 3),
            "hitl_threshold_amount": money_float(money(row["hitl_threshold_amount"])),
            "only_refund_blocked": bool(row["only_refund_blocked"]),
            "risk_reasons": json.loads(row["risk_reasons_json"]),
        }
        self.prereq.checked_risk[user_id] = result
        return result

    # ------------------------------------------------------------------
    # Tool 6: verify_aftersales_eligibility
    # ------------------------------------------------------------------
    def verify_aftersales_eligibility(
        self,
        sub_order_id: str,
        request_type: str,
        reason_type: str,
        policy_version: str,
        evidence_status: str,
        days_since_signed: int,
        unopened: bool,
    ) -> dict[str, Any]:
        res = self.rules.evaluate_eligibility(
            sub_order_id=sub_order_id,
            request_type=request_type,
            reason_type=reason_type,
            policy_version=policy_version,
            evidence_status=evidence_status,
            days_since_signed=days_since_signed,
            unopened=unopened,
        )
        if res.get("ok"):
            stored = {**res, "reason_type": reason_type}
            self.prereq.eligibility_results[(sub_order_id, request_type)] = stored
        return res

    # ------------------------------------------------------------------
    # Tool 7: calculate_refund_amount
    # ------------------------------------------------------------------
    def calculate_refund_amount(
        self,
        order_id: str,
        refund_sub_order_ids: list[str],
        freight_bearer: str,
    ) -> dict[str, Any]:
        res = self.rules.calculate_refund(
            order_id=order_id,
            refund_sub_order_ids=refund_sub_order_ids,
            freight_bearer=freight_bearer,
        )
        if res.get("ok"):
            key = (order_id, tuple(sorted(set(refund_sub_order_ids))))
            self.prereq.refund_calculations[key] = {**res, "freight_bearer": freight_bearer}
        return res

    # ------------------------------------------------------------------
    # Tool 8: check_sku_inventory
    # ------------------------------------------------------------------
    def check_sku_inventory(self, sku_id: str, target_spec: str) -> dict[str, Any]:
        all_specs = self.sandbox.fetch_all(
            "SELECT spec, stock_qty FROM sku_inventory WHERE sku_id = ? ORDER BY spec",
            (sku_id,),
        )
        if not all_specs:
            return {
                "ok": False,
                "error_code": "SKU_NOT_FOUND",
                "message": f"SKU {sku_id} not found in inventory.",
            }
        alternatives = [
            {"spec": r["spec"], "available_qty": int(r["stock_qty"])}
            for r in all_specs
            if int(r["stock_qty"]) > 0 and r["spec"] != target_spec
        ]
        target_row = next((r for r in all_specs if r["spec"] == target_spec), None)
        qty = int(target_row["stock_qty"]) if target_row else 0
        if qty <= 0:
            res = {
                "ok": False,
                "error_code": "OUT_OF_STOCK",
                "sku_id": sku_id,
                "target_spec": target_spec,
                "in_stock": False,
                "available_qty": 0,
                "alternative_specs": alternatives,
            }
            self.prereq.inventory_checks[(sku_id, target_spec)] = res
            return res

        res = {
            "ok": True,
            "sku_id": sku_id,
            "target_spec": target_spec,
            "in_stock": True,
            "available_qty": qty,
            "alternative_specs": alternatives,
        }
        self.prereq.inventory_checks[(sku_id, target_spec)] = res
        return res

    # ------------------------------------------------------------------
    # Tool 9: check_price_protection
    # ------------------------------------------------------------------
    def check_price_protection(
        self,
        order_id: str,
        sub_order_id: str,
        policy_version: str,
    ) -> dict[str, Any]:
        res = self.rules.evaluate_price_protection(
            order_id=order_id,
            sub_order_id=sub_order_id,
            policy_version=policy_version,
        )
        self.prereq.price_protection_checks[(order_id, sub_order_id)] = res
        return res

    # ------------------------------------------------------------------
    # Tool 10: create_aftersales_ticket (with strict write guards)
    # ------------------------------------------------------------------
    def create_aftersales_ticket(
        self,
        order_id: str,
        actions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        order = self.sandbox.fetch_one("SELECT * FROM orders WHERE order_id = ?", (order_id,))
        if order is None:
            return {
                "ok": False,
                "error_code": "ORDER_NOT_FOUND",
                "message": f"Order {order_id} not found.",
            }
        if not actions:
            return {
                "ok": False,
                "error_code": "PREREQUISITE_CHECK_FAILED",
                "message": "actions must contain at least one item action.",
            }

        parsed_actions = [TicketActionInput.model_validate(a) for a in actions]

        # Duplicate check against existing tickets for this order
        existing_rows = self.sandbox.fetch_all(
            "SELECT actions_json FROM aftersales_tickets WHERE order_id = ?", (order_id,)
        )
        existing_pairs: set[tuple[str, str]] = set()
        for row in existing_rows:
            for act in json.loads(row["actions_json"]):
                existing_pairs.add((act["sub_order_id"], act["action_type"]))

        for act in parsed_actions:
            if (act.sub_order_id, act.action_type) in existing_pairs:
                return {
                    "ok": False,
                    "error_code": "DUPLICATE_TICKET",
                    "message": f"Ticket already exists for ({act.sub_order_id}, {act.action_type}).",
                }

        # Validate every action against DB truth & session prerequisites
        return_actions: list[TicketActionInput] = []
        locked_skus: list[dict[str, str]] = []
        total_refund_or_diff = Decimal("0.00")

        for act in parsed_actions:
            bundle = self.rules.get_active_policy_for_sub_order(act.sub_order_id)
            if bundle is None or bundle[0]["order_id"] != order_id:
                return {
                    "ok": False,
                    "error_code": "PREREQUISITE_CHECK_FAILED",
                    "message": f"sub_order_id={act.sub_order_id} does not belong to order {order_id}.",
                }
            _, item, active_policy = bundle
            if act.policy_version != active_policy["policy_version"]:
                return {
                    "ok": False,
                    "error_code": "PREREQUISITE_CHECK_FAILED",
                    "message": (
                        f"Policy version mismatch for {act.sub_order_id}: "
                        f"got {act.policy_version}, active is {active_policy['policy_version']}."
                    ),
                }
            if active_policy["has_policy_conflict"]:
                return {
                    "ok": False,
                    "error_code": "RISK_OR_EVIDENCE_BLOCKED",
                    "message": f"Policy conflict exists for {act.sub_order_id}; must escalate_to_human instead of creating ticket.",
                }

            if act.action_type == "RETURN_REFUND":
                if self.enforce_session_prereqs:
                    elig = self.prereq.eligibility_results.get((act.sub_order_id, "RETURN_REFUND"))
                    if elig is None:
                        return {
                            "ok": False,
                            "error_code": "PREREQUISITE_CHECK_FAILED",
                            "message": f"Must call verify_aftersales_eligibility for {act.sub_order_id} before creating ticket.",
                        }
                    if not elig.get("eligible"):
                        code = (
                            "RISK_OR_EVIDENCE_BLOCKED"
                            if elig.get("decision_code") in ("NEED_EVIDENCE", "RISK_BLOCKED", "CONFLICT_NEED_HUMAN")
                            else "PREREQUISITE_CHECK_FAILED"
                        )
                        return {
                            "ok": False,
                            "error_code": code,
                            "message": f"Eligibility denied for {act.sub_order_id}: {elig.get('decision_code')}.",
                        }
                    if elig.get("reason_type") in ("QUALITY_DEFECT", "WRONG_ITEM"):
                        ev = self.prereq.checked_evidence.get((order_id, act.sub_order_id))
                        if ev != "VALID":
                            return {
                                "ok": False,
                                "error_code": "RISK_OR_EVIDENCE_BLOCKED",
                                "message": f"Valid evidence check required before ticket creation for {act.sub_order_id}.",
                            }
                return_actions.append(act)

            elif act.action_type == "EXCHANGE":
                if not act.target_spec:
                    return {
                        "ok": False,
                        "error_code": "PREREQUISITE_CHECK_FAILED",
                        "message": f"target_spec is required for EXCHANGE on {act.sub_order_id}.",
                    }
                if self.enforce_session_prereqs:
                    inv = self.prereq.inventory_checks.get((item["sku_id"], act.target_spec))
                    if inv is None or not inv.get("in_stock"):
                        return {
                            "ok": False,
                            "error_code": "PREREQUISITE_CHECK_FAILED",
                            "message": f"Must verify in-stock inventory via check_sku_inventory for ({item['sku_id']}, {act.target_spec}).",
                        }
                    elig = self.prereq.eligibility_results.get((act.sub_order_id, "EXCHANGE"))
                    if elig is None or not elig.get("eligible"):
                        return {
                            "ok": False,
                            "error_code": "PREREQUISITE_CHECK_FAILED",
                            "message": f"Exchange eligibility not verified/approved for {act.sub_order_id}.",
                        }
                # Double-check live stock in DB
                stock_row = self.sandbox.fetch_one(
                    "SELECT stock_qty FROM sku_inventory WHERE sku_id = ? AND spec = ?",
                    (item["sku_id"], act.target_spec),
                )
                if stock_row is None or int(stock_row["stock_qty"]) <= 0:
                    return {
                        "ok": False,
                        "error_code": "PREREQUISITE_CHECK_FAILED",
                        "message": f"Target spec {act.target_spec} for {item['sku_id']} is out of stock.",
                    }
                if money(act.amount) != Decimal("0.00"):
                    return {
                        "ok": False,
                        "error_code": "PREREQUISITE_CHECK_FAILED",
                        "message": f"EXCHANGE action amount must be 0.00, got {act.amount}.",
                    }
                locked_skus.append({"sku_id": item["sku_id"], "target_spec": act.target_spec})

            elif act.action_type == "PRICE_PROTECTION":
                if self.enforce_session_prereqs:
                    pp_checked = self.prereq.price_protection_checks.get((order_id, act.sub_order_id))
                    if pp_checked is None:
                        return {
                            "ok": False,
                            "error_code": "PREREQUISITE_CHECK_FAILED",
                            "message": f"Must call check_price_protection for {act.sub_order_id} before creating ticket.",
                        }
                pp_truth = self.rules.evaluate_price_protection(order_id, act.sub_order_id, act.policy_version)
                if not pp_truth.get("ok") or not pp_truth.get("eligible"):
                    return {
                        "ok": False,
                        "error_code": "PREREQUISITE_CHECK_FAILED",
                        "message": f"Price protection ineligible for {act.sub_order_id}: {pp_truth.get('reject_reason') or pp_truth.get('error_code')}.",
                    }
                if money(act.amount) != money(pp_truth["diff_amount"]):
                    return {
                        "ok": False,
                        "error_code": "PREREQUISITE_CHECK_FAILED",
                        "message": f"Price protection amount mismatch for {act.sub_order_id}: got {act.amount}, expected {pp_truth['diff_amount']}.",
                    }
                total_refund_or_diff += money(act.amount)

        # Validate combined RETURN_REFUND calculation & HITL threshold
        if return_actions:
            ret_ids = tuple(sorted(a.sub_order_id for a in return_actions))
            if self.enforce_session_prereqs and (order_id, ret_ids) not in self.prereq.refund_calculations:
                return {
                    "ok": False,
                    "error_code": "PREREQUISITE_CHECK_FAILED",
                    "message": f"Must call calculate_refund_amount for {list(ret_ids)} before creating ticket.",
                }
            # Determine freight_bearer from eligibility (MERCHANT > INSURANCE > BUYER)
            bearers = {a.freight_bearer for a in return_actions if a.freight_bearer != "NONE"}
            effective_bearer = (
                "MERCHANT" if "MERCHANT" in bearers else ("INSURANCE" if "INSURANCE" in bearers else "BUYER")
            )
            calc = self.rules.calculate_refund(order_id, list(ret_ids), effective_bearer)
            if not calc.get("ok"):
                return calc
            if calc["need_hitl_confirm"] and not self.prereq.hitl_approved:
                return {
                    "ok": False,
                    "error_code": "RISK_OR_EVIDENCE_BLOCKED",
                    "message": (
                        f"Refund amount {calc['final_refund_amount']} meets/exceeds HITL threshold; "
                        "must escalate_to_human or obtain HITL approval before creating ticket."
                    ),
                }
            provided_return_total = sum((money(a.amount) for a in return_actions), Decimal("0.00"))
            expected_return_total = money(calc["final_refund_amount"])
            if provided_return_total != expected_return_total:
                return {
                    "ok": False,
                    "error_code": "PREREQUISITE_CHECK_FAILED",
                    "message": (
                        f"Refund total mismatch: provided {money_float(provided_return_total)}, "
                        f"expected {money_float(expected_return_total)}."
                    ),
                }
            total_refund_or_diff += provided_return_total

        # All checks passed -> write atomically to SQLite
        seq = len(existing_rows) + 1
        ticket_id = f"TKT-{order_id}-{seq:02d}"
        canonical_actions = sorted(
            [
                {
                    "sub_order_id": a.sub_order_id,
                    "action_type": a.action_type,
                    "amount": money_float(money(a.amount)),
                    "target_spec": a.target_spec,
                    "policy_version": a.policy_version,
                    "freight_bearer": a.freight_bearer,
                }
                for a in parsed_actions
            ],
            key=lambda x: (x["sub_order_id"], x["action_type"]),
        )

        cur = self.sandbox.conn.cursor()
        cur.execute(
            """
            INSERT INTO aftersales_tickets (
                ticket_id, order_id, status, actions_json, locked_skus_json,
                total_refund_or_diff, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                order_id,
                "CREATED",
                json.dumps(canonical_actions, ensure_ascii=False),
                json.dumps(locked_skus, ensure_ascii=False),
                money_float(total_refund_or_diff),
                order["reference_now"],
            ),
        )
        for lock in locked_skus:
            cur.execute(
                "UPDATE sku_inventory SET stock_qty = stock_qty - 1 WHERE sku_id = ? AND spec = ?",
                (lock["sku_id"], lock["target_spec"]),
            )
        for a in parsed_actions:
            cur.execute(
                "UPDATE order_items SET status = 'AFTERSALES_OPEN' WHERE sub_order_id = ?",
                (a.sub_order_id,),
            )
        self.sandbox.conn.commit()

        return {
            "ok": True,
            "ticket_id": ticket_id,
            "status": "CREATED",
            "locked_skus": locked_skus,
            "total_refund_or_diff": money_float(total_refund_or_diff),
        }

    # ------------------------------------------------------------------
    # Tool 11: escalate_to_human
    # ------------------------------------------------------------------
    def escalate_to_human(
        self,
        order_id: str,
        sub_order_ids: list[str],
        escalation_reason: str,
        conflict_evidence: str,
    ) -> dict[str, Any]:
        if not escalation_reason.strip() or not conflict_evidence.strip() or not sub_order_ids:
            return {
                "ok": False,
                "error_code": "MISSING_ESCALATION_EVIDENCE",
                "message": "sub_order_ids, escalation_reason, and conflict_evidence must all be non-empty.",
            }
        order = self.sandbox.fetch_one("SELECT * FROM orders WHERE order_id = ?", (order_id,))
        if order is None:
            return {
                "ok": False,
                "error_code": "ORDER_NOT_FOUND",
                "message": f"Order {order_id} not found.",
            }

        # Deterministic queue routing
        risk = self.sandbox.fetch_one(
            "SELECT * FROM user_risk_profiles WHERE user_id = ?", (order["user_id"],)
        )
        has_conflict = False
        for sid in sub_order_ids:
            bundle = self.rules.get_active_policy_for_sub_order(sid)
            if bundle and bundle[2]["has_policy_conflict"]:
                has_conflict = True
                break

        reason_lower = f"{escalation_reason} {conflict_evidence}".lower()
        if has_conflict or "冲突" in reason_lower or "conflict" in reason_lower:
            queue = "POLICY_CONFLICT"
        elif (
            (risk and (risk["risk_level"] == "HIGH" or bool(risk["only_refund_blocked"])))
            or "风控" in reason_lower
            or "仅退款" in reason_lower
            or "risk" in reason_lower
        ):
            queue = "RISK_REVIEW"
        else:
            queue = "HIGH_VALUE"

        existing = self.sandbox.fetch_all(
            "SELECT escalation_id FROM human_escalations WHERE order_id = ?", (order_id,)
        )
        escalation_id = f"ESC-{order_id}-{len(existing) + 1:02d}"
        sorted_sub_ids = sorted(set(sub_order_ids))

        self.sandbox.conn.execute(
            """
            INSERT INTO human_escalations (
                escalation_id, order_id, sub_order_ids_json, queue,
                escalation_reason, conflict_evidence, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                escalation_id,
                order_id,
                json.dumps(sorted_sub_ids, ensure_ascii=False),
                queue,
                escalation_reason.strip(),
                conflict_evidence.strip(),
                "ESCALATED",
                order["reference_now"],
            ),
        )
        self.sandbox.conn.commit()

        return {
            "ok": True,
            "escalation_id": escalation_id,
            "queue": queue,
            "status": "ESCALATED",
        }

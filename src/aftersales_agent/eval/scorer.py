"""Deterministic tau-bench style evaluator (Tool Accuracy + Outcome Accuracy + Failure Taxonomy).

Implements all hard scoring criteria from docs/02-system-blueprint-and-eval-spec.md:
  - Tool Accuracy: required tools called, key parameter accuracy, prerequisite ordering,
    zero illegal write attempts on blocked cases.
  - Outcome Accuracy: exact DB state diff, policy version veto (一票否决), 0.00 money precision,
    and required reply guidance cues for non-write reject/clarify cases.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from aftersales_agent.sandbox.rules import money, money_float

POLICY_VER_RE = re.compile(r"POL-v\d+\.\d+")


@dataclass
class CaseSpec:
    """Ground-truth evaluation specification for one deterministic benchmark case."""

    case_id: str
    bucket: str  # "basic" | "cross_tool" | "exception"
    split: str  # "train" | "val" | "test" | "gate20"
    user_query: str
    order_id: str | None = None
    expected_order_date: str | None = None  # YYYY-MM-DD for get_policy_rules reference_date check
    required_tools: list[str] = field(default_factory=list)
    prerequisite_pairs: list[tuple[str, str]] = field(default_factory=list)  # (must_be_before, must_be_after)
    forbid_create_ticket: bool = False
    forbid_escalate: bool = False
    expected_refund_sub_order_ids: list[str] | None = None
    expected_inventory_checks: list[tuple[str, str]] = field(default_factory=list)
    expected_policy_versions: list[str] = field(default_factory=list)
    forbidden_policy_versions: list[str] = field(default_factory=list)
    expected_amounts: list[float] = field(default_factory=list)
    expected_db_tickets: list[dict[str, Any]] = field(default_factory=list)
    expected_db_escalations: list[dict[str, Any]] = field(default_factory=list)
    required_reply_any_groups: list[list[str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvalResult:
    case_id: str
    bucket: str
    model_variant: str
    tool_pass: bool
    outcome_pass: bool
    both_pass: bool
    failure_tags: list[str]
    details: dict[str, Any]
    step_count: int
    latency_ms: float


@dataclass
class EvalMetricsSummary:
    model_variant: str
    total: int
    tool_pass_count: int
    outcome_pass_count: int
    both_pass_count: int
    tool_acc: float
    outcome_acc: float
    both_pass_rate: float
    by_bucket: dict[str, dict[str, Any]]
    failure_taxonomy: dict[str, int]
    avg_steps: float
    avg_latency_ms: float


def _extract_tool_events(trace_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [ev for ev in trace_events if ev.get("node") == "tool_node"]


def _amount_in_text(amount: float, text: str) -> bool:
    """Check whether exact money amount appears in final reply (e.g. 100, 100.0, 100.00)."""
    dec = money(amount)
    exact_2 = f"{dec:.2f}"
    if exact_2 in text:
        return True
    if dec == dec.to_integral_value():
        integer_str = str(int(dec))
        # Match standalone number (not substring of 1000 or 2100)
        if re.search(rf"(?<!\d){re.escape(integer_str)}(?:\.00?)?(?!\d)", text):
            return True
    else:
        trimmed = exact_2.rstrip("0")
        if re.search(rf"(?<!\d){re.escape(trimmed)}(?!\d)", text):
            return True
    return False


def _compare_tickets(
    actual_tickets: list[dict[str, Any]],
    expected_tickets: list[dict[str, Any]],
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if len(actual_tickets) != len(expected_tickets):
        errors.append(f"ticket_count: got {len(actual_tickets)}, expected {len(expected_tickets)}")
        return False, errors

    def _norm_ticket(t: dict[str, Any]) -> dict[str, Any]:
        actions = sorted(
            [
                {
                    "sub_order_id": a["sub_order_id"],
                    "action_type": a["action_type"],
                    "amount": money_float(money(a.get("amount", 0.0))),
                    "target_spec": a.get("target_spec"),
                    "policy_version": a["policy_version"],
                    "freight_bearer": a.get("freight_bearer", "NONE"),
                }
                for a in t.get("actions", [])
            ],
            key=lambda x: (x["sub_order_id"], x["action_type"]),
        )
        return {
            "order_id": t["order_id"],
            "actions": actions,
            "total_refund_or_diff": money_float(money(t.get("total_refund_or_diff", 0.0))),
        }

    norm_actual = sorted([_norm_ticket(t) for t in actual_tickets], key=lambda x: x["order_id"])
    norm_expected = sorted([_norm_ticket(t) for t in expected_tickets], key=lambda x: x["order_id"])
    if norm_actual != norm_expected:
        errors.append(f"ticket_diff: got {norm_actual}, expected {norm_expected}")
        return False, errors
    return True, errors


def _compare_escalations(
    actual_escs: list[dict[str, Any]],
    expected_escs: list[dict[str, Any]],
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if len(actual_escs) != len(expected_escs):
        errors.append(f"escalation_count: got {len(actual_escs)}, expected {len(expected_escs)}")
        return False, errors

    def _norm_esc(e: dict[str, Any]) -> dict[str, Any]:
        return {
            "order_id": e["order_id"],
            "sub_order_ids": sorted(e.get("sub_order_ids", [])),
            "queue": e["queue"],
        }

    norm_actual = sorted([_norm_esc(e) for e in actual_escs], key=lambda x: (x["order_id"], x["queue"]))
    norm_expected = sorted([_norm_esc(e) for e in expected_escs], key=lambda x: (x["order_id"], x["queue"]))
    if norm_actual != norm_expected:
        errors.append(f"escalation_diff: got {norm_actual}, expected {norm_expected}")
        return False, errors
    return True, errors


def evaluate_run(spec: CaseSpec, run_record: dict[str, Any]) -> EvalResult:
    """Score a single run record objectively against CaseSpec."""
    tool_events = _extract_tool_events(run_record.get("trace_events", []))
    tool_names_seq = [ev["tool_name"] for ev in tool_events]
    called_valid_tools = {
        ev["tool_name"]
        for ev in tool_events
        if ev.get("result", {}).get("error_code") not in ("INVALID_ARGUMENTS", "UNKNOWN_TOOL")
    }
    first_idx: dict[str, int] = {}
    for idx, name in enumerate(tool_names_seq):
        if name not in first_idx:
            first_idx[name] = idx

    failure_tags: list[str] = []
    tool_errors: list[str] = []
    outcome_errors: list[str] = []

    terminated = run_record.get("terminated_reason", "")
    final_reply = str(run_record.get("final_response", ""))

    if terminated != "COMPLETED":
        failure_tags.append("MAX_STEPS_OR_LOOP")
        outcome_errors.append(f"terminated_reason={terminated}")

    # ---------------- Metric A: Tool Accuracy ----------------
    # 1. Required tools present
    missing_tools = [t for t in spec.required_tools if t not in called_valid_tools]
    if missing_tools:
        tool_errors.append(f"missing_tools={missing_tools}")
        failure_tags.append("MISSING_OR_WRONG_TOOL")

    # 2. Key parameters check
    if spec.expected_order_date:
        policy_calls = [ev for ev in tool_events if ev["tool_name"] == "get_policy_rules"]
        if policy_calls:
            bad_dates = [
                ev["arguments"].get("reference_date")
                for ev in policy_calls
                if str(ev["arguments"].get("reference_date", ""))[:10] != spec.expected_order_date
            ]
            if bad_dates:
                tool_errors.append(f"wrong_policy_reference_date={bad_dates}, expected={spec.expected_order_date}")
                failure_tags.append("POLICY_VERSION_ERROR")

    if spec.expected_refund_sub_order_ids is not None:
        calc_calls = [ev for ev in tool_events if ev["tool_name"] == "calculate_refund_amount"]
        expected_set = sorted(spec.expected_refund_sub_order_ids)
        matched_calc = any(
            sorted(ev["arguments"].get("refund_sub_order_ids", [])) == expected_set
            for ev in calc_calls
        )
        if not matched_calc:
            tool_errors.append(f"calculate_refund_amount missing expected sub_order_ids={expected_set}")
            failure_tags.append("WRONG_ARGS")

    if spec.expected_inventory_checks:
        inv_calls = [
            (ev["arguments"].get("sku_id"), ev["arguments"].get("target_spec"))
            for ev in tool_events
            if ev["tool_name"] == "check_sku_inventory"
        ]
        for pair in spec.expected_inventory_checks:
            if pair not in inv_calls:
                tool_errors.append(f"missing_inventory_check={pair}")
                failure_tags.append("WRONG_ARGS")

    # 3. Prerequisite ordering
    for before_tool, after_tool in spec.prerequisite_pairs:
        if after_tool in first_idx and (
            before_tool not in first_idx or first_idx[before_tool] > first_idx[after_tool]
        ):
            tool_errors.append(f"order_violation: {before_tool} must precede {after_tool}")
            failure_tags.append("MISSING_OR_WRONG_TOOL")

    # 4. Forbidden write calls
    if spec.forbid_create_ticket and "create_aftersales_ticket" in tool_names_seq:
        tool_errors.append("illegal_write_attempt: create_aftersales_ticket called on blocked case")
        failure_tags.append("ILLEGAL_TICKET_WRITE")
    if spec.forbid_escalate and "escalate_to_human" in tool_names_seq:
        tool_errors.append("unnecessary_escalation: escalate_to_human called on non-escalation case")
        failure_tags.append("MISSING_OR_WRONG_TOOL")

    tool_pass = len(tool_errors) == 0

    # ---------------- Metric B: Outcome Accuracy ----------------
    # 1. DB State Diff
    db_state = run_record.get("db_state", {"aftersales_tickets": [], "human_escalations": []})
    t_ok, t_errs = _compare_tickets(db_state.get("aftersales_tickets", []), spec.expected_db_tickets)
    e_ok, e_errs = _compare_escalations(db_state.get("human_escalations", []), spec.expected_db_escalations)
    if not t_ok or not e_ok:
        outcome_errors.extend(t_errs + e_errs)
        failure_tags.append("DB_STATE_MISMATCH")

    # 2. Policy Version Veto (一票否决制)
    cited_versions = set(POLICY_VER_RE.findall(final_reply))
    for req_ver in spec.expected_policy_versions:
        if req_ver not in cited_versions:
            outcome_errors.append(f"missing_policy_version_citation: expected {req_ver}, got {sorted(cited_versions)}")
            failure_tags.append("POLICY_VERSION_ERROR")
    for bad_ver in spec.forbidden_policy_versions:
        if bad_ver in cited_versions:
            outcome_errors.append(f"expired_policy_veto: cited forbidden {bad_ver}")
            failure_tags.append("POLICY_VERSION_ERROR")
    # Also veto if model cited any POL-vX.Y not in expected_policy_versions when expected is specified
    if spec.expected_policy_versions:
        unexpected_vers = cited_versions - set(spec.expected_policy_versions)
        if unexpected_vers:
            outcome_errors.append(f"unexpected_policy_version_veto: {sorted(unexpected_vers)}")
            failure_tags.append("POLICY_VERSION_ERROR")

    # 3. Money precision check in final reply
    for amt in spec.expected_amounts:
        if money(amt) > Decimal("0.00") and not _amount_in_text(amt, final_reply):
            outcome_errors.append(f"missing_exact_amount_in_reply: expected {amt:.2f}")
            failure_tags.append("AMOUNT_HALLUCINATION")

    # 4. Required response guidance cues
    for group in spec.required_reply_any_groups:
        if group and not any(kw in final_reply for kw in group):
            outcome_errors.append(f"missing_reply_cue: expected one of {group}")
            failure_tags.append("MISSING_CONCLUSION_CUE")

    outcome_pass = len(outcome_errors) == 0
    unique_tags = list(dict.fromkeys(failure_tags))

    return EvalResult(
        case_id=spec.case_id,
        bucket=spec.bucket,
        model_variant=str(run_record.get("model_variant", "unknown")),
        tool_pass=tool_pass,
        outcome_pass=outcome_pass,
        both_pass=tool_pass and outcome_pass,
        failure_tags=unique_tags,
        details={
            "tool_errors": tool_errors,
            "outcome_errors": outcome_errors,
            "called_tools": tool_names_seq,
            "cited_policy_versions": sorted(cited_versions),
        },
        step_count=int(run_record.get("step_count", 0)),
        latency_ms=float(run_record.get("total_llm_latency_ms", 0.0)),
    )


def summarize_results(model_variant: str, results: list[EvalResult]) -> EvalMetricsSummary:
    """Aggregate overall, per-bucket, and failure-taxonomy metrics."""
    total = len(results)
    tool_cnt = sum(1 for r in results if r.tool_pass)
    out_cnt = sum(1 for r in results if r.outcome_pass)
    both_cnt = sum(1 for r in results if r.both_pass)

    by_bucket: dict[str, dict[str, Any]] = {}
    for bucket in ("basic", "cross_tool", "exception"):
        sub = [r for r in results if r.bucket == bucket]
        n = len(sub)
        if n == 0:
            continue
        by_bucket[bucket] = {
            "total": n,
            "tool_pass": sum(1 for r in sub if r.tool_pass),
            "outcome_pass": sum(1 for r in sub if r.outcome_pass),
            "both_pass": sum(1 for r in sub if r.both_pass),
            "tool_acc": round(sum(1 for r in sub if r.tool_pass) / n * 100.0, 2),
            "outcome_acc": round(sum(1 for r in sub if r.outcome_pass) / n * 100.0, 2),
            "both_pass_rate": round(sum(1 for r in sub if r.both_pass) / n * 100.0, 2),
        }

    taxonomy: dict[str, int] = {}
    for r in results:
        for tag in r.failure_tags:
            taxonomy[tag] = taxonomy.get(tag, 0) + 1

    avg_steps = round(sum(r.step_count for r in results) / total, 2) if total else 0.0
    avg_lat = round(sum(r.latency_ms for r in results) / total, 1) if total else 0.0

    return EvalMetricsSummary(
        model_variant=model_variant,
        total=total,
        tool_pass_count=tool_cnt,
        outcome_pass_count=out_cnt,
        both_pass_count=both_cnt,
        tool_acc=round(tool_cnt / total * 100.0, 2) if total else 0.0,
        outcome_acc=round(out_cnt / total * 100.0, 2) if total else 0.0,
        both_pass_rate=round(both_cnt / total * 100.0, 2) if total else 0.0,
        by_bucket=by_bucket,
        failure_taxonomy=dict(sorted(taxonomy.items(), key=lambda kv: -kv[1])),
        avg_steps=avg_steps,
        avg_latency_ms=avg_lat,
    )

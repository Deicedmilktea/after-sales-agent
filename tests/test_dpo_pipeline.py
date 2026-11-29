"""Unit tests for zero-leakage DPO mining pool, Step-DPO pair extraction, and split-backward math."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from aftersales_agent.eval.scorer import CaseSpec, EvalResult
from aftersales_agent.eval.step_dpo import extract_step_dpo_pairs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_dpo_mine_pool import audit_dpo_mine_zero_leakage
from train_step_dpo import compute_dpo_split_weight


def test_dpo_mine_pool_strict_zero_leakage() -> None:
    audit = audit_dpo_mine_zero_leakage("data")
    assert audit["status"] == "PASSED_ZERO_LEAKAGE_AUDIT"
    assert audit["v3_policy_count_in_dpo_mine"] == 0
    assert audit["test_only_archetype_count_in_dpo_mine"] == 0
    assert all(v == 0 for v in audit["overlap_with_test"].values())


def test_step_dpo_extractor_localizes_missing_risk_check_and_reply_fidelity() -> None:
    spec = CaseSpec(
        case_id="DM_EXC_0001",
        bucket="exception",
        split="dpo_mine",
        user_query="订单 ORD_DM_0001 退货",
        order_id="ORD_DM_0001",
        expected_order_date="2026-06-10",
        required_tools=[
            "get_order_detail",
            "check_user_risk_profile",
            "calculate_refund_amount",
            "escalate_to_human",
        ],
        forbid_create_ticket=True,
        forbid_escalate=False,
        expected_policy_versions=["POL-v2.0"],
        metadata={"archetype": "E11_HIGH_VALUE_THRESHOLD"},
    )
    oracle_msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "退货"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_order_detail", "arguments": {"order_id": "ORD_DM_0001"}}}],
        },
        {"role": "tool", "name": "get_order_detail", "content": json.dumps({"ok": True})},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "check_user_risk_profile", "arguments": {"user_id": "USR_DM_0001"}}}],
        },
        {"role": "tool", "name": "check_user_risk_profile", "content": json.dumps({"ok": True})},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "calculate_refund_amount", "arguments": {"order_id": "ORD_DM_0001"}}}],
        },
        {"role": "tool", "name": "calculate_refund_amount", "content": json.dumps({"ok": True, "need_hitl_confirm": True})},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c4", "type": "function", "function": {"name": "escalate_to_human", "arguments": {"order_id": "ORD_DM_0001"}}}],
        },
        {"role": "tool", "name": "escalate_to_human", "content": json.dumps({"ok": True})},
        {"role": "assistant", "content": "实退 607.00 元已转人工复核。"},
    ]

    # Case A: Skipped check_user_risk_profile before escalate_to_human
    failed_skip_risk = [
        oracle_msgs[0],
        oracle_msgs[1],
        oracle_msgs[2],
        oracle_msgs[3],
        oracle_msgs[6],
        oracle_msgs[7],
        oracle_msgs[8],  # escalate_to_human without check_user_risk_profile
        oracle_msgs[9],
        oracle_msgs[10],
    ]
    ev_a = EvalResult(
        case_id=spec.case_id,
        bucket=spec.bucket,
        model_variant="sft",
        tool_pass=False,
        outcome_pass=True,
        both_pass=False,
        failure_tags=["MISSING_OR_WRONG_TOOL"],
        step_count=4,
        latency_ms=100.0,
        details={},
    )
    pairs_a = extract_step_dpo_pairs(spec, oracle_msgs, {"messages": failed_skip_risk}, ev_a)
    assert len(pairs_a) == 1
    assert pairs_a[0]["pair_type"] == "missing_prerequisite_tool"
    assert pairs_a[0]["chosen"]["tool_calls"][0]["function"]["name"] == "check_user_risk_profile"
    assert pairs_a[0]["rejected"]["tool_calls"][0]["function"]["name"] == "escalate_to_human"

    # Case B: Pure final reply omission (tools & DB passed)
    failed_reply = [*oracle_msgs[:-1], {"role": "assistant", "content": "已为您转人工处理。"}]
    ev_b = EvalResult(
        case_id=spec.case_id,
        bucket=spec.bucket,
        model_variant="sft",
        tool_pass=True,
        outcome_pass=False,
        both_pass=False,
        failure_tags=["AMOUNT_HALLUCINATION"],
        step_count=5,
        latency_ms=100.0,
        details={},
    )
    pairs_b = extract_step_dpo_pairs(spec, oracle_msgs, {"messages": failed_reply}, ev_b)
    assert len(pairs_b) == 1
    assert pairs_b[0]["pair_type"] == "final_reply_fidelity"
    assert "607.00" in pairs_b[0]["chosen"]["content"]
    assert "607.00" not in pairs_b[0]["rejected"]["content"]


def test_split_backward_dpo_rpo_matches_joint_autograd_exactly() -> None:
    """Prove 1-sequence split-backward produces mathematically identical gradients to joint DPO+RPO."""
    torch.manual_seed(0)
    w_joint = torch.randn(4, 5, requires_grad=True)
    w_split = w_joint.detach().clone().requires_grad_(True)

    x_w = torch.randn(3, 4)
    y_w = torch.tensor([0, 2, 4])
    x_l = torch.randn(4, 4)
    y_l = torch.tensor([1, 3, 0, 2])
    ref_w, ref_l, beta, rpo_alpha = -4.2, -5.8, 0.1, 0.2

    # Joint autograd
    nll_w_j = F.cross_entropy(x_w @ w_joint, y_w, reduction="none")
    nll_l_j = F.cross_entropy(x_l @ w_joint, y_l, reduction="none")
    pi_w_j = -nll_w_j.sum()
    pi_l_j = -nll_l_j.sum()
    margin_j = beta * ((pi_w_j - ref_w) - (pi_l_j - ref_l))
    loss_j = -F.logsigmoid(margin_j) + rpo_alpha * nll_w_j.mean()
    loss_j.backward()

    # Split backward (two completely separate graphs)
    with torch.no_grad():
        pi_l_det = -F.cross_entropy(x_l @ w_split, y_l, reduction="sum")
    nll_w_s = F.cross_entropy(x_w @ w_split, y_w, reduction="none")
    pi_w_s = -nll_w_s.sum()
    grad_w, _, _, _ = compute_dpo_split_weight(pi_w_s.detach(), pi_l_det, ref_w, ref_l, beta)
    (-grad_w * pi_w_s + rpo_alpha * nll_w_s.mean()).backward()

    pi_l_s = -F.cross_entropy(x_l @ w_split, y_l, reduction="sum")
    (grad_w * pi_l_s).backward()

    assert torch.allclose(w_joint.grad, w_split.grad, atol=1e-6)

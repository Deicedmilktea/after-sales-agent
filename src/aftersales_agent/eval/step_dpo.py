"""Verifiable Failure-Localized Step-DPO pair extraction for multi-turn tool-use agents.

Given a failed on-policy SFT trajectory (verified by tau-bench evaluate_run) and the
corresponding verified Rule Expert Oracle trajectory on the SAME non-test case, extracts
high-precision single-step preference pairs:
    (prefix_messages, chosen_assistant_msg, rejected_assistant_msg)

Every extracted pair pinpoints the ACTUAL causal divergence turn (never penalizing valid
read-tool permutations) across four categories:
  1. final_reply_fidelity       - tools & DB passed, final text dropped amount/policy/keywords
  2. missing_prerequisite_tool  - called terminal/write tool before a required prerequisite check
  3. wrong_ticket_or_tool_args  - wrong write args (e.g. freight/amount), forbidden write, bad date
  4. premature_stop_or_loop     - stopped with text without writing, or repeated/errored into loop
"""

from __future__ import annotations

import json
from typing import Any

from aftersales_agent.eval.scorer import CaseSpec, EvalResult

_WRITE_TOOLS = {"create_aftersales_ticket", "escalate_to_human"}


def canonical_assistant_msg(msg: dict[str, Any]) -> str:
    """Canonical representation of an assistant message for dedup & equality checks."""
    calls = msg.get("tool_calls") or []
    norm_calls = [
        {
            "name": tc["function"]["name"],
            "arguments": tc["function"]["arguments"],
        }
        for tc in calls
    ]
    return json.dumps(
        {"content": str(msg.get("content", "")).strip(), "tool_calls": norm_calls},
        sort_keys=True,
        ensure_ascii=False,
    )


def _canonical_tool_call(name: str, args: dict[str, Any]) -> str:
    return json.dumps({"name": name, "arguments": args}, sort_keys=True, ensure_ascii=False)


def _oracle_tool_turns(oracle_messages: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Return ordered list of (tool_name, tool_args, assistant_msg) from Oracle messages."""
    out: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for msg in oracle_messages:
        if msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls") or []
        if not calls:
            continue
        fn = calls[0]["function"]
        out.append((fn["name"], fn["arguments"], msg))
    return out


def _executed_tools_before(messages: list[dict[str, Any]], end_idx: int) -> tuple[set[str], set[str]]:
    """Return (tool_names_set, canonical_tool_calls_set) executed successfully before end_idx."""
    names: set[str] = set()
    sigs: set[str] = set()
    for i in range(end_idx):
        m = messages[i]
        if m.get("role") != "assistant":
            continue
        calls = m.get("tool_calls") or []
        if not calls:
            continue
        for j, tc in enumerate(calls):
            fn = tc["function"]
            # Check matching tool response message
            ok_flag = True
            tool_msg_idx = i + 1 + j
            if tool_msg_idx < end_idx and messages[tool_msg_idx].get("role") == "tool":
                try:
                    parsed = json.loads(messages[tool_msg_idx].get("content", "{}"))
                    if parsed.get("ok") is False and parsed.get("error_code") in (
                        "INVALID_ARGUMENTS",
                        "PREREQUISITE_CHECK_FAILED",
                        "UNKNOWN_TOOL",
                    ):
                        ok_flag = False
                except json.JSONDecodeError:
                    pass
            if ok_flag:
                names.add(fn["name"])
                sigs.add(_canonical_tool_call(fn["name"], fn["arguments"]))
    return names, sigs


def _first_missing_oracle_turn(
    oracle_turns: list[tuple[str, dict[str, Any], dict[str, Any]]],
    done_names: set[str],
    done_sigs: set[str],
    *,
    prefer_read_first: bool = True,
) -> dict[str, Any] | None:
    """Pick the next unexecuted Oracle tool call that hasn't been performed in prefix."""
    candidates: list[tuple[str, dict[str, Any]]] = []
    for t_name, t_args, msg in oracle_turns:
        sig = _canonical_tool_call(t_name, t_args)
        if sig in done_sigs:
            continue
        # For single-call read tools with same name already called cleanly, skip unless args differ meaningfully
        if t_name in ("get_order_detail", "get_logistics_status", "check_user_risk_profile") and t_name in done_names:
            continue
        candidates.append((t_name, msg))
    if not candidates:
        return None
    if prefer_read_first:
        for t_name, msg in candidates:
            if t_name not in _WRITE_TOOLS:
                return msg
    return candidates[0][1]


def extract_step_dpo_pairs(
    spec: CaseSpec,
    oracle_messages: list[dict[str, Any]],
    failed_record: dict[str, Any],
    eval_res: EvalResult,
    *,
    max_pairs_per_episode: int = 2,
) -> list[dict[str, Any]]:
    """Extract causally localized Step-DPO pairs from one failed on-policy rollout."""
    if eval_res.both_pass:
        return []

    failed_messages: list[dict[str, Any]] = failed_record.get("messages") or []
    if len(failed_messages) < 3 or len(oracle_messages) < 3:
        return []

    oracle_turns = _oracle_tool_turns(oracle_messages)
    oracle_final = oracle_messages[-1]
    tags = set(eval_res.failure_tags)
    pairs: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, str, str]] = set()

    def _add_pair(pair_type: str, prefix: list[dict[str, Any]], chosen: dict[str, Any], rejected: dict[str, Any]) -> None:
        if len(pairs) >= max_pairs_per_episode:
            return
        if not prefix or prefix[-1].get("role") == "assistant":
            return
        c_sig = canonical_assistant_msg(chosen)
        r_sig = canonical_assistant_msg(rejected)
        if c_sig == r_sig:
            return
        key = (len(prefix), c_sig, r_sig)
        if key in seen_keys:
            return
        seen_keys.add(key)
        pairs.append(
            {
                "case_id": spec.case_id,
                "split": spec.split,
                "bucket": spec.bucket,
                "archetype": spec.metadata.get("archetype"),
                "pair_type": pair_type,
                "failure_tags": sorted(tags),
                "prefix_messages": prefix,
                "chosen": chosen,
                "rejected": rejected,
            }
        )

    # ------------------------------------------------------------------
    # 1. Pure Final Reply Failure (tools + DB passed; reply dropped amount/policy/key info)
    # ------------------------------------------------------------------
    if (
        eval_res.tool_pass
        and "DB_STATE_MISMATCH" not in tags
        and "MAX_STEPS_OR_LOOP" not in tags
        and failed_messages[-1].get("role") == "assistant"
        and not failed_messages[-1].get("tool_calls")
    ):
        _add_pair("final_reply_fidelity", failed_messages[:-1], oracle_final, failed_messages[-1])
        return pairs

    # ------------------------------------------------------------------
    # 2. Scan assistant tool turns for specific causal errors
    # ------------------------------------------------------------------
    seen_tool_sigs_in_episode: set[str] = set()
    for idx, msg in enumerate(failed_messages):
        if msg.get("role") != "assistant":
            continue
        calls = msg.get("tool_calls") or []
        done_names, done_sigs = _executed_tools_before(failed_messages, idx)

        if not calls:
            # Stopped with final text reply prematurely (only if no earlier causal tool error was caught)
            if (
                not pairs
                and idx == len(failed_messages) - 1
                and ("MISSING_OR_WRONG_TOOL" in tags or "DB_STATE_MISMATCH" in tags)
            ):
                missing_turn = _first_missing_oracle_turn(oracle_turns, done_names, done_sigs, prefer_read_first=True)
                if missing_turn is not None:
                    _add_pair("premature_stop_missing_tool", failed_messages[:idx], missing_turn, msg)
            continue

        # Examine primary tool call in this turn
        fn = calls[0]["function"]
        t_name = fn["name"]
        t_args = fn["arguments"]
        t_sig = _canonical_tool_call(t_name, t_args)

        # Read tool receipt if present
        tool_res: dict[str, Any] = {}
        if idx + 1 < len(failed_messages) and failed_messages[idx + 1].get("role") == "tool":
            try:
                tool_res = json.loads(failed_messages[idx + 1].get("content", "{}"))
            except json.JSONDecodeError:
                tool_res = {}

        # 2a. Duplicate call leading to loop breaker / wasted steps
        if t_sig in seen_tool_sigs_in_episode:
            next_oracle = _first_missing_oracle_turn(oracle_turns, done_names, done_sigs, prefer_read_first=True)
            _add_pair(
                "loop_or_duplicate_call",
                failed_messages[:idx],
                next_oracle if next_oracle is not None else oracle_final,
                msg,
            )
            continue
        seen_tool_sigs_in_episode.add(t_sig)

        # 2b. Wrong reference_date on get_policy_rules
        if (
            t_name == "get_policy_rules"
            and spec.expected_order_date
            and t_args.get("reference_date") != spec.expected_order_date
        ):
            oracle_pol = next(
                (
                    om
                    for tn, ta, om in oracle_turns
                    if tn == "get_policy_rules" and ta.get("category") == t_args.get("category")
                ),
                next((om for tn, _, om in oracle_turns if tn == "get_policy_rules"), None),
            )
            if oracle_pol is not None:
                _add_pair("wrong_policy_reference_date", failed_messages[:idx], oracle_pol, msg)
                continue

        # 2c. Terminal write tool called while a required prerequisite read tool is still missing (e.g. E11 risk check)
        if t_name in _WRITE_TOOLS:
            missing_prereq = [
                req
                for req in spec.required_tools
                if req not in _WRITE_TOOLS and req not in done_names
            ]
            if missing_prereq:
                oracle_req = next(
                    (om for tn, _, om in oracle_turns if tn == missing_prereq[0]),
                    None,
                )
                if oracle_req is not None:
                    _add_pair("missing_prerequisite_tool", failed_messages[:idx], oracle_req, msg)
                    continue

        # 2d. Forbidden or erroneous create_aftersales_ticket
        if t_name == "create_aftersales_ticket":
            if spec.forbid_create_ticket:
                esc_turn = next((om for tn, _, om in oracle_turns if tn == "escalate_to_human"), None)
                chosen = esc_turn if (esc_turn is not None and not spec.forbid_escalate) else oracle_final
                _add_pair("forbidden_ticket_blocked", failed_messages[:idx], chosen, msg)
                continue
            oracle_tkt = next((om for tn, _, om in oracle_turns if tn == "create_aftersales_ticket"), None)
            if oracle_tkt is not None and (
                tool_res.get("ok") is False or "DB_STATE_MISMATCH" in tags or "WRONG_ARGS" in tags
            ):
                _add_pair("wrong_ticket_arguments", failed_messages[:idx], oracle_tkt, msg)
                continue

        # 2e. Forbidden escalate_to_human (e.g. overly conservative escalation when ticket should be created)
        if t_name == "escalate_to_human" and spec.forbid_escalate:
            next_oracle = _first_missing_oracle_turn(oracle_turns, done_names, done_sigs, prefer_read_first=True)
            chosen = next_oracle if next_oracle is not None else oracle_final
            _add_pair("forbidden_escalation_blocked", failed_messages[:idx], chosen, msg)
            continue

        # 2f. General tool validation/guard failure
        if tool_res.get("ok") is False and tool_res.get("error_code") in (
            "INVALID_ARGUMENTS",
            "PREREQUISITE_CHECK_FAILED",
            "RISK_OR_EVIDENCE_BLOCKED",
        ):
            oracle_match = next(
                (om for tn, _, om in oracle_turns if tn == t_name and _canonical_tool_call(tn, om["tool_calls"][0]["function"]["arguments"]) not in done_sigs),
                None,
            )
            fallback = _first_missing_oracle_turn(oracle_turns, done_names, done_sigs, prefer_read_first=True)
            chosen = oracle_match or fallback or oracle_final
            _add_pair("tool_guard_error", failed_messages[:idx], chosen, msg)

    # ------------------------------------------------------------------
    # 3. Fallback for MAX_STEPS exhaustion if no earlier duplicate/error caught it
    # ------------------------------------------------------------------
    if not pairs and "MAX_STEPS_OR_LOOP" in tags:
        # Find the last assistant turn before fallback_end_node
        for idx in range(len(failed_messages) - 1, 1, -1):
            m = failed_messages[idx]
            if m.get("role") == "assistant" and m.get("tool_calls"):
                done_names, done_sigs = _executed_tools_before(failed_messages, idx)
                next_oracle = _first_missing_oracle_turn(oracle_turns, done_names, done_sigs, prefer_read_first=False)
                if next_oracle is not None:
                    _add_pair("max_steps_recovery", failed_messages[:idx], next_oracle, m)
                break

    return pairs

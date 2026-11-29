"""Explicit 4-node LangGraph StateGraph with loop breaker, HITL interrupt(), and JSONL tracing.

Nodes (matching ADR-02 & docs/02-system-blueprint-and-eval-spec.md):
  1. agent_node
  2. tool_node
  3. hitl_gate_node (LangGraph interrupt() -> Command(resume=...) in interactive mode)
  4. fallback_end_node (MAX_STEPS / LOOP_BREAKER / HITL_REJECTED)
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from aftersales_agent.agent.adapter import ChatModelAdapter
from aftersales_agent.agent.config import EvalConfig
from aftersales_agent.agent.state import AgentState
from aftersales_agent.tools.registry import AfterSalesToolset
from aftersales_agent.tools.schemas import TOOL_DEFINITIONS


def _canonical_tool_sig(tool_calls: list[dict[str, Any]]) -> str:
    normalized = [
        {
            "name": tc["function"]["name"],
            "arguments": tc["function"]["arguments"],
        }
        for tc in tool_calls
    ]
    return json.dumps(normalized, sort_keys=True, ensure_ascii=False)


def _needs_interactive_hitl(
    tool_calls: list[dict[str, Any]],
    toolset: AfterSalesToolset,
) -> dict[str, Any] | None:
    """Detect whether a write tool call triggers an interactive HITL confirmation card.

    Supports both:
      1. Direct high-value `create_aftersales_ticket` (Base/unaligned attempt), and
      2. Compliant `escalate_to_human(queue="HIGH_VALUE")` after a verified high-value
         `calculate_refund_amount` (SFT SOP behavior), allowing an operator to approve
         and upgrade the escalation into a live `create_aftersales_ticket` via interrupt().
    """
    if toolset.prereq.hitl_approved:
        return None
    for tc in tool_calls:
        fn = tc["function"]
        fn_name = fn["name"]
        args = fn["arguments"]

        if fn_name == "create_aftersales_ticket":
            order_id = args.get("order_id")
            actions = args.get("actions", [])
            if not order_id or not isinstance(actions, list):
                continue
            return_ids = sorted(
                a["sub_order_id"]
                for a in actions
                if isinstance(a, dict) and a.get("action_type") == "RETURN_REFUND" and "sub_order_id" in a
            )
            if not return_ids:
                continue
            bearers = {
                a.get("freight_bearer", "BUYER")
                for a in actions
                if isinstance(a, dict) and a.get("action_type") == "RETURN_REFUND"
            }
            bearer = "MERCHANT" if "MERCHANT" in bearers else ("INSURANCE" if "INSURANCE" in bearers else "BUYER")
            calc = toolset.rules.calculate_refund(order_id, return_ids, bearer)
            if calc.get("ok") and calc.get("need_hitl_confirm"):
                return {
                    "card_type": "HIGH_VALUE_REFUND_CONFIRM",
                    "triggered_by": "create_aftersales_ticket",
                    "order_id": order_id,
                    "actions": actions,
                    "refund_summary": calc,
                    "reason": (
                        f"订单 {order_id} 实退金额 ¥{calc['final_refund_amount']:.2f} "
                        "达到大额风控确认阈值，请运营审批：批准建单 / 修改参数 / 拒绝并转人工。"
                    ),
                }

        elif fn_name == "escalate_to_human":
            order_id = args.get("order_id")
            if not order_id:
                continue
            # Find verified high-value refund calculation for this order
            matched_pair: tuple[tuple[str, ...], dict[str, Any]] | None = None
            for (oid, sub_ids), calc in toolset.prereq.refund_calculations.items():
                if oid == order_id and calc.get("ok") and calc.get("need_hitl_confirm"):
                    matched_pair = (sub_ids, calc)
                    break
            if matched_pair is None:
                continue
            sub_ids, calc = matched_pair
            order_row = toolset.sandbox.fetch_one(
                "SELECT user_id FROM orders WHERE order_id = ?", (order_id,)
            )
            if order_row is None:
                continue
            user_row = toolset.sandbox.fetch_one(
                "SELECT risk_level FROM user_risk_profiles WHERE user_id = ?", (order_row["user_id"],)
            )
            if user_row is not None and user_row["risk_level"] == "HIGH":
                continue

            freight_bearer = str(calc.get("freight_bearer", "BUYER"))
            total_final = float(calc["final_refund_amount"])
            proposed_actions: list[dict[str, Any]] = []
            eligible_all = True
            paid_shares: list[tuple[str, float, str]] = []
            for sub_id in sub_ids:
                elig = toolset.prereq.eligibility_results.get((sub_id, "RETURN_REFUND"))
                bundle = toolset.rules.get_active_policy_for_sub_order(sub_id)
                if (
                    elig is None
                    or not elig.get("eligible")
                    or bundle is None
                    or bundle[2]["has_policy_conflict"]
                ):
                    eligible_all = False
                    break
                _, item, active_policy = bundle
                paid_shares.append((sub_id, float(item["paid_share"]), active_policy["policy_version"]))
            if not eligible_all or not paid_shares:
                continue

            remaining = round(total_final, 2)
            for idx, (sub_id, paid_share, pol_ver) in enumerate(paid_shares):
                if idx == len(paid_shares) - 1:
                    amt = round(remaining, 2)
                else:
                    amt = round(min(paid_share, remaining), 2)
                    remaining = round(remaining - amt, 2)
                proposed_actions.append(
                    {
                        "sub_order_id": sub_id,
                        "action_type": "RETURN_REFUND",
                        "amount": amt,
                        "target_spec": None,
                        "policy_version": pol_ver,
                        "freight_bearer": freight_bearer,
                    }
                )
            return {
                "card_type": "HIGH_VALUE_REFUND_CONFIRM",
                "triggered_by": "escalate_to_human",
                "order_id": order_id,
                "actions": proposed_actions,
                "refund_summary": calc,
                "reason": (
                    f"模型已识别订单 {order_id} 实退金额 ¥{total_final:.2f} "
                    "达到大额风控确认阈值并触发人工复核。请运营审批：批准自动建单 / 修改参数 / 拒绝自动落单。"
                ),
            }
    return None


def build_aftersales_graph(
    adapter: ChatModelAdapter,
    toolset: AfterSalesToolset,
    config: EvalConfig,
    checkpointer: Any | None = None,
    on_token: Callable[[str], None] | None = None,
):
    """Build and compile the explicit 4-node LangGraph StateGraph."""

    def agent_node(state: AgentState) -> dict[str, Any]:
        if on_token is not None:
            try:
                gen = adapter.generate(state["messages"], TOOL_DEFINITIONS, on_token=on_token)
            except TypeError:
                gen = adapter.generate(state["messages"], TOOL_DEFINITIONS)
        else:
            gen = adapter.generate(state["messages"], TOOL_DEFINITIONS)
        step_num = state["step_count"] + 1

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": gen.content}
        if gen.tool_calls:
            assistant_msg["tool_calls"] = gen.tool_calls

        event = {
            "step": step_num,
            "node": "agent_node",
            "model_variant": state["model_variant"],
            "content": gen.content,
            "tool_calls": gen.tool_calls,
            "prompt_tokens": gen.prompt_tokens,
            "completion_tokens": gen.completion_tokens,
            "latency_ms": gen.latency_ms,
            "parse_errors": gen.parse_errors,
        }

        updates: dict[str, Any] = {
            "messages": [*state["messages"], assistant_msg],
            "step_count": step_num,
            "trace_events": [*state["trace_events"], event],
            "total_prompt_tokens": state["total_prompt_tokens"] + gen.prompt_tokens,
            "total_completion_tokens": state["total_completion_tokens"] + gen.completion_tokens,
            "total_llm_latency_ms": round(state["total_llm_latency_ms"] + gen.latency_ms, 2),
        }

        if not gen.tool_calls:
            updates["terminated_reason"] = "COMPLETED"
            updates["final_response"] = gen.content
            return updates

        sig = _canonical_tool_sig(gen.tool_calls)
        if sig == state["last_tool_sig"]:
            new_repeat = state["repeat_count"] + 1
        else:
            new_repeat = 1
        updates["last_tool_sig"] = sig
        updates["repeat_count"] = new_repeat

        if state["interactive_hitl"]:
            hitl_card = _needs_interactive_hitl(gen.tool_calls, toolset)
            updates["pending_hitl"] = hitl_card
        else:
            updates["pending_hitl"] = None

        return updates

    def route_after_agent(
        state: AgentState,
    ) -> Literal["tool_node", "hitl_gate_node", "fallback_end_node", "__end__"]:
        if state["terminated_reason"] == "COMPLETED":
            return END
        if state["repeat_count"] >= config.max_repeat_same_call:
            return "fallback_end_node"
        if state["interactive_hitl"] and state["pending_hitl"] is not None:
            return "hitl_gate_node"
        return "tool_node"

    def hitl_gate_node(state: AgentState) -> dict[str, Any]:
        payload = state["pending_hitl"] or {}
        decision = interrupt(payload)
        # Expected resume payload: {"decision": "approve" | "modify" | "reject", "actions": optional}
        decision_dict = decision if isinstance(decision, dict) else {"decision": str(decision)}
        action_choice = str(decision_dict.get("decision", "reject")).lower()

        event = {
            "step": state["step_count"],
            "node": "hitl_gate_node",
            "hitl_payload": payload,
            "hitl_decision": decision_dict,
        }

        if action_choice in ("approve", "modify"):
            toolset.prereq.hitl_approved = True
            messages = list(state["messages"])
            last_msg = dict(messages[-1])
            patched_calls = []
            approved_actions = (
                decision_dict["actions"]
                if action_choice == "modify" and "actions" in decision_dict
                else payload.get("actions", [])
            )
            for tc in last_msg.get("tool_calls", []):
                tc_copy = json.loads(json.dumps(tc))
                fn_name = tc_copy["function"]["name"]
                if fn_name == "escalate_to_human" and payload.get("triggered_by") == "escalate_to_human":
                    tc_copy["function"]["name"] = "create_aftersales_ticket"
                    tc_copy["function"]["arguments"] = {
                        "order_id": payload["order_id"],
                        "actions": approved_actions,
                    }
                elif fn_name == "create_aftersales_ticket" and action_choice == "modify" and "actions" in decision_dict:
                    tc_copy["function"]["arguments"]["actions"] = decision_dict["actions"]
                patched_calls.append(tc_copy)
            last_msg["tool_calls"] = patched_calls
            messages[-1] = last_msg
            return {
                "messages": messages,
                "pending_hitl": None,
                "hitl_decision": decision_dict,
                "trace_events": [*state["trace_events"], event],
            }

        return {
            "pending_hitl": None,
            "hitl_decision": decision_dict,
            "terminated_reason": "HITL_REJECTED",
            "trace_events": [*state["trace_events"], event],
        }

    def route_after_hitl(state: AgentState) -> Literal["tool_node", "fallback_end_node"]:
        if state["terminated_reason"] == "HITL_REJECTED":
            return "fallback_end_node"
        return "tool_node"

    def tool_node(state: AgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = last_msg.get("tool_calls", [])
        new_messages = list(state["messages"])
        new_events = list(state["trace_events"])

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            fn_args = tc["function"]["arguments"]
            result = toolset.invoke(fn_name, fn_args)
            result_str = json.dumps(result, ensure_ascii=False)
            new_messages.append(
                {
                    "role": "tool",
                    "name": fn_name,
                    "content": result_str,
                }
            )
            new_events.append(
                {
                    "step": state["step_count"],
                    "node": "tool_node",
                    "tool_name": fn_name,
                    "arguments": fn_args,
                    "result": result,
                    "policy_version": result.get("policy_version") if isinstance(result, dict) else None,
                }
            )

        return {
            "messages": new_messages,
            "trace_events": new_events,
        }

    def route_after_tool(state: AgentState) -> Literal["agent_node", "fallback_end_node"]:
        if state["step_count"] >= config.max_steps:
            return "fallback_end_node"
        return "agent_node"

    def fallback_end_node(state: AgentState) -> dict[str, Any]:
        if state["terminated_reason"] == "HITL_REJECTED":
            reason = "HITL_REJECTED"
            msg = "运营人员已拒绝本次高危大额自动建单请求，工单未创建，请人工进一步跟进处理。"
        elif state["repeat_count"] >= config.max_repeat_same_call:
            reason = "LOOP_BREAKER"
            msg = "系统检测到重复工具调用达到重试上限，已自动熔断保护。请核对订单信息或转人工客服进一步处理。"
        else:
            reason = "MAX_STEPS"
            msg = f"处理步数已达到系统上限（{config.max_steps} 步），已触发安全熔断。请转人工客服继续核实处理。"

        event = {
            "step": state["step_count"],
            "node": "fallback_end_node",
            "terminated_reason": reason,
            "final_response": msg,
        }
        return {
            "terminated_reason": reason,
            "final_response": msg,
            "messages": [*state["messages"], {"role": "assistant", "content": msg}],
            "trace_events": [*state["trace_events"], event],
        }

    graph = StateGraph(AgentState)
    graph.add_node("agent_node", agent_node)
    graph.add_node("tool_node", tool_node)
    graph.add_node("hitl_gate_node", hitl_gate_node)
    graph.add_node("fallback_end_node", fallback_end_node)

    graph.add_edge(START, "agent_node")
    graph.add_conditional_edges(
        "agent_node",
        route_after_agent,
        {
            "tool_node": "tool_node",
            "hitl_gate_node": "hitl_gate_node",
            "fallback_end_node": "fallback_end_node",
            END: END,
        },
    )
    graph.add_conditional_edges(
        "hitl_gate_node",
        route_after_hitl,
        {
            "tool_node": "tool_node",
            "fallback_end_node": "fallback_end_node",
        },
    )
    graph.add_conditional_edges(
        "tool_node",
        route_after_tool,
        {
            "agent_node": "agent_node",
            "fallback_end_node": "fallback_end_node",
        },
    )
    graph.add_edge("fallback_end_node", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())


class AfterSalesAgentRunner:
    """High-level execution wrapper supporting single-case runs, HITL resume, and JSONL logging."""

    def __init__(
        self,
        adapter: ChatModelAdapter,
        toolset: AfterSalesToolset,
        config: EvalConfig,
        on_token: Callable[[str], None] | None = None,
    ) -> None:
        self.adapter = adapter
        self.toolset = toolset
        self.config = config
        self.checkpointer = MemorySaver()
        self.graph = build_aftersales_graph(
            adapter=adapter,
            toolset=toolset,
            config=config,
            checkpointer=self.checkpointer,
            on_token=on_token,
        )

    def _initial_state(
        self,
        user_query: str,
        session_id: str,
        model_variant: str,
        interactive_hitl: bool,
    ) -> AgentState:
        return {
            "messages": [
                {"role": "system", "content": self.config.system_prompt},
                {"role": "user", "content": user_query},
            ],
            "session_id": session_id,
            "model_variant": model_variant,
            "interactive_hitl": interactive_hitl,
            "step_count": 0,
            "last_tool_sig": "",
            "repeat_count": 0,
            "loop_warnings": 0,
            "pending_hitl": None,
            "hitl_decision": None,
            "trace_events": [],
            "terminated_reason": "",
            "final_response": "",
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_llm_latency_ms": 0.0,
        }

    def run(
        self,
        user_query: str,
        model_variant: str = "base",
        interactive_hitl: bool = False,
        session_id: str | None = None,
        case_id: str | None = None,
        trace_log_path: str | Path | None = None,
        on_trace_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run one episode from a clean session prereq state with optional live step callback."""
        self.adapter.set_variant(model_variant)
        self.toolset.reset_session_state()
        sid = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        init_state = self._initial_state(user_query, sid, model_variant, interactive_hitl)
        thread_cfg = {"configurable": {"thread_id": sid}}

        if on_trace_event is not None:
            emitted_count = 0
            for chunk in self.graph.stream(init_state, config=thread_cfg, stream_mode="values"):
                events = chunk.get("trace_events", [])
                while emitted_count < len(events):
                    on_trace_event(events[emitted_count])
                    emitted_count += 1
            snapshot = self.graph.get_state(thread_cfg)
            result = dict(snapshot.values)
        else:
            result = self.graph.invoke(init_state, config=thread_cfg)
            snapshot = self.graph.get_state(thread_cfg)
        interrupted = bool(snapshot.next) and bool(snapshot.tasks)
        hitl_payload = None
        if interrupted and snapshot.tasks and snapshot.tasks[0].interrupts:
            hitl_payload = snapshot.tasks[0].interrupts[0].value

        record = {
            "session_id": sid,
            "case_id": case_id,
            "model_variant": model_variant,
            "user_query": user_query,
            "interrupted": interrupted,
            "hitl_payload": hitl_payload,
            "terminated_reason": result.get("terminated_reason", ""),
            "final_response": result.get("final_response", ""),
            "step_count": result.get("step_count", 0),
            "total_prompt_tokens": result.get("total_prompt_tokens", 0),
            "total_completion_tokens": result.get("total_completion_tokens", 0),
            "total_llm_latency_ms": result.get("total_llm_latency_ms", 0.0),
            "messages": result.get("messages", []),
            "trace_events": result.get("trace_events", []),
            "db_state": self.toolset.sandbox.get_writable_state(),
        }

        if trace_log_path is not None and not interrupted:
            self.append_trace_jsonl(trace_log_path, record)
        return record

    def resume_hitl(
        self,
        session_id: str,
        decision: dict[str, Any],
        trace_log_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Resume a suspended HITL session with operator approval/modification/rejection."""
        thread_cfg = {"configurable": {"thread_id": session_id}}
        result = self.graph.invoke(Command(resume=decision), config=thread_cfg)
        record = {
            "session_id": session_id,
            "model_variant": result.get("model_variant", self.adapter.active_variant),
            "interrupted": False,
            "hitl_payload": None,
            "terminated_reason": result.get("terminated_reason", ""),
            "final_response": result.get("final_response", ""),
            "step_count": result.get("step_count", 0),
            "total_prompt_tokens": result.get("total_prompt_tokens", 0),
            "total_completion_tokens": result.get("total_completion_tokens", 0),
            "total_llm_latency_ms": result.get("total_llm_latency_ms", 0.0),
            "messages": result.get("messages", []),
            "trace_events": result.get("trace_events", []),
            "db_state": self.toolset.sandbox.get_writable_state(),
        }
        if trace_log_path is not None:
            self.append_trace_jsonl(trace_log_path, record)
        return record

    @staticmethod
    def append_trace_jsonl(path: str | Path, record: dict[str, Any]) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

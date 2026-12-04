"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Code2,
  Database,
  Headset,
  Loader2,
  MessageSquare,
  SendHorizontal,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  User,
  Wrench,
  XCircle,
} from "lucide-react";
import type { RunResult, TraceEvent } from "@/lib/api";
import {
  ChatMarkdown,
  describeToolStep,
  EscalationCard,
  EvidenceAlertCard,
  InventoryOosCard,
  OrderBubbleCard,
  PriceProtectCard,
  RefundBillCard,
  TicketResultCard,
  ToolErrorCard,
} from "./ChatCards";

interface TracePanelProps {
  title: string;
  badgeText: string;
  accent: "slate" | "emerald";
  running: boolean;
  queued?: boolean;
  runKey?: number;
  userQuery?: string;
  previewQuery?: string;
  events: TraceEvent[];
  result: RunResult | null;
  streamingText?: string;
  hitlSlot?: React.ReactNode;
}

const SERVICE_CAPABILITIES = [
  "拆单满减精算",
  "质量凭证审核",
  "换货库存锁定",
  "大促价保核验",
  "冲突风控转人工",
];

function getWorkingHint(toolEvents: TraceEvent[], agentSteps: number): string {
  if (toolEvents.length === 0) {
    return "正在识别订单号并查询订单明细...";
  }
  const last = toolEvents[toolEvents.length - 1]?.tool_name;
  switch (last) {
    case "get_order_detail":
      return "已获取订单商品，正在核查物流签收与售后政策...";
    case "get_logistics_status":
      return "正在匹配下单当期有效售后政策条款...";
    case "get_policy_rules":
      return "正在按政策门禁核验凭证/库存/资格...";
    case "check_evidence_status":
    case "check_sku_inventory":
    case "check_user_risk_profile":
      return "正在综合校验售后资格与风控规则...";
    case "verify_aftersales_eligibility":
      return "正在精算实退金额或核验履约动作...";
    case "calculate_refund_amount":
    case "check_price_protection":
      return "核算完成，正在执行落库建单或整理答复...";
    case "create_aftersales_ticket":
    case "escalate_to_human":
      return "系统已处理完毕，正在为您生成回复...";
    default:
      return `正在推进售后核查流程（第 ${agentSteps + 1} 步）...`;
  }
}

function AgentAvatar({
  isEmerald,
  size = "sm",
}: {
  isEmerald: boolean;
  size?: "sm" | "md";
}) {
  const dim = size === "md" ? "w-9 h-9" : "w-7 h-7";
  const iconDim = size === "md" ? "w-[18px] h-[18px]" : "w-3.5 h-3.5";
  const avatarGradient = isEmerald
    ? "bg-gradient-to-br from-emerald-500 to-teal-600 text-white shadow-emerald-200"
    : "bg-gradient-to-br from-slate-600 to-slate-800 text-white shadow-slate-200";
  return (
    <div
      className={`${dim} rounded-full ${avatarGradient} shadow-sm flex items-center justify-center shrink-0 relative`}
    >
      {isEmerald ? <Headset className={iconDim} /> : <Bot className={iconDim} />}
    </div>
  );
}

export function TracePanel({
  title,
  badgeText,
  accent,
  running,
  queued = false,
  runKey = 0,
  userQuery = "",
  previewQuery = "",
  events,
  result,
  streamingText = "",
  hitlSlot,
}: TracePanelProps) {
  const toolEvents = useMemo(
    () => events.filter((e) => e.node === "tool_node"),
    [events]
  );
  const agentSteps = useMemo(
    () => events.filter((e) => e.node === "agent_node").length,
    [events]
  );

  const [viewMode, setViewMode] = useState<"chat" | "raw">("chat");
  const [stepsExpanded, setStepsExpanded] = useState<boolean>(true);
  const [expandedStepIndices, setExpandedStepIndices] = useState<Record<number, boolean>>({});
  const [dbDrawerOpen, setDbDrawerOpen] = useState<boolean>(false);

  const scrollRef = useRef<HTMLDivElement | null>(null);
  const autoFollowRef = useRef<boolean>(true);
  const prevRunningRef = useRef<boolean>(false);

  const hasConversation = Boolean(
    running ||
      queued ||
      events.length > 0 ||
      result ||
      streamingText ||
      hitlSlot
  );

  const activeBuyerText = (userQuery || previewQuery || "").trim();

  // Reset per-run UI state cleanly when a new execution starts
  useEffect(() => {
    if (running && !prevRunningRef.current) {
      autoFollowRef.current = true;
      setStepsExpanded(true);
      setExpandedStepIndices({});
      setDbDrawerOpen(false);
    }
    prevRunningRef.current = running;
  }, [running]);

  const hasHitlSlot = Boolean(hitlSlot);

  // Smooth auto-scroll following the live chat stream unless user scrolled up
  useEffect(() => {
    const el = scrollRef.current;
    if (!el || !autoFollowRef.current) return;
    if (typeof el.scrollTo === "function") {
      try {
        el.scrollTo({
          top: el.scrollHeight,
          behavior: streamingText ? "auto" : "smooth",
        });
      } catch {
        el.scrollTop = el.scrollHeight;
      }
    } else {
      el.scrollTop = el.scrollHeight;
    }
  }, [
    toolEvents.length,
    streamingText,
    result,
    running,
    queued,
    hasHitlSlot,
    viewMode,
  ]);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    autoFollowRef.current = distanceFromBottom < 110;
  };

  const toggleStepJson = (idx: number) => {
    setExpandedStepIndices((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  // Extract first valid order card and key customer-facing service cards
  const firstOrderEvent = useMemo(
    () =>
      toolEvents.find(
        (e) =>
          e.tool_name === "get_order_detail" &&
          (e.result as Record<string, unknown> | undefined)?.ok !== false &&
          Array.isArray((e.result as Record<string, unknown> | undefined)?.items)
      ) ?? null,
    [toolEvents]
  );

  const surfacedPolicies = useMemo(() => {
    const set = new Set<string>();
    for (const ev of toolEvents) {
      const res = (ev.result || {}) as Record<string, unknown>;
      const pol = (ev.policy_version || res.policy_version) as string | undefined;
      if (pol) set.add(pol);
    }
    return Array.from(set);
  }, [toolEvents]);

  const hasToolWarning = useMemo(
    () => toolEvents.some((ev) => describeToolStep(ev).status !== "ok"),
    [toolEvents]
  );

  // Build deduplicated high-signal business cards in chronological order
  const serviceCards = useMemo(() => {
    const cards: Array<{ key: string; kind: string; event: TraceEvent }> = [];
    const seen = new Set<string>();
    let errorCount = 0;

    for (let i = 0; i < toolEvents.length; i++) {
      const ev = toolEvents[i];
      const res = (ev.result || {}) as Record<string, unknown>;
      const name = ev.tool_name || "";

      if (name === "calculate_refund_amount" && res.ok !== false) {
        const sig = `refund:${res.order_id}:${res.final_refund_amount}`;
        if (!seen.has(sig)) {
          seen.add(sig);
          cards.push({ key: `${sig}-${i}`, kind: "refund", event: ev });
        }
      } else if (name === "create_aftersales_ticket" && res.ok !== false) {
        const sig = `ticket:${res.ticket_id}`;
        if (!seen.has(sig)) {
          seen.add(sig);
          cards.push({ key: `${sig}-${i}`, kind: "ticket", event: ev });
        }
      } else if (name === "escalate_to_human" && res.ok !== false) {
        const sig = `esc:${res.escalation_id}`;
        if (!seen.has(sig)) {
          seen.add(sig);
          cards.push({ key: `${sig}-${i}`, kind: "escalation", event: ev });
        }
      } else if (name === "check_evidence_status" && res.evidence_status !== "VALID") {
        const sig = `ev:${res.sub_order_id}:${res.evidence_status}`;
        if (!seen.has(sig)) {
          seen.add(sig);
          cards.push({ key: `${sig}-${i}`, kind: "evidence", event: ev });
        }
      } else if (name === "check_sku_inventory" && res.in_stock === false) {
        const sig = `oos:${res.sku_id}:${res.target_spec}`;
        if (!seen.has(sig)) {
          seen.add(sig);
          cards.push({ key: `${sig}-${i}`, kind: "oos", event: ev });
        }
      } else if (name === "check_price_protection") {
        const sig = `pp:${res.sub_order_id}:${res.eligible}:${res.diff_amount}`;
        if (!seen.has(sig)) {
          seen.add(sig);
          cards.push({ key: `${sig}-${i}`, kind: "price_protect", event: ev });
        }
      } else if (res.ok === false && errorCount < 2) {
        const code = String(res.error_code || "");
        if (
          code &&
          code !== "OUT_OF_STOCK" &&
          code !== "EVIDENCE_RECORD_MISSING" &&
          code !== "EXCLUDED_PROMOTION" &&
          code !== "PRICE_PROTECT_EXPIRED"
        ) {
          const sig = `err:${name}:${code}`;
          if (!seen.has(sig)) {
            seen.add(sig);
            errorCount += 1;
            cards.push({ key: `${sig}-${i}`, kind: "error", event: ev });
          }
        }
      }
    }
    return cards;
  }, [toolEvents]);

  const isEmerald = accent === "emerald";
  const borderClass = isEmerald ? "border-emerald-200/90" : "border-slate-200/90";
  const headerBg = isEmerald
    ? "bg-gradient-to-r from-emerald-50 via-teal-50/60 to-white border-emerald-200/80"
    : "bg-gradient-to-r from-slate-100/90 via-slate-50 to-white border-slate-200/80";

  const welcomeMessage = isEmerald
    ? "您好！我是官方智能售后专员，已连接订单中心、政策版本库与工单系统。请发送订单号和诉求，我将按平台 SOP 为您极速核算办理。"
    : "您好！我是基座售后客服助手（未微调）。请发送您的订单号和售后问题，我将为您查询并处理。";

  const statusSubtitle = running
    ? streamingText
      ? "正在输入答复中..."
      : `正在核查订单与工具链（第 ${agentSteps + 1} 步）`
    : queued
      ? "排队接入中 · 等待左侧完成推理"
      : hitlSlot
        ? "等待运营人工审批确认中..."
        : result
          ? `接待完成 · ${result.step_count} 步 · ${((result.total_llm_latency_ms || 0) / 1000).toFixed(1)}s`
          : "在线服务中 · 7×24h 极速售后履约";

  const tickets = result?.db_state?.aftersales_tickets ?? [];
  const escalations = result?.db_state?.human_escalations ?? [];
  const toolErrors = result?.eval_result?.details?.tool_errors ?? [];
  const outcomeErrors = result?.eval_result?.details?.outcome_errors ?? [];
  const failureTags = result?.eval_result?.failure_tags ?? [];

  return (
    <div
      className={`flex flex-col rounded-2xl border shadow-sm overflow-hidden bg-white ${borderClass}`}
    >
      {/* Taobao / JD Style Customer Service Window Top Bar */}
      <div className={`px-4 py-3 border-b ${headerBg}`}>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="relative shrink-0">
              <AgentAvatar isEmerald={isEmerald} size="md" />
              <span
                className={`absolute -bottom-0.5 -right-0.5 w-3 h-3 rounded-full border-2 border-white ${
                  running
                    ? "bg-indigo-500 animate-pulse"
                    : queued
                      ? "bg-amber-400 animate-pulse"
                      : "bg-emerald-500"
                }`}
              />
            </div>

            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="font-bold text-sm text-slate-900 truncate">{title}</span>
                <span
                  className={`px-2 py-0.5 rounded-full text-[11px] font-semibold ${
                    isEmerald
                      ? "bg-emerald-600 text-white"
                      : "bg-slate-700 text-white"
                  }`}
                >
                  {badgeText}
                </span>
              </div>
              <div className="flex items-center gap-1.5 text-[11px] text-slate-500 mt-0.5">
                {running && <Loader2 className="w-3 h-3 text-indigo-600 animate-spin shrink-0" />}
                <span className={running ? "text-indigo-700 font-medium" : ""}>
                  {statusSubtitle}
                </span>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {/* Animated PASS / FAIL Verdict Stamp */}
            {result?.eval_result && (
              <span
                className={`animate-stamp-in inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-xs font-bold shadow-sm ${
                  result.eval_result.both_pass
                    ? "bg-emerald-100 text-emerald-800 border border-emerald-200"
                    : "bg-rose-100 text-rose-800 border border-rose-200"
                }`}
              >
                {result.eval_result.both_pass ? (
                  <>
                    <CheckCircle2 className="w-3.5 h-3.5" /> PASS
                  </>
                ) : (
                  <>
                    <XCircle className="w-3.5 h-3.5" /> FAIL
                  </>
                )}
              </span>
            )}

            {/* Chat / Raw Trace Segmented Switch */}
            <div className="inline-flex items-center rounded-lg bg-slate-200/70 p-0.5 text-[11px] font-medium">
              <button
                type="button"
                onClick={() => setViewMode("chat")}
                className={`inline-flex items-center gap-1 px-2 py-1 rounded-md transition ${
                  viewMode === "chat"
                    ? "bg-white text-slate-900 shadow-sm"
                    : "text-slate-500 hover:text-slate-800"
                }`}
              >
                <MessageSquare className="w-3 h-3" />
                对话
              </button>
              <button
                type="button"
                onClick={() => setViewMode("raw")}
                className={`inline-flex items-center gap-1 px-2 py-1 rounded-md transition ${
                  viewMode === "raw"
                    ? "bg-white text-slate-900 shadow-sm"
                    : "text-slate-500 hover:text-slate-800"
                }`}
              >
                <Code2 className="w-3 h-3" />
                证据链
                {toolEvents.length > 0 && (
                  <span className="font-mono text-[10px] text-slate-400">
                    ({toolEvents.length})
                  </span>
                )}
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Main Content Body */}
      {viewMode === "chat" ? (
        <div
          ref={scrollRef}
          onScroll={handleScroll}
          className="chat-canvas chat-scrollbar flex-1 h-[540px] overflow-y-auto px-4 py-4 space-y-3.5"
        >
          {/* Centered Session Notice */}
          <div className="flex justify-center">
            <span className="px-3 py-0.5 rounded-full bg-slate-200/70 text-[11px] text-slate-500">
              官方售后客服通道已连接 · 11 项确定性工具实时护航
            </span>
          </div>

          {/* Welcome Greeting Message (Always makes the chat window feel alive) */}
          <div className="flex items-start gap-2.5 animate-chat-left">
            <AgentAvatar isEmerald={isEmerald} />
            <div className="flex-1 min-w-0 max-w-[88%] space-y-2">
              <div className="flex items-center gap-1.5 text-[11px] text-slate-400 pl-0.5">
                <span className="font-medium text-slate-600">
                  {isEmerald ? "官方智能售后专员" : "基座客服助手"}
                </span>
                <span>·</span>
                <span>系统欢迎语</span>
              </div>
              <div className="rounded-2xl rounded-tl-sm bg-white border border-slate-200/80 shadow-sm px-3.5 py-2.5 text-[13px] leading-relaxed text-slate-700">
                <p>{welcomeMessage}</p>
                {!hasConversation && (
                  <div className="mt-2.5 pt-2 border-t border-slate-100 flex flex-wrap gap-1.5">
                    {SERVICE_CAPABILITIES.map((cap) => (
                      <span
                        key={cap}
                        className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium ${
                          isEmerald
                            ? "bg-emerald-50 text-emerald-700 border border-emerald-100"
                            : "bg-slate-100 text-slate-600 border border-slate-200/70"
                        }`}
                      >
                        <Sparkles className="w-2.5 h-2.5" />
                        {cap}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Idle State Preview Buyer Bubble (Replaces the cold empty dashed box!) */}
          {!hasConversation && (
            <div className="space-y-3 pt-1">
              {activeBuyerText ? (
                <div className="flex items-start justify-end gap-2.5 animate-chat-right">
                  <div className="max-w-[85%] space-y-1 flex flex-col items-end">
                    <div className="flex items-center gap-1.5 text-[11px] text-slate-400 pr-0.5">
                      <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-indigo-50 text-indigo-600 font-medium text-[10px]">
                        <SendHorizontal className="w-2.5 h-2.5" />
                        待发送买家咨询
                      </span>
                    </div>
                    <div className="rounded-2xl rounded-tr-sm border border-dashed border-indigo-300 bg-indigo-50/70 px-3.5 py-2.5 text-[13px] leading-relaxed text-indigo-950/85">
                      {activeBuyerText}
                    </div>
                    <div className="text-[11px] text-slate-400 pr-0.5">
                      点击上方按钮即可同步发送至客服窗口
                    </div>
                  </div>
                  <div className="w-7 h-7 rounded-full bg-gradient-to-br from-orange-400 to-rose-500 text-white flex items-center justify-center shrink-0 shadow-sm opacity-75">
                    <User className="w-3.5 h-3.5" />
                  </div>
                </div>
              ) : (
                <div className="flex justify-center pt-4">
                  <div className="rounded-xl border border-dashed border-slate-300 bg-white/70 px-4 py-3 text-xs text-slate-500 text-center">
                    请在上方选择测试场景或输入售后问题后发起对话
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Active Conversation Stream */}
          {hasConversation && (
            <>
              {/* 1. Buyer Sent Message Bubble */}
              {activeBuyerText && (
                <div
                  key={`buyer-${runKey}`}
                  className="flex items-start justify-end gap-2.5 animate-chat-right"
                >
                  <div className="max-w-[85%] space-y-1 flex flex-col items-end">
                    <div className="rounded-2xl rounded-tr-sm bg-gradient-to-br from-indigo-600 to-blue-600 text-white shadow-sm px-3.5 py-2.5 text-[13.5px] leading-relaxed">
                      {activeBuyerText}
                    </div>
                    <div className="flex items-center gap-1.5 text-[10.5px] text-slate-400 pr-1">
                      <span>买家</span>
                      <span>·</span>
                      <span className={queued ? "text-amber-600" : "text-emerald-600"}>
                        {queued ? "排队等待接入" : "客服已读"}
                      </span>
                    </div>
                  </div>
                  <div className="w-7 h-7 rounded-full bg-gradient-to-br from-orange-500 to-rose-500 text-white flex items-center justify-center shrink-0 shadow-sm">
                    <User className="w-3.5 h-3.5" />
                  </div>
                </div>
              )}

              {/* 2. Queued Waiting Notice (Right side waiting for left side on single GPU) */}
              {queued && !running && toolEvents.length === 0 && !result && (
                <div className="flex justify-center py-2 animate-chat-fade">
                  <div className="inline-flex items-center gap-2 rounded-full bg-white border border-amber-200 px-3.5 py-1.5 text-xs text-amber-800 shadow-sm">
                    <span className="flex items-center gap-1">
                      <span className="w-1.5 h-1.5 rounded-full bg-amber-500 typing-dot" />
                      <span className="w-1.5 h-1.5 rounded-full bg-amber-500 typing-dot-2" />
                      <span className="w-1.5 h-1.5 rounded-full bg-amber-500 typing-dot-3" />
                    </span>
                    单卡顺序对照中，等待左侧推理完成后自动接力...
                  </div>
                </div>
              )}

              {/* 3. Auto-Attached E-Commerce Order Card */}
              {firstOrderEvent && (
                <div className="space-y-2">
                  <div className="flex justify-center animate-chat-fade">
                    <span className="px-2.5 py-0.5 rounded-full bg-white/85 border border-slate-200/80 text-[10.5px] text-slate-500">
                      系统已为您自动关联订单卡片
                    </span>
                  </div>
                  <div className="flex items-start gap-2.5">
                    <AgentAvatar isEmerald={isEmerald} />
                    <div className="flex-1 min-w-0">
                      <OrderBubbleCard event={firstOrderEvent} />
                    </div>
                  </div>
                </div>
              )}

              {/* 4. Interactive SOP Verification Progress Card (Tool Execution Chain) */}
              {toolEvents.length > 0 && (
                <div className="flex items-start gap-2.5 animate-chat-left">
                  <AgentAvatar isEmerald={isEmerald} />
                  <div className="flex-1 min-w-0 max-w-[92%]">
                    <div
                      className={`rounded-2xl rounded-tl-sm border bg-white shadow-sm overflow-hidden ${
                        running
                          ? "border-indigo-200"
                          : hasToolWarning
                            ? "border-amber-200"
                            : "border-slate-200/90"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => setStepsExpanded((v) => !v)}
                        className={`w-full flex items-center justify-between gap-2 px-3 py-2 text-left transition ${
                          running
                            ? "bg-indigo-50/70 shimmer-bar"
                            : "bg-slate-50/80 hover:bg-slate-100/70"
                        }`}
                      >
                        <div className="flex flex-wrap items-center gap-1.5 min-w-0">
                          {running ? (
                            <Loader2 className="w-3.5 h-3.5 text-indigo-600 animate-spin shrink-0" />
                          ) : hasToolWarning ? (
                            <AlertTriangle className="w-3.5 h-3.5 text-amber-600 shrink-0" />
                          ) : (
                            <ShieldCheck className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                          )}
                          <span className="text-xs font-bold text-slate-800">
                            {running
                              ? `售后 SOP 核查中（已完成 ${toolEvents.length} 步）`
                              : `已完成 ${toolEvents.length} 项售后系统核查`}
                          </span>
                          {surfacedPolicies.map((pol) => (
                            <span
                              key={pol}
                              className="px-1.5 py-0 rounded bg-emerald-100 text-emerald-800 font-mono text-[10px] font-semibold"
                            >
                              {pol}
                            </span>
                          ))}
                        </div>
                        <span className="inline-flex items-center gap-0.5 text-[11px] text-slate-500 shrink-0">
                          {stepsExpanded ? "收起" : "展开"}
                          {stepsExpanded ? (
                            <ChevronUp className="w-3.5 h-3.5" />
                          ) : (
                            <ChevronDown className="w-3.5 h-3.5" />
                          )}
                        </span>
                      </button>

                      {stepsExpanded && (
                        <div className="px-3 py-2 space-y-1.5 border-t border-slate-100">
                          {toolEvents.map((ev, idx) => {
                            const meta = describeToolStep(ev);
                            const Icon = meta.icon;
                            const isOpen = Boolean(expandedStepIndices[idx]);
                            const dotColor =
                              meta.status === "error"
                                ? "bg-rose-50 text-rose-600 border-rose-200"
                                : meta.status === "warn"
                                  ? "bg-amber-50 text-amber-600 border-amber-200"
                                  : "bg-emerald-50 text-emerald-600 border-emerald-200";

                            return (
                              <div
                                key={`${ev.tool_name}-${idx}`}
                                className="animate-chat-fade rounded-lg hover:bg-slate-50/90 transition"
                              >
                                <button
                                  type="button"
                                  onClick={() => toggleStepJson(idx)}
                                  className="w-full flex items-start gap-2 px-1.5 py-1 text-left"
                                >
                                  <span
                                    className={`mt-0.5 w-5 h-5 rounded-md border flex items-center justify-center shrink-0 ${dotColor}`}
                                  >
                                    <Icon className="w-3 h-3" />
                                  </span>
                                  <div className="flex-1 min-w-0">
                                    <div className="flex flex-wrap items-center gap-1.5">
                                      <span className="text-[11px] font-semibold text-slate-800">
                                        {idx + 1}. {meta.label}
                                      </span>
                                      {meta.decisionCode && (
                                        <span
                                          className={`px-1.5 py-0 rounded font-mono text-[10px] font-semibold ${
                                            meta.decisionCode === "APPROVED"
                                              ? "bg-emerald-100 text-emerald-800"
                                              : "bg-amber-100 text-amber-900"
                                          }`}
                                        >
                                          {meta.decisionCode}
                                        </span>
                                      )}
                                      {meta.errorCode && (
                                        <span className="px-1.5 py-0 rounded bg-rose-100 text-rose-700 font-mono text-[10px] font-semibold">
                                          {meta.errorCode}
                                        </span>
                                      )}
                                    </div>
                                    <div className="text-[11px] text-slate-500 leading-snug mt-0.5 break-all">
                                      {meta.summary}
                                    </div>
                                  </div>
                                  <span className="text-[10px] font-mono text-slate-400 shrink-0 pt-0.5">
                                    {isOpen ? "隐藏JSON" : "JSON"}
                                  </span>
                                </button>

                                {isOpen && (
                                  <div className="mx-2 mb-1.5 mt-0.5 rounded-lg bg-slate-900 text-slate-100 p-2 font-mono text-[10.5px] space-y-1 overflow-x-auto">
                                    <div>
                                      <span className="text-indigo-300">tool: </span>
                                      {ev.tool_name}
                                    </div>
                                    <div className="break-all">
                                      <span className="text-emerald-300">args: </span>
                                      {JSON.stringify(ev.arguments)}
                                    </div>
                                    <div className="break-all">
                                      <span className="text-amber-300">ret: </span>
                                      {JSON.stringify(ev.result)}
                                    </div>
                                  </div>
                                )}
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {/* 5. Key Customer-Facing Business Result Cards (Refund Bill, Ticket, Escalation, OOS, etc.) */}
              {serviceCards.map((item) => (
                <div key={item.key} className="flex items-start gap-2.5">
                  <AgentAvatar isEmerald={isEmerald} />
                  <div className="flex-1 min-w-0">
                    {item.kind === "refund" && <RefundBillCard event={item.event} />}
                    {item.kind === "ticket" && <TicketResultCard event={item.event} />}
                    {item.kind === "escalation" && <EscalationCard event={item.event} />}
                    {item.kind === "evidence" && <EvidenceAlertCard event={item.event} />}
                    {item.kind === "oos" && <InventoryOosCard event={item.event} />}
                    {item.kind === "price_protect" && <PriceProtectCard event={item.event} />}
                    {item.kind === "error" && <ToolErrorCard event={item.event} />}
                  </div>
                </div>
              ))}

              {/* 6. Optional Embedded Interactive HITL Confirmation Card */}
              {hitlSlot && (
                <div className="flex items-start gap-2.5 animate-chat-left">
                  <AgentAvatar isEmerald={isEmerald} />
                  <div className="flex-1 min-w-0">{hitlSlot}</div>
                </div>
              )}

              {/* 7. Live Customer Service Typing / Working Indicator Bubble */}
              {running && !streamingText && (
                <div className="flex items-start gap-2.5 animate-chat-left">
                  <AgentAvatar isEmerald={isEmerald} />
                  <div className="rounded-2xl rounded-tl-sm bg-white border border-indigo-200/80 shadow-sm px-3.5 py-2.5 shimmer-bar">
                    <div className="flex items-center gap-2.5">
                      <span className="inline-flex items-center gap-1">
                        <span className="w-2 h-2 rounded-full bg-indigo-500 typing-dot" />
                        <span className="w-2 h-2 rounded-full bg-indigo-500 typing-dot-2" />
                        <span className="w-2 h-2 rounded-full bg-indigo-500 typing-dot-3" />
                      </span>
                      <span className="text-xs font-medium text-indigo-700">
                        {getWorkingHint(toolEvents, agentSteps)}
                      </span>
                    </div>
                  </div>
                </div>
              )}

              {/* 8. Agent Final Reply Bubble (Live SSE Typewriter Streaming or Completed) */}
              {(result || (running && streamingText)) && (
                <div className="flex items-start gap-2.5 animate-chat-left">
                  <AgentAvatar isEmerald={isEmerald} />
                  <div className="flex-1 min-w-0 max-w-[90%] space-y-1">
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-slate-400 pl-0.5">
                      <span className="font-semibold text-slate-600">
                        {isEmerald ? "官方智能售后专员" : "基座客服助手"}
                      </span>
                      {!result && running ? (
                        <span className="inline-flex items-center gap-1 px-1.5 py-0 rounded-full bg-indigo-50 text-indigo-700 text-[10px] font-semibold">
                          <span className="w-1.5 h-1.5 rounded-full bg-indigo-500 animate-ping" />
                          正在回复
                        </span>
                      ) : (
                        result &&
                        result.terminated_reason !== "COMPLETED" && (
                          <span className="inline-flex items-center gap-1 px-1.5 py-0 rounded-full bg-amber-100 text-amber-800 text-[10px] font-semibold">
                            <AlertTriangle className="w-3 h-3" />
                            {result.terminated_reason}
                          </span>
                        )
                      )}
                    </div>

                    <div
                      className={`rounded-2xl rounded-tl-sm bg-white border shadow-sm px-3.5 py-3 ${
                        isEmerald ? "border-emerald-200/90" : "border-slate-200"
                      }`}
                    >
                      {result ? (
                        <ChatMarkdown content={result.final_response || "（无文本输出）"} />
                      ) : (
                        <ChatMarkdown content={streamingText} streaming />
                      )}
                    </div>
                  </div>
                </div>
              )}

              {/* 9. Evaluator Failure Attribution Banner (Critical for Base vs SFT PK!) */}
              {result?.eval_result && !result.eval_result.both_pass && (
                <div className="animate-chat-fade rounded-xl border border-rose-200 bg-rose-50/95 p-3 text-xs text-rose-900 space-y-1 shadow-sm">
                  <div className="font-bold flex items-center gap-1.5">
                    <ShieldAlert className="w-4 h-4 text-rose-600 shrink-0" />
                    自动判分器失败归因：{failureTags.join(" / ")}
                  </div>
                  {toolErrors.map((err, i) => (
                    <div key={`te-${i}`} className="font-mono text-[11px] break-all">
                      • [Tool] {err}
                    </div>
                  ))}
                  {outcomeErrors.map((err, i) => (
                    <div key={`oe-${i}`} className="font-mono text-[11px] break-all">
                      • [Outcome] {err}
                    </div>
                  ))}
                </div>
              )}
            </>
          )}
        </div>
      ) : (
        /* Raw Developer Evidence Chain View (1-click toggle for full technical audit) */
        <div
          ref={scrollRef}
          className="chat-scrollbar flex-1 h-[540px] overflow-y-auto p-4 space-y-3 bg-slate-50/60"
        >
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
              <Wrench className="w-3.5 h-3.5" /> 原始工具调用与证据链 ({toolEvents.length} 步)
            </h4>
          </div>

          {toolEvents.length === 0 ? (
            <div className="text-xs text-slate-400 italic py-8 text-center border border-dashed border-slate-200 rounded-xl bg-white">
              {running ? "等待模型发出首个工具调用..." : "暂无原始工具调用记录"}
            </div>
          ) : (
            <div className="space-y-2">
              {toolEvents.map((ev, idx) => {
                const res = (ev.result || {}) as Record<string, unknown>;
                const isOk = res.ok !== false;
                const errorCode = res.error_code as string | undefined;
                const polVer = (ev.policy_version || res.policy_version) as string | undefined;
                const decisionCode = res.decision_code as string | undefined;
                const isConflictOrBlock =
                  decisionCode === "CONFLICT_NEED_HUMAN" ||
                  decisionCode === "RISK_BLOCKED" ||
                  decisionCode === "NEED_EVIDENCE" ||
                  errorCode === "RISK_OR_EVIDENCE_BLOCKED" ||
                  errorCode === "OUT_OF_STOCK" ||
                  errorCode === "EXCLUDED_PROMOTION";

                return (
                  <div
                    key={`raw-${ev.tool_name}-${idx}`}
                    className={`rounded-xl border p-2.5 text-xs ${
                      isConflictOrBlock || !isOk
                        ? "border-amber-200 bg-amber-50/70"
                        : "border-slate-200 bg-white"
                    }`}
                  >
                    <div className="flex flex-wrap items-center gap-1.5 mb-1">
                      <span className="font-mono font-bold text-slate-800">
                        #{idx + 1} {ev.tool_name}
                      </span>
                      {polVer && (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-800 font-mono text-[11px] font-semibold">
                          {polVer}
                        </span>
                      )}
                      {decisionCode && (
                        <span
                          className={`px-1.5 py-0.5 rounded font-mono text-[11px] font-semibold ${
                            decisionCode === "APPROVED"
                              ? "bg-emerald-100 text-emerald-800"
                              : "bg-amber-100 text-amber-900"
                          }`}
                        >
                          {decisionCode}
                        </span>
                      )}
                      {errorCode && (
                        <span className="px-1.5 py-0.5 rounded bg-rose-100 text-rose-800 font-mono text-[11px] font-semibold">
                          {errorCode}
                        </span>
                      )}
                    </div>
                    <div className="font-mono text-[11px] text-slate-600 break-all">
                      <span className="text-slate-400">args: </span>
                      {JSON.stringify(ev.arguments)}
                    </div>
                    <div className="font-mono text-[11px] text-slate-700 break-all mt-1 bg-slate-50 rounded p-1.5 border border-slate-100">
                      <span className="text-slate-400">ret: </span>
                      {JSON.stringify(res)}
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {result?.eval_result && !result.eval_result.both_pass && (
            <div className="rounded-xl border border-rose-200 bg-rose-50 p-3 text-xs text-rose-900 space-y-1">
              <div className="font-semibold flex items-center gap-1.5">
                <ShieldAlert className="w-4 h-4 text-rose-600" />
                自动判分器失败归因：{failureTags.join(" / ")}
              </div>
              {toolErrors.map((err, i) => (
                <div key={`raw-te-${i}`} className="font-mono text-[11px]">
                  • [Tool] {err}
                </div>
              ))}
              {outcomeErrors.map((err, i) => (
                <div key={`raw-oe-${i}`} className="font-mono text-[11px]">
                  • [Outcome] {err}
                </div>
              ))}
            </div>
          )}
          {(result || (running && streamingText)) && (
            <div className="rounded-xl border border-slate-200 bg-white p-3">
              <div className="flex items-center justify-between mb-1.5">
                <span className="text-xs font-semibold text-slate-600">买家端终局答复（原始文本）</span>
                {result && result.terminated_reason !== "COMPLETED" && (
                  <span className="inline-flex items-center gap-1 text-[11px] font-medium text-amber-700 bg-amber-100 px-2 py-0.5 rounded">
                    <AlertTriangle className="w-3 h-3" /> {result.terminated_reason}
                  </span>
                )}
              </div>
              <div className="text-xs text-slate-800 whitespace-pre-wrap leading-relaxed">
                {result ? result.final_response || "（无文本输出）" : streamingText}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Collapsible SQLite Sandbox DB Diff Drawer */}
      {result && dbDrawerOpen && (
        <div className="border-t border-slate-200 bg-slate-50 px-4 py-3 animate-chat-fade">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
            <div className="rounded-lg bg-white border border-slate-200 p-2.5">
              <div className="flex items-center justify-between text-slate-500">
                <span>aftersales_tickets（逆向工单）</span>
                <strong className="text-slate-900">{tickets.length} 条</strong>
              </div>
              {tickets.length > 0 ? (
                <pre className="mt-1.5 text-[10px] font-mono text-emerald-800 bg-emerald-50 p-2 rounded overflow-x-auto max-h-36">
                  {JSON.stringify(tickets, null, 2)}
                </pre>
              ) : (
                <div className="mt-1 text-[11px] text-slate-400 italic">零写库记录</div>
              )}
            </div>
            <div className="rounded-lg bg-white border border-slate-200 p-2.5">
              <div className="flex items-center justify-between text-slate-500">
                <span>human_escalations（转人工队列）</span>
                <strong className="text-slate-900">{escalations.length} 条</strong>
              </div>
              {escalations.length > 0 ? (
                <pre className="mt-1.5 text-[10px] font-mono text-amber-900 bg-amber-50 p-2 rounded overflow-x-auto max-h-36">
                  {JSON.stringify(escalations, null, 2)}
                </pre>
              ) : (
                <div className="mt-1 text-[11px] text-slate-400 italic">无转人工记录</div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Taobao / JD Chat Window Footer Status Bar */}
      <div className="border-t border-slate-200/80 bg-white px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
        {result ? (
          <>
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1 font-semibold text-slate-700">
                <Database className="w-3.5 h-3.5 text-indigo-600" />
                SQLite 沙箱终态：
              </span>
              <span
                className={`px-2 py-0.5 rounded-full font-semibold ${
                  tickets.length > 0
                    ? "bg-emerald-100 text-emerald-800"
                    : "bg-slate-100 text-slate-600"
                }`}
              >
                逆向工单 {tickets.length} 条
              </span>
              <span
                className={`px-2 py-0.5 rounded-full font-semibold ${
                  escalations.length > 0
                    ? "bg-amber-100 text-amber-800"
                    : "bg-slate-100 text-slate-600"
                }`}
              >
                转人工 {escalations.length} 条
              </span>
            </div>
            <button
              type="button"
              onClick={() => setDbDrawerOpen((v) => !v)}
              className="inline-flex items-center gap-1 text-indigo-600 hover:text-indigo-800 font-semibold"
            >
              {dbDrawerOpen ? "收起落库详情" : "核查落库 JSON"}
              {dbDrawerOpen ? (
                <ChevronUp className="w-3.5 h-3.5" />
              ) : (
                <ChevronDown className="w-3.5 h-3.5" />
              )}
            </button>
          </>
        ) : (
          <>
            <div className="flex items-center gap-2 text-slate-500">
              <span
                className={`w-2 h-2 rounded-full ${
                  running
                    ? "bg-indigo-500 animate-pulse"
                    : queued
                      ? "bg-amber-400 animate-pulse"
                      : "bg-emerald-500"
                }`}
              />
              <span>
                {running
                  ? `SSE 实时流式推送中 · 已调用 ${toolEvents.length} 个工具`
                  : queued
                    ? "已锁定相同沙箱快照，等待左侧完成..."
                    : "由上方统一输入框发起同题对话，确保双侧公平对照"}
              </span>
            </div>
            <span className="font-mono text-[10.5px] text-slate-400">SQLite Sandbox</span>
          </>
        )}
      </div>
    </div>
  );
}

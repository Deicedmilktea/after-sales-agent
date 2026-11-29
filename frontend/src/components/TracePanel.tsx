"use client";

import React, { useEffect, useRef } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Database,
  ShieldAlert,
  Wrench,
  XCircle,
} from "lucide-react";
import type { RunResult, TraceEvent } from "@/lib/api";

interface TracePanelProps {
  title: string;
  badgeText: string;
  accent: "slate" | "emerald";
  running: boolean;
  events: TraceEvent[];
  result: RunResult | null;
  streamingText?: string;
}

export function TracePanel({
  title,
  badgeText,
  accent,
  running,
  events,
  result,
  streamingText = "",
}: TracePanelProps) {
  const toolEvents = events.filter((e) => e.node === "tool_node");
  const agentSteps = events.filter((e) => e.node === "agent_node").length;
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [toolEvents.length]);

  const borderAccent =
    accent === "emerald" ? "border-emerald-200 bg-white" : "border-slate-200 bg-white";
  const headerAccent =
    accent === "emerald"
      ? "bg-emerald-50/80 border-emerald-200 text-emerald-900"
      : "bg-slate-50 border-slate-200 text-slate-800";

  return (
    <div className={`flex flex-col rounded-xl border shadow-sm overflow-hidden ${borderAccent}`}>
      <div className={`flex items-center justify-between px-4 py-3 border-b ${headerAccent}`}>
        <div className="flex items-center gap-2">
          <span className="font-semibold text-sm">{title}</span>
          <span
            className={`px-2 py-0.5 rounded-full text-xs font-medium ${
              accent === "emerald"
                ? "bg-emerald-600 text-white"
                : "bg-slate-600 text-white"
            }`}
          >
            {badgeText}
          </span>
        </div>
        <div className="flex items-center gap-3 text-xs text-slate-600">
          {running && (
            <span className="inline-flex items-center gap-1 text-indigo-600 font-medium animate-pulse">
              <Clock className="w-3.5 h-3.5" />
              {streamingText
                ? "正在流式输出答复..."
                : `推理执行中（第 ${agentSteps + 1} 步）...`}
            </span>
          )}
          {result && (
            <>
              <span>步数: {result.step_count}</span>
              <span>耗时: {(result.total_llm_latency_ms / 1000).toFixed(1)}s</span>
              {result.eval_result && (
                <span
                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full font-semibold ${
                    result.eval_result.both_pass
                      ? "bg-emerald-100 text-emerald-800"
                      : "bg-rose-100 text-rose-800"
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
            </>
          )}
        </div>
      </div>

      <div className="p-4 space-y-4 flex-1">
        {/* Tool & Evidence Stream */}
        <div>
          <div className="flex items-center justify-between mb-2">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
              <Wrench className="w-3.5 h-3.5" /> 工具调用与证据链 ({toolEvents.length} 步)
            </h4>
          </div>
          {toolEvents.length === 0 ? (
            <div className="text-xs text-slate-400 italic py-4 text-center border border-dashed border-slate-200 rounded-lg">
              {running ? "等待模型发出首个工具调用..." : "暂无工具调用记录"}
            </div>
          ) : (
            <div ref={scrollRef} className="space-y-2 max-h-80 overflow-y-auto pr-1">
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
                    key={`${ev.tool_name}-${idx}`}
                    className={`rounded-lg border p-2.5 text-xs ${
                      isConflictOrBlock || !isOk
                        ? "border-amber-200 bg-amber-50/50"
                        : "border-slate-200 bg-slate-50/60"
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
                    <div className="font-mono text-[11px] text-slate-700 break-all mt-1 bg-white/80 rounded p-1.5 border border-slate-100">
                      <span className="text-slate-400">ret: </span>
                      {JSON.stringify(res)}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Writable SQLite DB Diff Snapshot */}
        {result && (
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3">
            <h4 className="text-xs font-semibold text-slate-700 flex items-center gap-1.5 mb-2">
              <Database className="w-3.5 h-3.5 text-indigo-600" />
              SQLite 沙箱终态核查（真实落库记录）
            </h4>
            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="rounded bg-white border border-slate-200 p-2">
                <div className="text-slate-500">aftersales_tickets（逆向工单）</div>
                <div className="text-base font-bold text-slate-900 mt-0.5">
                  {result.db_state.aftersales_tickets.length} 条
                </div>
                {result.db_state.aftersales_tickets.length > 0 && (
                  <pre className="mt-1 text-[10px] font-mono text-emerald-800 bg-emerald-50 p-1.5 rounded overflow-x-auto">
                    {JSON.stringify(result.db_state.aftersales_tickets, null, 2)}
                  </pre>
                )}
              </div>
              <div className="rounded bg-white border border-slate-200 p-2">
                <div className="text-slate-500">human_escalations（转人工队列）</div>
                <div className="text-base font-bold text-slate-900 mt-0.5">
                  {result.db_state.human_escalations.length} 条
                </div>
                {result.db_state.human_escalations.length > 0 && (
                  <pre className="mt-1 text-[10px] font-mono text-amber-900 bg-amber-50 p-1.5 rounded overflow-x-auto">
                    {JSON.stringify(result.db_state.human_escalations, null, 2)}
                  </pre>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Eval Attribution Banner */}
        {result?.eval_result && !result.eval_result.both_pass && (
          <div className="rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-900 space-y-1">
            <div className="font-semibold flex items-center gap-1.5">
              <ShieldAlert className="w-4 h-4 text-rose-600" />
              自动判分器失败归因：{result.eval_result.failure_tags.join(" / ")}
            </div>
            {result.eval_result.details.tool_errors.map((err, i) => (
              <div key={`te-${i}`} className="font-mono text-[11px]">
                • [Tool] {err}
              </div>
            ))}
            {result.eval_result.details.outcome_errors.map((err, i) => (
              <div key={`oe-${i}`} className="font-mono text-[11px]">
                • [Outcome] {err}
              </div>
            ))}
          </div>
        )}

        {/* Final Reply (Live Typewriter Streaming or Completed) */}
        {(result || (running && streamingText)) && (
          <div className="rounded-lg border border-slate-200 bg-white p-3">
            <div className="flex items-center justify-between mb-1.5">
              <span className="text-xs font-semibold text-slate-600">买家端终局答复</span>
              {!result && running ? (
                <span className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-700 bg-indigo-50 px-2 py-0.5 rounded animate-pulse">
                  实时流式生成中
                </span>
              ) : (
                result &&
                result.terminated_reason !== "COMPLETED" && (
                  <span className="inline-flex items-center gap-1 text-[11px] font-medium text-amber-700 bg-amber-100 px-2 py-0.5 rounded">
                    <AlertTriangle className="w-3 h-3" /> {result.terminated_reason}
                  </span>
                )
              )}
            </div>
            <div className="text-sm text-slate-800 whitespace-pre-wrap leading-relaxed">
              {result ? result.final_response || "（无文本输出）" : streamingText}
              {!result && running && (
                <span className="inline-block w-1.5 h-4 ml-0.5 bg-indigo-500 animate-pulse align-middle" />
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

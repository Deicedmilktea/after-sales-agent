"use client";

import React, { useEffect, useState } from "react";
import { CheckCircle2, Loader2, Play, ShieldCheck, XCircle } from "lucide-react";
import { consumeSSE, type PresetItem, type RunResult, type TraceEvent } from "@/lib/api";
import { TracePanel } from "./TracePanel";

interface HitlViewProps {
  presets: PresetItem[];
  availableVariants: string[];
}

export function HitlView({ presets, availableVariants }: HitlViewProps) {
  const hitlPreset = presets.find((p) => p.interactive_hitl) ?? presets[0];
  const [query, setQuery] = useState<string>(hitlPreset?.user_query ?? "");
  const [submittedQuery, setSubmittedQuery] = useState<string>("");
  const [runKey, setRunKey] = useState<number>(0);
  const [variant, setVariant] = useState<string>(
    availableVariants.includes("aligned")
      ? "aligned"
      : availableVariants.includes("sft")
        ? "sft"
        : "base"
  );
  const [interactiveHitl, setInteractiveHitl] = useState<boolean>(true);
  const [running, setRunning] = useState<boolean>(false);
  const [events, setEvents] = useState<TraceEvent[]>([]);
  const [streamingText, setStreamingText] = useState<string>("");
  const [result, setResult] = useState<RunResult | null>(null);

  // Suspended LangGraph interrupt() state
  const [hitlSessionId, setHitlSessionId] = useState<string | null>(null);
  const [hitlPayload, setHitlPayload] = useState<Record<string, unknown> | null>(null);
  const [resuming, setResuming] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!query && hitlPreset) {
      setQuery(hitlPreset.user_query);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [presets]);

  useEffect(() => {
    if (availableVariants.includes("aligned") && variant === "base") {
      setVariant("aligned");
    } else if (availableVariants.includes("sft") && variant === "base") {
      setVariant("sft");
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [availableVariants]);

  const handleRun = async () => {
    const trimmed = query.trim();
    if (!trimmed) return;
    setRunning(true);
    setErrorMsg(null);
    setSubmittedQuery(trimmed);
    setRunKey((k) => k + 1);
    setEvents([]);
    setStreamingText("");
    setResult(null);
    setHitlSessionId(null);
    setHitlPayload(null);

    try {
      await consumeSSE(
        "/api/chat/stream",
        {
          user_query: trimmed,
          variant,
          sandbox_source: "demo",
          interactive_hitl: interactiveHitl,
        },
        (eventName, data) => {
          if (eventName === "token") {
            setStreamingText((prev) => prev + String(data.delta || ""));
          } else if (eventName === "trace") {
            const ev = data.event as TraceEvent;
            setEvents((prev) => [...prev, ev]);
            if (
              ev.node === "tool_node" ||
              (ev.node === "agent_node" && Array.isArray(ev.tool_calls) && ev.tool_calls.length > 0)
            ) {
              setStreamingText("");
            }
          } else if (eventName === "hitl_interrupt") {
            setHitlSessionId(String(data.session_id));
            setHitlPayload((data.hitl_payload as Record<string, unknown>) || {});
            setStreamingText("");
            setRunning(false);
          } else if (eventName === "done") {
            setResult(data as unknown as RunResult);
            setStreamingText("");
            setRunning(false);
          } else if (eventName === "error") {
            setErrorMsg(String(data.message || "流式推理发生错误"));
            setRunning(false);
          }
        }
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setRunning(false);
    }
  };

  const handleResume = async (decision: "approve" | "reject") => {
    if (!hitlSessionId) return;
    setResuming(true);
    setErrorMsg(null);
    try {
      const res = await fetch("/api/hitl/resume", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: hitlSessionId, decision }),
      });
      if (!res.ok) {
        throw new Error(await res.text());
      }
      const resumed = (await res.json()) as RunResult;
      setEvents(resumed.trace_events || []);
      setResult(resumed);
      setHitlSessionId(null);
      setHitlPayload(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setResuming(false);
    }
  };

  const refundSummary = (hitlPayload?.refund_summary || {}) as Record<string, unknown>;

  const hitlCardNode =
    hitlSessionId && hitlPayload ? (
      <div className="rounded-2xl border-2 border-amber-400 bg-gradient-to-br from-amber-50 to-orange-50/50 p-4 shadow-md space-y-3.5 max-w-[96%]">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <div className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-amber-200/90 text-amber-950 text-[11px] font-bold mb-1.5">
              LangGraph interrupt() 事务已挂起 · 等待运营审批
            </div>
            <h3 className="text-sm font-bold text-slate-900">
              高危大额退款建单确认卡（订单 {String(hitlPayload.order_id || "")}）
            </h3>
            <p className="text-xs text-amber-900 mt-1 leading-relaxed">
              {String(hitlPayload.reason || "")}
            </p>
          </div>
          <span className="font-mono text-[11px] text-slate-500">
            session: {hitlSessionId}
          </span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
          <div className="rounded-xl bg-white border border-amber-200 p-2.5">
            <div className="text-slate-500 text-[11px]">子商品实付小计</div>
            <div className="text-base font-bold text-slate-900 mt-0.5 font-mono">
              ¥{Number(refundSummary.items_refund_total || 0).toFixed(2)}
            </div>
          </div>
          <div className="rounded-xl bg-white border border-amber-200 p-2.5">
            <div className="text-slate-500 text-[11px]">跨店满减扣回</div>
            <div className="text-base font-bold text-slate-900 mt-0.5 font-mono">
              ¥{Number(refundSummary.promo_clawback || 0).toFixed(2)}
            </div>
          </div>
          <div className="rounded-xl bg-white border border-amber-200 p-2.5">
            <div className="text-slate-500 text-[11px]">运费扣减</div>
            <div className="text-base font-bold text-slate-900 mt-0.5 font-mono">
              ¥{Number(refundSummary.freight_deduction || 0).toFixed(2)}
            </div>
          </div>
          <div className="rounded-xl bg-white border-2 border-amber-400 p-2.5">
            <div className="text-amber-800 text-[11px] font-semibold">最终实退金额</div>
            <div className="text-base font-bold text-orange-600 mt-0.5 font-mono">
              ¥{Number(refundSummary.final_refund_amount || 0).toFixed(2)}
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 pt-0.5">
          <button
            onClick={() => handleResume("approve")}
            disabled={resuming}
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 text-xs sm:text-sm font-semibold text-white hover:bg-emerald-700 disabled:opacity-50 shadow-sm transition"
          >
            {resuming ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <CheckCircle2 className="w-4 h-4" />
            )}
            批准建单（Resume & Write SQLite）
          </button>
          <button
            onClick={() => handleResume("reject")}
            disabled={resuming}
            className="inline-flex items-center gap-1.5 rounded-lg bg-rose-600 px-4 py-2 text-xs sm:text-sm font-semibold text-white hover:bg-rose-700 disabled:opacity-50 shadow-sm transition"
          >
            <XCircle className="w-4 h-4" />
            拒绝自动落单（零写库）
          </button>
        </div>
      </div>
    ) : null;

  return (
    <div className="space-y-5">
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-sm font-semibold text-slate-800 flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-amber-600" />
            高危大额退款 HITL 人工确认卡演示（LangGraph 原生 interrupt() 断点挂起与恢复）
          </div>
          <div className="flex items-center gap-3 text-xs">
            <label
              htmlFor="hitl-enable-toggle"
              className="inline-flex items-center gap-1.5 cursor-pointer"
            >
              <input
                id="hitl-enable-toggle"
                name="interactive_hitl"
                type="checkbox"
                checked={interactiveHitl}
                onChange={(e) => setInteractiveHitl(e.target.checked)}
                className="rounded border-slate-300"
              />
              开启 HITL 确认卡拦截（≥ ¥500）
            </label>
            <select
              id="hitl-variant"
              name="hitl_variant"
              value={variant}
              onChange={(e) => setVariant(e.target.value)}
              className="rounded-lg border border-slate-300 px-2.5 py-1 bg-white"
            >
              {availableVariants.map((v) => (
                <option key={v} value={v}>
                  {v.toUpperCase()}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="flex flex-col sm:flex-row gap-3">
          <textarea
            id="hitl-user-query"
            name="hitl_user_query"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !running && !resuming && query.trim()) {
                e.preventDefault();
                handleRun();
              }
            }}
            rows={2}
            className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none"
          />
          <button
            onClick={handleRun}
            disabled={running || resuming || !query.trim()}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-amber-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-amber-700 disabled:opacity-50 shrink-0 shadow-sm transition"
          >
            {running ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            {running ? "受理对话中..." : "发起售后事务"}
          </button>
        </div>

        {errorMsg && (
          <div className="rounded-lg bg-rose-50 border border-rose-200 px-3 py-2 text-xs text-rose-800">
            {errorMsg}
          </div>
        )}
      </div>

      <TracePanel
        title="官方大额售后接待窗口（HITL 断点审批）"
        badgeText={variant.toUpperCase()}
        accent="emerald"
        running={running}
        runKey={runKey}
        userQuery={submittedQuery}
        previewQuery={query}
        events={events}
        result={result}
        streamingText={streamingText}
        hitlSlot={hitlCardNode}
      />
    </div>
  );
}

"use client";

import React, { useEffect, useState } from "react";
import { Loader2, Play, RotateCcw, Sparkles } from "lucide-react";
import { consumeSSE, type PresetItem, type RunResult, type TraceEvent } from "@/lib/api";
import { TracePanel } from "./TracePanel";

interface CompareViewProps {
  presets: PresetItem[];
  availableVariants: string[];
}

export function CompareView({ presets, availableVariants }: CompareViewProps) {
  const nonHitlPresets = presets.filter((p) => !p.interactive_hitl);
  const [selectedPreset, setSelectedPreset] = useState<PresetItem | null>(
    nonHitlPresets[0] ?? null
  );
  const [query, setQuery] = useState<string>(nonHitlPresets[0]?.user_query ?? "");
  const [submittedQuery, setSubmittedQuery] = useState<string>("");
  const [runKey, setRunKey] = useState<number>(0);
  const [sandboxSource, setSandboxSource] = useState<"demo" | "test">(
    nonHitlPresets[0]?.sandbox_source ?? "demo"
  );
  const [caseId, setCaseId] = useState<string | null>(nonHitlPresets[0]?.case_id ?? null);

  const hasSft = availableVariants.includes("sft");
  const hasAligned = availableVariants.includes("aligned");
  const [leftVariant, setLeftVariant] = useState<"base" | "sft">("base");
  const [rightVariant, setRightVariant] = useState<"sft" | "aligned">(
    hasAligned ? "aligned" : "sft"
  );

  useEffect(() => {
    if (hasAligned) {
      setRightVariant("aligned");
    }
  }, [hasAligned]);

  const [runningSide, setRunningSide] = useState<"left" | "right" | null>(null);
  const [leftEvents, setLeftEvents] = useState<TraceEvent[]>([]);
  const [rightEvents, setRightEvents] = useState<TraceEvent[]>([]);
  const [leftStreamingText, setLeftStreamingText] = useState<string>("");
  const [rightStreamingText, setRightStreamingText] = useState<string>("");
  const [leftResult, setLeftResult] = useState<RunResult | null>(null);
  const [rightResult, setRightResult] = useState<RunResult | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedPreset && !query && nonHitlPresets.length > 0) {
      const first = nonHitlPresets[0];
      setSelectedPreset(first);
      setQuery(first.user_query);
      setSandboxSource(first.sandbox_source);
      setCaseId(first.case_id);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [presets]);

  const selectPreset = (p: PresetItem) => {
    setSelectedPreset(p);
    setQuery(p.user_query);
    setSandboxSource(p.sandbox_source);
    setCaseId(p.case_id);
  };

  const handleResetChat = () => {
    if (runningSide !== null) return;
    setErrorMsg(null);
    setSubmittedQuery("");
    setLeftEvents([]);
    setRightEvents([]);
    setLeftStreamingText("");
    setRightStreamingText("");
    setLeftResult(null);
    setRightResult(null);
  };

  const handleRunPK = async () => {
    const trimmed = query.trim();
    if (!trimmed) return;
    setErrorMsg(null);
    setSubmittedQuery(trimmed);
    setRunKey((k) => k + 1);
    setLeftEvents([]);
    setRightEvents([]);
    setLeftStreamingText("");
    setRightStreamingText("");
    setLeftResult(null);
    setRightResult(null);

    if (!hasSft && rightVariant === "sft") {
      setErrorMsg("SFT 权重尚未训练导出（./adapters/qwen3-4b-sft），训练完成后即可一键双跑 PK。");
      return;
    }

    setRunningSide("left");
    try {
      await consumeSSE(
        "/api/compare/stream",
        {
          user_query: trimmed,
          left_variant: leftVariant,
          right_variant: rightVariant,
          sandbox_source: sandboxSource,
          case_id: caseId,
        },
        (eventName, data) => {
          if (eventName === "status") {
            setRunningSide(data.side === "right" ? "right" : "left");
          } else if (eventName === "token") {
            const delta = String(data.delta || "");
            if (data.side === "left") {
              setLeftStreamingText((prev) => prev + delta);
            } else {
              setRightStreamingText((prev) => prev + delta);
            }
          } else if (eventName === "trace") {
            const ev = data.event as TraceEvent;
            const clearsDraft =
              ev.node === "tool_node" ||
              (ev.node === "agent_node" && Array.isArray(ev.tool_calls) && ev.tool_calls.length > 0);
            if (data.side === "left") {
              setLeftEvents((prev) => [...prev, ev]);
              if (clearsDraft) setLeftStreamingText("");
            } else {
              setRightEvents((prev) => [...prev, ev]);
              if (clearsDraft) setRightStreamingText("");
            }
          } else if (eventName === "side_done") {
            const res = data.result as RunResult;
            if (data.side === "left") {
              setLeftResult(res);
              setLeftStreamingText("");
            } else {
              setRightResult(res);
              setRightStreamingText("");
            }
          } else if (eventName === "error") {
            setErrorMsg(String(data.message || "流式推理发生错误"));
          } else if (eventName === "all_done") {
            setRunningSide(null);
          }
        }
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setRunningSide(null);
    }
  };

  const hasHistory =
    leftEvents.length > 0 ||
    rightEvents.length > 0 ||
    leftResult !== null ||
    rightResult !== null;

  const runButtonLabel =
    runningSide === "left"
      ? leftVariant === "sft"
        ? "左侧 SFT 对话中..."
        : "左侧基座对话中..."
      : runningSide === "right"
        ? "右侧对齐对话中..."
        : "一键同题双跑 PK";

  return (
    <div className="space-y-5">
      {/* Preset Scenario Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
        {nonHitlPresets.map((p) => {
          const active = selectedPreset?.id === p.id;
          return (
            <button
              key={p.id}
              onClick={() => selectPreset(p)}
              className={`text-left rounded-xl border p-3.5 transition ${
                active
                  ? "border-indigo-500 bg-indigo-50/70 ring-1 ring-indigo-500 shadow-sm"
                  : "border-slate-200 bg-white hover:border-slate-300 hover:shadow-sm"
              }`}
            >
              <div className="flex items-center justify-between gap-2 mb-1">
                <span
                  className={`text-xs font-semibold px-2 py-0.5 rounded-full ${
                    active ? "bg-indigo-100 text-indigo-800" : "bg-slate-100 text-slate-700"
                  }`}
                >
                  {p.badge}
                </span>
                <span className="text-[11px] font-mono text-slate-400">
                  {p.case_id || p.sandbox_source}
                </span>
              </div>
              <div className="font-semibold text-sm text-slate-900">{p.title}</div>
              <p className="text-xs text-slate-500 mt-1 line-clamp-2">{p.highlight}</p>
            </button>
          );
        })}
      </div>

      {/* Query Input Bar */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-semibold text-slate-600 flex items-center gap-1.5">
            <Sparkles className="w-4 h-4 text-indigo-600" />
            同题双跑输入（严格锁定 System Prompt、11 工具、temp=0.0、沙箱快照，仅单卡热切换 PEFT Adapter）
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="text-slate-500">左侧：</span>
            <select
              id="pk-left-variant"
              name="left_variant"
              value={leftVariant}
              onChange={(e) => setLeftVariant(e.target.value as "base" | "sft")}
              className="rounded-lg border border-slate-300 px-2.5 py-1 text-xs bg-white"
            >
              <option value="base">Base 基座</option>
              {hasSft && <option value="sft">QLoRA SFT</option>}
            </select>
            <span className="text-slate-500">vs 右侧：</span>
            <select
              id="pk-right-variant"
              name="right_variant"
              value={rightVariant}
              onChange={(e) => setRightVariant(e.target.value as "sft" | "aligned")}
              className="rounded-lg border border-slate-300 px-2.5 py-1 text-xs bg-white"
            >
              <option value="sft">QLoRA SFT</option>
              {hasAligned && <option value="aligned">SFT + Step-DPO</option>}
            </select>
            {hasHistory && runningSide === null && (
              <button
                type="button"
                onClick={handleResetChat}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 px-2.5 py-1 text-xs text-slate-600 transition"
                title="清空当前对话记录"
              >
                <RotateCcw className="w-3 h-3" />
                重置窗口
              </button>
            )}
          </div>
        </div>

        <div className="flex flex-col sm:flex-row gap-3">
          <textarea
            id="pk-user-query"
            name="user_query"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelectedPreset(null);
            }}
            onKeyDown={(e) => {
              if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && runningSide === null && query.trim()) {
                e.preventDefault();
                handleRunPK();
              }
            }}
            rows={2}
            placeholder="输入买家售后口语请求（含订单号）或点击上方典型测试单...（Ctrl+Enter 快速发送）"
            className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-indigo-500 focus:outline-none"
          />
          <button
            onClick={handleRunPK}
            disabled={runningSide !== null || !query.trim()}
            className="inline-flex items-center justify-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-700 disabled:opacity-50 shrink-0 shadow-sm transition"
          >
            {runningSide ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <Play className="w-4 h-4" />
            )}
            {runButtonLabel}
          </button>
        </div>

        {errorMsg && (
          <div className="rounded-lg bg-rose-50 border border-rose-200 px-3 py-2 text-xs text-rose-800">
            {errorMsg}
          </div>
        )}
      </div>

      {/* Side-by-Side Taobao / JD Customer Service Chat Windows */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <TracePanel
          title={leftVariant === "sft" ? "左侧 · 一阶段微调客服" : "左侧 · 未微调基座客服"}
          badgeText={leftVariant === "sft" ? "Qwen3-4B (SFT)" : "Qwen3-4B (Base)"}
          accent="slate"
          running={runningSide === "left"}
          runKey={runKey}
          userQuery={submittedQuery}
          previewQuery={query}
          events={leftEvents}
          result={leftResult}
          streamingText={leftStreamingText}
        />
        <TracePanel
          title={rightVariant === "aligned" ? "右侧 · 二阶段对齐专员" : "右侧 · 垂类微调专员"}
          badgeText={rightVariant === "aligned" ? "Qwen3-4B (SFT+Step-DPO)" : "Qwen3-4B (SFT)"}
          accent="emerald"
          running={runningSide === "right"}
          queued={runningSide === "left" && !rightResult && rightEvents.length === 0}
          runKey={runKey}
          userQuery={submittedQuery}
          previewQuery={query}
          events={rightEvents}
          result={rightResult}
          streamingText={rightStreamingText}
        />
      </div>
    </div>
  );
}

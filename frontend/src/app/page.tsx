"use client";

import React, { useEffect, useState } from "react";
import { BarChart3, Cpu, ShieldCheck, Swords } from "lucide-react";
import type { HealthInfo, PresetItem } from "@/lib/api";
import { CompareView } from "@/components/CompareView";
import { HitlView } from "@/components/HitlView";
import { EvalDashboard } from "@/components/EvalDashboard";

type TabKey = "compare" | "hitl" | "eval";

export default function WorkbenchPage() {
  const [tab, setTab] = useState<TabKey>("compare");
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [presets, setPresets] = useState<PresetItem[]>([]);

  useEffect(() => {
    fetch("/api/health")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setHealth(d))
      .catch(() => null);

    fetch("/api/presets")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d?.presets && setPresets(d.presets))
      .catch(() => null);
  }, []);

  return (
    <div className="min-h-screen flex flex-col">
      {/* Top Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/90 backdrop-blur">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h1 className="text-base sm:text-lg font-bold text-slate-900">
              电商智能售后履约与工单 Agent 工作台
            </h1>
            <p className="text-xs text-slate-500">
              Qwen3-4B-Instruct-2507 (4-bit QLoRA) · LangGraph StateGraph · 11 可验证工具链 · tau-bench 自动评测
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-3 py-1 text-slate-700">
              <Cpu className="w-3.5 h-3.5 text-indigo-600" />
              可用权重：
              <strong className="font-mono">
                {health ? health.available_variants.join(" / ") : "连接后端中..."}
              </strong>
            </span>
            {health && (
              <span className="rounded-full bg-emerald-50 border border-emerald-200 px-2.5 py-1 text-emerald-800 font-mono">
                temp={health.budgets.temperature} · max_steps={health.budgets.max_steps}
                {health.peak_vram_mb > 0 ? ` · VRAM ${(health.peak_vram_mb / 1024).toFixed(2)} GiB` : ""}
              </span>
            )}
          </div>
        </div>

        {/* Navigation Tabs */}
        <div className="max-w-7xl mx-auto px-4 sm:px-6 flex items-center gap-1 border-t border-slate-100">
          {[
            { key: "compare" as const, label: "同题左右 PK 台 (Base vs SFT)", icon: Swords },
            { key: "hitl" as const, label: "HITL 高危确认卡 (interrupt)", icon: ShieldCheck },
            { key: "eval" as const, label: "400 题留出评测与 Bad Case 看板", icon: BarChart3 },
          ].map((t) => {
            const Icon = t.icon;
            const active = tab === t.key;
            return (
              <button
                key={t.key}
                onClick={() => setTab(t.key)}
                className={`inline-flex items-center gap-1.5 px-4 py-2.5 text-xs sm:text-sm font-semibold border-b-2 transition ${
                  active
                    ? "border-indigo-600 text-indigo-700"
                    : "border-transparent text-slate-500 hover:text-slate-800"
                }`}
              >
                <Icon className="w-4 h-4" />
                {t.label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-7xl w-full mx-auto px-4 sm:px-6 py-6 flex-1">
        {tab === "compare" && (
          <CompareView
            presets={presets}
            availableVariants={health?.available_variants ?? ["base"]}
          />
        )}
        {tab === "hitl" && (
          <HitlView
            presets={presets}
            availableVariants={health?.available_variants ?? ["base"]}
          />
        )}
        {tab === "eval" && <EvalDashboard />}
      </main>
    </div>
  );
}

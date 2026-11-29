"use client";

import React, { useEffect, useState } from "react";
import { BarChart3, CheckCircle2, Eye, RefreshCw, XCircle } from "lucide-react";

interface VariantSummary {
  variant: string;
  summary: {
    total: number;
    tool_pass_count: number;
    outcome_pass_count: number;
    both_pass_count: number;
    tool_acc: number;
    outcome_acc: number;
    both_pass_rate: number;
    avg_steps: number;
    avg_latency_ms: number;
    by_bucket: Record<
      string,
      { total: number; tool_acc: number; outcome_acc: number; both_pass_rate: number }
    >;
    failure_taxonomy: Record<string, number>;
  };
  unseen_pol_v3_summary?: {
    total: number;
    tool_acc: number;
    outcome_acc: number;
    both_pass_rate: number;
  } | null;
}

interface CaseRow {
  case_id: string;
  bucket: string;
  archetype: string;
  user_query: string;
  expected_policy_versions: string[];
  is_unseen_pol_v3: boolean;
  base?: { tool_pass: boolean; outcome_pass: boolean; both_pass: boolean; failure_tags: string[] } | null;
  sft?: { tool_pass: boolean; outcome_pass: boolean; both_pass: boolean; failure_tags: string[] } | null;
  aligned?: { tool_pass: boolean; outcome_pass: boolean; both_pass: boolean; failure_tags: string[] } | null;
}

type EvalFilterMode = "all" | "sft_improved" | "dpo_improved" | "sft_failed" | "aligned_failed" | "pol_v3";

export function EvalDashboard() {
  const [split, setSplit] = useState<"test" | "val">("test");
  const [variants, setVariants] = useState<Record<string, VariantSummary>>({});
  const [cases, setCases] = useState<CaseRow[]>([]);
  const [totalCases, setTotalCases] = useState<number>(0);
  const [filterMode, setFilterMode] = useState<EvalFilterMode>("all");
  const [bucketFilter, setBucketFilter] = useState<string>("");
  const [detail, setDetail] = useState<Record<string, unknown> | null>(null);
  const [loading, setLoading] = useState<boolean>(false);

  const loadSummary = async () => {
    const sRes = await fetch(`/api/eval/summary?split=${split}`);
    const sJson = await sRes.json();
    setVariants(sJson.variants || {});
  };

  const loadCases = async () => {
    setLoading(true);
    try {
      const cRes = await fetch(
        `/api/eval/cases?split=${split}&filter_mode=${filterMode}${
          bucketFilter ? `&bucket=${bucketFilter}` : ""
        }&limit=60`
      );
      const cJson = await cRes.json();
      setCases(cJson.items || []);
      setTotalCases(cJson.total || 0);
    } finally {
      setLoading(false);
    }
  };

  const loadData = async () => {
    setLoading(true);
    try {
      await Promise.all([loadSummary(), loadCases()]);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadSummary();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [split]);

  useEffect(() => {
    loadCases();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [split, filterMode, bucketFilter]);

  const openCaseDiff = async (cid: string) => {
    const res = await fetch(`/api/eval/cases/${cid}?split=${split}`);
    if (res.ok) {
      setDetail(await res.json());
    }
  };

  const baseSum = variants.base?.summary;
  const sftSum = variants.sft?.summary;
  const alignedSum = variants.aligned?.summary;
  const baseV3 = variants.base?.unseen_pol_v3_summary;
  const sftV3 = variants.sft?.unseen_pol_v3_summary;
  const alignedV3 = variants.aligned?.unseen_pol_v3_summary;
  const hasAligned = Boolean(alignedSum);

  return (
    <div className="space-y-5">
      {/* Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
        <div className="flex items-center gap-2">
          <BarChart3 className="w-5 h-5 text-indigo-600" />
          <h2 className="font-bold text-slate-900">
            tau-bench 留出评测大盘与 Bad Case 归因看板
          </h2>
        </div>
        <div className="flex items-center gap-2 text-xs">
          <select
            id="eval-split-select"
            name="eval_split"
            value={split}
            onChange={(e) => setSplit(e.target.value as "test" | "val")}
            className="rounded-lg border border-slate-300 px-2.5 py-1.5 bg-white"
          >
            <option value="test">独立留出测试集 test (400 题)</option>
            <option value="val">验证集 val (50 题)</option>
          </select>
          <button
            onClick={loadData}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-3 py-1.5 hover:bg-slate-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} /> 刷新
          </button>
        </div>
      </div>

      {/* Top Metric Cards */}
      {!baseSum && !sftSum && !alignedSum ? (
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-500">
          当前 {split} 评测报表尚未生成（`outputs/eval/{split}_base/report.json` / `{split}_sft/report.json`）。运行 `scripts/run_eval_split.py` 后刷新此页即可查看完整对比大盘。
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          {[
            {
              label: "工具使用正确率 (Tool Acc)",
              base: baseSum?.tool_acc,
              sft: sftSum?.tool_acc,
              aligned: alignedSum?.tool_acc,
            },
            {
              label: "终局结果正确率 (Outcome Acc)",
              base: baseSum?.outcome_acc,
              sft: sftSum?.outcome_acc,
              aligned: alignedSum?.outcome_acc,
            },
            {
              label: "双指标同时通过 (Both Pass)",
              base: baseSum?.both_pass_rate,
              sft: sftSum?.both_pass_rate,
              aligned: alignedSum?.both_pass_rate,
            },
            {
              label: `未见新政策 POL-v3.x (${alignedV3?.total ?? sftV3?.total ?? baseV3?.total ?? 0} 题)`,
              base: baseV3?.both_pass_rate,
              sft: sftV3?.both_pass_rate,
              aligned: alignedV3?.both_pass_rate,
            },
          ].map((m) => {
            const headline = m.aligned ?? m.sft;
            const deltaVsBase =
              m.base !== undefined && headline !== undefined ? (headline - m.base).toFixed(1) : null;
            const deltaDpoVsSft =
              m.sft !== undefined && m.aligned !== undefined ? (m.aligned - m.sft).toFixed(2) : null;
            return (
              <div
                key={m.label}
                className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
              >
                <div className="text-xs font-medium text-slate-500">{m.label}</div>
                <div className="mt-2 flex flex-wrap items-baseline gap-1.5">
                  <span className="text-2xl font-bold text-indigo-700">
                    {headline !== undefined ? `${headline}%` : "-"}
                  </span>
                  {deltaVsBase && (
                    <span className="text-xs font-semibold px-1.5 py-0.5 rounded bg-emerald-100 text-emerald-800">
                      {Number(deltaVsBase) >= 0 ? `+${deltaVsBase}%` : `${deltaVsBase}%`}
                    </span>
                  )}
                  {deltaDpoVsSft && (
                    <span className="text-[11px] font-semibold px-1.5 py-0.5 rounded bg-indigo-100 text-indigo-800">
                      DPO {Number(deltaDpoVsSft) >= 0 ? `+${deltaDpoVsSft}%` : `${deltaDpoVsSft}%`}
                    </span>
                  )}
                </div>
                <div className="text-xs text-slate-400 mt-1.5 font-mono">
                  Base {m.base !== undefined ? `${m.base}%` : "-"}
                  {m.sft !== undefined ? ` → SFT ${m.sft}%` : ""}
                  {m.aligned !== undefined ? ` → DPO ${m.aligned}%` : ""}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* 3-Bucket Comparison Bars */}
      {(baseSum || sftSum || alignedSum) && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
          <h3 className="text-sm font-bold text-slate-800">
            三桶细分对比（Both Pass Rate：{hasAligned ? "Base → SFT → SFT+DPO" : "Base → SFT"}）
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {[
              { key: "basic", name: "基础单品桶" },
              { key: "cross_tool", name: "跨工具多件拆单桶" },
              { key: "exception", name: "异常与风控边界桶" },
            ].map((b) => {
              const bv = baseSum?.by_bucket?.[b.key]?.both_pass_rate ?? 0;
              const sv = sftSum?.by_bucket?.[b.key]?.both_pass_rate ?? 0;
              const av = alignedSum?.by_bucket?.[b.key]?.both_pass_rate ?? 0;
              const n =
                alignedSum?.by_bucket?.[b.key]?.total ??
                sftSum?.by_bucket?.[b.key]?.total ??
                baseSum?.by_bucket?.[b.key]?.total ??
                0;
              return (
                <div key={b.key} className="rounded-lg border border-slate-100 bg-slate-50 p-3.5">
                  <div className="flex justify-between text-xs font-semibold text-slate-700 mb-2">
                    <span>{b.name}</span>
                    <span className="text-slate-400">{n} 题</span>
                  </div>
                  <div className="space-y-2 text-xs">
                    <div>
                      <div className="flex justify-between mb-0.5">
                        <span className="text-slate-500">Base</span>
                        <span className="font-mono">{bv}%</span>
                      </div>
                      <div className="h-2 rounded-full bg-slate-200 overflow-hidden">
                        <div className="h-full bg-slate-500" style={{ width: `${bv}%` }} />
                      </div>
                    </div>
                    <div>
                      <div className="flex justify-between mb-0.5">
                        <span className="text-emerald-700 font-medium">QLoRA SFT</span>
                        <span className="font-mono font-semibold text-emerald-700">{sv}%</span>
                      </div>
                      <div className="h-2 rounded-full bg-emerald-100 overflow-hidden">
                        <div className="h-full bg-emerald-600" style={{ width: `${sv}%` }} />
                      </div>
                    </div>
                    {hasAligned && (
                      <div>
                        <div className="flex justify-between mb-0.5">
                          <span className="text-indigo-700 font-semibold">SFT + Step-DPO</span>
                          <span className="font-mono font-bold text-indigo-700">{av}%</span>
                        </div>
                        <div className="h-2 rounded-full bg-indigo-100 overflow-hidden">
                          <div className="h-full bg-indigo-600" style={{ width: `${av}%` }} />
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Filterable Case Table */}
      <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-slate-200 bg-slate-50">
          <div className="text-xs font-semibold text-slate-700">
            逐题结果与 Bad Case 下钻（共匹配 {totalCases} 题，展示前 {cases.length} 题）
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <select
              id="eval-bucket-filter"
              name="bucket_filter"
              value={bucketFilter}
              onChange={(e) => setBucketFilter(e.target.value)}
              className="rounded border border-slate-300 px-2 py-1 bg-white"
            >
              <option value="">全部桶</option>
              <option value="basic">基础桶</option>
              <option value="cross_tool">跨工具桶</option>
              <option value="exception">异常边界桶</option>
            </select>
            <select
              id="eval-filter-mode"
              name="filter_mode"
              value={filterMode}
              onChange={(e) => setFilterMode(e.target.value as EvalFilterMode)}
              className="rounded border border-slate-300 px-2 py-1 bg-white"
            >
              <option value="all">全部题目</option>
              <option value="sft_improved">仅看 SFT 修复案例 (Base 错 → SFT 对)</option>
              {hasAligned && (
                <option value="dpo_improved">仅看 DPO 进阶修复 (SFT 错 → SFT+DPO 对)</option>
              )}
              <option value="sft_failed">仅看 SFT 残留 Bad Case</option>
              {hasAligned && <option value="aligned_failed">仅看 SFT+DPO 残留 Bad Case</option>}
              <option value="pol_v3">仅看未见新政策 POL-v3.x</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-500 border-b border-slate-200">
              <tr>
                <th className="px-3 py-2">题号</th>
                <th className="px-3 py-2">分桶 / 政策</th>
                <th className="px-3 py-2">买家口语请求</th>
                <th className="px-3 py-2 text-center">Base</th>
                <th className="px-3 py-2 text-center">SFT</th>
                {hasAligned && <th className="px-3 py-2 text-center text-indigo-700">DPO</th>}
                <th className="px-3 py-2 text-right">轨迹 Diff</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {cases.map((row) => (
                <tr key={row.case_id} className="hover:bg-slate-50">
                  <td className="px-3 py-2 font-mono font-semibold text-slate-800 whitespace-nowrap">
                    {row.case_id}
                  </td>
                  <td className="px-3 py-2 whitespace-nowrap">
                    <span className="px-1.5 py-0.5 rounded bg-slate-100 text-slate-700 mr-1">
                      {row.bucket}
                    </span>
                    {row.expected_policy_versions.map((pv) => (
                      <span
                        key={pv}
                        className={`px-1.5 py-0.5 rounded font-mono ${
                          pv.startsWith("POL-v3")
                            ? "bg-indigo-100 text-indigo-800 font-semibold"
                            : "bg-emerald-50 text-emerald-700"
                        }`}
                      >
                        {pv}
                      </span>
                    ))}
                  </td>
                  <td className="px-3 py-2 text-slate-700 max-w-md truncate">{row.user_query}</td>
                  <td className="px-3 py-2 text-center">
                    {row.base ? (
                      row.base.both_pass ? (
                        <CheckCircle2 className="w-4 h-4 text-emerald-600 inline" />
                      ) : (
                        <XCircle className="w-4 h-4 text-rose-500 inline" />
                      )
                    ) : (
                      <span className="text-slate-300">-</span>
                    )}
                  </td>
                  <td className="px-3 py-2 text-center">
                    {row.sft ? (
                      row.sft.both_pass ? (
                        <CheckCircle2 className="w-4 h-4 text-emerald-600 inline" />
                      ) : (
                        <XCircle className="w-4 h-4 text-rose-500 inline" />
                      )
                    ) : (
                      <span className="text-slate-300">-</span>
                    )}
                  </td>
                  {hasAligned && (
                    <td className="px-3 py-2 text-center">
                      {row.aligned ? (
                        row.aligned.both_pass ? (
                          <CheckCircle2 className="w-4 h-4 text-indigo-600 inline" />
                        ) : (
                          <XCircle className="w-4 h-4 text-rose-500 inline" />
                        )
                      ) : (
                        <span className="text-slate-300">-</span>
                      )}
                    </td>
                  )}
                  <td className="px-3 py-2 text-right">
                    <button
                      onClick={() => openCaseDiff(row.case_id)}
                      className="inline-flex items-center gap-1 text-indigo-600 hover:text-indigo-800 font-medium"
                    >
                      <Eye className="w-3.5 h-3.5" /> 查看
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Trace Diff Modal */}
      {detail && (
        <div className="fixed inset-0 z-50 bg-slate-900/50 flex items-center justify-center p-4">
          <div className="bg-white rounded-2xl max-w-6xl w-full max-h-[85vh] overflow-hidden flex flex-col shadow-2xl">
            <div className="flex items-center justify-between px-5 py-3.5 border-b border-slate-200 bg-slate-50">
              <div className="font-bold text-sm text-slate-900">
                逐题轨迹 Diff — {String((detail.spec as Record<string, unknown>)?.case_id || "")}
              </div>
              <button
                onClick={() => setDetail(null)}
                className="text-xs px-3 py-1 rounded-lg bg-slate-200 hover:bg-slate-300"
              >
                关闭
              </button>
            </div>
            <div className="p-5 overflow-y-auto space-y-4 text-xs">
              <div className="rounded-lg bg-slate-50 border border-slate-200 p-3">
                <div className="font-semibold text-slate-600 mb-1">标准预期规范 (Oracle Spec)</div>
                <pre className="font-mono text-[11px] overflow-x-auto">
                  {JSON.stringify(detail.spec, null, 2)}
                </pre>
              </div>
              <div className={`grid grid-cols-1 ${hasAligned ? "md:grid-cols-3" : "md:grid-cols-2"} gap-4`}>
                {(hasAligned ? (["base", "sft", "aligned"] as const) : (["base", "sft"] as const)).map(
                  (varKey) => {
                    const tr = (detail.traces as Record<string, Record<string, unknown>>)?.[varKey];
                    const titleLabel =
                      varKey === "aligned" ? "SFT + Step-DPO" : varKey === "sft" ? "QLoRA SFT" : "Base";
                    return (
                      <div key={varKey} className="rounded-lg border border-slate-200 p-3">
                        <div className="font-bold text-slate-800 mb-2">{titleLabel} 实际运行轨迹</div>
                        {tr ? (
                          <pre className="font-mono text-[11px] overflow-x-auto max-h-96">
                            {JSON.stringify(
                              {
                                terminated_reason: tr.terminated_reason,
                                step_count: tr.step_count,
                                db_state: tr.db_state,
                                final_response: tr.final_response,
                                called_tools: (tr.trace_events as Array<Record<string, unknown>>)
                                  ?.filter((e) => e.node === "tool_node")
                                  .map((e) => ({
                                    tool: e.tool_name,
                                    args: e.arguments,
                                    ok: (e.result as Record<string, unknown>)?.ok,
                                  })),
                              },
                              null,
                              2
                            )}
                          </pre>
                        ) : (
                          <div className="text-slate-400 italic">暂无 {titleLabel} 轨迹记录</div>
                        )}
                      </div>
                    );
                  }
                )}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

"""Run Exp-02: 20-case Gate evaluation with local Qwen3-4B-Instruct-2507 (Base or SFT).

Checks ADR-03 gate metrics:
  - Peak VRAM (< 9.5 GiB)
  - Avg latency per case & total elapsed time
  - Tool Accuracy, Outcome Accuracy, Both Pass Rate, and failure taxonomy
  - Saves full JSONL traces and summary report to ./outputs/gate20_<variant>/
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

from aftersales_agent.agent import (
    AfterSalesAgentRunner,
    LocalQwenChatAdapter,
    load_eval_config,
)
from aftersales_agent.eval import evaluate_run, summarize_results
from aftersales_agent.eval.gate20 import build_gate20_sandbox_and_cases
from aftersales_agent.tools import AfterSalesToolset


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 20-case M1 Gate evaluation.")
    parser.add_argument("--variant", default="base", choices=["base", "sft", "aligned"])
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--limit", type=int, default=20, help="Optional subset limit for quick smoke")
    parser.add_argument("--out-dir", default="outputs/gate20")
    args = parser.parse_args()

    cfg = load_eval_config(args.config)
    sb, cases = build_gate20_sandbox_and_cases()
    cases = cases[: args.limit]

    out_dir = Path(args.out_dir) / args.variant
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "traces.jsonl"
    if trace_path.exists():
        trace_path.unlink()

    adapter = LocalQwenChatAdapter(cfg)
    adapter.set_variant(args.variant)
    toolset = AfterSalesToolset(sb, enforce_session_prereqs=True)
    runner = AfterSalesAgentRunner(adapter, toolset, cfg)

    results = []
    t_start = time.perf_counter()
    for idx, spec in enumerate(cases, start=1):
        sb.reset()
        t0 = time.perf_counter()
        run_rec = runner.run(
            user_query=spec.user_query,
            model_variant=args.variant,
            interactive_hitl=False,
            session_id=f"{args.variant}_{spec.case_id}",
            case_id=spec.case_id,
            trace_log_path=trace_path,
        )
        ev = evaluate_run(spec, run_rec)
        results.append(ev)
        wall_s = time.perf_counter() - t0
        status = "PASS" if ev.both_pass else f"FAIL({','.join(ev.failure_tags)})"
        print(
            f"[{idx:02d}/{len(cases):02d}] {spec.case_id} ({spec.bucket:10s}) | "
            f"steps={ev.step_count:2d} | {wall_s:5.1f}s | "
            f"tool={int(ev.tool_pass)} out={int(ev.outcome_pass)} | {status}",
            flush=True,
        )

    total_wall_s = round(time.perf_counter() - t_start, 2)
    peak_vram_mb = LocalQwenChatAdapter.get_peak_vram_mb()
    summary = summarize_results(args.variant, results)

    report = {
        "variant": args.variant,
        "total_wall_sec": total_wall_s,
        "avg_wall_sec": round(total_wall_s / max(1, len(cases)), 2),
        "peak_vram_mb": peak_vram_mb,
        "summary": dataclasses.asdict(summary),
        "per_case": [dataclasses.asdict(r) for r in results],
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== GATE-20 SUMMARY ===")
    print(f"Variant:      {args.variant}")
    print(f"Tool Acc:     {summary.tool_pass_count}/{summary.total} ({summary.tool_acc}%)")
    print(f"Outcome Acc:  {summary.outcome_pass_count}/{summary.total} ({summary.outcome_acc}%)")
    print(f"Both Pass:    {summary.both_pass_count}/{summary.total} ({summary.both_pass_rate}%)")
    print(f"By Bucket:    {json.dumps(summary.by_bucket, ensure_ascii=False)}")
    print(f"Failures:     {json.dumps(summary.failure_taxonomy, ensure_ascii=False)}")
    print(f"Avg Steps:    {summary.avg_steps} | Avg Wall: {report['avg_wall_sec']}s | Total: {total_wall_s}s")
    print(f"Peak VRAM:    {peak_vram_mb} MiB ({peak_vram_mb / 1024:.2f} GiB)")
    print(f"Saved report: {report_path}")
    sb.close()


if __name__ == "__main__":
    main()

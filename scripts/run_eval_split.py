"""Resumable offline evaluation runner for val (50) and test (400) splits under ADR-07 fairness.

Only switches --variant (base / sft / aligned) while locking eval_config.yaml, tools,
and SQLite baseline snapshot. Supports automatic resume from partial traces.jsonl.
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
from aftersales_agent.eval import CaseSpec, evaluate_run, summarize_results
from aftersales_agent.sandbox import SandboxManager
from aftersales_agent.tools import AfterSalesToolset


def _load_cases(cases_path: Path) -> list[CaseSpec]:
    specs: list[CaseSpec] = []
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        raw["prerequisite_pairs"] = [tuple(p) for p in raw.get("prerequisite_pairs", [])]
        raw["expected_inventory_checks"] = [tuple(p) for p in raw.get("expected_inventory_checks", [])]
        specs.append(CaseSpec(**raw))
    return specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resumable split evaluation (val/test).")
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--variant", required=True, choices=["base", "sft", "aligned"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--out-dir", default="outputs/eval")
    parser.add_argument("--limit", type=int, default=0, help="0 = all cases in split")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite any existing traces")
    args = parser.parse_args()

    cfg = load_eval_config(args.config)
    data_dir = Path(args.data_dir)
    cases = _load_cases(data_dir / f"{args.split}_cases.jsonl")
    if args.limit > 0:
        cases = cases[: args.limit]

    out_dir = Path(args.out_dir) / f"{args.split}_{args.variant}"
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "traces.jsonl"

    completed_records: dict[str, dict] = {}
    if trace_path.exists() and not args.no_resume:
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("case_id"):
                completed_records[str(rec["case_id"])] = rec
        print(f"[eval] Resuming {args.split}/{args.variant}: found {len(completed_records)} completed traces.")
    elif trace_path.exists():
        trace_path.unlink()

    sb = SandboxManager.from_baseline_file(data_dir / f"sandbox_{args.split}.sqlite")
    adapter = LocalQwenChatAdapter(cfg)
    adapter.set_variant(args.variant)
    toolset = AfterSalesToolset(sb, enforce_session_prereqs=True)
    runner = AfterSalesAgentRunner(adapter, toolset, cfg)

    results = []
    t_start = time.perf_counter()
    newly_run = 0

    for idx, spec in enumerate(cases, start=1):
        if spec.case_id in completed_records:
            run_rec = completed_records[spec.case_id]
            ev = evaluate_run(spec, run_rec)
            results.append(ev)
            continue

        sb.reset()
        t0 = time.perf_counter()
        run_rec = runner.run(
            user_query=spec.user_query,
            model_variant=args.variant,
            interactive_hitl=False,
            session_id=f"{args.split}_{args.variant}_{spec.case_id}",
            case_id=spec.case_id,
            trace_log_path=trace_path,
        )
        ev = evaluate_run(spec, run_rec)
        results.append(ev)
        newly_run += 1
        wall_s = time.perf_counter() - t0

        if idx % 10 == 0 or idx == len(cases) or idx <= 5:
            so_far_tool = sum(1 for r in results if r.tool_pass) / len(results) * 100
            so_far_out = sum(1 for r in results if r.outcome_pass) / len(results) * 100
            status = "PASS" if ev.both_pass else f"FAIL({','.join(ev.failure_tags)})"
            print(
                f"[{idx:03d}/{len(cases):03d}] {spec.case_id} ({spec.bucket:10s}) | "
                f"steps={ev.step_count:2d} | {wall_s:4.1f}s | {status} | "
                f"running tool={so_far_tool:.1f}% out={so_far_out:.1f}%",
                flush=True,
            )

    total_wall_s = round(time.perf_counter() - t_start, 2)
    peak_vram_mb = LocalQwenChatAdapter.get_peak_vram_mb()
    summary = summarize_results(args.variant, results)

    # Also compute unseen POL-v3.x generalization metrics when running test split!
    v3_results = [
        r
        for spec, r in zip(cases, results, strict=True)
        if any(v.startswith("POL-v3") for v in spec.expected_policy_versions)
    ]
    v3_summary = dataclasses.asdict(summarize_results(args.variant, v3_results)) if v3_results else None

    report = {
        "split": args.split,
        "variant": args.variant,
        "newly_run": newly_run,
        "total_wall_sec": total_wall_s,
        "peak_vram_mb": peak_vram_mb,
        "summary": dataclasses.asdict(summary),
        "unseen_pol_v3_summary": v3_summary,
        "per_case": [dataclasses.asdict(r) for r in results],
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== EVAL SUMMARY ({args.split} / {args.variant}) ===")
    print(f"Tool Acc:     {summary.tool_pass_count}/{summary.total} ({summary.tool_acc}%)")
    print(f"Outcome Acc:  {summary.outcome_pass_count}/{summary.total} ({summary.outcome_acc}%)")
    print(f"Both Pass:    {summary.both_pass_count}/{summary.total} ({summary.both_pass_rate}%)")
    print(f"By Bucket:    {json.dumps(summary.by_bucket, ensure_ascii=False)}")
    if v3_summary:
        print(
            f"Unseen POL-v3.x ({v3_summary['total']} cases): "
            f"Tool={v3_summary['tool_acc']}% | Outcome={v3_summary['outcome_acc']}% | Both={v3_summary['both_pass_rate']}%"
        )
    print(f"Failures:     {json.dumps(summary.failure_taxonomy, ensure_ascii=False)}")
    print(f"Avg Steps:    {summary.avg_steps} | Peak VRAM: {peak_vram_mb} MiB | Saved: {report_path}")
    sb.close()


if __name__ == "__main__":
    main()

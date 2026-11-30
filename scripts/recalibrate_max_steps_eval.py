"""Fairly recalibrate MAX_STEPS-truncated cases across Base/SFT/Aligned under updated max_steps budget.

Because decoding is strictly greedy (temperature=0.0, do_sample=False), every episode that
terminated cleanly within <= 12 steps (COMPLETED or LOOP_BREAKER) produces bit-identical
trajectories under max_steps=16. This script re-runs ONLY episodes that previously hit
terminated_reason == 'MAX_STEPS' across all variants & splits (val + test) under the same
locked configs/eval_config.yaml, rebuilds traces.jsonl and report.json, and audits exact deltas.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

from aftersales_agent.agent import (
    AfterSalesAgentRunner,
    LocalQwenChatAdapter,
    load_eval_config,
)
from aftersales_agent.eval import CaseSpec, evaluate_run, summarize_results
from aftersales_agent.sandbox import SandboxManager
from aftersales_agent.tools import AfterSalesToolset


def _load_cases(cases_path: Path) -> list[CaseSpec]:
    out: list[CaseSpec] = []
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        raw["prerequisite_pairs"] = [tuple(p) for p in raw.get("prerequisite_pairs", [])]
        raw["expected_inventory_checks"] = [tuple(p) for p in raw.get("expected_inventory_checks", [])]
        out.append(CaseSpec(**raw))
    return out


def main() -> None:
    cfg = load_eval_config("configs/eval_config.yaml")
    print(
        f"[recalibrate] Locked config: max_steps={cfg.max_steps}, "
        f"max_repeat_same_call={cfg.max_repeat_same_call}, temp={cfg.temperature}",
        flush=True,
    )
    adapter = LocalQwenChatAdapter(cfg)
    data_dir = Path("data")
    eval_root = Path("outputs/eval")
    t0 = time.perf_counter()

    calibration_log: dict[str, Any] = {"new_max_steps": cfg.max_steps, "runs": {}}

    for split in ("val", "test"):
        cases = _load_cases(data_dir / f"{split}_cases.jsonl")
        spec_map = {c.case_id: c for c in cases}
        sb = SandboxManager.from_baseline_file(data_dir / f"sandbox_{split}.sqlite")

        for variant in ("base", "sft", "aligned"):
            run_dir = eval_root / f"{split}_{variant}"
            traces_path = run_dir / "traces.jsonl"
            report_path = run_dir / "report.json"
            if not traces_path.exists() or not report_path.exists():
                continue

            old_report = json.loads(report_path.read_text(encoding="utf-8"))
            old_summary = old_report["summary"]
            records_by_cid: dict[str, dict[str, Any]] = {}
            for line in traces_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                records_by_cid[rec["case_id"]] = rec

            truncated_cids = [
                c.case_id
                for c in cases
                if records_by_cid.get(c.case_id, {}).get("terminated_reason") == "MAX_STEPS"
            ]
            print(
                f"\n[recalibrate] {split}/{variant}: {len(truncated_cids)} MAX_STEPS cases to re-run "
                f"(old Both={old_summary['both_pass_rate']}%)",
                flush=True,
            )

            rerun_details: list[dict[str, Any]] = []
            if truncated_cids:
                adapter.set_variant(variant)
                for idx, cid in enumerate(truncated_cids, start=1):
                    spec = spec_map[cid]
                    sb.reset()
                    ts = AfterSalesToolset(sb, enforce_session_prereqs=True)
                    runner = AfterSalesAgentRunner(adapter, ts, cfg)
                    old_ev = evaluate_run(spec, records_by_cid[cid])
                    t_case = time.perf_counter()
                    new_rec = runner.run(
                        user_query=spec.user_query,
                        model_variant=variant,
                        interactive_hitl=False,
                        case_id=cid,
                    )
                    new_ev = evaluate_run(spec, new_rec)
                    records_by_cid[cid] = new_rec
                    status = "PASS" if new_ev.both_pass else f"FAIL({','.join(new_ev.failure_tags)})"
                    print(
                        f"  [{idx:02d}/{len(truncated_cids):02d}] {cid} ({spec.metadata.get('archetype')}) | "
                        f"steps={new_rec['step_count']:2d} term={new_rec['terminated_reason']} | "
                        f"{time.perf_counter()-t_case:4.1f}s | {status}",
                        flush=True,
                    )
                    rerun_details.append(
                        {
                            "case_id": cid,
                            "archetype": spec.metadata.get("archetype"),
                            "old_both_pass": old_ev.both_pass,
                            "new_both_pass": new_ev.both_pass,
                            "new_steps": new_rec["step_count"],
                            "new_terminated_reason": new_rec["terminated_reason"],
                            "new_failure_tags": new_ev.failure_tags,
                        }
                    )

                # Rewrite canonical ordered traces.jsonl
                ordered_records = [records_by_cid[c.case_id] for c in cases]
                traces_path.write_text(
                    "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered_records) + "\n",
                    encoding="utf-8",
                )

            # Recompute exact full report
            eval_results = [evaluate_run(c, records_by_cid[c.case_id]) for c in cases]
            new_summary = dataclasses.asdict(summarize_results(variant, eval_results))
            v3_results = [
                ev
                for c, ev in zip(cases, eval_results, strict=True)
                if any(v.startswith("POL-v3") for v in c.expected_policy_versions)
            ]
            v3_summary = (
                dataclasses.asdict(summarize_results(variant, v3_results)) if v3_results else None
            )

            new_report = {
                **old_report,
                "max_steps_calibrated_to": cfg.max_steps,
                "recalibrated_max_steps_cases": len(truncated_cids),
                "summary": new_summary,
                "unseen_pol_v3_summary": v3_summary,
                "per_case": [dataclasses.asdict(ev) for ev in eval_results],
            }
            report_path.write_text(
                json.dumps(new_report, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            recovered = sum(1 for d in rerun_details if (not d["old_both_pass"]) and d["new_both_pass"])
            print(
                f"  => {split}/{variant} UPDATED: Tool={new_summary['tool_acc']}% "
                f"Out={new_summary['outcome_acc']}% Both={new_summary['both_pass_rate']}% "
                f"(recovered +{recovered} cases)",
                flush=True,
            )
            calibration_log["runs"][f"{split}_{variant}"] = {
                "rerun_count": len(truncated_cids),
                "recovered_both_pass": recovered,
                "old_both_pass_rate": old_summary["both_pass_rate"],
                "new_both_pass_rate": new_summary["both_pass_rate"],
                "old_tool_acc": old_summary["tool_acc"],
                "new_tool_acc": new_summary["tool_acc"],
                "old_outcome_acc": old_summary["outcome_acc"],
                "new_outcome_acc": new_summary["outcome_acc"],
                "details": rerun_details,
            }

        sb.close()

    calibration_log["wall_sec"] = round(time.perf_counter() - t0, 1)
    (eval_root / "max_steps_16_calibration.json").write_text(
        json.dumps(calibration_log, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[recalibrate] Done in {calibration_log['wall_sec']}s.", flush=True)


if __name__ == "__main__":
    main()

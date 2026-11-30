"""Single-case CLI replay script comparing Base, SFT, and SFT+Step-DPO on one GPU.

Usage:
    uv run python scripts/replay_single_case.py --case-id TE_CRS_0129
    uv run python scripts/replay_single_case.py --case-id TE_BAS_0003 --variants base aligned
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from aftersales_agent.agent import (
    AfterSalesAgentRunner,
    LocalQwenChatAdapter,
    load_eval_config,
)
from aftersales_agent.eval import CaseSpec, evaluate_run
from aftersales_agent.sandbox import SandboxManager
from aftersales_agent.tools import AfterSalesToolset


def _find_case(data_dir: Path, case_id: str, split: str) -> tuple[CaseSpec, Path]:
    cases_path = data_dir / f"{split}_cases.jsonl"
    db_path = data_dir / f"sandbox_{split}.sqlite"
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        if raw["case_id"] == case_id:
            raw["prerequisite_pairs"] = [tuple(p) for p in raw.get("prerequisite_pairs", [])]
            raw["expected_inventory_checks"] = [
                tuple(p) for p in raw.get("expected_inventory_checks", [])
            ]
            return CaseSpec(**raw), db_path
    raise SystemExit(f"Case {case_id!r} not found in {cases_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay one holdout case across model variants.")
    parser.add_argument("--case-id", required=True, help="Case ID (e.g. TE_CRS_0129 or TE_BAS_0003)")
    parser.add_argument("--split", choices=["test", "val", "train"], default="test")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["base", "sft", "aligned"],
        choices=["base", "sft", "aligned"],
    )
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    cfg = load_eval_config(args.config)
    spec, db_path = _find_case(Path(args.data_dir), args.case_id, args.split)
    sb = SandboxManager.from_baseline_file(db_path)
    adapter = LocalQwenChatAdapter(cfg)

    print(f"=== Single-Case Fair Replay: {spec.case_id} ({spec.bucket} / {spec.metadata.get('archetype')}) ===")
    print(f"Policy: {spec.expected_policy_versions} | Locked: temp={cfg.temperature}, max_steps={cfg.max_steps}")
    print(f"Buyer Query: {spec.user_query}\n")

    for var in args.variants:
        if var != "base":
            adapter_dir = Path(cfg.adapters.get(var, ""))
            if not adapter_dir.exists():
                print(f"[{var}] Skipped (adapter not found at {adapter_dir})\n")
                continue
        sb.reset()
        ts = AfterSalesToolset(sb, enforce_session_prereqs=True)
        runner = AfterSalesAgentRunner(adapter, ts, cfg)
        rec = runner.run(
            user_query=spec.user_query,
            model_variant=var,
            interactive_hitl=False,
            case_id=spec.case_id,
        )
        ev = evaluate_run(spec, rec)
        tools_called: list[str] = [
            e["tool_name"] for e in rec["trace_events"] if e.get("node") == "tool_node"
        ]
        verdict = "PASS" if ev.both_pass else f"FAIL ({', '.join(ev.failure_tags)})"
        print(f"--- Variant: {var.upper()} | {verdict} ---")
        print(
            f"  Steps: {rec['step_count']} | Terminated: {rec['terminated_reason']} | "
            f"Latency: {rec['total_llm_latency_ms']/1000:.1f}s"
        )
        print(f"  Tools ({len(tools_called)}): {' -> '.join(tools_called) or '(none)'}")
        print(
            f"  DB Writes: tickets={len(rec['db_state']['aftersales_tickets'])}, "
            f"escalations={len(rec['db_state']['human_escalations'])}"
        )
        print(f"  Final Reply: {rec['final_response']}\n")

    sb.close()


if __name__ == "__main__":
    main()

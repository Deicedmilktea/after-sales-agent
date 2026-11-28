"""Convert Exp-02 real Base failure trajectories into verified corrected SFT samples (Exp-03).

Uses Gate-20 dev failures (completely disjoint G20_ IDs, zero overlap with val/test),
executes the deterministic Oracle corrections live against AfterSalesToolset, verifies
100% pass under tau-bench scorer, and archives full before/after audit records for Step 3.
"""

from __future__ import annotations

import json

# Reuse verified Gate-20 Oracle scripts from tests/test_gate20_oracle.py
import sys
from pathlib import Path
from typing import Any

from aftersales_agent.agent import AfterSalesAgentRunner, load_eval_config
from aftersales_agent.eval import evaluate_run
from aftersales_agent.eval.gate20 import build_gate20_sandbox_and_cases
from aftersales_agent.tools import AfterSalesToolset

sys.path.insert(0, str(Path("tests").resolve()))
from test_gate20_oracle import ORACLE_SCRIPTS, _OracleAdapter


def main() -> None:
    cfg = load_eval_config()
    sb, cases = build_gate20_sandbox_and_cases()
    case_by_id = {c.case_id: c for c in cases}

    base_report = json.loads(Path("outputs/gate20/base/report.json").read_text(encoding="utf-8"))
    base_traces = {
        json.loads(line)["case_id"]: json.loads(line)
        for line in Path("outputs/gate20/base/traces.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

    sft_rows: list[dict[str, Any]] = []
    audit_pairs: list[dict[str, Any]] = []

    for per_case in base_report["per_case"]:
        if per_case["both_pass"]:
            continue
        cid = per_case["case_id"]
        spec = case_by_id[cid]

        sb.reset()
        ts = AfterSalesToolset(sb, enforce_session_prereqs=True)
        runner = AfterSalesAgentRunner(_OracleAdapter(ORACLE_SCRIPTS[cid]), ts, cfg)
        corrected_rec = runner.run(spec.user_query, model_variant="oracle_correction", case_id=cid)
        ev = evaluate_run(spec, corrected_rec)
        assert ev.both_pass, f"Corrected Oracle failed on {cid}: {ev.failure_tags} {ev.details}"

        sample_id = f"EXP03_CORR_{cid}"
        sft_rows.append(
            {
                "case_id": sample_id,
                "source_case_id": cid,
                "split": "train_failure_correction",
                "bucket": spec.bucket,
                "base_failure_tags": per_case["failure_tags"],
                "messages": corrected_rec["messages"],
            }
        )

        base_t = base_traces[cid]
        audit_pairs.append(
            {
                "sample_id": sample_id,
                "source_case_id": cid,
                "bucket": spec.bucket,
                "user_query": spec.user_query,
                "base_failure_tags": per_case["failure_tags"],
                "base_tool_errors": per_case["details"]["tool_errors"],
                "base_outcome_errors": per_case["details"]["outcome_errors"],
                "base_called_tools": per_case["details"]["called_tools"],
                "base_final_response_preview": base_t["final_response"][:240],
                "corrected_called_tools": [
                    e["tool_name"] for e in corrected_rec["trace_events"] if e["node"] == "tool_node"
                ],
                "corrected_final_response": corrected_rec["final_response"],
                "corrected_db_state": corrected_rec["db_state"],
            }
        )

    out_sft = Path("data/exp03_failure_corrections_sft.jsonl")
    out_sft.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + "\n",
        encoding="utf-8",
    )

    out_audit = Path("outputs/exp03/failure_to_sft_archive.json")
    out_audit.parent.mkdir(parents=True, exist_ok=True)
    out_audit.write_text(json.dumps(audit_pairs, ensure_ascii=False, indent=2), encoding="utf-8")

    # Sync updated system_prompt across data/*_oracle_sft.jsonl so prompt is 100% byte-identical
    for split in ("train", "val", "test"):
        p = Path(f"data/{split}_oracle_sft.jsonl")
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        for row in rows:
            for msg in row["messages"]:
                if msg.get("role") == "system":
                    msg["content"] = cfg.system_prompt
        p.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )

    print(f"Exported {len(sft_rows)} verified failure-correction SFT samples -> {out_sft}")
    print(f"Saved detailed Exp-03 before/after audit archive -> {out_audit}")
    print("Synced locked system_prompt across train/val/test_oracle_sft.jsonl.")
    sb.close()


if __name__ == "__main__":
    main()

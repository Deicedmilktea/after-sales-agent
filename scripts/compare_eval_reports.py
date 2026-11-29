"""Compare Base vs SFT (vs Aligned) evaluation reports and export Markdown + JSON diff tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare evaluation reports across model variants.")
    parser.add_argument("--base", required=True, help="Path to base report.json")
    parser.add_argument("--sft", required=True, help="Path to sft report.json")
    parser.add_argument("--aligned", default="", help="Optional path to aligned/DPO report.json")
    parser.add_argument("--out-json", default="outputs/eval/comparison_summary.json")
    args = parser.parse_args()

    reports = [("Base", _load(Path(args.base))), ("SFT", _load(Path(args.sft)))]
    if args.aligned and Path(args.aligned).exists():
        reports.append(("SFT+DPO", _load(Path(args.aligned))))

    rows = []
    for label, rep in reports:
        s = rep["summary"]
        b = s["by_bucket"]
        v3 = rep.get("unseen_pol_v3_summary")
        rows.append(
            {
                "label": label,
                "variant": rep["variant"],
                "tool_acc": s["tool_acc"],
                "outcome_acc": s["outcome_acc"],
                "both_pass_rate": s["both_pass_rate"],
                "basic_both": b.get("basic", {}).get("both_pass_rate", 0.0),
                "cross_tool_both": b.get("cross_tool", {}).get("both_pass_rate", 0.0),
                "exception_both": b.get("exception", {}).get("both_pass_rate", 0.0),
                "unseen_v3_both": v3["both_pass_rate"] if v3 else None,
                "avg_steps": s["avg_steps"],
                "avg_latency_ms": s["avg_latency_ms"],
                "failure_taxonomy": s["failure_taxonomy"],
            }
        )

    base_row, sft_row = rows[0], rows[1]
    delta = {
        "tool_acc_delta": round(sft_row["tool_acc"] - base_row["tool_acc"], 2),
        "outcome_acc_delta": round(sft_row["outcome_acc"] - base_row["outcome_acc"], 2),
        "both_pass_delta": round(sft_row["both_pass_rate"] - base_row["both_pass_rate"], 2),
        "basic_delta": round(sft_row["basic_both"] - base_row["basic_both"], 2),
        "cross_tool_delta": round(sft_row["cross_tool_both"] - base_row["cross_tool_both"], 2),
        "exception_delta": round(sft_row["exception_both"] - base_row["exception_both"], 2),
    }

    out: dict[str, Any] = {"models": rows, "delta_sft_vs_base": delta}
    if len(rows) >= 3:
        dpo_row = rows[2]
        out["delta_dpo_vs_sft"] = {
            "tool_acc_delta": round(dpo_row["tool_acc"] - sft_row["tool_acc"], 2),
            "outcome_acc_delta": round(dpo_row["outcome_acc"] - sft_row["outcome_acc"], 2),
            "both_pass_delta": round(dpo_row["both_pass_rate"] - sft_row["both_pass_rate"], 2),
            "basic_delta": round(dpo_row["basic_both"] - sft_row["basic_both"], 2),
            "cross_tool_delta": round(dpo_row["cross_tool_both"] - sft_row["cross_tool_both"], 2),
            "exception_delta": round(dpo_row["exception_both"] - sft_row["exception_both"], 2),
            "unseen_v3_delta": (
                round(dpo_row["unseen_v3_both"] - sft_row["unseen_v3_both"], 2)
                if dpo_row["unseen_v3_both"] is not None and sft_row["unseen_v3_both"] is not None
                else None
            ),
        }
        out["delta_dpo_vs_base"] = {
            "tool_acc_delta": round(dpo_row["tool_acc"] - base_row["tool_acc"], 2),
            "outcome_acc_delta": round(dpo_row["outcome_acc"] - base_row["outcome_acc"], 2),
            "both_pass_delta": round(dpo_row["both_pass_rate"] - base_row["both_pass_rate"], 2),
        }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("| 模型版本 | Tool Acc | Outcome Acc | Both Pass | 基础桶 | 跨工具桶 | 异常边界桶 | 未见 POL-v3.x | 平均步数 |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rows:
        v3_s = f"{r['unseen_v3_both']}%" if r["unseen_v3_both"] is not None else "-"
        print(
            f"| {r['label']} | {r['tool_acc']}% | {r['outcome_acc']}% | {r['both_pass_rate']}% | "
            f"{r['basic_both']}% | {r['cross_tool_both']}% | {r['exception_both']}% | {v3_s} | {r['avg_steps']} |"
        )
    print(
        f"| Δ (SFT - Base) | {delta['tool_acc_delta']:+.2f}% | {delta['outcome_acc_delta']:+.2f}% | "
        f"{delta['both_pass_delta']:+.2f}% | {delta['basic_delta']:+.2f}% | "
        f"{delta['cross_tool_delta']:+.2f}% | {delta['exception_delta']:+.2f}% | - | - |"
    )
    if "delta_dpo_vs_sft" in out:
        dd = out["delta_dpo_vs_sft"]
        v3_d = f"{dd['unseen_v3_delta']:+.2f}%" if dd["unseen_v3_delta"] is not None else "-"
        print(
            f"| Δ (SFT+DPO - SFT) | {dd['tool_acc_delta']:+.2f}% | {dd['outcome_acc_delta']:+.2f}% | "
            f"{dd['both_pass_delta']:+.2f}% | {dd['basic_delta']:+.2f}% | "
            f"{dd['cross_tool_delta']:+.2f}% | {dd['exception_delta']:+.2f}% | {v3_d} | - |"
        )


if __name__ == "__main__":
    main()

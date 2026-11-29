"""Unattended end-to-end Exp-06 pipeline: Mine -> Train Step-DPO -> Val Gate -> 400-Case Test Eval."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path


def _run_step(title: str, cmd: list[str]) -> None:
    print(f"\n{'='*72}\n[Exp-06] {title}\nCMD: {' '.join(cmd)}\n{'='*72}", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, check=False)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        raise SystemExit(f"[Exp-06] FAILED at stage '{title}' (exit={res.returncode}, elapsed={elapsed:.1f}s)")
    print(f"[Exp-06] COMPLETED '{title}' in {elapsed:.1f}s", flush=True)


def main() -> None:
    py = sys.executable

    # Stage 1: Mine zero-leakage on-policy Step-DPO pairs (dpo_mine + hard train)
    _run_step(
        "Stage 1/4: Mine On-Policy Step-DPO Failure Pairs (Zero-Leakage)",
        [
            py,
            "scripts/mine_step_dpo_pairs.py",
            "--variant",
            "sft",
            "--out-pairs",
            "data/step_dpo_pairs.jsonl",
            "--work-dir",
            "outputs/dpo_mine",
        ],
    )

    # Verify non-empty pairs before training
    pairs_path = Path("data/step_dpo_pairs.jsonl")
    num_pairs = sum(1 for line in pairs_path.read_text(encoding="utf-8").splitlines() if line.strip())
    if num_pairs < 10:
        raise SystemExit(f"[Exp-06] Too few mined pairs ({num_pairs}); aborting DPO training.")
    print(f"[Exp-06] Proceeding to Step-DPO training with {num_pairs} verified pairs.", flush=True)

    # Stage 2: Train Step-DPO + RPO LoRA starting from ./adapters/qwen3-4b-sft
    _run_step(
        "Stage 2/4: Train Step-DPO + RPO QLoRA Adapter",
        [
            py,
            "scripts/train_step_dpo.py",
            "--pairs-file",
            "data/step_dpo_pairs.jsonl",
            "--init-adapter",
            "adapters/qwen3-4b-sft",
            "--adapter-dir",
            "adapters/qwen3-4b-dpo",
            "--output-dir",
            "outputs/dpo_train",
            "--beta",
            "0.1",
            "--rpo-alpha",
            "0.2",
            "--lr",
            "1.5e-5",
            "--epochs",
            "2",
            "--grad-accum",
            "8",
        ],
    )

    # Stage 3: Unseen val (50 cases) gate check
    _run_step(
        "Stage 3/4: Unseen Validation Gate (50 cases) on aligned (SFT+DPO)",
        [
            py,
            "scripts/run_eval_split.py",
            "--split",
            "val",
            "--variant",
            "aligned",
        ],
    )
    val_rep = json.loads(Path("outputs/eval/val_aligned/report.json").read_text(encoding="utf-8"))
    val_sum = val_rep["summary"]
    print(
        f"[Exp-06] Val Gate Result (aligned): Tool={val_sum['tool_acc']:.4f}, "
        f"Outcome={val_sum['outcome_acc']:.4f}, Both={val_sum['both_pass_rate']:.4f}",
        flush=True,
    )
    if val_sum["both_pass_rate"] < 0.70:
        raise SystemExit(
            f"[Exp-06] Val gate regression detected (Both={val_sum['both_pass_rate']:.4f} < 0.70); "
            "stopping before 400-case test eval so SFT remains protected."
        )

    # Stage 4: Full 400-case test holdout fair evaluation
    _run_step(
        "Stage 4/4: Full 400-Case Holdout Test Evaluation (aligned = SFT+DPO)",
        [
            py,
            "scripts/run_eval_split.py",
            "--split",
            "test",
            "--variant",
            "aligned",
        ],
    )
    test_rep = json.loads(Path("outputs/eval/test_aligned/report.json").read_text(encoding="utf-8"))
    print("\n=== Exp-06 400-Case Holdout Result (SFT+DPO) ===", flush=True)
    print(json.dumps(test_rep["summary"], ensure_ascii=False, indent=2), flush=True)
    print(json.dumps(test_rep.get("unseen_pol_v3_summary"), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

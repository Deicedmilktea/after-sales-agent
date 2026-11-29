"""Mine genuine on-policy SFT failure trajectories on NON-TEST pools and build Step-DPO pairs.

Strict zero-leakage guarantee:
  - ONLY reads data/dpo_mine_* and data/train_* (NEVER touches data/val_* or data/test_*).
  - Evaluates every rollout live with tau-bench evaluate_run() against resettable SQLite sandboxes.
  - Pass 1 (greedy temp=0.0): runs all 120 dpo_mine cases to capture deterministic SFT errors.
  - Pass 2 (stochastic temp=0.75): explores hard cross-tool & exception cases in dpo_mine + train
    to collect rich on-policy decision-boundary failures.
  - Outputs verified Step-DPO pairs to data/step_dpo_pairs.jsonl and audit report to outputs/dpo_mine/.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from aftersales_agent.agent import (
    AfterSalesAgentRunner,
    LocalQwenChatAdapter,
    load_eval_config,
)
from aftersales_agent.eval import CaseSpec, evaluate_run
from aftersales_agent.eval.step_dpo import extract_step_dpo_pairs
from aftersales_agent.sandbox import SandboxManager
from aftersales_agent.tools import AfterSalesToolset

HARD_ARCHETYPES = {
    "C1_PROMO_BREACH_CLAWBACK",
    "C2_PROMO_NO_BREACH_PARTIAL",
    "C3_PROMO_FULL_RETURN",
    "C4_SPLIT_ELIGIBLE_AND_INELIGIBLE",
    "C5_MIXED_EXCHANGE_AND_PP",
    "C6_MIXED_RETURN_AND_EXCHANGE",
    "C7_MIXED_3ITEM_ALL_THREE",
    "E4_MISSING_OR_BLURRY_EVIDENCE",
    "E5_EXPIRED_WINDOW",
    "E7_EXCLUDED_PROMOTION_PP",
    "E8_EXCHANGE_OUT_OF_STOCK",
    "E9_HIGH_RISK_ONLY_REFUND",
    "E10_POLICY_CONFLICT",
    "E11_HIGH_VALUE_THRESHOLD",
}

TRAIN_STOCHASTIC_ARCHETYPES = {
    "C3_PROMO_FULL_RETURN",
    "C4_SPLIT_ELIGIBLE_AND_INELIGIBLE",
    "C5_MIXED_EXCHANGE_AND_PP",
    "C6_MIXED_RETURN_AND_EXCHANGE",
    "C7_MIXED_3ITEM_ALL_THREE",
    "E10_POLICY_CONFLICT",
    "E11_HIGH_VALUE_THRESHOLD",
}


def _load_cases_and_oracles(data_dir: Path, split: str) -> tuple[list[CaseSpec], dict[str, list[dict[str, Any]]]]:
    if split in ("val", "test"):
        raise ValueError(f"ANTI-LEAKAGE GUARD: refusing to mine DPO pairs from split={split!r}!")
    cases_path = data_dir / f"{split}_cases.jsonl"
    oracle_path = data_dir / f"{split}_oracle_sft.jsonl"
    specs: list[CaseSpec] = []
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        raw["prerequisite_pairs"] = [tuple(p) for p in raw.get("prerequisite_pairs", [])]
        raw["expected_inventory_checks"] = [tuple(p) for p in raw.get("expected_inventory_checks", [])]
        specs.append(CaseSpec(**raw))
    oracle_map: dict[str, list[dict[str, Any]]] = {}
    for line in oracle_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        oracle_map[rec["case_id"]] = rec["messages"]
    return specs, oracle_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine zero-leakage on-policy Step-DPO pairs from SFT.")
    parser.add_argument("--config", default="configs/eval_config.yaml")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--variant", default="sft")
    parser.add_argument("--out-pairs", default="data/step_dpo_pairs.jsonl")
    parser.add_argument("--work-dir", default="outputs/dpo_mine")
    parser.add_argument("--stochastic-temp", type=float, default=0.75)
    parser.add_argument("--stochastic-top-p", type=float, default=0.9)
    parser.add_argument("--max-dpo-mine-stochastic", type=int, default=65)
    parser.add_argument("--max-train-stochastic", type=int, default=55)
    parser.add_argument("--target-min-pairs", type=int, default=80)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = work_dir / "mined_rollouts.jsonl"

    base_cfg = load_eval_config(args.config)
    greedy_cfg = copy.deepcopy(base_cfg)
    greedy_cfg.do_sample = False
    greedy_cfg.temperature = 0.0
    greedy_cfg.top_p = 1.0

    stoch_cfg = copy.deepcopy(base_cfg)
    stoch_cfg.do_sample = True
    stoch_cfg.temperature = args.stochastic_temp
    stoch_cfg.top_p = args.stochastic_top_p

    # Load one shared 4-bit adapter (LCP KV-cached)
    adapter = LocalQwenChatAdapter(greedy_cfg)
    adapter.set_variant(args.variant)

    dm_specs, dm_oracles = _load_cases_and_oracles(data_dir, "dpo_mine")
    tr_specs, tr_oracles = _load_cases_and_oracles(data_dir, "train")

    dm_sb = SandboxManager.from_baseline_file(data_dir / "sandbox_dpo_mine.sqlite")
    tr_sb = SandboxManager.from_baseline_file(data_dir / "sandbox_train.sqlite")

    # Resume support: load already-executed rollout keys
    existing_rollouts: dict[str, dict[str, Any]] = {}
    if rollouts_path.exists():
        for line in rollouts_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            existing_rollouts[r["rollout_key"]] = r
        print(f"[mine_dpo] Resuming with {len(existing_rollouts)} cached rollouts.", flush=True)

    all_pairs: list[dict[str, Any]] = []
    pair_dedup: set[tuple[str, int, str, str]] = set()
    fail_counts = Counter()
    pair_types = Counter()
    t_start = time.perf_counter()

    def _register_pairs(spec: CaseSpec, oracle_msgs: list[dict[str, Any]], rec: dict[str, Any], ev: Any) -> int:
        extracted = extract_step_dpo_pairs(spec, oracle_msgs, rec, ev, max_pairs_per_episode=2)
        added = 0
        for p in extracted:
            key = (
                p["case_id"],
                len(p["prefix_messages"]),
                json.dumps(p["chosen"], sort_keys=True, ensure_ascii=False),
                json.dumps(p["rejected"], sort_keys=True, ensure_ascii=False),
            )
            if key in pair_dedup:
                continue
            pair_dedup.add(key)
            all_pairs.append(p)
            pair_types[p["pair_type"]] += 1
            added += 1
        return added

    def _run_or_load(
        rollout_key: str,
        split_name: str,
        sb: SandboxManager,
        spec: CaseSpec,
        oracle_msgs: list[dict[str, Any]],
        run_cfg: Any,
    ) -> tuple[bool, int]:
        if rollout_key in existing_rollouts:
            cached = existing_rollouts[rollout_key]
            ev = evaluate_run(spec, cached["record"])
            added = 0 if ev.both_pass else _register_pairs(spec, oracle_msgs, cached["record"], ev)
            if not ev.both_pass:
                fail_counts[split_name] += 1
            return ev.both_pass, added

        adapter.config = run_cfg
        sb.reset()
        ts = AfterSalesToolset(sb, enforce_session_prereqs=True)
        runner = AfterSalesAgentRunner(adapter, ts, run_cfg)
        rec = runner.run(
            user_query=spec.user_query,
            model_variant=args.variant,
            interactive_hitl=False,
            case_id=spec.case_id,
        )
        ev = evaluate_run(spec, rec)
        entry = {
            "rollout_key": rollout_key,
            "split": split_name,
            "case_id": spec.case_id,
            "archetype": spec.metadata.get("archetype"),
            "do_sample": run_cfg.do_sample,
            "temperature": run_cfg.temperature,
            "both_pass": ev.both_pass,
            "failure_tags": ev.failure_tags,
            "record": rec,
        }
        with rollouts_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        existing_rollouts[rollout_key] = entry

        added = 0
        if not ev.both_pass:
            fail_counts[split_name] += 1
            added = _register_pairs(spec, oracle_msgs, rec, ev)
        return ev.both_pass, added

    # ---------------- Pass 1: Greedy pass over all 120 dpo_mine cases ----------------
    print(f"[mine_dpo] Pass 1: greedy rollout on dpo_mine ({len(dm_specs)} cases)...", flush=True)
    dm_passed_hard: list[CaseSpec] = []
    for idx, spec in enumerate(dm_specs, start=1):
        passed, _ = _run_or_load(
            f"dpo_mine_greedy::{spec.case_id}", "dpo_mine_greedy", dm_sb, spec, dm_oracles[spec.case_id], greedy_cfg
        )
        if passed and spec.metadata.get("archetype") in HARD_ARCHETYPES:
            dm_passed_hard.append(spec)
        if idx % 15 == 0 or idx == len(dm_specs):
            elapsed = time.perf_counter() - t_start
            print(
                f"  [Pass 1 {idx}/{len(dm_specs)}] elapsed={elapsed:.0f}s "
                f"fails={fail_counts['dpo_mine_greedy']} total_pairs={len(all_pairs)}",
                flush=True,
            )

    # ---------------- Pass 2: Stochastic exploration on hard dpo_mine cases ----------------
    stoch_dm_targets = dm_passed_hard[: args.max_dpo_mine_stochastic]
    print(
        f"[mine_dpo] Pass 2: stochastic (temp={args.stochastic_temp}) rollout on "
        f"{len(stoch_dm_targets)} hard dpo_mine cases...",
        flush=True,
    )
    for idx, spec in enumerate(stoch_dm_targets, start=1):
        _run_or_load(
            f"dpo_mine_stoch1::{spec.case_id}", "dpo_mine_stoch", dm_sb, spec, dm_oracles[spec.case_id], stoch_cfg
        )
        if idx % 15 == 0 or idx == len(stoch_dm_targets):
            elapsed = time.perf_counter() - t_start
            print(
                f"  [Pass 2 {idx}/{len(stoch_dm_targets)}] elapsed={elapsed:.0f}s "
                f"stoch_fails={fail_counts['dpo_mine_stoch']} total_pairs={len(all_pairs)}",
                flush=True,
            )

    # ---------------- Pass 3: Stochastic exploration on hard colloquial train cases ----------------
    train_hard_specs = [
        s for s in tr_specs if s.metadata.get("archetype") in TRAIN_STOCHASTIC_ARCHETYPES
    ][: args.max_train_stochastic]
    print(
        f"[mine_dpo] Pass 3: stochastic (temp={args.stochastic_temp}) rollout on "
        f"{len(train_hard_specs)} hard colloquial train cases...",
        flush=True,
    )
    for idx, spec in enumerate(train_hard_specs, start=1):
        _run_or_load(
            f"train_stoch1::{spec.case_id}", "train_stoch", tr_sb, spec, tr_oracles[spec.case_id], stoch_cfg
        )
        if idx % 15 == 0 or idx == len(train_hard_specs):
            elapsed = time.perf_counter() - t_start
            print(
                f"  [Pass 3 {idx}/{len(train_hard_specs)}] elapsed={elapsed:.0f}s "
                f"train_fails={fail_counts['train_stoch']} total_pairs={len(all_pairs)}",
                flush=True,
            )

    # If still below target_min_pairs, do one extra stochastic sweep over dpo_mine hard cases
    if len(all_pairs) < args.target_min_pairs:
        extra_targets = [s for s in dm_specs if s.metadata.get("archetype") in TRAIN_STOCHASTIC_ARCHETYPES][:40]
        print(
            f"[mine_dpo] Pass 4 (top-up): extra stochastic sweep on {len(extra_targets)} dpo_mine cases...",
            flush=True,
        )
        for spec in extra_targets:
            _run_or_load(
                f"dpo_mine_stoch2::{spec.case_id}", "dpo_mine_stoch2", dm_sb, spec, dm_oracles[spec.case_id], stoch_cfg
            )
            if len(all_pairs) >= args.target_min_pairs:
                break

    dm_sb.close()
    tr_sb.close()

    # Final strict zero-leakage assertion on exported pairs
    test_case_ids = {
        json.loads(line)["case_id"]
        for line in (data_dir / "test_cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    val_case_ids = {
        json.loads(line)["case_id"]
        for line in (data_dir / "val_cases.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    for p in all_pairs:
        assert p["split"] in ("dpo_mine", "train"), f"Illegal split in DPO pair: {p['split']}"
        assert p["case_id"] not in test_case_ids, f"TEST LEAKAGE: {p['case_id']}"
        assert p["case_id"] not in val_case_ids, f"VAL LEAKAGE: {p['case_id']}"
        serialized = json.dumps(p, ensure_ascii=False)
        assert "POL-v3.0" not in serialized and "POL-v3.1" not in serialized, "POL-v3.x leaked into DPO pair!"

    out_pairs_path = Path(args.out_pairs)
    out_pairs_path.parent.mkdir(parents=True, exist_ok=True)
    out_pairs_path.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in all_pairs) + ("\n" if all_pairs else ""),
        encoding="utf-8",
    )

    summary = {
        "variant_mined": args.variant,
        "total_rollouts": len(existing_rollouts),
        "fail_counts": dict(fail_counts),
        "total_step_dpo_pairs": len(all_pairs),
        "pair_type_breakdown": dict(pair_types),
        "archetype_breakdown": dict(Counter(p["archetype"] for p in all_pairs)),
        "anti_leakage_verified": True,
        "wall_sec": round(time.perf_counter() - t_start, 1),
        "peak_vram_mb": LocalQwenChatAdapter.get_peak_vram_mb(),
        "out_pairs": str(out_pairs_path),
    }
    (work_dir / "mining_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== Step-DPO Mining Complete ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

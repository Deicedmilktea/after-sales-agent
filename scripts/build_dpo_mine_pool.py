"""Generate an isolated zero-leakage DPO mining pool (data/sandbox_dpo_mine.sqlite + JSONLs).

Anti-leakage guarantees strictly audited after generation:
  1. Disjoint user_id / order_id / sub_order_id / sku_id / product_name / unit_price
     against ALL three existing splits (train, val, test).
  2. Policy versions strictly restricted to POL-v1.0 and POL-v2.0 (0 POL-v3.0/v3.1).
  3. Archetypes strictly restricted to seen non-test archetypes (0 C8/C9/E12).
  4. 100% live Oracle pass rate against tau-bench evaluate_run().
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aftersales_agent.agent.config import load_eval_config
from aftersales_agent.data.catalog import DPO_MINE_SPLIT_CONFIG
from aftersales_agent.data.generator import _build_split
from aftersales_agent.sandbox.db import SandboxManager


def audit_dpo_mine_zero_leakage(data_dir: str | Path = "data") -> dict[str, Any]:
    """Verify strict zero overlap between dpo_mine and train/val/test."""
    base = Path(data_dir)
    splits = ("dpo_mine", "train", "val", "test")
    sets_by_split: dict[str, dict[str, set[str]]] = {}

    for sp in splits:
        sb = SandboxManager.from_baseline_file(base / f"sandbox_{sp}.sqlite")
        users = {r["user_id"] for r in sb.fetch_all("SELECT user_id FROM user_risk_profiles")}
        orders = {r["order_id"] for r in sb.fetch_all("SELECT order_id FROM orders")}
        sub_orders = {r["sub_order_id"] for r in sb.fetch_all("SELECT sub_order_id FROM order_items")}
        skus = {r["sku_id"] for r in sb.fetch_all("SELECT DISTINCT sku_id FROM sku_inventory")}
        products = {r["product_name"] for r in sb.fetch_all("SELECT DISTINCT product_name FROM order_items")}
        unit_prices = {str(r["unit_price"]) for r in sb.fetch_all("SELECT DISTINCT unit_price FROM order_items")}
        policies = {r["policy_version"] for r in sb.fetch_all("SELECT DISTINCT policy_version FROM policies")}
        sb.close()

        lines = (base / f"{sp}_cases.jsonl").read_text(encoding="utf-8").strip().splitlines()
        archetypes = {json.loads(line)["metadata"]["archetype"] for line in lines}
        sets_by_split[sp] = {
            "users": users,
            "orders": orders,
            "sub_orders": sub_orders,
            "skus": skus,
            "products": products,
            "unit_prices": unit_prices,
            "policies": policies,
            "archetypes": archetypes,
        }

    for field_name in ("users", "orders", "sub_orders", "skus", "products", "unit_prices"):
        for other in ("train", "val", "test"):
            overlap = sets_by_split["dpo_mine"][field_name] & sets_by_split[other][field_name]
            if overlap:
                raise AssertionError(
                    f"DPO_MINE LEAKAGE in {field_name} with {other}: {sorted(overlap)[:5]}"
                )

    leaked_v3 = sets_by_split["dpo_mine"]["policies"] & {"POL-v3.0", "POL-v3.1"}
    if leaked_v3:
        raise AssertionError(f"Unseen policy versions leaked into dpo_mine: {leaked_v3}")

    test_only_archetypes = {
        "C8_TEST_COMPOUND_3ITEM_SPLIT",
        "C9_TEST_COMPOUND_PP_AND_CONFLICT",
        "E12_TEST_COMPOUND_OOS_AND_EXCLUDED_PP",
    }
    leaked_arch = sets_by_split["dpo_mine"]["archetypes"] & test_only_archetypes
    if leaked_arch:
        raise AssertionError(f"Test-only compound archetypes leaked into dpo_mine: {leaked_arch}")

    return {
        "status": "PASSED_ZERO_LEAKAGE_AUDIT",
        "dpo_mine_counts": {k: len(v) for k, v in sets_by_split["dpo_mine"].items()},
        "dpo_mine_policies": sorted(sets_by_split["dpo_mine"]["policies"]),
        "overlap_with_test": {
            field_name: len(sets_by_split["dpo_mine"][field_name] & sets_by_split["test"][field_name])
            for field_name in ("users", "orders", "sub_orders", "skus", "products", "unit_prices")
        },
        "v3_policy_count_in_dpo_mine": 0,
        "test_only_archetype_count_in_dpo_mine": 0,
    }


def main() -> None:
    eval_cfg = load_eval_config()
    out_dir = Path("data")
    summary = _build_split(DPO_MINE_SPLIT_CONFIG, eval_cfg, out_dir)
    audit = audit_dpo_mine_zero_leakage(out_dir)
    manifest = {"dpo_mine": summary, "anti_leakage_audit": audit}
    (out_dir / "dpo_mine_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

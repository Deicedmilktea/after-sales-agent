"""Validate and apply JDDC-style colloquial buyer rewrites with strict entity preservation.

Guarantees that colloquial rewriting NEVER alters:
  - order_id (exact match; and NO invented order_id on E2_MISSING_ORDER_KEY)
  - target_spec (exact match on exchange cases)
  - core request intent cues (no silent semantic drift)
Also synchronizes the rewritten user message into <split>_oracle_sft.jsonl cleanly.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ORDER_ID_RE = re.compile(r"ORD_[A-Z0-9_]+")


def validate_rewrite(case_obj: dict[str, Any], rewritten: str) -> tuple[bool, list[str]]:
    errors: list[str] = []
    text = rewritten.strip()
    if len(text) < 10 or len(text) > 260:
        errors.append(f"length_out_of_range({len(text)})")

    entities = case_obj.get("metadata", {}).get("entities", {})
    archetype = case_obj.get("metadata", {}).get("archetype", "")
    req_order_id = entities.get("order_id")
    found_orders = set(ORDER_ID_RE.findall(text))

    if archetype == "E2_MISSING_ORDER_KEY":
        if found_orders:
            errors.append(f"invented_order_id_on_missing_key={sorted(found_orders)}")
    elif req_order_id:
        if req_order_id not in text:
            errors.append(f"missing_order_id={req_order_id}")
        extra_orders = found_orders - {req_order_id}
        if extra_orders:
            errors.append(f"hallucinated_extra_order_ids={sorted(extra_orders)}")

    target_spec = entities.get("target_spec")
    if target_spec and target_spec not in text:
        errors.append(f"missing_target_spec={target_spec}")

    # Anti-leakage: buyer query must NEVER leak hidden Oracle answers/rules
    leaked_phrases = ("一个能退一个不能退", "不参与活动", "属于排除", "POL-v", "扣回", "高危风控", "命中冲突")
    for lp in leaked_phrases:
        if lp in text:
            errors.append(f"leaked_hidden_answer={lp}")

    # Check intent cues by archetype family
    if archetype in ("B4_EXCHANGE_IN_STOCK", "E8_EXCHANGE_OUT_OF_STOCK", "C5_MIXED_EXCHANGE_AND_PP", "C6_MIXED_RETURN_AND_EXCHANGE", "C7_MIXED_3ITEM_ALL_THREE", "E12_TEST_COMPOUND_OOS_AND_EXCLUDED_PP") and not any(
        k in text for k in ("换", "尺码", "码", "规格")
    ):
        errors.append("missing_exchange_intent")
    if archetype in ("B5_PRICE_PROTECT_ELIGIBLE", "B6_LEGACY_OR_NEW_VERSION_POLICY", "E7_EXCLUDED_PROMOTION_PP", "C5_MIXED_EXCHANGE_AND_PP", "C7_MIXED_3ITEM_ALL_THREE", "C8_TEST_COMPOUND_3ITEM_SPLIT", "C9_TEST_COMPOUND_PP_AND_CONFLICT", "E12_TEST_COMPOUND_OOS_AND_EXCLUDED_PP") and not any(
        k in text for k in ("价保", "降价", "差价", "补差", "便宜")
    ):
        errors.append("missing_price_protection_intent")
    if archetype in ("B1_NO_REASON_INSURED", "B2_NO_REASON_BUYER_FREIGHT", "C3_PROMO_FULL_RETURN", "C4_SPLIT_ELIGIBLE_AND_INELIGIBLE", "E6_CATEGORY_OR_OPENED_EXCLUDED") and not any(
        k in text for k in ("退货", "退了", "退款", "无理由", "不想要")
    ):
        errors.append("missing_return_intent")
    if archetype == "E9_HIGH_RISK_ONLY_REFUND" and not any(
        k in text for k in ("仅退款", "不退货", "直接退钱", "只退款")
    ):
        errors.append("missing_only_refund_intent")
    if archetype in ("B3_QUALITY_RETURN_VALID", "E4_MISSING_OR_BLURRY_EVIDENCE", "E10_POLICY_CONFLICT", "C6_MIXED_RETURN_AND_EXCHANGE", "C7_MIXED_3ITEM_ALL_THREE", "C9_TEST_COMPOUND_PP_AND_CONFLICT") and not any(
        k in text for k in ("质量", "坏", "破", "裂", "瑕疵", "故障", "划痕", "发错", "断连", "问题", "不能用", "充不了", "漏", "开线", "拉链", "污渍", "脱胶", "杂音", "开机", "按出", "失灵", "变质", "腐烂")
    ):
        errors.append("missing_quality_defect_intent")

    return len(errors) == 0, errors


def apply_rewrites(data_dir: Path, rewrites_dir: Path) -> dict[str, Any]:
    rewrites: dict[str, str] = {}
    for path in sorted(rewrites_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "case_id" in obj and "rewritten_query" in obj:
                rewrites[str(obj["case_id"])] = str(obj["rewritten_query"]).strip()

    report: dict[str, Any] = {"loaded_rewrites": len(rewrites), "splits": {}}
    for split in ("train", "val", "test"):
        cases_path = data_dir / f"{split}_cases.jsonl"
        oracle_path = data_dir / f"{split}_oracle_sft.jsonl"
        cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        oracles = [json.loads(line) for line in oracle_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        oracle_by_id = {o["case_id"]: o for o in oracles}

        applied = 0
        fallback = 0
        failures: list[dict[str, Any]] = []

        for c in cases:
            cid = c["case_id"]
            if "canonical_query" not in c.get("metadata", {}):
                c.setdefault("metadata", {})["canonical_query"] = c["user_query"]
            cand = rewrites.get(cid)
            if cand is None:
                fallback += 1
                continue
            ok, errs = validate_rewrite(c, cand)
            if ok:
                c["user_query"] = cand
                c["metadata"]["colloquial_rewritten"] = True
                if cid in oracle_by_id:
                    for msg in oracle_by_id[cid]["messages"]:
                        if msg.get("role") == "user":
                            msg["content"] = cand
                            break
                applied += 1
            else:
                fallback += 1
                failures.append({"case_id": cid, "errors": errs, "candidate": cand})

        cases_path.write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n",
            encoding="utf-8",
        )
        oracle_path.write_text(
            "\n".join(json.dumps(o, ensure_ascii=False) for o in oracles) + "\n",
            encoding="utf-8",
        )
        report["splits"][split] = {
            "total": len(cases),
            "applied": applied,
            "fallback": fallback,
            "failures_sample": failures[:10],
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate & apply colloquial query rewrites.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--rewrites-dir", default="data/rewrites")
    args = parser.parse_args()
    rep = apply_rewrites(Path(args.data_dir), Path(args.rewrites_dir))
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

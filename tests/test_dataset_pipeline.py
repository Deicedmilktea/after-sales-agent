"""Gate-3 Tests: 700-case generation, 100% Oracle self-consistency, and strict anti-leakage audit."""

from __future__ import annotations

from pathlib import Path

from aftersales_agent.data import generate_all_splits


def test_generate_700_cases_and_anti_leakage(tmp_path: Path) -> None:
    manifest = generate_all_splits(out_dir=tmp_path)

    assert manifest["splits"]["train"]["total"] == 250
    assert manifest["splits"]["train"]["basic"] == 80
    assert manifest["splits"]["train"]["cross_tool"] == 90
    assert manifest["splits"]["train"]["exception"] == 80
    assert manifest["splits"]["train"]["oracle_pass"] == 250

    assert manifest["splits"]["val"]["total"] == 50
    assert manifest["splits"]["val"]["oracle_pass"] == 50

    assert manifest["splits"]["test"]["total"] == 400
    assert manifest["splits"]["test"]["basic"] == 120
    assert manifest["splits"]["test"]["cross_tool"] == 160
    assert manifest["splits"]["test"]["exception"] == 120
    assert manifest["splits"]["test"]["oracle_pass"] == 400

    audit = manifest["anti_leakage_audit"]
    assert audit["status"] == "PASSED_ALL_ANTI_LEAKAGE_CHECKS"
    assert audit["test_only_policies"] == ["POL-v3.0", "POL-v3.1"]
    assert len(audit["test_only_archetypes"]) == 3

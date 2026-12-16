"""Tests for scripts/build_milp_optimality_audit_v2.py (WS-C)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("igraph")

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = REPO_ROOT / "results/milp_optimality_audit_v2.json"

sys.path.insert(0, str(REPO_ROOT / "scripts"))


@pytest.fixture(scope="module")
def built_records():
    import build_milp_optimality_audit_v2 as builder

    audit_rows = json.loads(builder.AUDIT_JSON_PATH.read_text())
    codes_to_audit = builder._load_codes_to_audit(builder.AUDIT_SOURCE_PATH)
    return builder.build_records(audit_rows, codes_to_audit)


def test_joins_all_four_labels(built_records):
    assert len(built_records) == 4
    assert len({r["label"] for r in built_records}) == 4


def test_digests_are_unique_64_char_hex(built_records):
    digests = [r["canonical_digest"] for r in built_records]
    assert len(set(digests)) == len(digests)
    for d in digests:
        assert len(d) == 64
        assert all(c in "0123456789abcdef" for c in d)


def test_all_optimal_maps_to_exact_milp_audit(built_records):
    for r in built_records:
        if r["all_optimal"]:
            assert r["distance_certainty"] == "exact"
            assert r["distance_method"] == "milp_audit"
        else:
            assert r["distance_certainty"] == "upper_bound"
            assert r["distance_method"] == "milp"


def test_known_incumbent_row_is_the_360_16_14_code(built_records):
    incumbents = [r for r in built_records if not r["all_optimal"]]
    assert len(incumbents) == 1
    assert incumbents[0]["label"] == "[[360,16,14]] at (15,12)"
    assert incumbents[0]["n"] == 360 and incumbents[0]["k"] == 16


def test_mismatched_label_fails_closed():
    import build_milp_optimality_audit_v2 as builder

    audit_rows = [{
        "label": "not a real label", "n": 1, "k": 1, "d": 1,
        "d_x": 1, "d_z": 1, "expected_d": 1, "match": True,
        "all_optimal": True, "logicals_total": 0, "logicals_optimal": 0,
        "logicals_incumbent": 0, "total_time_s": 0.0, "timeout_per_logical": 1,
    }]
    codes_to_audit = builder._load_codes_to_audit(builder.AUDIT_SOURCE_PATH)
    with pytest.raises(ValueError, match="no matching entry"):
        builder.build_records(audit_rows, codes_to_audit)


def test_recomputed_nk_mismatch_fails_closed():
    import build_milp_optimality_audit_v2 as builder

    audit_rows = [{
        "label": "[[144,12,12]] gross code (control)",
        "n": 999, "k": 999, "d": 12, "d_x": 12, "d_z": 12,
        "expected_d": 12, "match": True, "all_optimal": True,
        "logicals_total": 24, "logicals_optimal": 24, "logicals_incumbent": 0,
        "total_time_s": 1.0, "timeout_per_logical": 300,
    }]
    codes_to_audit = builder._load_codes_to_audit(builder.AUDIT_SOURCE_PATH)
    with pytest.raises(ValueError, match="does not match audit row"):
        builder.build_records(audit_rows, codes_to_audit)


@pytest.mark.skipif(not OUTPUT_PATH.exists(), reason="results/milp_optimality_audit_v2.json not present")
def test_output_file_matches_fresh_build(built_records):
    data = json.loads(OUTPUT_PATH.read_text())
    assert data["schema_version"] == "milp-optimality-audit-v2"
    assert len(data["records"]) == 4
    assert len(data["source_files"]) == 2
    persisted_by_label = {r["label"]: r for r in data["records"]}
    for r in built_records:
        assert persisted_by_label[r["label"]]["canonical_digest"] == r["canonical_digest"]

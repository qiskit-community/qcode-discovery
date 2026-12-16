"""Tests for scripts/build_catalogue_manifest.py (WS-C)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("igraph")

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = REPO_ROOT / "results/catalogue_manifest.json"

sys.path.insert(0, str(REPO_ROOT / "scripts"))


@pytest.fixture(scope="module")
def manifest():
    import build_catalogue_manifest as builder

    return builder.build_manifest_core_only()


def test_counts_match_plan_exactly(manifest):
    counts = manifest["counts"]
    assert counts["css_classes"] == 99
    assert counts["css_novel_classes"] == 97
    assert counts["css_bravyi_rediscoveries"] == 2
    assert counts["pbb_classes"] == 368
    assert counts["by_distance_certainty"] == {"exact": 328, "upper_bound": 139, "reported": 0}
    assert counts["by_distance_method"] == {
        "bposd": 35, "exact_w6": 101,
        "low_weight_exhaustive": 8, "milp": 283, "milp_audit": 35, "structural": 5,
    }


def test_css_distance_breakdown_matches_plan(manifest):
    css = [r for r in manifest["records"] if r["family"] == "css"]
    assert len(css) == 99
    by_method = {}
    for r in css:
        key = (r["distance_certainty"], r["distance_method"])
        by_method[key] = by_method.get(key, 0) + 1
    assert by_method == {
        ("exact", "milp"): 34,
        ("exact", "low_weight_exhaustive"): 8,
        ("exact", "milp_audit"): 35,
        ("upper_bound", "milp"): 17,
        ("upper_bound", "structural"): 5,
    }


def test_record_count_is_99_plus_368(manifest):
    assert len(manifest["records"]) == 99 + 368


def test_no_duplicate_or_null_code_id(manifest):
    ids = [r["code_id"] for r in manifest["records"]]
    assert len(set(ids)) == len(ids)
    assert all(ids)


def test_no_digest_shared_between_css_and_pbb(manifest):
    css_digests = {r["canonical_digest"] for r in manifest["records"] if r["family"] == "css"}
    pbb_digests = {r["canonical_digest"] for r in manifest["records"] if r["family"] == "pbb"}
    assert not (css_digests & pbb_digests)


def test_every_digest_is_64_char_hex(manifest):
    for r in manifest["records"]:
        d = r["canonical_digest"]
        assert len(d) == 64
        assert all(c in "0123456789abcdef" for c in d)


def test_no_reported_row_is_marked_exact(manifest):
    for r in manifest["records"]:
        if r["distance_certainty"] == "reported":
            assert r["distance_method"] == "legacy_table"
            assert r["exact_fom"] is None


def test_exact_rows_have_exact_fom_and_no_ceiling(manifest):
    for r in manifest["records"]:
        if r["distance_certainty"] == "exact":
            assert r["exact_fom"] is not None
            assert r["fom_ceiling"] is None


def test_upper_bound_rows_have_ceiling_and_no_exact_fom(manifest):
    for r in manifest["records"]:
        if r["distance_certainty"] == "upper_bound":
            assert r["fom_ceiling"] is not None
            assert r["exact_fom"] is None


def test_bravyi_rediscoveries_are_the_expected_two_classes(manifest):
    rediscovered = sorted(
        (r["n"], r["k"], r["distance_value"], r["label"])
        for r in manifest["records"] if r["family"] == "css" and r["is_bravyi_rediscovery"]
    )
    assert len(rediscovered) == 2
    ns = {r[0] for r in rediscovered}
    assert ns == {144, 360}


def test_pbb_records_have_no_bravyi_rediscovery(manifest):
    assert all(not r["is_bravyi_rediscovery"] for r in manifest["records"] if r["family"] == "pbb")


def test_css_representations_sorted_and_primary_is_first(manifest):
    for r in manifest["records"]:
        if r["family"] != "css":
            continue
        reps = r["representations"]
        keys = [(rep["ell"], rep["m"], tuple(map(tuple, rep["A_terms"])), tuple(map(tuple, rep["B_terms"])),
                  rep["source_path"], rep["source_row"]) for rep in reps]
        assert keys == sorted(keys)
        assert r["primary_representation"] == reps[0]


def test_manifest_has_no_generated_at_timestamp(manifest):
    assert "generated_at" not in manifest
    for r in manifest["records"]:
        assert "generated_at" not in r


def test_final_mode_raises_missing_prerequisites(monkeypatch):
    import build_catalogue_manifest as builder

    missing = REPO_ROOT / "results/does_not_exist_ws0.jsonl"
    monkeypatch.setattr(builder, "EXTENSION_VERIFIED_PATH", missing)
    with pytest.raises(FileNotFoundError, match="WS-A/WS0"):
        builder.build_manifest_final()


@pytest.mark.skipif(not OUTPUT_PATH.exists(), reason="results/catalogue_manifest.json not present")
def test_output_file_matches_fresh_build_of_its_own_mode():
    """results/catalogue_manifest.json may be checked in as core-only (pre-WS0)
    or final (post-WS0); either is legitimate, so this compares against a
    fresh build of whichever mode the file itself declares."""
    import build_catalogue_manifest as builder

    data = json.loads(OUTPUT_PATH.read_text())
    assert data["schema_version"] == "catalogue-manifest-v1"
    fresh = builder.build_manifest_core_only() if data["mode"] == "core-only" else builder.build_manifest_final()
    assert data["mode"] == fresh["mode"]
    assert data["counts"] == fresh["counts"]
    assert len(data["records"]) == len(fresh["records"])


def test_rebuild_is_byte_identical(tmp_path):
    import build_catalogue_manifest as builder

    m1 = builder.build_manifest_core_only()
    m2 = builder.build_manifest_core_only()
    assert json.dumps(m1, sort_keys=True) == json.dumps(m2, sort_keys=True)


# ---------------------------------------------------------------------------
# --final mode (WS-D): merges results/verified_extension.jsonl (WS0) and
# results/preverified_css_promotions.jsonl (WS-A) into the core manifest.
# Requires build_candidate_list.py's newer schema (ell/m/A_terms/B_terms on
# promotion rows) -- skipped if that hasn't been rebuilt yet.
# ---------------------------------------------------------------------------

def _final_mode_ready() -> bool:
    import build_catalogue_manifest as builder

    if not (builder.EXTENSION_VERIFIED_PATH.exists() and builder.EXTENSION_PROMOTIONS_PATH.exists()):
        return False
    lines = [l for l in builder.EXTENSION_PROMOTIONS_PATH.read_text().splitlines() if l.strip()]
    rows = [json.loads(l) for l in lines]
    return all("ell" in r and "A_terms" in r for r in rows)


pytestmark_final = pytest.mark.skipif(
    not _final_mode_ready(), reason="preverified_css_promotions.jsonl lacks ell/A_terms (WS-A rebuild not done)"
)


@pytest.fixture(scope="module")
def final_manifest():
    import build_catalogue_manifest as builder

    return builder.build_manifest_final()


@pytestmark_final
def test_final_mode_core_counts_unchanged(final_manifest):
    core = [r for r in final_manifest["records"] if r["origin"] == "published_core"]
    assert sum(1 for r in core if r["family"] == "css") == 99
    assert sum(1 for r in core if r["family"] == "pbb") == 368


@pytestmark_final
def test_final_mode_extension_counts_match_ws_reports(final_manifest):
    counts = final_manifest["counts"]
    assert counts["extension_css_classes"] == 23
    assert counts["extension_pbb_classes"] == 681
    assert counts["extension_by_subtype"] == {"campaign_verified": 684, "pre_verified_css": 20}


@pytestmark_final
def test_final_mode_record_count_is_core_plus_extension(final_manifest):
    assert len(final_manifest["records"]) == (99 + 368) + (23 + 681)


@pytestmark_final
def test_final_mode_no_digest_collisions(final_manifest):
    digests = [r["canonical_digest"] for r in final_manifest["records"]]
    assert len(set(digests)) == len(digests)


@pytestmark_final
def test_final_mode_extension_records_have_origin_and_subtype(final_manifest):
    for r in final_manifest["records"]:
        if r["origin"] == "verified_extension":
            assert r["subtype"] in ("campaign_verified", "pre_verified_css")
            assert r["primary_representation"]["is_published"] is False


def test_untrusted_flag_follows_the_pbb_trust_level(manifest):
    pbb = [r for r in manifest["records"] if r["family"] == "pbb"]
    assert all(r["untrusted"] == (r["trust_level"] in ("PARTIAL", "UNTRUSTED")) for r in pbb)
    assert sum(r["untrusted"] for r in pbb) == 7


def test_distance_evidence_fields_never_promote_a_ceiling(manifest):
    for r in manifest["records"]:
        if r["distance_certainty"] == "exact":
            assert r["exact_distance"] == r["upper_bound"] == r["rigorous_lower_bound"] == r["distance_value"]
        elif r["distance_certainty"] == "upper_bound":
            assert r["exact_distance"] is None and r["rigorous_lower_bound"] is None
            assert r["upper_bound"] == r["distance_value"]
        else:
            assert r["exact_distance"] is r["upper_bound"] is r["rigorous_lower_bound"] is None
        assert r["reported_distance"] is not None


def test_core_pbb_records_carry_the_legacy_hash_bridge(manifest):
    compat = json.loads((REPO_ROOT / "results/legacy_hash_compat.json").read_text())
    legacy = {e["canonical_digest_noncss"]: e["legacy_bliss_hash"] for e in compat["records"]}
    pbb = [r for r in manifest["records"] if r["family"] == "pbb"]
    assert {r["canonical_digest"]: r["legacy_bliss_hash"] for r in pbb} == legacy


@pytestmark_final
def test_final_mode_extension_records_carry_provenance_novelty_and_witness(final_manifest):
    ext = [r for r in final_manifest["records"] if r["origin"] == "verified_extension"]
    for r in ext:
        assert r["campaigns"] and r["campaign_provenance"]["num_tuples"] >= 1
        assert r["primary_representation"]["campaigns"] == r["campaigns"]
        assert r["novelty"]["outcome"] == "new_to_v1_core"
        assert r["witness"]["x"] is not None and r["witness"]["z"] is not None
        assert r["distance_method"] in ("milp", "bposd")
        if r["distance_method"] == "bposd":
            assert r["distance_certainty"] == "upper_bound"
    assert final_manifest["counts"]["ws0_excluded_by_state"] == {
        "css": {"unresolved": 0, "permanent_error": 0},
        "pbb": {"unresolved": 0, "permanent_error": 0},
    }


@pytestmark_final
def test_a_rejected_witness_aborts_the_build():
    import build_catalogue_manifest as builder
    from evaluation.bb_code import build_bb_code

    row = json.loads(builder.EXTENSION_PROMOTIONS_PATH.read_text().splitlines()[0])
    code = build_bb_code(row["ell"], row["m"], [tuple(t) for t in row["A_terms"]], [tuple(t) for t in row["B_terms"]])
    builder._validated_witness_fields(code, row["digest"], row["witness"], row["d"], "test")
    bad = {"x": [0] * len(row["witness"]["x"]), "z": [0] * len(row["witness"]["z"])}
    with pytest.raises(ValueError, match="witness rejected"):
        builder._validated_witness_fields(code, row["digest"], bad, row["d"], "test")


@pytestmark_final
def test_an_unaccounted_ledger_row_aborts_the_build(final_manifest, tmp_path, monkeypatch):
    import build_catalogue_manifest as builder

    ledger = builder._load_jsonl(builder.VERIFICATION_LEDGER_PATH)
    ledger.append(dict(ledger[0], digest="f" * 64, verification_state="pending"))
    path = tmp_path / "ledger.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in ledger))
    monkeypatch.setattr(builder, "VERIFICATION_LEDGER_PATH", path)
    ext = [r for r in final_manifest["records"] if r["origin"] == "verified_extension"]
    with pytest.raises(ValueError, match="neither promoted nor"):
        builder.check_extension_counts_against_ws_reports(ext)


@pytestmark_final
def test_final_mode_rebuild_is_byte_identical():
    import build_catalogue_manifest as builder

    m1 = builder.build_manifest_final()
    m2 = builder.build_manifest_final()
    assert json.dumps(m1, sort_keys=True) == json.dumps(m2, sort_keys=True)


# ---------------------------------------------------------------------------
# P2-c: audit_v2 vs Campaign 4 precedence. Synthetic sources over the gross
# code, so the precedence rule is tested apart from the on-disk data.
# ---------------------------------------------------------------------------

_GROSS = {"ell": 6, "m": 6, "A_terms": [[3, 0], [0, 1], [0, 2]], "B_terms": [[0, 3], [1, 0], [2, 0]]}


def _gross_digest():
    from evaluation.bb_code import build_bb_code
    from evaluation.tanner_equivalence import canonical_digest

    code = build_bb_code(6, 6, [tuple(t) for t in _GROSS["A_terms"]], [tuple(t) for t in _GROSS["B_terms"]])
    return canonical_digest(code)


def _precedence_sources(tmp_path, monkeypatch, audit, campaign4_rows):
    import build_catalogue_manifest as builder

    digest = _gross_digest()
    records = [] if audit is None else [dict(audit, canonical_digest=digest)]
    audit_path = tmp_path / "audit_v2.json"
    audit_path.write_text(json.dumps({"records": records}))
    c4_path = tmp_path / "campaign4.jsonl"
    c4_path.write_text("".join(json.dumps(dict(_GROSS, **row)) + "\n" for row in campaign4_rows))
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    monkeypatch.setattr(builder, "AUDIT_V2_PATH", audit_path)
    monkeypatch.setattr(builder, "CAMPAIGN4_PATH", c4_path)
    monkeypatch.setattr(builder, "CAMPAIGN4_REVERIFIED_PATH", empty)
    monkeypatch.setattr(builder, "REPORTED_CSS_AUDIT_PATH", empty)
    monkeypatch.setattr(builder, "EXPECTED_STRUCTURAL_WITNESSES", 0)
    monkeypatch.setattr(builder, "EXPECTED_REPORTED_CSS_AUDIT_CLASSES", 0)
    return builder, digest


_C4_EXACT_12 = {"stage": "milp_exact", "d": 12, "milp_details": {"exact": True}}
_C4_INCUMBENT_14 = {"stage": "milp_incumbent", "d": 14, "milp_details": {"exact": False}}


def test_campaign4_exact_wins_over_an_audit_upper_bound(tmp_path, monkeypatch):
    audit = {"distance_certainty": "upper_bound", "distance_method": "milp", "d": 14}
    builder, digest = _precedence_sources(tmp_path, monkeypatch, audit, [_C4_EXACT_12])
    ev = builder.build_css_distance_evidence({digest})[digest]
    assert (ev["distance_certainty"], ev["d"], ev["evidence_source"]) == (
        "exact", 12, "campaign4_milp_verified+reverified"
    )


def test_audit_exact_wins_over_a_campaign4_upper_bound(tmp_path, monkeypatch):
    audit = {"distance_certainty": "exact", "distance_method": "milp", "d": 12}
    builder, digest = _precedence_sources(tmp_path, monkeypatch, audit, [_C4_INCUMBENT_14])
    ev = builder.build_css_distance_evidence({digest})[digest]
    assert (ev["distance_certainty"], ev["d"], ev["evidence_source"]) == ("exact", 12, "milp_optimality_audit_v2")


_C4_INCUMBENT_12 = {"stage": "milp_incumbent", "d": 12, "milp_details": {"exact": False}}


def test_tighter_campaign4_upper_bound_wins_over_a_looser_audit_one(tmp_path, monkeypatch):
    audit = {"distance_certainty": "upper_bound", "distance_method": "milp", "d": 14}
    builder, digest = _precedence_sources(tmp_path, monkeypatch, audit, [_C4_INCUMBENT_12])
    ev = builder.build_css_distance_evidence({digest})[digest]
    assert (ev["distance_certainty"], ev["d"], ev["evidence_source"]) == (
        "upper_bound", 12, "campaign4_milp_verified+reverified"
    )


@pytest.mark.parametrize("audit_d", [12, 13])
def test_audit_upper_bound_wins_when_tightest_or_tied(tmp_path, monkeypatch, audit_d):
    audit = {"distance_certainty": "upper_bound", "distance_method": "milp", "d": audit_d}
    builder, digest = _precedence_sources(
        tmp_path, monkeypatch, audit, [_C4_INCUMBENT_14] + ([_C4_INCUMBENT_12] if audit_d == 12 else []),
    )
    ev = builder.build_css_distance_evidence({digest})[digest]
    assert (ev["distance_certainty"], ev["d"], ev["evidence_source"]) == (
        "upper_bound", audit_d, "milp_optimality_audit_v2"
    )


def test_disagreeing_exact_values_abort(tmp_path, monkeypatch):
    audit = {"distance_certainty": "exact", "distance_method": "milp", "d": 10}
    builder, digest = _precedence_sources(tmp_path, monkeypatch, audit, [_C4_EXACT_12])
    with pytest.raises(ValueError, match="disagreeing exact d"):
        builder.build_css_distance_evidence({digest})


def test_an_upper_bound_below_the_exact_value_aborts(tmp_path, monkeypatch):
    audit = {"distance_certainty": "upper_bound", "distance_method": "milp", "d": 10}
    builder, digest = _precedence_sources(tmp_path, monkeypatch, audit, [_C4_EXACT_12])
    with pytest.raises(ValueError, match="upper bound 10 is below the exact d=12"):
        builder.build_css_distance_evidence({digest})


# ---------------------------------------------------------------------------
# P1-c: --lc-input builds the final records without gate 3, so the LC audit
# can run before --final (which runs gate 3).
# ---------------------------------------------------------------------------

def test_lc_input_mode_skips_gate3_and_writes_the_lc_input_path(tmp_path, monkeypatch):
    import build_catalogue_manifest as builder

    calls = []
    monkeypatch.setattr(builder, "build_manifest_final",
                        lambda check_lc=True: calls.append(check_lc) or {"mode": "final_pending_lc", "counts": {}, "records": []})
    monkeypatch.setattr(builder, "LC_INPUT_PATH", tmp_path / "lc_input.json")
    monkeypatch.setattr(builder, "OUTPUT_PATH", tmp_path / "final.json")
    monkeypatch.setattr(sys, "argv", ["build_catalogue_manifest.py", "--lc-input"])
    builder.main()
    assert calls == [False]
    assert json.loads((tmp_path / "lc_input.json").read_text())["mode"] == "final_pending_lc"
    assert not (tmp_path / "final.json").exists()


def test_final_mode_runs_gate3_on_the_manifest_it_builds(monkeypatch):
    import build_catalogue_manifest as builder
    import verify_ws0_gates

    if not _final_mode_ready():
        pytest.skip("final-mode inputs not present")
    seen = []
    monkeypatch.setattr(verify_ws0_gates, "check_gate3_lc_digest_set", lambda manifest=None: seen.append(manifest))
    manifest = builder.build_manifest_final()
    assert manifest["mode"] == "final"
    assert seen == [manifest]

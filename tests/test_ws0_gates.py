"""Tests for scripts/verify_ws0_gates.py (WS-D gates 1-4).

Runs each gate against the frozen WS0/WS-A artifacts on disk. Skipped
wholesale if those artifacts aren't present (fresh checkout before WS0 runs).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

pytest.importorskip("igraph")

pytestmark = pytest.mark.skipif(
    not (REPO_ROOT / "results/verification_ledger.jsonl").exists(),
    reason="results/verification_ledger.jsonl not present (WS0 not yet run)",
)


def test_gate1_pool_ledger_summary():
    import verify_ws0_gates as gates

    gates.check_gate1_pool_ledger_summary()


def _write_plan(tmp_path, plan):
    import json

    path = tmp_path / "verification_resource_plan.json"
    path.write_text(json.dumps(plan))
    return path


def test_recomputed_hash_rejects_a_declared_hash_that_does_not_recompute(tmp_path, monkeypatch):
    import verify_candidate_pool as vcp
    import verify_ws0_gates as gates

    config = vcp.solver_protocol_config()
    good = vcp.compute_protocol_hash(config)
    monkeypatch.setattr(gates, "RESOURCE_PLAN_PATH",
                        _write_plan(tmp_path, {"protocol_hash": good, "solver_config": config}))
    assert gates._recomputed_protocol_hash({"protocol_hash": good, "solver_config": config}) == good

    stale = {"protocol_hash": "0" * 64, "solver_config": config}
    monkeypatch.setattr(gates, "RESOURCE_PLAN_PATH", _write_plan(tmp_path, stale))
    with pytest.raises(ValueError, match="protocol_hash mismatch"):
        gates._recomputed_protocol_hash(stale)


def test_recomputed_hash_requires_a_persisted_solver_config(tmp_path, monkeypatch):
    import verify_ws0_gates as gates

    monkeypatch.setattr(gates, "RESOURCE_PLAN_PATH", _write_plan(tmp_path, {"protocol_hash": "x"}))
    with pytest.raises(ValueError, match="no persisted solver_config"):
        gates._recomputed_protocol_hash({"protocol_hash": "x"})


def test_gate2_promotion_predicate():
    import verify_ws0_gates as gates

    gates.check_gate2_promotion_predicate()


def test_gate4_preverified_css():
    import verify_ws0_gates as gates

    gates.check_gate4_preverified_css()


def test_gate3_lc_digest_set():
    import verify_ws0_gates as gates

    if not gates.lc_artifacts_present():
        pytest.skip("run_lc_analysis.py not yet run")
    gates.check_gate3_lc_digest_set()


def test_proved_css_rerun_flags_evidence_the_manifest_code_does_not_give():
    import json

    import verify_ws0_gates as gates

    if not (gates.lc_artifacts_present() and gates.MANIFEST_PATH.exists()):
        pytest.skip("LC artifacts or manifest not present")
    manifest = json.loads(gates.MANIFEST_PATH.read_text())
    records = {r["canonical_digest"]: r for r in manifest["records"] if r["family"] == "pbb"}
    row = next(r for r in gates._load_jsonl(gates.LC_AUDIT_PATH) if r["lc_conclusion"] == "proved_css")
    assert gates.proved_css_rerun_problems([row], records) == []

    tampered = json.loads(json.dumps(row))
    ev = tampered["lc_evidence"]["lc_nonuniform_is_hs_css"]
    ev["constraint_rank"] += 1
    assert gates.proved_css_rerun_problems([tampered], records) == [f"{row['canonical_digest'][:12]} lc_evidence"]

    # A row whose recorded code differs: the check runs on the manifest code.
    other = next(d for d, r in records.items() if r["n"] != row["n"])
    assert gates.proved_css_rerun_problems([row], {row["canonical_digest"]: records[other]}) != []


def test_gate3_fails_instead_of_skipping_when_lc_artifacts_are_missing(tmp_path, monkeypatch):
    import verify_ws0_gates as gates

    monkeypatch.setattr(gates, "LC_AUDIT_PATH", tmp_path / "missing.jsonl")
    with pytest.raises(FileNotFoundError, match="run_lc_analysis"):
        gates.check_gate3_lc_digest_set()


def test_manifest_pbb_digest_set_must_equal_the_independent_gate3_set():
    import verify_ws0_gates as gates

    core, promoted = gates.expected_lc_digests()
    records = [{"canonical_digest": d, "family": "pbb", "origin": "published_core"} for d in sorted(core)]
    records += [{"canonical_digest": d, "family": "pbb", "origin": "verified_extension"} for d in sorted(promoted)]
    gates.check_manifest_pbb_digest_set({"mode": "final", "records": records})

    with pytest.raises(ValueError, match="manifest PBB digest set"):
        gates.check_manifest_pbb_digest_set({"mode": "final", "records": records[:-1]})


def _ledger_and_hash():
    import json

    import verify_ws0_gates as gates

    summary = json.loads(gates.SUMMARY_PATH.read_text())
    return gates._load_jsonl(gates.LEDGER_PATH), summary["protocol_hash"]


def _write_index(tmp_path, index):
    import json

    path = tmp_path / "verification_attempts_index.json"
    path.write_text(json.dumps(index))
    return path


def test_shard_index_rejects_a_tampered_content_hash(tmp_path, monkeypatch):
    import json

    import verify_ws0_gates as gates

    ledger, protocol_hash = _ledger_and_hash()
    index = json.loads(gates.SHARD_INDEX_PATH.read_text())
    first = sorted(index["shards"])[0]
    index["shards"][first] = "0" * 64
    monkeypatch.setattr(gates, "SHARD_INDEX_PATH", _write_index(tmp_path, index))
    with pytest.raises(ValueError, match="content hash mismatch"):
        gates._check_shard_index(protocol_hash, ledger)


def test_shard_index_rejects_an_unindexed_shard(tmp_path, monkeypatch):
    import json

    import verify_ws0_gates as gates

    ledger, protocol_hash = _ledger_and_hash()
    index = json.loads(gates.SHARD_INDEX_PATH.read_text())
    del index["shards"][sorted(index["shards"])[0]]
    index["shard_count"] -= 1
    monkeypatch.setattr(gates, "SHARD_INDEX_PATH", _write_index(tmp_path, index))
    with pytest.raises(ValueError, match="on-disk shard set != shard index"):
        gates._check_shard_index(protocol_hash, ledger)


def test_ledger_must_account_for_every_attempt():
    import verify_ws0_gates as gates

    ledger, protocol_hash = _ledger_and_hash()
    bad = [dict(row) for row in ledger]
    bad[0]["num_attempts"] += 1
    with pytest.raises(ValueError, match="num_attempts"):
        gates._check_shard_index(protocol_hash, bad)


# ---------------------------------------------------------------------------
# P1-f: evidence binding. Synthetic rows, so these do not depend on the
# on-disk WS0 state.
# ---------------------------------------------------------------------------

_WITNESS = {"x": [1, 0, 0, 0], "z": [0, 1, 0, 0]}


def _milp_evidence(exact=True):
    details = {
        "exact": exact, "witness": dict(_WITNESS),
        "total_logicals": 2, "logicals_optimal": 2 if exact else 1, "logicals_incumbent": 0 if exact else 1,
    }
    return {
        "method": "compute_distance_milp_symplectic_evidence", "weight": 2, "witness": dict(_WITNESS),
        "certainty": "exact" if exact else "upper_bound",
        "solver_status": "optimal" if exact else "incumbent", "details": details,
    }


def test_evidence_problems_accepts_consistent_milp_evidence():
    import verify_ws0_gates as gates

    assert gates.evidence_problems(_milp_evidence(exact=True)) == []
    assert gates.evidence_problems(_milp_evidence(exact=False)) == []


def test_evidence_problems_rejects_an_incumbent_relabelled_exact():
    import verify_ws0_gates as gates

    ev = _milp_evidence(exact=False)
    ev["certainty"], ev["solver_status"] = "exact", "optimal"
    assert any("MILP details give 'upper_bound'" in p for p in gates.evidence_problems(ev))


def test_evidence_problems_rejects_exact_details_with_incumbent_logicals():
    import verify_ws0_gates as gates

    ev = _milp_evidence(exact=True)
    ev["details"]["logicals_incumbent"], ev["details"]["logicals_optimal"] = 1, 1
    problems = gates.evidence_problems(ev)
    assert any("logicals_incumbent=1" in p for p in problems)
    assert any("logicals_optimal=1" in p for p in problems)


def test_evidence_problems_rejects_a_witness_of_the_wrong_weight():
    import verify_ws0_gates as gates

    ev = _milp_evidence(exact=True)
    ev["weight"] = 3
    assert any("witness support 2 != weight 3" in p for p in gates.evidence_problems(ev))


def test_evidence_problems_rejects_a_mismatched_details_witness():
    import verify_ws0_gates as gates

    ev = _milp_evidence(exact=True)
    ev["details"]["witness"] = {"x": [0, 0, 1, 0], "z": [0, 0, 0, 1]}
    assert "MILP details witness != evidence witness" in gates.evidence_problems(ev)


def test_evidence_problems_rejects_exact_bposd_and_unknown_methods():
    import verify_ws0_gates as gates

    bposd = {"method": "estimate_distance_noncss_evidence", "weight": 2, "witness": dict(_WITNESS), "certainty": "exact"}
    assert any("BP-OSD evidence" in p for p in gates.evidence_problems(bposd))
    unknown = dict(bposd, method="guess", certainty="upper_bound")
    assert any("unrecognized evidence method" in p for p in gates.evidence_problems(unknown))
    assert gates.evidence_problems(None) == ["no selected_evidence"]


def _promotion_case(exact=True):
    details = {"exact": exact, "total_logicals": 2, "logicals_optimal": 2 if exact else 1,
               "logicals_incumbent": 0 if exact else 1}
    source = {"d": 2, "milp_details": details}
    row = {"milp_evidence_source": dict(details), "recorded_d": 2, "recorded_exact": exact,
           "d": 2, "witness": dict(_WITNESS)}
    return row, [source]


def test_promotion_evidence_problems_accepts_a_bound_promotion():
    import verify_ws0_gates as gates

    assert gates.promotion_evidence_problems(*_promotion_case(exact=True)) == []
    assert gates.promotion_evidence_problems(*_promotion_case(exact=False)) == []


def test_promotion_evidence_problems_rejects_a_flipped_recorded_exact():
    import verify_ws0_gates as gates

    row, sources = _promotion_case(exact=False)
    row["recorded_exact"] = True
    assert any("recorded_exact=True" in p for p in gates.promotion_evidence_problems(row, sources))


def test_promotion_evidence_problems_rejects_evidence_from_another_row():
    import verify_ws0_gates as gates

    row, sources = _promotion_case(exact=True)
    row["milp_evidence_source"]["total_logicals"] = 4
    assert "milp_evidence_source != the selected Campaign 4 milp_details" in gates.promotion_evidence_problems(row, sources)


def test_promotion_evidence_problems_rejects_disagreeing_exact_sources_and_bad_d():
    import verify_ws0_gates as gates

    row, sources = _promotion_case(exact=True)
    sources.append({"d": 3, "milp_details": dict(sources[0]["milp_details"])})
    assert any("disagree" in p for p in gates.promotion_evidence_problems(row, sources))

    row, sources = _promotion_case(exact=True)
    row["d"] = 1
    problems = gates.promotion_evidence_problems(row, sources)
    assert any("exact promotion has d=1" in p for p in problems)
    assert any("witness support 2 != d 1" in p for p in problems)

    assert gates.promotion_evidence_problems(row, [{"d": 2}]) == [
        "no Campaign 4 source row carries MILP evidence for this digest"
    ]

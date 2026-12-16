"""LC-recipe coverage of scripts/run_lc_analysis.py (v2) and
evaluation/clifford_equivalence.py.

Complements, and deliberately does not duplicate, tests/test_run_lc_analysis.py
(the counterexample-is-genuine fixture at ell=2,m=4; the Kleene-OR truth
table; lc_state completeness; the slow full-manifest recompute) and
tests/test_clifford_equivalence.py (the 36-gate transformation primitives,
Code #38's algebraic/group fixtures). This file instead:

  - Exercises all 36 uniform per-block Clifford assignments against real
    catalogue fixtures (not the synthetic _LC_A/_LC_B pair).
  - Exercises the non-uniform {I,S}/{H,HS} exact reduction
    (verify_uniform_reduction_exact) against a real known-CSS-equivalent
    PBB code (proved_css in the committed v2 audit) and a real
    known-not-found case.
  - Documents (does not "fix") the accepted non-uniform {SH,HSH} coverage
    gap.
  - Pins the real committed results/pbb_lc_audit_v2_summary.json counts.
  - Adds regression tests for the two bugs fixed by the v2 rewrite (commit
    "Rewrite LC-equivalence audit against manifest (WS-C)"), read directly
    from that commit's own description and confirmed against the current
    source of scripts/run_lc_analysis.py:
      (1) lc_nonuniform_is_hs_css must read
          verify_uniform_reduction_exact(...)["consistent"], never
          ["reduction_holds"] (a different, theorem-support question).
      (2) lc_uniform_36_css must use verify_lc_bruteforce(...)
          ["group_css_assignments"] (the full 6x6=36 uniform per-block
          grid), never the narrower is_lc_equivalent_css_group() helper
          (which only explores per-qubit {I,S} twists within block-1,
          holding block-2 fixed -- a strict sub-case of the full grid).

No mocking of the core LC-verification logic: every check below calls the
real evaluation.clifford_equivalence functions and scripts.run_lc_analysis's
real lc_worker, either on real catalogue fixtures or against the real
committed audit artifacts.
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_lc_analysis as lca  # noqa: E402

from evaluation.clifford_equivalence import (  # noqa: E402
    is_lc_equivalent_css_group,
    verify_lc_bruteforce,
    verify_uniform_reduction_exact,
)
from evaluation.pbb_code import build_pbb_code  # noqa: E402

AUDIT_PATH = REPO_ROOT / "results/pbb_lc_audit_v2.jsonl"
SUMMARY_PATH = REPO_ROOT / "results/pbb_lc_audit_v2_summary.json"
MANIFEST_PATH = REPO_ROOT / "results/catalogue_manifest.json"

pytestmark = pytest.mark.skipif(
    not (AUDIT_PATH.exists() and SUMMARY_PATH.exists() and MANIFEST_PATH.exists()),
    reason="LC audit v2 artifacts not present",
)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# --- Real fixtures pulled from the committed audit + manifest -----------
#
# Code #38 ([[36,4,6]]): the one PBB code the real committed audit proves
# CSS via BOTH the uniform-36 bruteforce and the non-uniform exact GF(2)
# reduction (lc_hadamard_css=False, lc_uniform_36_css=True,
# lc_nonuniform_is_hs_css=True). Confirmed against
# results/pbb_lc_audit_v2.jsonl's row for canonical_digest
# a6522061ffe1f29b94799fd6385c622af9e0552fc6937bd452296df4e5347b6b, whose
# primary_representation A/B/C/D terms match tests/test_clifford_equivalence.py's
# hardcoded _CODE38_* fixture exactly.
CODE38_DIGEST = "a6522061ffe1f29b94799fd6385c622af9e0552fc6937bd452296df4e5347b6b"
CODE38_ELL, CODE38_M = 6, 3
CODE38_A = [(0, 1), (3, 2), (4, 1)]
CODE38_B = [(3, 1), (4, 0), (4, 1)]
CODE38_C = [(0, 1), (3, 1)]
CODE38_D = [(1, 1), (4, 1)]

# A real not_found_in_tested_families row (lc_hadamard_css=lc_uniform_36_css=
# lc_nonuniform_is_hs_css=False for all three checks). canonical_digest
# 000f211c3b34881f1b56d4ea2ee4df4a17a7db5b3470f5ad0ce7aa867ccae716, n=36, k=2.
NOT_FOUND_DIGEST = "000f211c3b34881f1b56d4ea2ee4df4a17a7db5b3470f5ad0ce7aa867ccae716"
NOT_FOUND_ELL, NOT_FOUND_M = 6, 3
NOT_FOUND_A = [(0, 1), (3, 2), (4, 1)]
NOT_FOUND_B = [(3, 1), (4, 0), (4, 1)]
NOT_FOUND_C = [(1, 0), (5, 2)]
NOT_FOUND_D = [(0, 1), (0, 2), (4, 2)]

# A genuine, computationally-verified (ell=3, m=2) fixture where the full
# 36-case verify_lc_bruteforce group check finds a hit (['I,I', 'S,S',
# 'H,H', 'HS,HS']) that the narrower four-case is_lc_equivalent_css_group
# helper misses entirely (is_lc_css=False). Found by random search over
# small (ell,m) PBB tuples (this exact tuple was the second hit in a run of
# ~7.4k tries) rather than hand-derived. verify_lc_bruteforce's own
# "consistent" field (bool(group_css_assignments) == group["is_lc_css"])
# is False on this fixture, which is precisely the disagreement bug (2)
# fixed by the v2 rewrite.
GAP_ELL, GAP_M = 3, 2
GAP_A = [(2, 0), (0, 0)]
GAP_B = [(0, 1), (1, 1)]
GAP_C = [(0, 1), (2, 0), (0, 0)]
GAP_D = [(2, 0), (2, 1), (0, 0)]


def _manifest_by_digest() -> dict[str, dict]:
    manifest = json.loads(MANIFEST_PATH.read_text())
    return {r["canonical_digest"]: r for r in manifest["records"]}


def _record(code_id, ell, m, A_terms, B_terms, C_terms, D_terms, n, k, digest):
    return {
        "code_id": code_id,
        "canonical_digest": digest,
        "primary_representation": {
            "ell": ell, "m": m,
            "A_terms": A_terms, "B_terms": B_terms, "C_terms": C_terms, "D_terms": D_terms,
        },
        "n": n,
        "k": k,
    }


class TestRealFixturesMatchCommittedAudit:
    """Sanity-check that the hardcoded terms above really are the rows
    they claim to be, before anything else relies on them."""

    def test_code38_digest_and_terms_present_in_audit_and_manifest(self):
        audit_rows = {r["canonical_digest"]: r for r in _load_jsonl(AUDIT_PATH)}
        assert CODE38_DIGEST in audit_rows
        row = audit_rows[CODE38_DIGEST]
        assert row["lc_conclusion"] == "proved_css"
        assert row["lc_hadamard_css"] is False
        assert row["lc_uniform_36_css"] is True
        assert row["lc_nonuniform_is_hs_css"] is True

        by_digest = _manifest_by_digest()
        assert CODE38_DIGEST in by_digest
        rep = by_digest[CODE38_DIGEST]["primary_representation"]
        assert [tuple(t) for t in rep["A_terms"]] == CODE38_A
        assert [tuple(t) for t in rep["B_terms"]] == CODE38_B
        assert [tuple(t) for t in rep["C_terms"]] == CODE38_C
        assert [tuple(t) for t in rep["D_terms"]] == CODE38_D

    def test_not_found_fixture_digest_and_terms_present(self):
        audit_rows = {r["canonical_digest"]: r for r in _load_jsonl(AUDIT_PATH)}
        assert NOT_FOUND_DIGEST in audit_rows
        row = audit_rows[NOT_FOUND_DIGEST]
        assert row["lc_conclusion"] == "not_found_in_tested_families"
        assert row["lc_hadamard_css"] is False
        assert row["lc_uniform_36_css"] is False
        assert row["lc_nonuniform_is_hs_css"] is False

        by_digest = _manifest_by_digest()
        rep = by_digest[NOT_FOUND_DIGEST]["primary_representation"]
        assert [tuple(t) for t in rep["A_terms"]] == NOT_FOUND_A
        assert [tuple(t) for t in rep["B_terms"]] == NOT_FOUND_B
        assert [tuple(t) for t in rep["C_terms"]] == NOT_FOUND_C
        assert [tuple(t) for t in rep["D_terms"]] == NOT_FOUND_D


class TestUniform36AssignmentsExercised:
    """All 6x6=36 uniform per-block Clifford assignments (over
    {I, S, H, HS, SH, HSH}) are exercised, on real catalogue fixtures."""

    def test_gate_set_matches_run_lc_analysis_protocol_constant(self):
        assert lca.UNIFORM_GATES == ("I", "S", "H", "HS", "SH", "HSH")

    def test_code38_exercises_all_36_assignments(self):
        bf = verify_lc_bruteforce(CODE38_ELL, CODE38_M, CODE38_A, CODE38_B, CODE38_C, CODE38_D)
        assert len(bf["all_results"]) == 36
        expected_keys = {f"{g1},{g2}" for g1 in lca.UNIFORM_GATES for g2 in lca.UNIFORM_GATES}
        assert set(bf["all_results"]) == expected_keys

    def test_not_found_fixture_exercises_all_36_assignments(self):
        bf = verify_lc_bruteforce(
            NOT_FOUND_ELL, NOT_FOUND_M, NOT_FOUND_A, NOT_FOUND_B, NOT_FOUND_C, NOT_FOUND_D,
        )
        assert len(bf["all_results"]) == 36
        assert bf["group_css_assignments"] == []

    def test_code38_group_hits_are_exactly_ss_and_hshs(self):
        bf = verify_lc_bruteforce(CODE38_ELL, CODE38_M, CODE38_A, CODE38_B, CODE38_C, CODE38_D)
        assert set(bf["group_css_assignments"]) == {"S,S", "HS,HS"}
        # bruteforce's own internal cross-check between the 36-grid result
        # and the group-algebraic helper agrees on this fixture.
        assert bf["consistent"] is True


class TestNonuniformExactReductionRealFixtures:
    """verify_uniform_reduction_exact's non-uniform {I,S}/{H,HS} exact GF(2)
    solve, against a real known-CSS-equivalent PBB code and a real
    known-not-found PBB code (both drawn from the committed v2 audit)."""

    def test_code38_is_consistent_and_lc_worker_agrees(self):
        exact = verify_uniform_reduction_exact(
            CODE38_ELL, CODE38_M, CODE38_A, CODE38_B, CODE38_C, CODE38_D)
        assert exact["consistent"] is True
        assert (1, 1) in exact["uniform_solutions"]

        record = _record(
            "code38", CODE38_ELL, CODE38_M, CODE38_A, CODE38_B, CODE38_C, CODE38_D,
            n=36, k=4, digest=CODE38_DIGEST,
        )
        out = lca.lc_worker(json.dumps(record))
        assert out["lc_nonuniform_is_hs_css"] is True
        assert out["lc_any"] is True
        assert out["lc_conclusion"] == "proved_css"
        assert out["lc_state"] == "complete"

    def test_not_found_fixture_is_inconsistent_and_lc_worker_agrees(self):
        exact = verify_uniform_reduction_exact(
            NOT_FOUND_ELL, NOT_FOUND_M, NOT_FOUND_A, NOT_FOUND_B, NOT_FOUND_C, NOT_FOUND_D)
        assert exact["consistent"] is False
        assert exact["uniform_solutions"] == []

        record = _record(
            "not_found", NOT_FOUND_ELL, NOT_FOUND_M,
            NOT_FOUND_A, NOT_FOUND_B, NOT_FOUND_C, NOT_FOUND_D,
            n=36, k=2, digest=NOT_FOUND_DIGEST,
        )
        out = lca.lc_worker(json.dumps(record))
        assert out["lc_hadamard_css"] is False
        assert out["lc_uniform_36_css"] is False
        assert out["lc_nonuniform_is_hs_css"] is False
        assert out["lc_any"] is False
        assert out["lc_conclusion"] == "not_found_in_tested_families"
        assert out["lc_state"] == "complete"


class TestShHshCoverageGapDocumented:
    """Non-uniform {SH,HSH} patterns (and mixed-macro-class per-qubit
    patterns) are NOT exhaustively checked by any of the three named
    checks. This documents the accepted gap; it is not a fix demand."""

    def test_coverage_caveat_text_mentions_sh_hsh_gap(self):
        assert "SH" in lca.COVERAGE_CAVEAT and "HSH" in lca.COVERAGE_CAVEAT
        assert "not exhaustively tested" in lca.COVERAGE_CAVEAT

    def test_real_committed_summary_carries_the_same_caveat(self):
        summary = json.loads(SUMMARY_PATH.read_text())
        assert summary["coverage_caveat"] == lca.COVERAGE_CAVEAT

    def test_every_real_audit_row_carries_the_same_caveat_string(self):
        rows = _load_jsonl(AUDIT_PATH)
        assert len(rows) == 1049
        assert all(r["lc_coverage_caveat"] == lca.COVERAGE_CAVEAT for r in rows)

    def test_uniform_sh_and_hsh_assignments_are_tested_only_at_the_uniform_level(self):
        """Uniform SH,SH and HSH,HSH ARE among the 36 checked assignments
        (they're just two of the six gates in the per-block grid) -- the
        documented gap is specifically about *non-uniform* per-qubit
        {SH,HSH} patterns, which no function in the module solves exactly
        (unlike {I,S}/{H,HS}, which verify_uniform_reduction_exact covers)."""
        bf = verify_lc_bruteforce(CODE38_ELL, CODE38_M, CODE38_A, CODE38_B, CODE38_C, CODE38_D)
        assert "SH,SH" in bf["all_results"]
        assert "HSH,HSH" in bf["all_results"]
        # No non-uniform SH/HSH solver exists in the module; only the
        # {I,S}/{H,HS} exact reduction does.
        import evaluation.clifford_equivalence as ce
        assert not hasattr(ce, "verify_nonuniform_sh_hsh_exact")

    def test_module_docstrings_agree_with_the_caveat(self):
        import evaluation.clifford_equivalence as ce
        assert "SH, HSH" in ce.__doc__ or "SH,HSH" in ce.__doc__
        assert "not exhaustively" in ce.__doc__ and "covered" in ce.__doc__


class TestRealSummaryCountsExact:
    """Pin the real committed results/pbb_lc_audit_v2_summary.json counts."""

    @pytest.fixture(scope="class")
    def summary(self):
        return json.loads(SUMMARY_PATH.read_text())

    def test_schema_and_digest_set(self, summary):
        assert summary["schema_version"] == "pbb-lc-audit-v2"
        assert summary["expected_digest_count"] == 1049
        assert summary["actual_digest_count"] == 1049
        assert summary["digest_sets_match"] is True

    def test_lc_state_counts_all_complete(self, summary):
        assert summary["lc_state_counts"] == {"complete": 1049}

    def test_lc_conclusion_counts_exact(self, summary):
        assert summary["lc_conclusion_counts"] == {
            "not_found_in_tested_families": 988,
            "proved_css": 61,
        }

    def test_summary_counts_match_the_real_ledger_rows(self, summary):
        rows = _load_jsonl(AUDIT_PATH)
        assert len(rows) == summary["expected_digest_count"] == summary["actual_digest_count"]
        state_counts: dict[str, int] = {}
        conclusion_counts: dict[str, int] = {}
        for r in rows:
            state_counts[r["lc_state"]] = state_counts.get(r["lc_state"], 0) + 1
            conclusion_counts[r["lc_conclusion"]] = conclusion_counts.get(r["lc_conclusion"], 0) + 1
        assert state_counts == summary["lc_state_counts"]
        assert conclusion_counts == summary["lc_conclusion_counts"]

    def test_protocol_hash_is_reproducible_from_the_real_digest_set(self, summary):
        rows = _load_jsonl(AUDIT_PATH)
        expected_digests = sorted(r["canonical_digest"] for r in rows)
        assert lca._protocol_hash(expected_digests) == summary["protocol_hash"]


class TestHistoricalBugRegressions:
    """Regression coverage for the two bugs the v2 rewrite fixed (see
    commit "Rewrite LC-equivalence audit against manifest (WS-C)"),
    verified against the actual current source of lc_worker rather than
    guessed from the CLAUDE.md prose."""

    def test_bug1_nonuniform_check_reads_consistent_not_reduction_holds(self):
        """Confirmed bug: lc_nonuniform_is_hs_css must read
        verify_uniform_reduction_exact(...)["consistent"], never
        ["reduction_holds"] -- a different question (whether every
        consistent solution is necessarily uniform)."""
        source = inspect.getsource(lca.lc_worker)
        assert 'exact["consistent"]' in source
        assert "reduction_holds" not in source

    def test_bug2_uniform36_uses_full_bruteforce_grid_not_four_case_helper(self):
        """Confirmed bug: lc_uniform_36_css must use verify_lc_bruteforce's
        full 36-case group_css_assignments, never the narrower
        is_lc_equivalent_css_group() four-case helper (which only explores
        per-qubit {I,S} twists on block-1 with block-2 held fixed -- a
        strict sub-case of the full 6x6 grid)."""
        source = inspect.getsource(lca.lc_worker)
        assert "group_css_assignments" in source
        assert "is_lc_equivalent_css_group" not in source

    def test_bug2_behavioral_fixture_the_four_case_helper_misses_a_real_hit(self):
        """A genuine, computationally-verified (ell=3, m=2) fixture (see
        GAP_* module constants) where the full 36-case bruteforce group
        check finds a hit that the narrower four-case helper misses
        entirely. Confirms lc_worker's real (fixed) behavior reports this
        case as proved_css; had it used the pre-fix four-case helper
        instead, it would have wrongly reported not_found_in_tested_families."""
        bf = verify_lc_bruteforce(GAP_ELL, GAP_M, GAP_A, GAP_B, GAP_C, GAP_D)
        assert bf["group_css_assignments"] == ["I,I", "S,S", "H,H", "HS,HS"]

        narrow = is_lc_equivalent_css_group(GAP_ELL, GAP_M, GAP_A, GAP_B, GAP_C, GAP_D)
        assert narrow["is_lc_css"] is False

        # bruteforce's own internal cross-check flags this exact disagreement.
        assert bf["consistent"] is False

        code = build_pbb_code(GAP_ELL, GAP_M, GAP_A, GAP_B, GAP_C, GAP_D)
        record = _record(
            "gap_fixture", GAP_ELL, GAP_M, GAP_A, GAP_B, GAP_C, GAP_D,
            n=code.num_qubits, k=code.dimension, digest="1" * 64,
        )
        out = lca.lc_worker(json.dumps(record))
        assert out["lc_uniform_36_css"] is True
        assert out["lc_any"] is True
        assert out["lc_conclusion"] == "proved_css"


class TestLcWorkerRowInvariants:
    """Cross-cutting invariants that must hold for every real committed
    audit row (cheap to check -- no solver calls, just reading committed
    JSON), complementing the counterexample-specific tests above."""

    @pytest.fixture(scope="class")
    def rows(self):
        return _load_jsonl(AUDIT_PATH)

    def test_lc_state_complete_iff_all_three_checks_are_booleans(self, rows):
        checks = ("lc_hadamard_css", "lc_uniform_36_css", "lc_nonuniform_is_hs_css")
        for r in rows:
            all_bool = all(isinstance(r[k], bool) for k in checks)
            assert (r["lc_state"] == "complete") == all_bool

    def test_lc_conclusion_consistent_with_lc_any(self, rows):
        for r in rows:
            if r["lc_any"] is True:
                assert r["lc_conclusion"] == "proved_css"
            elif r["lc_any"] is False:
                assert r["lc_conclusion"] == "not_found_in_tested_families"
            else:
                assert r["lc_conclusion"] == "unknown"

    def test_lc_any_is_true_iff_any_check_true_false_iff_all_checks_false(self, rows):
        checks = ("lc_hadamard_css", "lc_uniform_36_css", "lc_nonuniform_is_hs_css")
        for r in rows:
            values = [r[k] for k in checks]
            if any(v is True for v in values):
                assert r["lc_any"] is True
            elif all(v is False for v in values):
                assert r["lc_any"] is False

    def test_no_permanent_error_or_partial_unknown_rows_in_the_real_run(self, rows):
        states = {r["lc_state"] for r in rows}
        assert states == {"complete"}
        assert not any("lc_errors" in r for r in rows)

    def test_every_row_ran_under_the_summary_protocol_hash(self, rows):
        summary = json.loads(SUMMARY_PATH.read_text())
        assert {r["lc_protocol_hash"] for r in rows} == {summary["protocol_hash"]}
        assert summary["rows_under_other_protocol"] == 0
        assert summary["missing_digests"] == [] and summary["extra_digests"] == []

    def test_every_boolean_follows_from_its_recorded_evidence(self, rows):
        for r in rows:
            ev = r["lc_evidence"]
            assert r["lc_hadamard_css"] == (ev["lc_hadamard_css"]["coloring"] is not None)
            assert r["lc_uniform_36_css"] == bool(ev["lc_uniform_36_css"]["group_css_assignments"])
            assert r["lc_nonuniform_is_hs_css"] == ev["lc_nonuniform_is_hs_css"]["consistent"]

    def test_every_row_records_its_attempt_history(self, rows):
        for r in rows:
            assert [a["outcome"] for a in r["lc_worker_attempts"]][-1] == "ok"
            for key in lca.CHECKS:
                assert r["lc_attempts"][key][-1]["outcome"] == "ok"

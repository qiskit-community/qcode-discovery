"""Legacy-caller regression coverage for the MILP timeout-sentinel fix.

Commit 345ef9e changed ``compute_distance_milp`` (CSS) and
``compute_distance_milp_symplectic`` (non-CSS) in ``evaluation/distance_milp.py``
so that when the MILP solver times out on *every* logical operator without
ever finding a feasible incumbent, they returned the sentinel ``d=0`` plus
``details["all_timeout"] = True``, ``details["bound_kind"] = "none"``,
``details["weight"] = None`` -- instead of the old buggy behaviour of
returning ``early_stop + 1`` as though it were a real distance. The
third review of 9cfb581 then replaced the ``d=0`` sentinel with ``d=None``
(also returned for k=0), so no caller can mistake it for a distance. A timeout
proves no lower bound either, so ``details["rigorous_lower_bound"]`` is
always None on that path (the connectivity-audit-v2 remediation removed the
former ``early_stop + 1`` value). No caller may surface a timeout-only result
as a trusted bound, an exact distance, or fold it into a FOM computation.

This file covers the 9 caller sites that were migrated for that fix:

  1. scripts/verify_publication.py     :: publication_verify_worker
  2. scripts/verify_from_scratch.py    :: publication_verify_worker
  3. scripts/verify_campaign7.py       :: verify_worker
  4. scripts/verify_campaign7d.py      :: main() tier-3 inline logic
  5. evolve/_noncss_distance_worker.py :: distance_worker
  6. tests/verify_novel_incumbents.py  :: verify_code
  7. tests/pbb_survey_milp_66.py       :: main() (Pass 1 and Pass 2)
  8. tests/pbb_survey.py               :: run_survey (Pass 2)
  9. evaluation/evaluator.py           :: evaluate_candidate_milp

All callers guard against the sentinel. Callers 7 and 8 previously leaked it
from their Pass 2 MILP block; both now skip timed-out codes, and both are
tested below. Caller 7's ``main()`` became testable once its pre-existing
``tests.ptb_survey`` import typo was fixed.
"""

from __future__ import annotations

import json
import sys

import pytest

import evaluation.distance_bposd_noncss as distance_bposd_noncss
import evaluation.distance_milp as distance_milp
import evaluation.evaluator as evaluator
import evolve._noncss_distance_worker as noncss_distance_worker
import scripts.verify_campaign7 as verify_campaign7
import scripts.verify_campaign7d as verify_campaign7d
import scripts.verify_from_scratch as verify_from_scratch
import scripts.verify_publication as verify_publication
import tests.pbb_survey as pbb_survey
import tests.verify_novel_incumbents as verify_novel_incumbents
from evaluation.bb_code import build_bb_code
from evaluation.pbb_code import build_pbb_code

# (ell=3, m=3) BB code -- n=18, k=4. Small enough that every real MILP call
# in this file (only for values we
# don't monkeypatch away) is sub-second.
CSS_A = [(0, 0), (0, 1), (1, 0)]
CSS_B = [(0, 0), (0, 2), (0, 1)]

# (ell=6, m=3) PBB code -- n=36, k=4. Same fixture used by
# tests/test_distance_evidence.py.
PBB_A = [(0, 0), (0, 1), (0, 2)]
PBB_B = [(1, 0), (0, 0), (0, 1)]
PBB_C = [(3, 1), (5, 0), (4, 1), (0, 0)]
PBB_D = [(5, 1), (2, 1)]


def _pbb_code():
    return build_pbb_code(6, 3, PBB_A, PBB_B, PBB_C, PBB_D)


def _css_sentinel(rigorous_lower_bound: int | None = None) -> dict:
    """Exact shape of compute_distance_milp's all-timeout sentinel dict."""
    return {
        "d_x": None, "d_z": None, "k": 4, "exact": False, "weight": None,
        "bound_kind": "none", "d_x_computed": True,
        "num_logicals_checked": 0, "logicals_optimal": 0,
        "logicals_incumbent": 0, "total_logicals": 8,
        "time_s": 0.01, "timeout_per_logical": 10,
        "all_timeout": True, "rigorous_lower_bound": rigorous_lower_bound,
        "witness": None,
    }


def _symp_sentinel(rigorous_lower_bound: int | None = None) -> dict:
    """Exact shape of compute_distance_milp_symplectic's all-timeout sentinel."""
    return {
        "k": 4, "exact": False, "weight": None, "bound_kind": "none",
        "num_logicals_checked": 0, "logicals_optimal": 0,
        "logicals_incumbent": 0, "total_logicals": 8,
        "time_s": 0.01, "timeout_per_logical": 10,
        "all_timeout": True, "rigorous_lower_bound": rigorous_lower_bound,
        "witness": None,
    }


# ---------------------------------------------------------------------------
# Caller #9: evaluation/evaluator.py :: evaluate_candidate_milp
# ---------------------------------------------------------------------------


class TestEvaluatorMilpCascade:
    def test_all_timeout_never_reports_trusted_bound_or_fom(self, monkeypatch):
        sentinel = _css_sentinel()

        def fake_symp_bound(code):
            # Bypass the "symplectic_low_d" early exit (d_symp <=
            # milp_early_stop) so the MILP call below is actually reached.
            return 999, 999, 999

        def fake_milp(code, **kwargs):
            return None, sentinel

        monkeypatch.setattr(evaluator, "symplectic_weight_bound", fake_symp_bound)
        monkeypatch.setattr(evaluator, "compute_distance_milp", fake_milp)

        result = evaluator.evaluate_candidate_milp(3, 3, CSS_A, CSS_B)

        assert result["stage"] == "milp_unresolved_timeout"
        assert result["d"] is None
        assert result["d_is_exact"] is False
        assert result["distance_trusted"] is False
        assert result["fom"] is None
        assert result["milp_details"]["all_timeout"] is True
        # A timeout proves no lower bound.
        assert result["milp_details"]["rigorous_lower_bound"] is None


# ---------------------------------------------------------------------------
# Callers #1 and #2: scripts/verify_publication.py and
# scripts/verify_from_scratch.py :: publication_verify_worker
#
# Both define a near-identical `publication_verify_worker(task)` with the
# same three-stage structure and the same correct sentinel guard
# (`milp_worked = (not all_timeout) and d_milp is not None and d_milp < n`),
# so one shared body drives both.
# ---------------------------------------------------------------------------


def _run_publication_style_worker_timeout_case(module, monkeypatch):
    sentinel = _symp_sentinel()

    def fake_low_weight(code, max_weight=6):
        return False, None

    def fake_milp_symp(code, **kwargs):
        return None, sentinel

    bp_calls = []

    def fake_estimate(code, num_trials=500, seed=None, **kwargs):
        bp_calls.append((num_trials, seed))
        return 12  # fixed upper bound, unrelated to the MILP sentinel

    monkeypatch.setattr(distance_bposd_noncss, "has_low_weight_logical", fake_low_weight)
    monkeypatch.setattr(distance_milp, "compute_distance_milp_symplectic", fake_milp_symp)
    monkeypatch.setattr(distance_bposd_noncss, "estimate_distance_noncss", fake_estimate)

    task = (6, 3, PBB_A, PBB_B, PBB_C, PBB_D, "fakehash", "code_0")
    result = module.publication_verify_worker(task)

    assert result["d_milp"] is None, "sentinel must be excluded, not folded into d_best"
    assert result["d_is_exact"] is False
    assert result["d"] == 12  # from the BP-OSD fallback only
    assert result["d_method"] == "bposd"
    assert bp_calls, "expected the BP-OSD fallback to run since MILP all-timed-out"


class TestVerifyPublicationWorker:
    """Caller #1: scripts/verify_publication.py::publication_verify_worker."""

    def test_all_timeout_excluded_from_d_best(self, monkeypatch):
        _run_publication_style_worker_timeout_case(verify_publication, monkeypatch)


class TestVerifyFromScratchWorker:
    """Caller #2: scripts/verify_from_scratch.py::publication_verify_worker."""

    def test_all_timeout_excluded_from_d_best(self, monkeypatch):
        _run_publication_style_worker_timeout_case(verify_from_scratch, monkeypatch)


# ---------------------------------------------------------------------------
# Caller #3: scripts/verify_campaign7.py :: verify_worker
# ---------------------------------------------------------------------------


class TestVerifyCampaign7Worker:
    def test_all_timeout_excluded_from_d_best(self, monkeypatch):
        sentinel = _symp_sentinel()

        def fake_low_weight(code, max_weight=6):
            return False, None

        def fake_milp_symp(code, **kwargs):
            return None, sentinel

        def fake_estimate(code, num_trials=500, seed=None, **kwargs):
            return 9

        monkeypatch.setattr(distance_bposd_noncss, "has_low_weight_logical", fake_low_weight)
        monkeypatch.setattr(distance_milp, "compute_distance_milp_symplectic", fake_milp_symp)
        monkeypatch.setattr(distance_bposd_noncss, "estimate_distance_noncss", fake_estimate)

        task = (6, 3, PBB_A, PBB_B, PBB_C, PBB_D, 0.0, 0)
        result = verify_campaign7.verify_worker(task)

        assert result["d_milp"] is None
        assert result["d"] == 9
        assert result["d_method"] == "bposd"


# ---------------------------------------------------------------------------
# Caller #4: scripts/verify_campaign7d.py -- tier-3 inline logic in main()
#
# The tier-3 MILP invariant lives inline inside main()'s per-code loop, not
# in a separable function, so main() itself is driven (via sys.argv and a
# temp input/output JSONL) with the surrounding tiers (1 and 2) and the
# MILP call monkeypatched away.
# ---------------------------------------------------------------------------


class TestVerifyCampaign7dTier3:
    def test_all_timeout_excluded_from_verified_d(self, tmp_path, monkeypatch):
        code = _pbb_code()
        n, k = code.num_qudits, code.dimension

        input_path = tmp_path / "in.jsonl"
        output_path = tmp_path / "out.jsonl"
        record = {
            "ell": 6, "m": 3,
            "A_terms": PBB_A, "B_terms": PBB_B,
            "C_terms": PBB_C, "D_terms": PBB_D,
            "n": n, "k": k, "d": 8, "fom": 5.0,
        }
        input_path.write_text(json.dumps(record) + "\n")

        def fake_check_low_weight(code, max_weight=4):
            return False, None

        def fake_verify_osdcs(code, num_seeds=10, trials_per_seed=2000):
            return 7, [7] * num_seeds

        sentinel = _symp_sentinel()

        def fake_milp_symp(code, **kwargs):
            return None, sentinel

        monkeypatch.setattr(verify_campaign7d, "check_low_weight_symplectic", fake_check_low_weight)
        monkeypatch.setattr(verify_campaign7d, "verify_osdcs", fake_verify_osdcs)
        monkeypatch.setattr(distance_milp, "compute_distance_milp_symplectic", fake_milp_symp)

        argv = [
            "verify_campaign7d.py",
            "--jsonl", str(input_path),
            "--output", str(output_path),
            "--top", "1",
            "--min-fom", "0",
            "--tier", "3",
            "--osd-seeds", "1",
            "--osd-trials", "1",
            "--milp-timeout", "5",
        ]
        monkeypatch.setattr(sys, "argv", argv)

        verify_campaign7d.main()

        lines = output_path.read_text().strip().splitlines()
        assert len(lines) == 1
        result = json.loads(lines[0])

        assert result["tier3_d"] is None
        assert result["tier3_lower_bound"] is None
        assert result["verified_exact"] is False
        # The timed-out MILP (d=None) must not be folded into
        # min(d_osd, d_milp) -- verified_d must come from OSD alone.
        assert result["verified_d"] == 7


# ---------------------------------------------------------------------------
# Caller #5: evolve/_noncss_distance_worker.py :: distance_worker
# ---------------------------------------------------------------------------


class TestNoncssDistanceWorker:
    def test_all_timeout_excluded_from_d_best(self, monkeypatch):
        sentinel = _symp_sentinel()

        def fake_low_weight(code, max_weight=6):
            return False, None

        def fake_milp_symp(code, **kwargs):
            return None, sentinel

        def fake_estimate(code, num_trials=100, seed=None, **kwargs):
            return 11

        monkeypatch.setattr(distance_bposd_noncss, "has_low_weight_logical", fake_low_weight)
        monkeypatch.setattr(distance_milp, "compute_distance_milp_symplectic", fake_milp_symp)
        monkeypatch.setattr(distance_bposd_noncss, "estimate_distance_noncss", fake_estimate)

        task = (6, 3, PBB_A, PBB_B, PBB_C, PBB_D, 100)
        result = noncss_distance_worker.distance_worker(task)

        assert result["d_milp"] is None
        assert result["d"] == 11
        assert result["d_method"] == "bposd"
        assert result["trust_level"] != "EXACT"


# ---------------------------------------------------------------------------
# Caller #6: tests/verify_novel_incumbents.py :: verify_code
# ---------------------------------------------------------------------------


class TestVerifyNovelIncumbents:
    def test_all_timeout_reports_sentinel_not_fictitious_bound(self, monkeypatch):
        sentinel = _css_sentinel()

        def fake_milp(code, **kwargs):
            return None, sentinel

        monkeypatch.setattr(verify_novel_incumbents, "compute_distance_milp", fake_milp)

        spec = {
            "name": "test-code", "ell": 3, "m": 3,
            "A": CSS_A, "B": CSS_B,
            "d_ub": 99, "expected_fom": 0.0,
        }
        result = verify_novel_incumbents.verify_code(spec, timeout_per_logical=1, total_timeout=1)

        assert result["d"] is None
        assert result["fom"] is None
        assert result["timed_out"] is True
        assert result["rigorous_lower_bound"] is None
        assert result["d_x"] is None
        assert result["d_z"] is None


# ---------------------------------------------------------------------------
# Caller #7: tests/pbb_survey_milp_66.py :: main() -- Pass 1 and Pass 2
#
# main() used to import `tests.ptb_survey` (a typo for tests.pbb_survey),
# which raised ModuleNotFoundError before any MILP logic ran, so this caller
# was untestable. With the import fixed, main() runs end to end on a small
# survey fixture. Both MILP passes here return the no-incumbent sentinel:
# Pass 1 must escalate every timed-out code (never count it as d<=2), and
# Pass 2 must record no distance for it (never report the timeout d=None).
# ---------------------------------------------------------------------------


class TestPbbSurveyMilp66TimeoutGuards:
    def test_main_never_reports_sentinel_as_real_distance(self, tmp_path, monkeypatch, capsys):
        import tests.pbb_survey_milp_66 as pbb_survey_milp_66

        survey_path = tmp_path / "survey.json"
        survey_path.write_text(json.dumps(
            {"lattice": [3, 3], "n": 18, "seed": 7, "num_trials_per_base": 200}
        ))
        output_path = tmp_path / "survey_milp.json"

        def fake_milp(code, **kwargs):
            # CSS baseline-distance comparison -- irrelevant here.
            return 2, {"exact": True}

        def fake_milp_symp(code, **kwargs):
            return None, _symp_sentinel()

        monkeypatch.setattr(pbb_survey_milp_66, "compute_distance_milp", fake_milp)
        monkeypatch.setattr(pbb_survey_milp_66, "compute_distance_milp_symplectic",
                            fake_milp_symp)
        monkeypatch.setattr(sys, "argv", [
            "pbb_survey_milp_66.py", "--input", str(survey_path),
            "--output", str(output_path), "--timeout", "77",
            "--total-timeout", "77", "--screen-timeout", "5",
        ])

        pbb_survey_milp_66.main()

        output = json.loads(output_path.read_text())
        captured = capsys.readouterr()
        assert output["total_codes"] > 0, "fixture produced no PBB codes to screen"
        assert output["d2_count"] == 0, "Pass 1 counted a timed-out code as d<=2"
        assert output["d_gt2_count"] == output["total_codes"]
        assert "no incumbent (MILP timed out, no bound)" in captured.out
        assert output["milp_results"] == [], (
            "MILP all-timeout result (d=None) leaked into milp_results"
        )
        assert "best PBB d" not in captured.out


# ---------------------------------------------------------------------------
# Caller #8: tests/pbb_survey.py :: run_survey -- Pass 2
#
# Pass 2 previously stored compute_distance_milp_symplectic's d directly into
# milp_results with no `all_timeout` guard, so a timed-out solve's sentinel
# d=0 was reported as a genuine distance (e.g. "best PBB d=0"). It now skips
# timed-out codes, matching the Pass 1 screening guard.
# ---------------------------------------------------------------------------


class TestPbbSurveyPass2TimeoutGuard:
    def test_pass2_never_reports_sentinel_as_real_distance(self, tmp_path, monkeypatch, capsys):
        pass1_timeout_per_logical = 5  # matches Pass 1's hardcoded value

        def fake_milp(code, **kwargs):
            # Step 2's CSS baseline-distance comparison -- irrelevant here.
            return 2, {"exact": True}

        def fake_milp_symp(code, **kwargs):
            if kwargs.get("timeout_per_logical") == pass1_timeout_per_logical:
                # Pass 1 screening: let everything through as "d>2, no
                # timeout" so codes reach Pass 2 below.
                return 5, {"exact": False, "all_timeout": False, "time_s": 0.01}
            # Pass 2 full verification: the exact no-incumbent-timeout
            # scenario 345ef9e fixed at the source.
            return None, _symp_sentinel()

        monkeypatch.setattr(pbb_survey, "compute_distance_milp", fake_milp)
        monkeypatch.setattr(pbb_survey, "compute_distance_milp_symplectic", fake_milp_symp)

        output = pbb_survey.run_survey(
            ell=3, m=3, num_trials=200, skip_milp=False,
            milp_timeout_per_logical=77, milp_total_timeout=77,
            seed=7, output_path=str(tmp_path / "survey_out.json"),
            max_base_codes=1,
        )

        milp_results = output["milp_results"]
        captured = capsys.readouterr()
        assert "no incumbent (MILP timed out, no bound)" in captured.out, (
            "expected at least one code to reach Pass 2 and time out"
        )
        pareto_lines = [l for l in captured.out.splitlines() if "best PBB d" in l]
        assert all(r["d"] is not None and r["d"] != 0 for r in milp_results), (
            f"MILP all-timeout result (d=None) leaked into milp_results "
            f"unchecked; printed summary lines: {pareto_lines}"
        )
        assert not any("d=0" in l for l in pareto_lines)

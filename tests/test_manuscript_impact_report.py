"""Tests for scripts/manuscript_impact_report.py (WS-C impact report)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "manuscript_impact_report", REPO_ROOT / "scripts" / "manuscript_impact_report.py"
)
mir = importlib.util.module_from_spec(_spec)
sys.modules["manuscript_impact_report"] = mir
_spec.loader.exec_module(mir)


class TestJoinRow:
    def test_unknown_spec_raises_keyerror(self):
        digest_to_record, conn_by_digest = {}, {}
        spec = {
            "label": "bogus", "ell": 12, "m": 6,
            "A_terms": [(3, 0), (0, 1), (0, 2)], "B_terms": [(0, 3), (1, 0), (2, 0)],
        }
        with pytest.raises(KeyError):
            mir.join_row(spec, digest_to_record, conn_by_digest)


class TestDText:
    def test_exact_has_no_leq(self):
        assert mir._d_text(12, "exact") == "12"

    def test_upper_bound_uses_leq(self):
        assert mir._d_text(14, "upper_bound") == "<=14"

    def test_missing_value_renders_placeholder_not_none_string(self):
        assert mir._d_text(None, None) == "?"


class TestReplicaSummary:
    def test_non_replica_returns_none(self):
        assert mir._replica_summary({"is_homogeneous_replica": False}) is None

    def test_replica_with_known_base_distance(self):
        conn = {
            "is_homogeneous_replica": True, "n": 288,
            "component_sizes": [144, 144], "component_k": [12, 12],
            "base_distance": 12, "base_distance_certainty": "exact",
        }
        summary = mir._replica_summary(conn)
        assert summary["multiplicity"] == 2
        assert summary["base_label"] == "[[144,12,12]]"
        assert summary["base_distance_unavailable"] is False

    def test_replica_with_unavailable_base_distance_does_not_render_none_string(self):
        conn = {
            "is_homogeneous_replica": True, "n": 288,
            "component_sizes": [72, 72, 72, 72], "component_k": [8, 8, 8, 8],
            "base_distance": None, "base_distance_certainty": None,
        }
        summary = mir._replica_summary(conn)
        assert summary["multiplicity"] == 4
        assert "None" not in summary["base_label"]
        assert summary["base_label"] == "[[72,8,?]]"
        assert summary["base_distance_unavailable"] is True


class TestBuildReportFullJoin:
    """Real, non-mocked build against the committed manifest/connectivity/LC/
    LER artifacts -- the acceptance check for the whole script. These
    committed artifacts are WS-D's final-mode manifest (published core plus
    the WS0-verified extension); the numeric expectations below are the
    final-v2 values, not the pre-WS0 core-only baseline."""

    @pytest.fixture(scope="class")
    def report(self):
        return mir.build_report()

    def test_all_claims_present_with_required_fields(self, report):
        assert report["schema_version"] == mir.RESULT_SCHEMA_VERSION
        assert report["mode"] == "final"
        claim_ids = [c["claim_id"] for c in report["claims"]]
        assert len(claim_ids) == len(set(claim_ids))
        for claim in report["claims"]:
            assert claim["verdict"] in ("corrected", "confirmed", "flagged_for_review")
            assert claim["paper_anchor"]
            assert claim["paper_claim"]
            assert isinstance(claim["computed"], dict)

    def test_tab_codes_decomposability_matches_plan_review_value(self, report):
        claim = next(c for c in report["claims"] if c["claim_id"] == "tab_codes_decomposability")
        assert claim["computed"]["total_rows"] == 12
        assert claim["computed"]["decomposable_count"] == 9
        assert claim["computed"]["newly_flagged_count"] == 8
        only_already_flagged = [
            r["label"] for r in claim["computed"]["rows"] if r["already_flagged_decomposable"]
        ]
        assert only_already_flagged == ["[[288,24,12]]"]

    def test_n360_replicas_are_both_twofold(self, report):
        claim = next(c for c in report["claims"] if c["claim_id"] == "n360_simulated_css_replicas")
        for replica in claim["computed"]["replicas"]:
            assert replica["multiplicity"] == 2

    def test_max_k_connected_simulated_matches_plan_review_value(self, report):
        claim = next(c for c in report["claims"] if c["claim_id"] == "max_k_connected_simulated_d12plus")
        computed = claim["computed"]
        assert computed["corrected_best_k"] == 16
        assert computed["corrected_best_n"] == 288
        assert computed["corrected_ratio"] == pytest.approx(4 / 3)

    def test_144_54_4_is_ninefold_replica_of_16_6_2(self, report):
        claim = next(c for c in report["claims"] if c["claim_id"] == "144_54_4_ninefold_replica")
        replica = claim["computed"]["replica"]
        assert replica["multiplicity"] == 9
        assert replica["base_label"] == "[[16,6,2]]"

    def test_univariate_css_all_decomposable(self, report):
        claim = next(c for c in report["claims"] if c["claim_id"] == "univariate_css_decomposability")
        assert claim["computed"]["total_univariate_css"] == 12
        assert claim["computed"]["all_decomposable"] is True

    def test_connected_css_k_maxima_matches_plan_review_value(self, report):
        claim = next(c for c in report["claims"] if c["claim_id"] == "connected_css_k_maxima")
        assert claim["computed"]["connected_k_maxima_by_n"] == {"144": 38, "288": 74, "360": 28}

    def test_360_60_6_is_fivefold_pbb_replica(self, report):
        claim = next(c for c in report["claims"] if c["claim_id"] == "360_60_6_fivefold_pbb_replica")
        assert claim["computed"]["replica"]["multiplicity"] == 5

    def test_max_connected_pbb_k_matches_plan_review_value(self, report):
        claim = next(c for c in report["claims"] if c["claim_id"] == "max_connected_pbb_k")
        assert claim["computed"]["corrected_max_connected_pbb_k"] == 24

    def test_tab_pbb_best_rows_all_connected(self, report):
        claim = next(c for c in report["claims"] if c["claim_id"] == "tab_pbb_best_rows_connected")
        assert claim["computed"]["all_connected"] is True
        assert len(claim["computed"]["rows"]) == 8

    def test_highest_k_d12_states_both_weight_scopes(self, report):
        claim = next(c for c in report["claims"] if c["claim_id"] == "highest_k_connected_exact_d12")
        computed = claim["computed"]
        assert claim["verdict"] == "corrected"
        assert computed["weight6_scoped_best"] == {"n": 288, "k": 16, "weight6": True}
        assert computed["unrestricted_best"] == {"n": 360, "k": 18, "weight6": False}
        assert computed["weight6_scope_matches_original_k16_claim"] is True
        assert computed["unrestricted_exceeds_weight6_scoped"] is True

    def test_ler_figure_relabeling_matches_the_two_known_replicas(self, report):
        claim = next(c for c in report["claims"] if c["claim_id"] == "ler_figure_replica_relabeling")
        curve_ids = {c["curve_id"] for c in claim["computed"]["relabeled_curves"]}
        assert curve_ids == {"threshold_simulation_milp:1", "threshold_simulation_milp:5"}

    def test_lc_equivalence_counts_confirm_existing_paper_claim(self, report):
        claim = next(c for c in report["claims"] if c["claim_id"] == "lc_equivalence_counts")
        assert claim["verdict"] == "confirmed"
        assert claim["computed"]["proved_css"] == 61
        assert claim["computed"]["not_found_in_tested_families"] == 988


class TestRenderMarkdown:
    def test_markdown_contains_every_claim_id_and_no_python_repr_artifacts(self):
        report = mir.build_report()
        md = mir.render_markdown(report)
        for claim in report["claims"]:
            assert f"## {claim['claim_id']}" in md
        assert "<=None" not in md

"""Tests for paper/2606.02418/figures/plot_pareto_frontier.py's manifest-driven
loader, classify_structure fix, and strict Pareto-dominance logic (not the
rendered PDF/PNG pixels themselves)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")


REPO_ROOT = Path(__file__).resolve().parent.parent
FIGURE_SCRIPT = REPO_ROOT / "paper" / "2606.02418" / "figures" / "plot_pareto_frontier.py"

import pytest

from tests.conftest import paper_v2_present

# The figure script lives in paper/2606.02418/figures/ and runs on import;
# skip before loading it while that folder still holds the v1 sources.
if not paper_v2_present():
    pytest.skip(
        "needs the revised arXiv:2606.02418 sources; paper/2606.02418 still holds v1",
        allow_module_level=True,
    )
pytestmark = pytest.mark.paper_v2

_spec = importlib.util.spec_from_file_location("plot_pareto_frontier", FIGURE_SCRIPT)
ppf = importlib.util.module_from_spec(_spec)
sys.modules["plot_pareto_frontier"] = ppf
_spec.loader.exec_module(ppf)


# ---------------------------------------------------------------------------
# classify_structure: constant terms must be stripped before classification
# ---------------------------------------------------------------------------

class TestClassifyStructure:
    def test_pure_constant_polynomial_is_constant(self):
        assert ppf.classify_structure([(0, 0)], [(1, 0)]) == "constant"
        assert ppf.classify_structure([(1, 0)], [(0, 0)]) == "constant"

    def test_mixed_monomial_detected_even_with_a_constant_term_present(self):
        # Previously the bare presence of (0,0) short-circuited to "constant"
        # before this mixed x^a*y^b term was ever inspected.
        assert ppf.classify_structure([(0, 0), (1, 1)], [(1, 0)]) == "mixed"

    def test_xy_swap_trinomial_with_constant_term_is_no_longer_swallowed(self):
        # A = 1 + x^a + y^b, B = 1 + y^c + x^d: a common trinomial-with-constant
        # shape that the old code misclassified as "constant".
        A_terms = [(0, 0), (2, 0), (0, 3)]
        B_terms = [(0, 0), (0, 5), (7, 0)]
        assert ppf.classify_structure(A_terms, B_terms) == "xy-swap"

    def test_univariate_trinomial_with_constant_term_is_no_longer_swallowed(self):
        A_terms = [(0, 0), (1, 0), (2, 0)]
        B_terms = [(0, 0), (0, 1), (0, 4)]
        assert ppf.classify_structure(A_terms, B_terms) == "univariate"

    def test_other_when_neither_pattern_matches(self):
        # A has both x and y support (rules out univariate, which needs A
        # entirely in one variable), but B has no y support at all (rules out
        # xy-swap, which needs x AND y support in both A and B).
        A_terms = [(1, 0), (0, 1)]
        B_terms = [(1, 0), (2, 0)]
        assert ppf.classify_structure(A_terms, B_terms) == "other"

    def test_no_variable_support_left_after_stripping_is_constant(self):
        assert ppf.classify_structure([(0, 0), (0, 0)], [(0, 0)]) == "constant"


# ---------------------------------------------------------------------------
# _fom_value: dispatches on distance_certainty
# ---------------------------------------------------------------------------

class TestFomValue:
    def test_exact_uses_exact_fom(self):
        record = {"distance_certainty": "exact", "exact_fom": 12.0, "code_id": "x"}
        assert ppf._fom_value(record) == 12.0

    def test_upper_bound_uses_fom_ceiling(self):
        record = {"distance_certainty": "upper_bound", "fom_ceiling": 6.5, "code_id": "x"}
        assert ppf._fom_value(record) == 6.5

    def test_reported_uses_reported_fom(self):
        record = {"distance_certainty": "reported", "reported_fom": 4.0, "code_id": "x"}
        assert ppf._fom_value(record) == 4.0

    def test_unknown_certainty_raises(self):
        record = {"distance_certainty": "bogus", "code_id": "x"}
        with pytest.raises(ValueError, match="bogus"):
            ppf._fom_value(record)


# ---------------------------------------------------------------------------
# _frontier: strict (d, k) dominance
# ---------------------------------------------------------------------------

class TestFrontier:
    def test_strict_dominance_excludes_same_k_smaller_d(self):
        # A point at d=8,k=10 is dominated by d=12,k=10 (same k, smaller d)
        # and must NOT appear on the frontier under strict '>' comparison.
        points = [
            {"digest": "a", "d": 12, "k": 10, "evidence_tier": "exact"},
            {"digest": "b", "d": 8, "k": 10, "evidence_tier": "exact"},
            {"digest": "c", "d": 4, "k": 20, "evidence_tier": "exact"},
        ]
        frontier = ppf._frontier(points, "exact")
        assert frontier["d"] == [4, 12]
        assert frontier["k"] == [20, 10]
        assert frontier["digests"] == {"c", "a"}
        assert "b" not in frontier["digests"]

    def test_ties_at_the_same_d_are_all_included(self):
        points = [
            {"digest": "a", "d": 6, "k": 10, "evidence_tier": "exact"},
            {"digest": "b", "d": 6, "k": 10, "evidence_tier": "exact"},
        ]
        frontier = ppf._frontier(points, "exact")
        assert frontier["digests"] == {"a", "b"}

    def test_other_tiers_never_leak_into_the_exact_frontier(self):
        points = [
            {"digest": "a", "d": 20, "k": 5, "evidence_tier": "upper_bound"},
            {"digest": "b", "d": 4, "k": 8, "evidence_tier": "exact"},
        ]
        frontier = ppf._frontier(points, "exact")
        assert frontier["digests"] == {"b"}

    def test_empty_tier_returns_empty_curve(self):
        points = [{"digest": "a", "d": 4, "k": 8, "evidence_tier": "exact"}]
        frontier = ppf._frontier(points, "lower_bound")
        assert frontier == {"d": [], "k": [], "digests": set()}


# ---------------------------------------------------------------------------
# load_points: manifest + connectivity join, connected-only filter
# ---------------------------------------------------------------------------

class TestLoadPoints:
    def test_disconnected_codes_are_excluded(self, monkeypatch):
        fake_manifest = {"records": [
            {
                "family": "css", "canonical_digest": "connected1", "n": 72, "k": 4,
                "distance_value": 6, "distance_certainty": "exact", "exact_fom": 2.0,
                "primary_representation": {"A_terms": [(1, 0)], "B_terms": [(0, 1)]},
            },
            {
                "family": "css", "canonical_digest": "disconnected1", "n": 144, "k": 8,
                "distance_value": 6, "distance_certainty": "exact", "exact_fom": 2.0,
                "primary_representation": {"A_terms": [(1, 0)], "B_terms": [(0, 1)]},
            },
        ]}
        fake_conn = {
            "connected1": {"is_connected": True},
            "disconnected1": {"is_connected": False},
        }
        monkeypatch.setattr(ppf, "MANIFEST", fake_manifest)
        monkeypatch.setattr(ppf, "CONNECTIVITY_BY_DIGEST", fake_conn)

        points = ppf.load_points("css")
        assert [p["digest"] for p in points] == ["connected1"]

    def test_pbb_points_have_no_structural_family_key(self, monkeypatch):
        fake_manifest = {"records": [
            {
                "family": "pbb", "canonical_digest": "p1", "n": 36, "k": 2,
                "distance_value": 6, "distance_certainty": "exact", "exact_fom": 2.0,
            },
        ]}
        monkeypatch.setattr(ppf, "MANIFEST", fake_manifest)
        monkeypatch.setattr(ppf, "CONNECTIVITY_BY_DIGEST", {"p1": {"is_connected": True}})

        points = ppf.load_points("pbb")
        assert "structural_family" not in points[0]


# ---------------------------------------------------------------------------
# Full figure-index build against the real committed artifacts (acceptance)
# ---------------------------------------------------------------------------

class TestFullFigureIndexBuild:
    """Real, non-mocked build against the committed manifest/connectivity
    artifacts -- the acceptance check for the whole script."""

    def _build(self):
        figure_index = ppf.build_figure_index()
        fig = figure_index.pop("_fig")
        fig.clf()
        return figure_index

    def test_point_counts_match_the_connected_manifest_join(self):
        figure_index = self._build()
        by_panel = {}
        for p in figure_index["points"]:
            by_panel.setdefault(p["panel"], []).append(p)

        assert len(by_panel["kd_css"]) == 56
        assert len(by_panel["kd_pbb"]) == 1016

    def test_no_disconnected_digest_ever_appears(self):
        figure_index = self._build()
        for p in figure_index["points"]:
            conn = ppf.CONNECTIVITY_BY_DIGEST[p["digest"]]
            assert conn["is_connected"] is True

    def test_kd_frontier_is_strictly_monotonic_in_k_as_d_increases(self):
        figure_index = self._build()
        css_frontier = sorted(
            (p["d"], p["k"]) for p in figure_index["points"]
            if p["panel"] == "kd_css" and p["in_frontier"]
        )
        assert len(css_frontier) >= 2
        for (d1, k1), (d2, k2) in zip(css_frontier, css_frontier[1:]):
            assert d2 > d1
            assert k2 < k1

    def test_frontier_membership_only_true_on_kd_panels(self):
        figure_index = self._build()
        for p in figure_index["points"]:
            if p["panel"].startswith("fom_"):
                assert p["in_frontier"] is False

    def test_frontier_points_are_all_exact_or_lower_bound_tier(self):
        figure_index = self._build()
        for p in figure_index["points"]:
            if p["in_frontier"]:
                assert p["evidence_tier"] in ("exact", "lower_bound")

    def test_fom_panel_never_certifies_an_upper_bound_against_d_min(self):
        figure_index = self._build()
        statuses = set()
        for p in figure_index["points"]:
            if not p["panel"].startswith("fom_"):
                continue
            assert p["d"] >= p["d_min"]
            expected = "certified" if p["evidence_tier"] in ("exact", "lower_bound") else "not_excluded"
            assert p["d_min_status"] == expected
            statuses.add(p["d_min_status"])
        assert statuses == {"certified", "not_excluded"}

    def test_d_min_status_rule(self):
        assert ppf.d_min_status({"d": 6, "evidence_tier": "exact"}, 6) == "certified"
        assert ppf.d_min_status({"d": 24, "evidence_tier": "upper_bound"}, 6) == "not_excluded"
        assert ppf.d_min_status({"d": 5, "evidence_tier": "upper_bound"}, 6) is None
        assert ppf.d_min_status({"d": 8, "evidence_tier": "reported"}, 6) == "not_excluded"

    def test_schema_version_and_source_paths_recorded(self):
        figure_index = self._build()
        assert figure_index["schema_version"] == "pareto-figure-index-v1"
        assert figure_index["source_manifest"] == "results/catalogue_manifest.json"
        assert figure_index["source_connectivity"] == "results/catalogue_connectivity_audit.jsonl"


class TestOutputPathsResolveFromFileLocation:
    """Output paths must never depend on the caller's cwd."""

    def test_here_and_root_are_anchored_to_file_location(self):
        assert ppf.HERE == FIGURE_SCRIPT.resolve().parent
        assert ppf.ROOT == REPO_ROOT
        assert ppf.MANIFEST_PATH.is_absolute()
        assert ppf.CONNECTIVITY_PATH.is_absolute()
        assert ppf.FIGURE_INDEX_PATH.is_absolute()

"""Tests for paper/2606.02418/figures/fig_ler_curves.py's identity-driven
label/figure-index logic (not the rendered PDF/PNG pixels themselves)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
FIGURE_SCRIPT = REPO_ROOT / "paper" / "2606.02418" / "figures" / "fig_ler_curves.py"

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

_spec = importlib.util.spec_from_file_location("fig_ler_curves", FIGURE_SCRIPT)
flc = importlib.util.module_from_spec(_spec)
sys.modules["fig_ler_curves"] = flc
_spec.loader.exec_module(flc)


class TestCodeLabel:
    def test_exact_distance_has_no_leq(self, monkeypatch):
        monkeypatch.setitem(
            flc.DIGEST_TO_RECORD, "d1",
            {"n": 144, "k": 12, "distance_value": 12, "distance_certainty": "exact"},
        )
        assert flc._code_label("d1") == "[[144,12,12]]"

    def test_upper_bound_distance_uses_leq(self, monkeypatch):
        monkeypatch.setitem(
            flc.DIGEST_TO_RECORD, "d2",
            {"n": 360, "k": 20, "distance_value": 14, "distance_certainty": "upper_bound"},
        )
        assert flc._code_label("d2") == r"[[360,20,$\leq$14]]"


class TestBaseLabel:
    def test_base_label_reads_component_fields_not_manifest(self, monkeypatch):
        monkeypatch.setitem(
            flc.RAW_CURVES, "fake:0", {"manifest_digest": "dfake"},
        )
        monkeypatch.setitem(
            flc.CONNECTIVITY_BY_DIGEST, "dfake",
            {
                "component_sizes": [144, 144],
                "component_k": [12, 12],
                "base_distance": 12,
                "base_distance_certainty": "exact",
            },
        )
        assert flc._base_label("fake:0") == "[[144,12,12]]"


class TestDisplayLabel:
    def test_pbb_family_gets_prefix_and_no_replica_suffix(self, monkeypatch):
        monkeypatch.setitem(flc.RAW_CURVES, "fake:1", {"manifest_digest": "d3", "family": "pbb"})
        monkeypatch.setitem(
            flc.DIGEST_TO_RECORD, "d3",
            {"n": 72, "k": 4, "distance_value": 8, "distance_certainty": "exact"},
        )
        monkeypatch.delitem(flc.REPLICA_BY_PARENT, "fake:1", raising=False)
        assert flc._display_label("fake:1") == "PBB [[72,4,8]]"

    def test_replica_gets_relabeled_with_base_and_multiplicity(self, monkeypatch):
        monkeypatch.setitem(flc.RAW_CURVES, "fake:2", {"manifest_digest": "d4", "family": "css"})
        monkeypatch.setitem(
            flc.DIGEST_TO_RECORD, "d4",
            {"n": 288, "k": 24, "distance_value": 12, "distance_certainty": "exact"},
        )
        monkeypatch.setitem(
            flc.CONNECTIVITY_BY_DIGEST, "d4",
            {
                "component_sizes": [144, 144],
                "component_k": [12, 12],
                "base_distance": 12,
                "base_distance_certainty": "exact",
            },
        )
        monkeypatch.setitem(
            flc.REPLICA_BY_PARENT, "fake:2",
            {"replica_multiplicity": 2, "base_component_digest": "dbase"},
        )
        label = flc._display_label("fake:2")
        assert label == r"[[288,24,12]] $=$ [[144,12,12]]$^{\oplus2}$"


class TestFullFigureIndexBuild:
    """Real, non-mocked build against the committed identity/manifest/
    connectivity files -- the acceptance check for the whole script."""

    def _build(self):
        figure_index = flc.build_figure_index()
        fig = figure_index.pop("_fig")
        fig.clf()
        return figure_index

    def test_all_ten_curves_resolve_with_no_missing_data(self):
        figure_index = self._build()
        curves = figure_index["curves"]
        assert len(curves) == len(flc.CODES_TO_PLOT)
        for curve in curves:
            assert len(curve["manifest_digest"]) == 64
            assert curve["family"] in ("css", "pbb")
            assert curve["raw_or_derived"] == "raw"
            assert len(curve["sample_keys"]) > 0

    def test_the_two_known_milp_replicas_are_relabeled(self):
        """Known cases: [[288,24,12]] = [[144,12,12]]^2 and
        [[360,20,<=14]] = [[180,10,<=14]]^2 (threshold_simulation_milp rows
        1 and 5)."""
        figure_index = self._build()
        by_curve_id = {c["curve_id"]: c for c in figure_index["curves"]}

        r1 = by_curve_id["threshold_simulation_milp:1"]
        assert r1["is_relabeled_replica"] is True
        assert r1["replica_multiplicity"] == 2
        assert r1["displayed_label"] == r"[[288,24,12]] $=$ [[144,12,12]]$^{\oplus2}$"

        r5 = by_curve_id["threshold_simulation_milp:5"]
        assert r5["is_relabeled_replica"] is True
        assert r5["replica_multiplicity"] == 2
        assert r5["displayed_label"] == r"[[360,20,$\leq$14]] $=$ [[180,10,$\leq$14]]$^{\oplus2}$"

    def test_non_replica_curves_are_not_relabeled(self):
        figure_index = self._build()
        by_curve_id = {c["curve_id"]: c for c in figure_index["curves"]}
        gross = by_curve_id["threshold_simulation_milp:0"]
        assert gross["is_relabeled_replica"] is False
        assert gross["displayed_label"] == "[[144,12,12]]"
        assert gross["base_component_digest"] is None
        assert gross["replica_multiplicity"] is None

    def test_sample_keys_reference_valid_source_rows(self):
        figure_index = self._build()
        for curve in figure_index["curves"]:
            for key_curve_id, sample_index in curve["sample_keys"]:
                assert key_curve_id == curve["curve_id"]
                assert isinstance(sample_index, int)


class TestOutputPathsResolveFromFileLocation:
    """Output paths must never depend on the caller's cwd."""

    def test_here_and_root_are_anchored_to_file_location(self):
        assert flc.HERE == FIGURE_SCRIPT.resolve().parent
        assert flc.ROOT == REPO_ROOT
        assert flc.IDENTITY_PATH.is_absolute()
        assert flc.FIGURE_INDEX_PATH.is_absolute()

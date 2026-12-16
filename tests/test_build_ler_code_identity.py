"""Tests for scripts/build_ler_code_identity.py (raw LER-curve identity join)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_ler_code_identity as bli  # noqa: E402


class TestFamilyAndDigest:
    def test_css_spec_gives_css_family(self):
        spec = {
            "ell": 12, "m": 6,
            "A_terms": [(3, 0), (0, 1), (0, 2)],
            "B_terms": [(0, 3), (1, 0), (2, 0)],
        }
        family, digest = bli._family_and_digest(spec)
        assert family == "css"
        assert len(digest) == 64

    def test_pbb_spec_gives_pbb_family(self):
        spec = {
            "ell": 12, "m": 6,
            "A_terms": [(0, 1), (0, 2), (3, 0)],
            "B_terms": [(0, 3), (1, 0), (2, 0)],
            "C_terms": [(0, 1), (3, 1)],
            "D_terms": [(0, 3), (3, 3)],
        }
        family, digest = bli._family_and_digest(spec)
        assert family == "pbb"
        assert len(digest) == 64


class TestMatchSpecsToRows:
    def test_label_match_finds_by_label(self):
        rows = [{"label": "b"}, {"label": "a"}]
        specs = [{"label": "a", "x": 1}, {"label": "b", "x": 2}]
        matched = bli._match_specs_to_rows(rows, specs, match_by_position=False)
        assert [s["x"] for s in matched] == [2, 1]

    def test_label_match_raises_on_missing_label(self):
        rows = [{"label": "missing"}]
        specs = [{"label": "a"}]
        with pytest.raises(KeyError):
            bli._match_specs_to_rows(rows, specs, match_by_position=False)

    def test_positional_match_requires_equal_length(self):
        rows = [{"label": "a"}, {"label": "b"}]
        specs = [{"label": "a"}]
        with pytest.raises(ValueError):
            bli._match_specs_to_rows(rows, specs, match_by_position=True)

    def test_positional_match_ignores_label_text(self):
        rows = [{"label": "historical text"}]
        specs = [{"label": "current text", "x": 42}]
        matched = bli._match_specs_to_rows(rows, specs, match_by_position=True)
        assert matched == specs


class TestLoadGeneratorSpecs:
    def test_single_dict_attr_wrapped_in_list(self):
        specs = bli._load_generator_specs(
            "tests/threshold_simulation_360_12_24.py", "CODE"
        )
        assert len(specs) == 1
        assert specs[0]["label"] == "[[360,12,<=24]] PBB (top TRUSTED FOM)"

    def test_multiple_attrs_concatenated_in_order(self):
        specs = bli._load_generator_specs(
            "tests/threshold_simulation_missing.py", ("CODES_CSS", "CODES_PBB")
        )
        labels = [s["label"] for s in specs]
        assert labels == [
            "[[288,50,8]] MILP d=8, FOM=11.1 (cross-factored)",
            "[[144,8,12]] MILP d=12, FOM=8.0 (mixed-monomial)",
            "[[360,12,<=20]] PBB (best PBB FOM)",
        ]


class TestRunFromAnotherFolder:
    def test_build_identity_reads_from_the_repo_root_not_the_cwd(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        identity, _, errors = bli.build_identity()
        assert errors == []
        committed = json.loads((REPO_ROOT / bli.OUTPUT_PATH).read_text())
        assert json.loads(json.dumps(identity)) == committed


class TestFullRegistryJoin:
    """The real, non-mocked join against every committed source file --
    this is the acceptance check for the whole script."""

    @pytest.fixture(scope="class")
    def joined(self):
        raw_curves, curve_order, errors = bli.build_raw_curves(bli.SOURCE_REGISTRY)
        assert errors == []
        derived_curves = bli.build_derived_curves(raw_curves)
        return raw_curves, curve_order, derived_curves

    def test_all_24_rows_join_with_no_errors(self, joined):
        raw_curves, curve_order, _ = joined
        assert len(raw_curves) == 24
        assert len(curve_order) == 24

    def test_raw_curve_schema(self, joined):
        raw_curves, _, _ = joined
        required = {
            "source_path", "source_row_index", "source_sha256", "curve_id",
            "manifest_digest", "family", "noise_model",
            "connectivity_digest_reference", "n_samples",
        }
        for curve in raw_curves.values():
            assert required <= set(curve)
            assert curve["family"] in ("css", "pbb")
            assert len(curve["manifest_digest"]) == 64

    def test_both_n360_milp_replicas_are_derived(self, joined):
        """Both n=360 simulated CSS rows are replicas:
        [[360,16,<=14]] and [[360,20,<=14]] from
        threshold_simulation_milp.json rows 4 and 5."""
        _, _, derived_curves = joined
        parent_ids = {d["parent_curve_id"] for d in derived_curves.values()}
        assert "threshold_simulation_milp:4" in parent_ids
        assert "threshold_simulation_milp:5" in parent_ids

    def test_derived_curve_schema(self, joined):
        _, _, derived_curves = joined
        for derived in derived_curves.values():
            assert derived["derived_from_replica"] is True
            assert derived["replica_multiplicity"] >= 2
            assert derived["formula_version"] == bli.REPLICA_FORMULA_VERSION
            assert len(derived["base_component_digest"]) == 64

    def test_shared_codes_across_noise_models_get_the_same_manifest_digest(self, joined):
        """[[360,12,<=20]] and [[360,12,<=24]] were each simulated under both
        noise models -- the join must resolve them to one digest apiece."""
        raw_curves, _, _ = joined
        d20_capacity = raw_curves["threshold_simulation_missing:2"]["manifest_digest"]
        d20_depol = raw_curves["threshold_simulation_360_12_20_depol:0"]["manifest_digest"]
        assert d20_capacity == d20_depol

        d24_capacity = raw_curves["threshold_simulation_360_12_24:0"]["manifest_digest"]
        d24_depol = raw_curves["threshold_simulation_360_12_24_depol:0"]["manifest_digest"]
        assert d24_capacity == d24_depol

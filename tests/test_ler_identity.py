"""LER code-identity coverage of scripts/build_ler_code_identity.py and
paper/2606.02418/figures/fig_ler_curves.py.

Complements, and deliberately does not duplicate:

  - tests/test_build_ler_code_identity.py, which already re-runs the real
    build_raw_curves()/build_derived_curves() join in-process and checks
    the resulting dicts (all 24 rows join with no errors, raw-curve
    schema, the two n=360 MILP replicas, shared-digest resolution across
    noise models). This file instead checks the *persisted*
    results/ler_code_identity.json artifact itself -- the thing
    fig_ler_curves.py (and any other downstream consumer) actually reads
    -- and its join back against results/catalogue_manifest.json and
    results/catalogue_connectivity_audit.jsonl by canonical digest.

  - tests/test_fig_ler_curves.py, whose
    TestFullFigureIndexBuild::test_non_replica_curves_are_not_relabeled
    checks only 1 of the 8 non-replica curves among the 10 plotted
    (threshold_simulation_milp:0). This file closes that gap: it checks
    all 8, guarding against future over-flagging (a code wrongly relabeled
    as a replica when it is not one).

No mocking of the core join/identity logic: every check below reads real
committed artifacts and/or calls the real, unmodified
build_figure_index()/build_raw_curves() functions.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from tests.conftest import paper_v2_present

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_ler_code_identity as bli  # noqa: E402

IDENTITY_PATH = REPO_ROOT / "results" / "ler_code_identity.json"
FIGURE_INDEX_PATH = REPO_ROOT / "results" / "ler_figure_index.json"
MANIFEST_PATH = REPO_ROOT / "results" / "catalogue_manifest.json"
CONNECTIVITY_PATH = REPO_ROOT / "results" / "catalogue_connectivity_audit.jsonl"
FIGURE_SCRIPT = REPO_ROOT / "paper" / "2606.02418" / "figures" / "fig_ler_curves.py"

pytestmark = pytest.mark.skipif(
    not (IDENTITY_PATH.exists() and FIGURE_INDEX_PATH.exists() and MANIFEST_PATH.exists()
         and CONNECTIVITY_PATH.exists() and FIGURE_SCRIPT.exists()),
    reason="LER code-identity artifacts or figure script not present",
)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


import matplotlib  # noqa: E402
matplotlib.use("Agg")

# The figure script runs on import; load it only when paper/2606.02418 holds
# the revised sources. Tests that use it are marked paper_v2.
flc = None
if paper_v2_present():
    _spec = importlib.util.spec_from_file_location("fig_ler_curves_v2", FIGURE_SCRIPT)
    flc = importlib.util.module_from_spec(_spec)
    sys.modules["fig_ler_curves_v2"] = flc
    _spec.loader.exec_module(flc)

# The two curves the figure relabels as homogeneous replicas (confirmed
# against the real committed results/ler_figure_index.json).
REPLICA_CURVE_IDS = {"threshold_simulation_milp:1", "threshold_simulation_milp:5"}


@pytest.fixture(scope="module")
def identity():
    return json.loads(IDENTITY_PATH.read_text())


@pytest.fixture(scope="module")
def figure_index():
    return json.loads(FIGURE_INDEX_PATH.read_text())


@pytest.fixture(scope="module")
def manifest_by_digest():
    manifest = json.loads(MANIFEST_PATH.read_text())
    return {r["canonical_digest"]: r for r in manifest["records"]}


@pytest.fixture(scope="module")
def connectivity_by_digest():
    return {row["canonical_digest"]: row for row in _load_jsonl(CONNECTIVITY_PATH)}


class TestLerCodeIdentitySchema:
    """Schema/existence checks against the real committed
    results/ler_code_identity.json."""

    def test_schema_version_and_counts(self, identity):
        assert identity["schema_version"] == "ler-code-identity-v1"
        assert identity["raw_curve_count"] == len(identity["raw_curves"]) == 24
        assert identity["derived_curve_count"] == len(identity["derived_curves"]) == 7

    def test_raw_curve_required_fields(self, identity):
        required = {
            "source_path", "source_row_index", "source_sha256", "source_label",
            "curve_id", "manifest_digest", "family", "noise_model",
            "connectivity_digest_reference", "n_samples",
        }
        for curve_id, curve in identity["raw_curves"].items():
            assert curve["curve_id"] == curve_id
            assert required <= set(curve)
            assert len(curve["manifest_digest"]) == 64
            assert curve["family"] in ("css", "pbb")

    def test_derived_curve_required_fields(self, identity):
        for derived_id, derived in identity["derived_curves"].items():
            assert derived["derived_curve_id"] == derived_id
            assert derived["derived_from_replica"] is True
            assert derived["replica_multiplicity"] >= 2
            assert derived["formula_version"] == bli.REPLICA_FORMULA_VERSION
            assert derived["parent_curve_id"] in identity["raw_curves"]
            assert len(derived["base_component_digest"]) == 64


class TestCodeIdentityJoinsByCanonicalDigest:
    """Each LER curve's code identity resolves against
    results/catalogue_manifest.json by canonical digest (checked against
    the persisted identity/figure-index artifacts, not by re-running the
    join)."""

    def test_every_raw_curve_digest_resolves_in_the_manifest(self, identity, manifest_by_digest):
        for curve_id, curve in identity["raw_curves"].items():
            digest = curve["manifest_digest"]
            assert digest in manifest_by_digest, f"{curve_id}: digest {digest} not in manifest"
            record = manifest_by_digest[digest]
            assert record["family"] == curve["family"]

    def test_every_raw_curve_connectivity_reference_resolves(self, identity, connectivity_by_digest):
        for curve_id, curve in identity["raw_curves"].items():
            ref = curve["connectivity_digest_reference"]
            assert ref in connectivity_by_digest, f"{curve_id}: connectivity ref {ref} missing"

    def test_every_derived_curve_base_digest_matches_its_parents_connectivity_row(
        self, identity, connectivity_by_digest,
    ):
        for derived in identity["derived_curves"].values():
            parent = identity["raw_curves"][derived["parent_curve_id"]]
            conn = connectivity_by_digest[parent["connectivity_digest_reference"]]
            assert conn["is_homogeneous_replica"] is True
            assert conn["base_component_digest"] == derived["base_component_digest"]

    def test_every_plotted_figure_curve_digest_resolves_in_the_manifest(
        self, figure_index, manifest_by_digest,
    ):
        for curve in figure_index["curves"]:
            digest = curve["manifest_digest"]
            assert digest in manifest_by_digest
            record = manifest_by_digest[digest]
            assert record["n"] == manifest_by_digest[digest]["n"]
            assert record["family"] == curve["family"]

    def test_figure_index_declares_its_source_identity_file(self, figure_index):
        assert figure_index["source_identity_file"] == "results/ler_code_identity.json"


class TestTwoReplicaCurvesCorrectlyLabeled:
    """The 2 relabeled replica curves are correctly labeled per the real
    committed results/ler_figure_index.json."""

    def test_replica_curve_ids_match_the_committed_figure_index(self, figure_index):
        actual_replica_ids = {
            c["curve_id"] for c in figure_index["curves"] if c["is_relabeled_replica"]
        }
        assert actual_replica_ids == REPLICA_CURVE_IDS

    def test_288_24_12_replica_label_and_multiplicity(self, figure_index):
        by_id = {c["curve_id"]: c for c in figure_index["curves"]}
        r = by_id["threshold_simulation_milp:1"]
        assert r["is_relabeled_replica"] is True
        assert r["replica_multiplicity"] == 2
        assert r["displayed_label"] == r"[[288,24,12]] $=$ [[144,12,12]]$^{\oplus2}$"
        assert r["base_component_digest"] is not None

    def test_360_20_leq14_replica_label_and_multiplicity(self, figure_index):
        by_id = {c["curve_id"]: c for c in figure_index["curves"]}
        r = by_id["threshold_simulation_milp:5"]
        assert r["is_relabeled_replica"] is True
        assert r["replica_multiplicity"] == 2
        assert r["displayed_label"] == r"[[360,20,$\leq$14]] $=$ [[180,10,$\leq$14]]$^{\oplus2}$"
        assert r["base_component_digest"] is not None

    def test_replica_curves_are_a_strict_subset_of_the_ten_plotted(self, figure_index):
        all_ids = {c["curve_id"] for c in figure_index["curves"]}
        assert REPLICA_CURVE_IDS <= all_ids
        assert len(all_ids) == 10


class TestAllEightNonReplicaCurvesAreNotFlagged:
    """Regression guard against over-flagging: closes the gap in
    tests/test_fig_ler_curves.py::test_non_replica_curves_are_not_relabeled,
    which checks only 1 of the 8 non-replica curves
    (threshold_simulation_milp:0). Checks all 8, against both the
    committed results/ler_figure_index.json and a fresh, real,
    non-mocked rebuild via flc.build_figure_index()."""

    def _non_replica_curve_ids(self, figure_index):
        return [
            c["curve_id"] for c in figure_index["curves"]
            if c["curve_id"] not in REPLICA_CURVE_IDS
        ]

    def test_exactly_eight_non_replica_curves_in_the_committed_index(self, figure_index):
        non_replica = self._non_replica_curve_ids(figure_index)
        assert len(non_replica) == 8

    def test_none_of_the_eight_are_flagged_as_replicas_in_committed_index(self, figure_index):
        by_id = {c["curve_id"]: c for c in figure_index["curves"]}
        for curve_id in self._non_replica_curve_ids(figure_index):
            curve = by_id[curve_id]
            assert curve["is_relabeled_replica"] is False, (
                f"{curve_id} unexpectedly flagged as a replica")
            assert curve["base_component_digest"] is None
            assert curve["replica_multiplicity"] is None
            # A non-replica label never contains the replica-equation marker.
            assert "$=$" not in curve["displayed_label"]

    @pytest.mark.paper_v2
    def test_none_of_the_eight_are_flagged_in_a_fresh_rebuild(self):
        """Same guard, but against a fresh (real, unmocked) rebuild via
        flc.build_figure_index() rather than the persisted JSON, so a
        regression introduced between commits (not yet re-run into
        results/ler_figure_index.json) would still be caught."""
        figure_index = flc.build_figure_index()
        fig = figure_index.pop("_fig")
        fig.clf()

        by_id = {c["curve_id"]: c for c in figure_index["curves"]}
        for curve_id, _color, _marker in flc.CODES_TO_PLOT:
            if curve_id in REPLICA_CURVE_IDS:
                continue
            curve = by_id[curve_id]
            assert curve["is_relabeled_replica"] is False, (
                f"{curve_id} unexpectedly flagged as a replica in a fresh rebuild")

    def test_all_eight_labels_match_the_plain_code_label_format(self, figure_index, manifest_by_digest):
        """Every non-replica curve's displayed_label is exactly
        _code_label(digest) (optionally "PBB "-prefixed) -- never a
        replica-equation string -- recomputed independently from the real
        manifest record rather than trusted at face value."""
        by_id = {c["curve_id"]: c for c in figure_index["curves"]}
        for curve_id in self._non_replica_curve_ids(figure_index):
            curve = by_id[curve_id]
            record = manifest_by_digest[curve["manifest_digest"]]
            n, k, d = record["n"], record["k"], record["distance_value"]
            d_text = str(d) if record["distance_certainty"] == "exact" else rf"$\leq${d}"
            expected = f"[[{n},{k},{d_text}]]"
            if curve["family"] == "pbb":
                expected = f"PBB {expected}"
            assert curve["displayed_label"] == expected, (
                f"{curve_id}: expected {expected!r}, got {curve['displayed_label']!r}")


class TestRawCurveJoinAgainstPersistedIdentity:
    """The manifest_digest and family recorded in the persisted
    results/ler_code_identity.json for each of the 10 plotted curves
    matches what a fresh join would compute right now (catches identity.json
    going stale relative to the manifest without re-running the full
    build_ler_code_identity.py script)."""

    @pytest.mark.paper_v2
    def test_plotted_curves_digest_and_family_match_a_fresh_recompute(self, identity):
        raw_curves = identity["raw_curves"]
        for curve_id, _color, _marker in flc.CODES_TO_PLOT:
            assert curve_id in raw_curves
            source_path = raw_curves[curve_id]["source_path"]
            entry = next(e for e in bli.SOURCE_REGISTRY if e["source_path"] == source_path)
            rows = bli._load_source_rows(source_path)
            specs = bli._load_generator_specs(entry["generator_path"], entry["generator_attr"])
            matched = bli._match_specs_to_rows(rows, specs, entry.get("match_by_position", False))
            row_index = raw_curves[curve_id]["source_row_index"]
            family, digest = bli._family_and_digest(matched[row_index])
            assert family == raw_curves[curve_id]["family"]
            assert digest == raw_curves[curve_id]["manifest_digest"]

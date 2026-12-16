"""Tests for the distance-evidence production boundary.

Covers the WS0 solver and witness test-coverage requirements:
exact / incumbent / no-incumbent-timeout paths for both MILP evidence
functions, upper_bound paths for both BP-OSD evidence functions, the
witness validator's three rejection classes (wrong weight, noncommuting,
stabilizer-row-space) exercised through every accepted evidence path, and
the k=0 trivial-code convention. Legacy-caller timeout-regression coverage
(the 9 callers migrated for the MILP timeout-sentinel fix) lives in
``test_distance_evidence_legacy_timeout.py``.
"""

import numpy as np
import pytest

import evaluation.distance_evidence as distance_evidence
from evaluation.bb_code import build_bb_code
from evaluation.pbb_code import build_pbb_code
from evaluation.distance_evidence import (
    compute_distance_milp_evidence,
    compute_distance_milp_symplectic_evidence,
    estimate_distance_noncss_evidence,
    run_css_bposd_150k_evidence,
    validate_witness,
)

# (ell=3, m=3) BB code -- n=18, k=4, d=2. Small enough for MILP to solve
# every logical to optimality in well under a second.
CSS_A = [(0, 0), (0, 1), (1, 0)]
CSS_B = [(0, 0), (0, 2), (0, 1)]

# (ell=6, m=3) PBB code -- n=36, k=4, d=2. C/D found via the same
# achievable-commutativity search used in test_bposd_noncss.py, fixed here
# for determinism.
PBB_A = [(0, 0), (0, 1), (0, 2)]
PBB_B = [(1, 0), (0, 0), (0, 1)]
PBB_C = [(3, 1), (5, 0), (4, 1), (0, 0)]
PBB_D = [(5, 1), (2, 1)]


@pytest.fixture(scope="module")
def css_code():
    return build_bb_code(3, 3, CSS_A, CSS_B)


@pytest.fixture(scope="module")
def noncss_code():
    return build_pbb_code(6, 3, PBB_A, PBB_B, PBB_C, PBB_D)


class _StubCode:
    """Minimal k=0 stand-in.

    Every evidence function checks ``code.dimension`` before touching any
    solver/decoder internals, so a stub exposing just the two attributes
    ``_trivial_k0_evidence`` reads is sufficient.
    """

    def __init__(self, n, k):
        self.num_qudits = n
        self.dimension = k


# --- validate_witness: acceptance and the three rejection classes ---


class TestValidateWitness:
    def test_accepts_genuine_witness_css(self, css_code):
        ev = compute_distance_milp_evidence(css_code, timeout_per_logical=10, total_timeout=30)
        wx, wz = np.array(ev.witness["x"]), np.array(ev.witness["z"])
        accepted, reason = validate_witness(css_code, wx, wz, ev.weight)
        assert accepted and reason == "ok"

    def test_accepts_genuine_witness_noncss(self, noncss_code):
        ev = compute_distance_milp_symplectic_evidence(
            noncss_code, timeout_per_logical=10, total_timeout=30
        )
        wx, wz = np.array(ev.witness["x"]), np.array(ev.witness["z"])
        accepted, reason = validate_witness(noncss_code, wx, wz, ev.weight)
        assert accepted and reason == "ok"

    def test_rejects_wrong_weight(self, css_code):
        ev = compute_distance_milp_evidence(css_code, timeout_per_logical=10, total_timeout=30)
        wx, wz = np.array(ev.witness["x"]), np.array(ev.witness["z"])
        accepted, reason = validate_witness(css_code, wx, wz, ev.weight + 1)
        assert not accepted
        assert reason.startswith("weight_mismatch")

    def test_rejects_stabilizer_row(self, css_code):
        # A genuine stabilizer commutes with every stabilizer (all
        # stabilizers mutually commute by definition) and acts trivially on
        # every logical -- exactly the "inside the stabilizer row space"
        # case the validator must reject.
        n = css_code.num_qudits
        stab = np.array(css_code.matrix, dtype=int) % 2
        row = stab[0]
        wx, wz = row[:n], row[n:]
        weight = int(np.count_nonzero(wx | wz))
        accepted, reason = validate_witness(css_code, wx, wz, weight)
        assert not accepted
        assert reason == "trivial_logical_action"

    def test_rejects_noncommuting_vector(self, css_code):
        # Weight-1 X on qubit 0 anticommutes with any Z-stabilizer touching
        # qubit 0; this code's qubit 0 has nonzero Z-support somewhere.
        n = css_code.num_qudits
        wx = np.zeros(n, dtype=int)
        wx[0] = 1
        wz = np.zeros(n, dtype=int)
        accepted, reason = validate_witness(css_code, wx, wz, 1)
        assert not accepted
        assert reason == "anticommutes_with_stabilizer"

    def test_rejects_shape_mismatch(self, css_code):
        accepted, reason = validate_witness(css_code, np.zeros(3), np.zeros(3), 0)
        assert not accepted
        assert reason == "shape_mismatch"


# --- k=0 trivial-code convention, all four evidence functions ---


class TestKZeroTrivialCode:
    def test_all_four_functions_report_undefined_distance(self):
        # No logical exists, so no witness can back a weight: the class
        # invariant forces weight=None and certainty="none".
        stub = _StubCode(n=10, k=0)
        for fn in (
            compute_distance_milp_evidence,
            compute_distance_milp_symplectic_evidence,
            estimate_distance_noncss_evidence,
            run_css_bposd_150k_evidence,
        ):
            ev = fn(stub)
            assert ev.weight is None
            assert ev.certainty == "none"
            assert ev.solver_status == "no_logicals_k0"
            assert ev.witness is None


# --- compute_distance_milp_evidence: exact / incumbent / timeout / rejected ---


class TestMilpEvidenceCSS:
    def test_exact_path(self, css_code):
        ev = compute_distance_milp_evidence(css_code, timeout_per_logical=10, total_timeout=30)
        assert ev.certainty == "exact"
        assert ev.solver_status == "optimal"
        assert ev.weight is not None and ev.weight >= 1
        assert ev.witness is not None

    def test_incumbent_path(self, css_code, monkeypatch):
        real = compute_distance_milp_evidence(css_code, timeout_per_logical=10, total_timeout=30)
        fake_details = {**real.details, "exact": False}

        def fake_milp(*args, **kwargs):
            return real.weight, fake_details

        monkeypatch.setattr(distance_evidence, "compute_distance_milp", fake_milp)
        ev = compute_distance_milp_evidence(css_code)
        assert ev.certainty == "upper_bound"
        assert ev.solver_status == "incumbent"
        assert ev.weight == real.weight

    def test_no_incumbent_timeout_path(self, css_code, monkeypatch):
        n = css_code.num_qudits
        sentinel_details = {
            "d_x": 0, "d_z": 0, "k": css_code.dimension, "exact": False,
            "weight": None, "bound_kind": "none", "d_x_computed": True,
            "num_logicals_checked": 0, "logicals_optimal": 0,
            "logicals_incumbent": 0, "total_logicals": 2 * css_code.dimension,
            "time_s": 1.0, "timeout_per_logical": 10, "all_timeout": True,
            "rigorous_lower_bound": None, "witness": None,
        }

        def fake_milp(*args, **kwargs):
            return 0, sentinel_details

        monkeypatch.setattr(distance_evidence, "compute_distance_milp", fake_milp)
        ev = compute_distance_milp_evidence(css_code)
        assert ev.weight is None
        assert ev.certainty == "none"
        assert ev.solver_status == "no_incumbent_timeout"
        assert ev.witness is None
        # A timeout proves no lower bound.
        assert ev.details.get("rigorous_lower_bound") is None

    def test_witness_rejected_path(self, css_code, monkeypatch):
        real = compute_distance_milp_evidence(css_code, timeout_per_logical=10, total_timeout=30)
        # Claim a weight that does not match the captured witness.
        tampered_details = {**real.details, "witness": real.witness}

        def fake_milp(*args, **kwargs):
            return real.weight + 3, tampered_details

        monkeypatch.setattr(distance_evidence, "compute_distance_milp", fake_milp)
        ev = compute_distance_milp_evidence(css_code)
        assert ev.weight is None
        assert ev.certainty == "none"
        assert ev.solver_status.startswith("witness_rejected:weight_mismatch")


class TestMilpEvidencePBB:
    def test_exact_path(self, noncss_code):
        ev = compute_distance_milp_symplectic_evidence(
            noncss_code, timeout_per_logical=10, total_timeout=30
        )
        assert ev.certainty == "exact"
        assert ev.solver_status == "optimal"
        assert ev.witness is not None

    def test_no_incumbent_timeout_path(self, noncss_code, monkeypatch):
        sentinel_details = {
            "k": noncss_code.dimension, "exact": False, "weight": None,
            "bound_kind": "none", "all_timeout": True,
            "rigorous_lower_bound": None, "witness": None,
            "time_s": 1.0,
        }

        def fake_milp_symp(*args, **kwargs):
            return 0, sentinel_details

        monkeypatch.setattr(distance_evidence, "compute_distance_milp_symplectic", fake_milp_symp)
        ev = compute_distance_milp_symplectic_evidence(noncss_code)
        assert ev.weight is None
        assert ev.certainty == "none"
        assert ev.solver_status == "no_incumbent_timeout"
        assert ev.witness is None

    def test_witness_rejected_path(self, noncss_code, monkeypatch):
        real = compute_distance_milp_symplectic_evidence(
            noncss_code, timeout_per_logical=10, total_timeout=30
        )
        tampered_details = {**real.details, "witness": real.witness}

        def fake_milp_symp(*args, **kwargs):
            return real.weight + 3, tampered_details

        monkeypatch.setattr(distance_evidence, "compute_distance_milp_symplectic", fake_milp_symp)
        ev = compute_distance_milp_symplectic_evidence(noncss_code)
        assert ev.weight is None
        assert ev.certainty == "none"
        assert ev.solver_status.startswith("witness_rejected:weight_mismatch")


class TestEarlyStopNeverExact:
    """An early-stop break minimizes over a subset of logicals only, so the
    result must never be flagged exact -- even when every logical it did
    solve was solved to optimality."""

    def test_pbb_early_stop_after_first_logical_is_not_exact(self, noncss_code):
        from evaluation.distance_milp import compute_distance_milp_symplectic

        n = noncss_code.num_qudits
        d, details = compute_distance_milp_symplectic(
            noncss_code, timeout_per_logical=10, total_timeout=30, early_stop=n)
        assert details["num_logicals_checked"] < details["total_logicals"]
        assert details["exact"] is False

    def test_pbb_full_run_is_exact(self, noncss_code):
        from evaluation.distance_milp import compute_distance_milp_symplectic

        d, details = compute_distance_milp_symplectic(
            noncss_code, timeout_per_logical=10, total_timeout=30, early_stop=None)
        assert details["num_logicals_checked"] == details["total_logicals"]
        assert details["exact"] is True

    def test_bounded_recovery_early_stop_reports_incumbent(self, noncss_code):
        ev = distance_evidence.recover_bounded_witness_pbb(
            noncss_code, noncss_code.num_qudits, timeout_per_logical=10, total_timeout=30)
        assert ev.weight is not None
        assert ev.certainty == "upper_bound"
        assert ev.solver_status == "incumbent"


# --- BP-OSD evidence: always upper_bound, never exact; rejection paths ---


class TestBpOsdEvidenceCSS:
    def test_upper_bound_path(self, css_code):
        ev = run_css_bposd_150k_evidence(css_code, seeds=(42, 137), trials_per_batch=200)
        assert ev.certainty == "upper_bound"
        assert ev.solver_status == "bp_osd_upper_bound"
        assert ev.weight is not None
        assert ev.witness is not None

    def test_witness_rejected_path(self, css_code, monkeypatch):
        # Inject a genuine pure-X stabilizer row (rows 0-8 of this code)
        # as the "found" witness on the very first _decode_channel call;
        # every other call reports no improvement. The lifted full operator
        # is then exactly a stabilizer -- trivial logical action, rejected.
        n = css_code.num_qudits
        stab = np.array(css_code.matrix, dtype=int) % 2
        pure_x_row = stab[0][:n]
        weight = int(np.count_nonzero(pure_x_row))
        calls = {"n": 0}

        def fake_decode_channel(check_matrix, logical_matrix, num_trials, *, rng, return_witness, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return weight, pure_x_row.copy()
            return n, None

        monkeypatch.setattr(distance_evidence, "_decode_channel", fake_decode_channel)
        ev = run_css_bposd_150k_evidence(css_code, seeds=(42,), trials_per_batch=10)
        assert ev.weight is None
        assert ev.certainty == "none"
        assert ev.solver_status == "witness_rejected:trivial_logical_action"


class TestBpOsdEvidencePBB:
    def test_upper_bound_path(self, noncss_code):
        ev = estimate_distance_noncss_evidence(noncss_code, seeds=(42, 137), num_trials=200)
        assert ev.certainty == "upper_bound"
        assert ev.solver_status == "bp_osd_upper_bound"
        assert ev.weight is not None
        assert ev.witness is not None

    def test_no_witness_found_path(self, noncss_code, monkeypatch):
        n = noncss_code.num_qudits

        def fake_estimate(*args, **kwargs):
            return n, None

        monkeypatch.setattr(distance_evidence, "estimate_distance_noncss", fake_estimate)
        ev = estimate_distance_noncss_evidence(noncss_code, seeds=(42,), num_trials=10)
        assert ev.weight is None
        assert ev.certainty == "none"
        assert ev.solver_status == "no_witness_found"

    def test_witness_rejected_path(self, noncss_code, monkeypatch):
        # A genuine stabilizer row of the *symplectic* matrix is trivial by
        # the same commutation argument as the CSS case above.
        n = noncss_code.num_qudits
        stab = np.array(noncss_code.matrix, dtype=int) % 2
        row = stab[0]
        weight = int(np.count_nonzero(row[:n] | row[n:]))

        def fake_estimate(*args, **kwargs):
            return weight, row.copy()

        monkeypatch.setattr(distance_evidence, "estimate_distance_noncss", fake_estimate)
        ev = estimate_distance_noncss_evidence(noncss_code, seeds=(42,), num_trials=10)
        assert ev.weight is None
        assert ev.certainty == "none"
        assert ev.solver_status == "witness_rejected:trivial_logical_action"


# --- DistanceEvidence.to_dict() ---


def test_to_dict_roundtrips_all_fields(css_code):
    ev = compute_distance_milp_evidence(css_code, timeout_per_logical=10, total_timeout=30)
    d = ev.to_dict()
    assert d["weight"] == ev.weight
    assert d["certainty"] == ev.certainty
    assert d["witness"] == ev.witness
    assert isinstance(d["protocol"], dict)

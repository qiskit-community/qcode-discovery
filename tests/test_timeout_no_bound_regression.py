"""Regression: a timeout-only MILP result never populates a bound, d or FOM.

Drives the *real* ``compute_distance_milp``/``compute_distance_milp_symplectic``
code paths into their no-incumbent branch by monkeypatching the per-logical
ILP solvers to report "no solution", across every ``early_stop`` setting
(the fabricated ``early_stop + 1`` lower bound used to depend on it), and
checks each production consumer layered on top.

Also covers the witness-returning upper-bound helpers and the bounded
recovery APIs added by the connectivity-audit-v2 remediation.
"""

from __future__ import annotations

import numpy as np
import pytest

import evaluation.distance_milp as distance_milp
from evaluation.bb_code import build_bb_code
from evaluation.distance_evidence import (
    compute_distance_milp_evidence,
    compute_distance_milp_symplectic_evidence,
    recover_bounded_witness_css,
    recover_bounded_witness_pbb,
    symplectic_weight_witness_pbb,
    validate_witness,
)
from evaluation.distance_milp import (
    compute_distance_milp,
    compute_distance_milp_symplectic,
    symplectic_weight_bound,
)
from evaluation.evaluator import evaluate_candidate_milp
from evaluation.pbb_code import build_pbb_code, symplectic_weight_bound_pbb

# Same small fixtures as tests/test_distance_evidence.py (both have d=2).
CSS_ELL, CSS_M = 3, 3
CSS_A = [(0, 0), (0, 1), (1, 0)]
CSS_B = [(0, 0), (0, 2), (0, 1)]
PBB_A = [(0, 0), (0, 1), (0, 2)]
PBB_B = [(1, 0), (0, 0), (0, 1)]
PBB_C = [(3, 1), (5, 0), (4, 1), (0, 0)]
PBB_D = [(5, 1), (2, 1)]

EARLY_STOPS = [None, 1, 2, 4, 10]


@pytest.fixture(scope="module")
def css_code():
    return build_bb_code(CSS_ELL, CSS_M, CSS_A, CSS_B)


@pytest.fixture(scope="module")
def pbb_code():
    return build_pbb_code(6, 3, PBB_A, PBB_B, PBB_C, PBB_D)


@pytest.fixture
def no_incumbent(monkeypatch):
    """Every per-logical ILP solve returns no feasible solution."""

    def fake(*args, return_witness=False, **kwargs):
        return (None, False, None) if return_witness else (None, False)

    monkeypatch.setattr(distance_milp, "ilp_min_weight", fake)
    monkeypatch.setattr(distance_milp, "ilp_min_weight_symplectic", fake)


def _assert_no_bound(d, details):
    assert details["all_timeout"] is True
    assert details["bound_kind"] == "none"
    assert details["exact"] is False
    assert details["weight"] is None
    assert details["rigorous_lower_bound"] is None
    assert d is None  # no distance known; never a 0 sentinel


@pytest.mark.parametrize("early_stop", EARLY_STOPS)
@pytest.mark.parametrize("capture_witness", [False, True])
class TestSolverTimeoutCarriesNoBound:
    def test_css(self, css_code, no_incumbent, early_stop, capture_witness):
        d, details = compute_distance_milp(
            css_code, timeout_per_logical=1, total_timeout=5,
            early_stop=early_stop, capture_witness=capture_witness,
        )
        _assert_no_bound(d, details)
        if capture_witness:
            assert details["witness"] is None

    def test_symplectic(self, pbb_code, no_incumbent, early_stop, capture_witness):
        d, details = compute_distance_milp_symplectic(
            pbb_code, timeout_per_logical=1, total_timeout=5,
            early_stop=early_stop, capture_witness=capture_witness,
        )
        _assert_no_bound(d, details)
        if capture_witness:
            assert details["witness"] is None


class TestConsumersOfTimeout:
    def test_css_evidence(self, css_code, no_incumbent):
        ev = compute_distance_milp_evidence(css_code, timeout_per_logical=1, total_timeout=5)
        assert ev.weight is None and ev.certainty == "none" and ev.witness is None
        assert ev.details["rigorous_lower_bound"] is None

    def test_pbb_evidence(self, pbb_code, no_incumbent):
        ev = compute_distance_milp_symplectic_evidence(
            pbb_code, timeout_per_logical=1, total_timeout=5,
        )
        assert ev.weight is None and ev.certainty == "none" and ev.witness is None
        assert ev.details["rigorous_lower_bound"] is None

    def test_evaluate_candidate_milp(self, no_incumbent):
        # early_stop=1 sits below d_symp so the MILP stage is reached.
        r = evaluate_candidate_milp(
            CSS_ELL, CSS_M, CSS_A, CSS_B,
            milp_timeout_per_logical=1, milp_total_timeout=5, milp_early_stop=1,
        )
        assert r["stage"] == "milp_unresolved_timeout"
        assert r["d"] is None
        assert r["fom"] is None
        assert r["score"] == 0.01  # search-ranking heuristic only
        assert r["d_is_exact"] is False
        assert r["distance_trusted"] is False
        assert r["milp_details"]["rigorous_lower_bound"] is None

    def test_evaluate_milp_parallel_survives_timeout(self, monkeypatch, tmp_path):
        # A None d/fom must not crash the incremental save or the progress
        # log, and must not be persisted as a distance.
        import concurrent.futures
        import evaluation.evaluator as evaluator

        timeout_row = {
            "ell": CSS_ELL, "m": CSS_M, "A_terms": CSS_A, "B_terms": CSS_B,
            "n": 18, "k": 4, "d": None, "fom": None, "d_is_exact": False,
            "score": 0.01, "stage": "milp_unresolved_timeout",
        }
        monkeypatch.setattr(evaluator, "_milp_worker", lambda args: dict(timeout_row))
        monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
        save = tmp_path / "milp.jsonl"
        results = evaluator.evaluate_milp_parallel(
            [(CSS_ELL, CSS_M, CSS_A, CSS_B)], max_workers=1, save_path=str(save),
        )
        assert [r["d"] for r in results] == [None]
        assert not save.exists() or save.read_text() == ""

    def test_evaluate_batch_milp_logs_timeout(self, no_incumbent, caplog):
        # score 0.01 > 0 on a timeout; the log line must not format d/FOM.
        # getMessage() raises on a %d/%.2f of None.
        import logging
        from evaluation.evaluator import evaluate_batch_milp

        with caplog.at_level(logging.INFO, logger="evaluation.evaluator"):
            results = evaluate_batch_milp(
                CSS_ELL, CSS_M, [(CSS_A, CSS_B)],
                milp_timeout_per_logical=1, milp_total_timeout=5, milp_early_stop=1,
            )
        assert [r["d"] for r in results] == [None]
        messages = [rec.getMessage() for rec in caplog.records]
        assert any("unresolved" in m and "?]]" in m for m in messages)

    @pytest.mark.parametrize("script", ["verify_campaign4_milp", "reverify_top_incumbents"])
    def test_milp_scripts_survive_timeout_rows(self, script, monkeypatch, caplog):
        import importlib.util
        import logging
        import sys
        from pathlib import Path

        path = Path(__file__).resolve().parent / f"{script}.py"
        spec = importlib.util.spec_from_file_location(f"_timeout_{script}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        code = {"ell": CSS_ELL, "m": CSS_M, "A_terms": CSS_A, "B_terms": CSS_B,
                "n": 18, "k": 4, "d": 6, "fom": 8.0}
        rows = [
            {**code, "d": None, "fom": None, "d_is_exact": False, "score": 0.01, "stage": "milp_unresolved_timeout"},
            {**code, "d": 4, "fom": 3.6, "d_is_exact": True, "score": 3.6, "stage": "milp_exact"},
        ]
        loader = "load_unique_codes" if script == "verify_campaign4_milp" else "load_top_incumbents"
        monkeypatch.setattr(module, loader, lambda *a, **k: [dict(code)])
        monkeypatch.setattr(module, "evaluate_milp_parallel", lambda *a, **k: [dict(r) for r in rows])
        monkeypatch.setattr(sys, "argv", [script])
        with caplog.at_level(logging.INFO):
            module.main()
        messages = [rec.getMessage() for rec in caplog.records]
        assert any("[[18, 4, 4]]" in m for m in messages)
        if script == "reverify_top_incumbents":
            assert any("[[18, 4, ?]] unresolved" in m for m in messages)

    def test_reverify_loader_skips_timeout_rows_without_fom(self, tmp_path, monkeypatch, caplog):
        # The real loader on a file with a no-incumbent timeout row (fom=None).
        import importlib.util
        import json
        import logging
        import sys
        from pathlib import Path

        path = Path(__file__).resolve().parent / "reverify_top_incumbents.py"
        spec = importlib.util.spec_from_file_location("_timeout_reverify_loader", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        code = {"ell": CSS_ELL, "m": CSS_M, "A_terms": CSS_A, "B_terms": CSS_B, "n": 18, "k": 4}
        rows = [
            {**code, "d": None, "fom": None, "stage": "milp_unresolved_timeout"},
            {**code, "A_terms": [[0, 0], [1, 1], [2, 0]], "d": 6, "fom": 8.0, "stage": "milp_incumbent"},
        ]
        results = tmp_path / "milp.jsonl"
        results.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with caplog.at_level(logging.INFO):
            loaded = module.load_top_incumbents(str(results), min_fom=8.0)
        assert [r["stage"] for r in loaded] == ["milp_incumbent"]
        assert any("Skipped 1 rows with no FOM" in rec.getMessage() for rec in caplog.records)

        monkeypatch.setattr(module, "MILP_RESULTS", str(results))
        monkeypatch.setattr(module, "evaluate_milp_parallel", lambda *a, **k: [dict(loaded[0], d_is_exact=False)])
        monkeypatch.setattr(sys, "argv", ["reverify_top_incumbents"])
        module.main()

    def test_milp_cache_skips_null_distance_rows(self, tmp_path):
        import json
        from evaluation.evaluator import _load_milp_cache, _milp_cache_key

        base = {"ell": CSS_ELL, "m": CSS_M, "A_terms": CSS_A, "B_terms": CSS_B}
        save = tmp_path / "milp.jsonl"
        save.write_text(
            json.dumps({**base, "d": None, "fom": None, "d_is_exact": False}) + "\n"
            + json.dumps({**base, "d": 4, "fom": 1.0, "d_is_exact": False}) + "\n"
            + json.dumps({**base, "d": 3, "fom": 0.5, "d_is_exact": False}) + "\n"
        )
        cache = _load_milp_cache(str(save))
        assert cache[_milp_cache_key(CSS_ELL, CSS_M, CSS_A, CSS_B)]["d"] == 3

        save.write_text(json.dumps({**base, "d": None, "fom": None}) + "\n")
        assert _load_milp_cache(str(save)) == {}

    @pytest.mark.parametrize("recover,fixture", [
        (recover_bounded_witness_css, "css_code"),
        (recover_bounded_witness_pbb, "pbb_code"),
    ])
    def test_bounded_recovery_is_unresolved(self, recover, fixture, request, no_incumbent):
        code = request.getfixturevalue(fixture)
        ev = recover(code, 10, timeout_per_logical=1, total_timeout=5)
        assert ev.solver_status == "unresolved"
        assert ev.weight is None and ev.certainty == "none" and ev.witness is None
        assert ev.details["recovery_inner_status"] == "no_incumbent_timeout"


class TestWitnessReturningBounds:
    def test_css_default_signature_unchanged(self, css_code):
        assert len(symplectic_weight_bound(css_code)) == 3

    def test_css_witness_validates(self, css_code):
        d, d_x, d_z, wx, wz = symplectic_weight_bound(css_code, return_witness=True)
        assert (d, d_x, d_z) == symplectic_weight_bound(css_code)
        ok, reason = validate_witness(css_code, wx, wz, d)
        assert ok, reason
        # CSS witness is pure X or pure Z.
        assert not (np.any(wx) and np.any(wz))

    def test_pbb_witness_validates(self, pbb_code):
        d, wx, wz = symplectic_weight_witness_pbb(pbb_code)
        assert d == symplectic_weight_bound_pbb(pbb_code)
        ok, reason = validate_witness(pbb_code, wx, wz, d)
        assert ok, reason


class TestBoundedRecovery:
    @pytest.mark.parametrize("recover,fixture", [
        (recover_bounded_witness_css, "css_code"),
        (recover_bounded_witness_pbb, "pbb_code"),
    ])
    @pytest.mark.parametrize("upper_bound", [2, 3, 8])
    def test_recovers_at_or_below_bound(self, recover, fixture, upper_bound, request):
        code = request.getfixturevalue(fixture)
        ev = recover(code, upper_bound, timeout_per_logical=10, total_timeout=30)
        assert ev.weight is not None and ev.weight <= upper_bound
        assert ev.certainty in ("exact", "upper_bound")
        assert ev.protocol["early_stop"] == upper_bound
        ok, reason = validate_witness(
            code, np.array(ev.witness["x"]), np.array(ev.witness["z"]), ev.weight,
        )
        assert ok, reason

    @pytest.mark.parametrize("recover,fixture", [
        (recover_bounded_witness_css, "css_code"),
        (recover_bounded_witness_pbb, "pbb_code"),
    ])
    def test_bound_below_distance_is_unresolved(self, recover, fixture, request):
        # Both fixtures have d=2: no logical of weight <= 1 exists.
        code = request.getfixturevalue(fixture)
        ev = recover(code, 1, timeout_per_logical=10, total_timeout=30)
        assert ev.solver_status == "unresolved"
        assert ev.weight is None and ev.witness is None
        assert ev.details["recovery_inner_weight"] == 2

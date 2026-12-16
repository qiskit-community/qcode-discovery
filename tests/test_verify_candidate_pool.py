"""Fast, monkeypatched unit tests for scripts/verify_candidate_pool.py (WS0).

No real MILP or BP-OSD solver call runs in this file -- every solver/fallback
entry point is monkeypatched with a fake evidence double
(``certainty``/``weight`` attributes + a matching ``to_dict()``), matching the
convention in tests/test_distance_evidence_legacy_timeout.py. The 12-code
pilot itself (real solver calls) is a separate, manually-run operation, not
part of the fast suite.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import scripts.verify_candidate_pool as vcp


class _FakeEvidence:
    def __init__(self, certainty: str, weight: int | None):
        self.certainty = certainty
        self.weight = weight

    def to_dict(self) -> dict:
        return {"certainty": self.certainty, "weight": self.weight}


def _row(digest: str, code_kind: str = "pbb", ell=6, m=3, k=4, u=6, n=36) -> dict:
    return {
        "digest": digest, "code_kind": code_kind, "ell": ell, "m": m,
        "A_terms": [], "B_terms": [], "C_terms": [], "D_terms": [],
        "n": n, "k": k, "u": u, "fom_ceiling": 1.0, "num_tuples_in_class": 1,
    }


class TestTighterEvidence:
    def test_none_a_returns_b(self):
        b = {"certainty": "upper_bound", "weight": 6}
        assert vcp._tighter_evidence(None, b) is b

    def test_none_b_returns_a(self):
        a = {"certainty": "upper_bound", "weight": 6}
        assert vcp._tighter_evidence(a, None) is a

    def test_exact_beats_upper_bound(self):
        a = {"certainty": "exact", "weight": 8}
        b = {"certainty": "upper_bound", "weight": 4}
        assert vcp._tighter_evidence(a, b) is a

    def test_upper_bound_beats_none(self):
        a = {"certainty": "none", "weight": None}
        b = {"certainty": "upper_bound", "weight": 6}
        assert vcp._tighter_evidence(a, b) is b

    def test_equal_certainty_prefers_lower_weight(self):
        a = {"certainty": "upper_bound", "weight": 8}
        b = {"certainty": "upper_bound", "weight": 6}
        assert vcp._tighter_evidence(a, b) is b

    def test_both_none_returns_first(self):
        a = {"certainty": "none", "weight": None}
        b = {"certainty": "none", "weight": None}
        assert vcp._tighter_evidence(a, b) is a


class TestSelectPilotCandidates:
    def _synthetic_pool(self) -> list[dict]:
        rows = [_row(f"css{i:03d}", code_kind="css", ell=12, m=6, k=10 + i, u=4) for i in range(3)]
        lattices = [(6, 3), (3, 6), (6, 6)]
        for li, (ell, m) in enumerate(lattices):
            for j in range(20):
                rows.append(_row(f"pbb{li}{j:03d}", ell=ell, m=m, k=4 + j, u=4 + (j % 6), n=2 * ell * m))
        return rows

    def test_includes_all_css_rows(self):
        pool = self._synthetic_pool()
        pilot = vcp.select_pilot_candidates(pool)
        css_digests = {r["digest"] for r in pool if r["code_kind"] == "css"}
        pilot_digests = {r["digest"] for r in pilot}
        assert css_digests <= pilot_digests

    def test_pilot_size_matches_target(self):
        pool = self._synthetic_pool()
        pilot = vcp.select_pilot_candidates(pool, target_total=12)
        assert len(pilot) == 12

    def test_deterministic_across_calls(self):
        pool = self._synthetic_pool()
        a = [r["digest"] for r in vcp.select_pilot_candidates(pool)]
        b = [r["digest"] for r in vcp.select_pilot_candidates(pool)]
        assert a == b

    def test_output_sorted_by_digest(self):
        pool = self._synthetic_pool()
        pilot = vcp.select_pilot_candidates(pool)
        assert [r["digest"] for r in pilot] == sorted(r["digest"] for r in pilot)

    def test_no_duplicate_digests(self):
        pool = self._synthetic_pool()
        pilot = vcp.select_pilot_candidates(pool)
        digests = [r["digest"] for r in pilot]
        assert len(digests) == len(set(digests))

    def test_covers_every_lattice(self):
        pool = self._synthetic_pool()
        pilot = vcp.select_pilot_candidates(pool)
        lattices_in_pilot = {(r["ell"], r["m"]) for r in pilot if r["code_kind"] == "pbb"}
        assert lattices_in_pilot == {(6, 3), (3, 6), (6, 6)}

    def test_small_pool_terminates_without_hanging(self):
        """Regression: target_total larger than the available pool must not loop forever."""
        pool = [_row("only_one")]
        pilot = vcp.select_pilot_candidates(pool, target_total=12)
        assert pilot == [pool[0]]

    def test_real_pool_matches_expected_size_and_shape(self):
        pool = vcp.load_candidate_pool()
        assert len(pool) == vcp.EXPECTED_POOL_SIZE
        pilot = vcp.select_pilot_candidates(pool)
        assert len(pilot) == 12
        css_in_pool = {r["digest"] for r in pool if r["code_kind"] == "css"}
        assert css_in_pool <= {r["digest"] for r in pilot}


class TestProtocolHash:
    def test_stable_across_repeated_calls(self):
        config = vcp.solver_protocol_config()
        assert vcp.compute_protocol_hash(config) == vcp.compute_protocol_hash(config)

    def test_changes_when_timeout_changes(self):
        c1 = vcp.solver_protocol_config(timeout_per_logical=300)
        c2 = vcp.solver_protocol_config(timeout_per_logical=600)
        assert vcp.compute_protocol_hash(c1) != vcp.compute_protocol_hash(c2)

    def test_is_64_char_hex(self):
        h = vcp.compute_protocol_hash(vcp.solver_protocol_config())
        assert len(h) == 64
        int(h, 16)


class TestJsonDefault:
    def test_numpy_integer(self):
        assert vcp._json_default(np.int64(7)) == 7

    def test_numpy_float(self):
        assert vcp._json_default(np.float64(1.5)) == 1.5

    def test_numpy_ndarray(self):
        assert vcp._json_default(np.array([1, 2, 3])) == [1, 2, 3]

    def test_unknown_type_raises(self):
        with pytest.raises(TypeError):
            vcp._json_default(object())

    def test_atomic_write_json_handles_numpy(self, tmp_path):
        path = tmp_path / "out.json"
        vcp._atomic_write_json(path, {"weight": np.int64(6), "arr": np.array([1, 2])})
        assert json.loads(path.read_text()) == {"weight": 6, "arr": [1, 2]}


class TestAttemptShardRoundTrip:
    @pytest.fixture(autouse=True)
    def _redirect_attempts_dir(self, tmp_path, monkeypatch):
        monkeypatch.setattr(vcp, "ATTEMPTS_DIR", tmp_path / "verification_attempts")

    def test_list_attempts_empty_when_missing(self):
        assert vcp.list_attempts("deadbeef", "protoabc") == []

    def test_write_then_list_round_trips(self):
        shard = {
            "digest": "deadbeef", "protocol_hash": "protoabc", "attempt_number": 1,
            "verification_state": "complete",
        }
        vcp.write_attempt_shard("deadbeef", "protoabc", 1, shard)
        attempts = vcp.list_attempts("deadbeef", "protoabc")
        assert attempts == [shard]

    def test_find_terminal_attempt_skips_non_terminal(self):
        pending_states = [
            {"verification_state": "retryable_error", "attempt_number": 1},
            {"verification_state": "complete", "attempt_number": 2},
        ]
        assert vcp.find_terminal_attempt(pending_states) is pending_states[1]

    def test_find_terminal_attempt_none_when_all_pending(self):
        assert vcp.find_terminal_attempt([{"verification_state": "retryable_error"}]) is None


class TestNeedsDispatch:
    @pytest.fixture(autouse=True)
    def _redirect_attempts_dir(self, tmp_path, monkeypatch):
        monkeypatch.setattr(vcp, "ATTEMPTS_DIR", tmp_path / "verification_attempts")

    def test_fresh_digest_needs_attempt_1(self):
        ok, attempt_number = vcp.needs_dispatch("dg1", "p1", retry_limit=3)
        assert ok is True
        assert attempt_number == 1

    def test_terminal_complete_attempt_needs_nothing(self):
        vcp.write_attempt_shard("dg1", "p1", 1, {
            "digest": "dg1", "protocol_hash": "p1", "attempt_number": 1,
            "verification_state": "complete",
        })
        ok, attempt_number = vcp.needs_dispatch("dg1", "p1", retry_limit=3)
        assert (ok, attempt_number) == (False, None)

    def test_retryable_error_below_limit_needs_next_attempt(self):
        vcp.write_attempt_shard("dg1", "p1", 1, {
            "digest": "dg1", "protocol_hash": "p1", "attempt_number": 1,
            "verification_state": "retryable_error",
        })
        ok, attempt_number = vcp.needs_dispatch("dg1", "p1", retry_limit=3)
        assert ok is True
        assert attempt_number == 2

    def test_retry_limit_exhausted_becomes_permanent_error(self):
        for i in range(1, 4):
            vcp.write_attempt_shard("dg1", "p1", i, {
                "digest": "dg1", "protocol_hash": "p1", "attempt_number": i,
                "verification_state": "retryable_error",
            })
        ok, attempt_number = vcp.needs_dispatch("dg1", "p1", retry_limit=3)
        assert (ok, attempt_number) == (False, None)
        attempts = vcp.list_attempts("dg1", "p1")
        assert attempts[-1]["verification_state"] == "permanent_error"

    def test_different_protocol_hash_is_independent(self):
        vcp.write_attempt_shard("dg1", "p1", 1, {
            "digest": "dg1", "protocol_hash": "p1", "attempt_number": 1,
            "verification_state": "complete",
        })
        ok, attempt_number = vcp.needs_dispatch("dg1", "p2", retry_limit=3)
        assert ok is True
        assert attempt_number == 1


class TestVerifyOneCandidate:
    def test_exact_milp_skips_fallback(self, monkeypatch):
        row = _row("dg1", code_kind="css")
        monkeypatch.setattr(vcp, "build_candidate_code", lambda r: ("CODE", 36, 4))
        monkeypatch.setattr(vcp, "compute_distance_milp_evidence", lambda code, **kw: _FakeEvidence("exact", 6))
        called = {"fallback": False}

        def _fail_if_called(*a, **kw):
            called["fallback"] = True
            raise AssertionError("fallback should not run when MILP is exact")

        monkeypatch.setattr(vcp, "run_css_bposd_150k_evidence", _fail_if_called)
        config = vcp.solver_protocol_config()
        result = vcp.verify_one_candidate(row, config)
        assert result["verification_state"] == "complete"
        assert result["selected_evidence"]["certainty"] == "exact"
        assert called["fallback"] is False

    def test_upper_bound_milp_runs_fallback_and_keeps_tighter(self, monkeypatch):
        row = _row("dg1", code_kind="pbb")
        monkeypatch.setattr(vcp, "build_candidate_code", lambda r: ("CODE", 36, 4))
        monkeypatch.setattr(
            vcp, "compute_distance_milp_symplectic_evidence",
            lambda code, **kw: _FakeEvidence("upper_bound", 8),
        )
        monkeypatch.setattr(
            vcp, "estimate_distance_noncss_evidence",
            lambda code, **kw: _FakeEvidence("upper_bound", 6),
        )
        config = vcp.solver_protocol_config()
        result = vcp.verify_one_candidate(row, config)
        assert result["verification_state"] == "complete"
        assert result["selected_evidence"]["weight"] == 6

    def test_both_solvers_none_is_unresolved(self, monkeypatch):
        row = _row("dg1", code_kind="pbb")
        monkeypatch.setattr(vcp, "build_candidate_code", lambda r: ("CODE", 36, 4))
        monkeypatch.setattr(
            vcp, "compute_distance_milp_symplectic_evidence",
            lambda code, **kw: _FakeEvidence("none", None),
        )
        monkeypatch.setattr(
            vcp, "estimate_distance_noncss_evidence",
            lambda code, **kw: _FakeEvidence("none", None),
        )
        config = vcp.solver_protocol_config()
        result = vcp.verify_one_candidate(row, config)
        assert result["verification_state"] == "unresolved"

    def test_exception_propagates_for_caller_to_classify(self, monkeypatch):
        row = _row("dg1", code_kind="css")

        def _boom(r):
            raise RuntimeError("construction failed")

        monkeypatch.setattr(vcp, "build_candidate_code", _boom)
        with pytest.raises(RuntimeError):
            vcp.verify_one_candidate(row, vcp.solver_protocol_config())


class TestCompact:
    @pytest.fixture(autouse=True)
    def _redirect_paths(self, tmp_path, monkeypatch):
        monkeypatch.setattr(vcp, "ATTEMPTS_DIR", tmp_path / "verification_attempts")
        monkeypatch.setattr(vcp, "OUT_LEDGER", tmp_path / "ledger.jsonl")
        monkeypatch.setattr(vcp, "OUT_EXTENSION", tmp_path / "extension.jsonl")
        monkeypatch.setattr(vcp, "OUT_SUMMARY", tmp_path / "summary.json")
        monkeypatch.setattr(vcp, "build_candidate_code", lambda r: ("CODE", r["n"], r["k"]))

    def _read_jsonl(self, path) -> list[dict]:
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line]

    def test_pending_row_with_no_attempts(self):
        rows = [_row("dg_pending")]
        summary = vcp.compact(rows, "p1", novelty_outcomes={})
        assert summary["state_counts"] == {"pending": 1}
        ledger = self._read_jsonl(vcp.OUT_LEDGER)
        assert ledger[0]["verification_state"] == "pending"

    def test_recompaction_is_byte_identical(self):
        for digest, started in (("dg_a", "2026-10-01T10:00:00+00:00"), ("dg_b", "2026-10-02T09:00:00+00:00")):
            vcp.write_attempt_shard(digest, "p1", 1, {
                "digest": digest, "protocol_hash": "p1", "attempt_number": 1,
                "verification_state": "unresolved", "started_at": started,
            })
        rows = [_row("dg_b"), _row("dg_a")]
        summary = vcp.compact(rows, "p1", novelty_outcomes={})
        assert "generated_at" not in summary
        assert summary["last_attempt_started_at"] == "2026-10-02T09:00:00+00:00"
        outputs = (vcp.OUT_LEDGER, vcp.OUT_EXTENSION, vcp.OUT_SUMMARY)
        first = [p.read_bytes() for p in outputs]
        vcp.compact(rows, "p1", novelty_outcomes={})
        assert [p.read_bytes() for p in outputs] == first

    def test_promotes_complete_connected_novel_positive_k(self, monkeypatch):
        row = _row("dg_promote", code_kind="pbb", k=4)
        vcp.write_attempt_shard("dg_promote", "p1", 1, {
            "digest": "dg_promote", "protocol_hash": "p1", "attempt_number": 1,
            "verification_state": "complete", "n": row["n"], "k": row["k"],
            "selected_evidence": {"certainty": "upper_bound", "weight": 6},
        })
        monkeypatch.setattr(vcp, "decompose", lambda code: type("D", (), {"is_connected": True})())
        summary = vcp.compact([row], "p1", novelty_outcomes={"dg_promote": "new_to_v1_core"})
        assert summary["N_promoted_pbb"] == 1
        extension = self._read_jsonl(vcp.OUT_EXTENSION)
        assert len(extension) == 1
        assert extension[0]["digest"] == "dg_promote"

    def test_disconnected_code_is_not_promoted(self, monkeypatch):
        row = _row("dg_disconnected", code_kind="pbb", k=4)
        vcp.write_attempt_shard("dg_disconnected", "p1", 1, {
            "digest": "dg_disconnected", "protocol_hash": "p1", "attempt_number": 1,
            "verification_state": "complete", "n": row["n"], "k": row["k"],
            "selected_evidence": {"certainty": "upper_bound", "weight": 6},
        })
        monkeypatch.setattr(vcp, "decompose", lambda code: type("D", (), {"is_connected": False})())
        summary = vcp.compact([row], "p1", novelty_outcomes={"dg_disconnected": "new_to_v1_core"})
        assert summary["N_promoted_pbb"] == 0
        assert self._read_jsonl(vcp.OUT_EXTENSION) == []

    def test_not_novel_is_not_promoted(self, monkeypatch):
        row = _row("dg_not_novel", code_kind="pbb", k=4)
        vcp.write_attempt_shard("dg_not_novel", "p1", 1, {
            "digest": "dg_not_novel", "protocol_hash": "p1", "attempt_number": 1,
            "verification_state": "complete", "n": row["n"], "k": row["k"],
            "selected_evidence": {"certainty": "upper_bound", "weight": 6},
        })
        monkeypatch.setattr(vcp, "decompose", lambda code: type("D", (), {"is_connected": True})())
        summary = vcp.compact([row], "p1", novelty_outcomes={"dg_not_novel": "rediscovers_v1"})
        assert summary["N_promoted_pbb"] == 0

    def test_zero_k_is_not_promoted(self, monkeypatch):
        row = _row("dg_zero_k", code_kind="pbb", k=0)
        vcp.write_attempt_shard("dg_zero_k", "p1", 1, {
            "digest": "dg_zero_k", "protocol_hash": "p1", "attempt_number": 1,
            "verification_state": "complete", "n": row["n"], "k": 0,
            "selected_evidence": {"certainty": "upper_bound", "weight": 6},
        })
        monkeypatch.setattr(vcp, "decompose", lambda code: type("D", (), {"is_connected": True})())
        summary = vcp.compact([row], "p1", novelty_outcomes={"dg_zero_k": "new_to_v1_core"})
        assert summary["N_promoted_pbb"] == 0

    def test_unresolved_is_not_promoted(self):
        row = _row("dg_unresolved", code_kind="pbb", k=4)
        vcp.write_attempt_shard("dg_unresolved", "p1", 1, {
            "digest": "dg_unresolved", "protocol_hash": "p1", "attempt_number": 1,
            "verification_state": "unresolved", "n": row["n"], "k": row["k"],
            "selected_evidence": {"certainty": "none", "weight": None},
        })
        summary = vcp.compact([row], "p1", novelty_outcomes={"dg_unresolved": "new_to_v1_core"})
        assert summary["state_counts"] == {"unresolved": 1}
        assert summary["N_promoted_pbb"] == 0

    def test_css_promotion_counted_separately_from_pbb(self, monkeypatch):
        row = _row("dg_css_promote", code_kind="css", k=4)
        vcp.write_attempt_shard("dg_css_promote", "p1", 1, {
            "digest": "dg_css_promote", "protocol_hash": "p1", "attempt_number": 1,
            "verification_state": "complete", "n": row["n"], "k": row["k"],
            "selected_evidence": {"certainty": "exact", "weight": 6},
        })
        monkeypatch.setattr(vcp, "decompose", lambda code: type("D", (), {"is_connected": True})())
        summary = vcp.compact([row], "p1", novelty_outcomes={"dg_css_promote": "new_to_v1_core"})
        assert summary["M_promoted_css"] == 1
        assert summary["N_promoted_pbb"] == 0


class TestLoadNoveltyOutcomes:
    def test_real_file_covers_every_pool_digest(self):
        pool = vcp.load_candidate_pool()
        outcomes = vcp.load_novelty_outcomes()
        missing = [r["digest"] for r in pool if r["digest"] not in outcomes]
        assert missing == []

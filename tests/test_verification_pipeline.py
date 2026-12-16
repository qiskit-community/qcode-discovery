"""WS0 coverage of scripts/verify_candidate_pool.py's resume/crash-safety
contract and evaluation/distance_evidence.py's MILP-timeout evidence
classification.

Complements (does not duplicate) tests/test_verify_candidate_pool.py, which
already covers ``_tighter_evidence``, ``select_pilot_candidates``,
``compute_protocol_hash``, ``_json_default``, the attempt-shard/
``needs_dispatch`` primitives in isolation, ``verify_one_candidate``'s own
dispatch logic (including exception *propagation*), and ``compact()``'s
promotion gate against synthetic rows.

This file adds:
  - ``_worker_entry``'s own exception -> shard *classification* (not
    exercised anywhere else: the existing file only checks that
    ``verify_one_candidate`` propagates for the caller to classify, never
    that the caller -- ``_worker_entry`` -- actually does so correctly).
  - A multi-row "interrupted, then resumed" pool run built directly on that
    classification: a terminal digest is never re-dispatched/re-verified, a
    crashed (``retryable_error``) digest resumes at the correct next attempt
    number (its crash history is preserved, not restarted from scratch), and
    a digest that never started gets its first attempt.
  - Ledger-file corruption resilience: ``compact()`` always fully rebuilds
    ``verification_ledger.jsonl`` from the (crash-safe, atomically-written)
    attempt shards, so a previous crash that left the ledger file truncated
    or corrupted mid-write poses no risk -- the next compact overwrites it
    completely rather than merging with the stale content.
  - ``run_full``'s two ``SystemExit`` guards (missing resource plan;
    ``protocol_hash`` mismatch) and the ``--watchdog-override-s`` contract:
    the override changes only the in-memory value passed to ``run_pool``,
    never the frozen ``verification_resource_plan.json`` file on disk.
  - Terminal-state invariants against the real, committed
    ``results/verification_ledger.jsonl`` / ``verification_summary.json`` /
    ``verified_extension.jsonl``.
  - A real-artifact-backed regression guard for the "MILP timeout must never
    populate a lower-bound/exact field" contract in
    ``evaluation/distance_evidence.py``'s ``_finalize_milp_evidence``, using
    both a hand-built (but exact-schema) all-timeout ``details`` dict and the
    real, already witness-validated production ``details``+witness pairs
    frozen in ``results/preverified_css_promotions.jsonl`` (6 exact + 14
    incumbent-only rows).

Per project convention (matching tests/test_verify_candidate_pool.py's own
stated policy), no real MILP or BP-OSD solver call runs anywhere in this
file: solver entry points are monkeypatched with fake evidence doubles, or
replaced with real already-validated frozen witness data -- never with a
mock of the acceptance/classification logic itself (``verify_one_candidate``,
``_worker_entry``, ``needs_dispatch``, ``compact``, ``_finalize_milp_evidence``
all run for real).
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import pytest

import scripts.verify_candidate_pool as vcp
from evaluation.bb_code import build_bb_code
from evaluation.distance_evidence import _finalize_milp_evidence

REPO_ROOT = Path(__file__).resolve().parent.parent
LEDGER_PATH = REPO_ROOT / "results/verification_ledger.jsonl"
EXTENSION_PATH = REPO_ROOT / "results/verified_extension.jsonl"
SUMMARY_PATH = REPO_ROOT / "results/verification_summary.json"
RESOURCE_PLAN_PATH = REPO_ROOT / "results/verification_resource_plan.json"
PROMOTIONS_PATH = REPO_ROOT / "results/preverified_css_promotions.jsonl"

pytestmark = pytest.mark.skipif(
    not LEDGER_PATH.exists(), reason="results/verification_ledger.jsonl not present (WS0 not yet run)"
)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class _FakeEvidence:
    def __init__(self, certainty: str, weight: int | None):
        self.certainty = certainty
        self.weight = weight

    def to_dict(self) -> dict:
        return {"certainty": self.certainty, "weight": self.weight}


def _row(digest: str, code_kind: str = "css", ell=6, m=3, k=4, u=6, n=36) -> dict:
    return {
        "digest": digest, "code_kind": code_kind, "ell": ell, "m": m,
        "A_terms": [], "B_terms": [], "C_terms": [], "D_terms": [],
        "n": n, "k": k, "u": u, "fom_ceiling": 1.0, "num_tuples_in_class": 1,
    }


# ---------------------------------------------------------------------------
# _worker_entry's own exception -> shard classification
# ---------------------------------------------------------------------------


class TestWorkerEntryShardClassification:
    @pytest.fixture(autouse=True)
    def _redirect(self, tmp_path, monkeypatch):
        monkeypatch.setattr(vcp, "ATTEMPTS_DIR", tmp_path / "verification_attempts")

    def test_value_error_writes_permanent_error_shard(self, monkeypatch):
        row = _row("dgA")

        def _boom(r):
            raise ValueError("commutativity violated")

        monkeypatch.setattr(vcp, "build_candidate_code", _boom)
        vcp._worker_entry(row, vcp.solver_protocol_config(), "dgA", "p1", 1)
        attempts = vcp.list_attempts("dgA", "p1")
        assert len(attempts) == 1
        assert attempts[0]["verification_state"] == "permanent_error"
        assert attempts[0]["error"]["type"] == "ValueError"
        assert attempts[0]["error"]["retryable"] is False

    def test_other_exception_writes_retryable_error_shard(self, monkeypatch):
        row = _row("dgB")

        def _boom(r):
            raise RuntimeError("solver crashed")

        monkeypatch.setattr(vcp, "build_candidate_code", _boom)
        vcp._worker_entry(row, vcp.solver_protocol_config(), "dgB", "p1", 1)
        attempts = vcp.list_attempts("dgB", "p1")
        assert len(attempts) == 1
        assert attempts[0]["verification_state"] == "retryable_error"
        assert attempts[0]["error"]["type"] == "RuntimeError"
        assert attempts[0]["error"]["retryable"] is True

    def test_success_writes_complete_shard_with_base_metadata(self, monkeypatch):
        row = _row("dgC")
        monkeypatch.setattr(vcp, "build_candidate_code", lambda r: ("CODE", r["n"], r["k"]))
        monkeypatch.setattr(vcp, "compute_distance_milp_evidence", lambda code, **kw: _FakeEvidence("exact", 6))
        vcp._worker_entry(row, vcp.solver_protocol_config(), "dgC", "p1", 1)
        attempts = vcp.list_attempts("dgC", "p1")
        assert len(attempts) == 1
        shard = attempts[0]
        assert shard["verification_state"] == "complete"
        assert shard["selected_evidence"]["certainty"] == "exact"
        assert shard["digest"] == "dgC"
        assert shard["code_kind"] == "css"
        assert "wall_time_s" in shard
        assert "peak_rss_bytes" in shard


# ---------------------------------------------------------------------------
# Crash/resume: an interrupted multi-row run, then a resuming re-invocation
# ---------------------------------------------------------------------------


class TestInterruptedRunResumesCorrectly:
    """Simulate a run killed partway through a 3-candidate pool, then a
    "re-invocation" (a fresh dispatch pass over the same rows, exactly what
    re-running --full after a crash does) and confirm: a terminal digest is
    never re-dispatched (zero new solver calls, zero new attempt shards), a
    crashed digest resumes at its correct next attempt number (its crash
    history is preserved, not restarted from attempt 1), and a digest that
    never got a single attempt during the interrupted run gets attempt 1 for
    the first time.
    """

    @pytest.fixture(autouse=True)
    def _redirect(self, tmp_path, monkeypatch):
        self.ledger_path = tmp_path / "ledger.jsonl"
        monkeypatch.setattr(vcp, "ATTEMPTS_DIR", tmp_path / "verification_attempts")
        monkeypatch.setattr(vcp, "OUT_LEDGER", self.ledger_path)
        monkeypatch.setattr(vcp, "OUT_EXTENSION", tmp_path / "extension.jsonl")
        monkeypatch.setattr(vcp, "OUT_SUMMARY", tmp_path / "summary.json")
        monkeypatch.setattr(vcp, "build_candidate_code", lambda r: ("CODE", r["n"], r["k"]))

    @staticmethod
    def _run_dispatch_pass(rows, protocol_hash, retry_limit=3):
        """Mimics run_pool's dispatch_next() loop without multiprocessing:
        for each row that needs_dispatch, run _worker_entry in-process. This
        exercises the same real needs_dispatch/_worker_entry contract that
        run_pool relies on, without spawning (which would re-import this
        module fresh in a child process and silently drop any monkeypatch)."""
        for row in rows:
            digest = row["digest"]
            ok, attempt_number = vcp.needs_dispatch(digest, protocol_hash, retry_limit)
            if ok:
                vcp._worker_entry(row, vcp.solver_protocol_config(), digest, protocol_hash, attempt_number)

    def test_interrupted_then_resumed_pool(self, monkeypatch):
        protocol_hash = "protoXYZ"
        row_done = _row("dg_done")
        row_crashed = _row("dg_crashed")
        row_never_started = _row("dg_never_started")
        rows = [row_done, row_crashed, row_never_started]

        calls = {"n": 0}

        def _counting_exact(code, **kw):
            calls["n"] += 1
            return _FakeEvidence("exact", 6)

        def _boom(code, **kw):
            raise RuntimeError("worker crashed mid-solve")

        # ---- Phase 1: the interrupted run.
        # dg_done finished cleanly before the crash.
        monkeypatch.setattr(vcp, "compute_distance_milp_evidence", _counting_exact)
        vcp._worker_entry(row_done, vcp.solver_protocol_config(), "dg_done", protocol_hash, 1)
        assert calls["n"] == 1

        # dg_crashed's solver call raised once, right before the process was
        # killed entirely -- so the interrupted run stopped here and never
        # reached dg_never_started at all.
        monkeypatch.setattr(vcp, "compute_distance_milp_evidence", _boom)
        vcp._worker_entry(row_crashed, vcp.solver_protocol_config(), "dg_crashed", protocol_hash, 1)

        assert len(vcp.list_attempts("dg_done", protocol_hash)) == 1
        assert len(vcp.list_attempts("dg_crashed", protocol_hash)) == 1
        assert vcp.list_attempts("dg_never_started", protocol_hash) == []

        # ---- Re-invoking the pipeline: a fresh dispatch pass over the same
        # pool. Reset the call counter first so it counts only calls made
        # during this resumed pass.
        calls["n"] = 0
        monkeypatch.setattr(vcp, "compute_distance_milp_evidence", _counting_exact)
        self._run_dispatch_pass(rows, protocol_hash)

        # dg_done was skipped by needs_dispatch before any solver call --
        # not re-verified, no new attempt shard.
        done_attempts = vcp.list_attempts("dg_done", protocol_hash)
        assert len(done_attempts) == 1
        assert done_attempts[0]["attempt_number"] == 1

        # dg_crashed resumed at attempt 2, not attempt 1: its crash history
        # (attempt 1, retryable_error) is preserved on disk, not overwritten
        # or discarded.
        crashed_attempts = vcp.list_attempts("dg_crashed", protocol_hash)
        assert len(crashed_attempts) == 2
        assert crashed_attempts[0]["verification_state"] == "retryable_error"
        assert crashed_attempts[0]["attempt_number"] == 1
        assert crashed_attempts[1]["verification_state"] == "complete"
        assert crashed_attempts[1]["attempt_number"] == 2

        # dg_never_started got its first-ever attempt in the resumed pass.
        never_started_attempts = vcp.list_attempts("dg_never_started", protocol_hash)
        assert len(never_started_attempts) == 1
        assert never_started_attempts[0]["attempt_number"] == 1
        assert never_started_attempts[0]["verification_state"] == "complete"

        # Exactly 2 solver calls happened in the resumed pass (dg_crashed's
        # retry + dg_never_started's fresh attempt) -- dg_done contributed
        # zero, proving it was not re-verified.
        assert calls["n"] == 2

        # A final compact() (writing into a redirected, temp ledger/extension/
        # summary so nothing touches the real repo files) sees every digest
        # terminal and complete, with the crash history reflected in
        # num_attempts for dg_crashed.
        summary = vcp.compact(rows, protocol_hash, novelty_outcomes={})
        assert summary["state_counts"] == {"complete": 3}
        ledger_by_digest = {r["digest"]: r for r in _load_jsonl(self.ledger_path)}
        assert ledger_by_digest["dg_done"]["num_attempts"] == 1
        assert ledger_by_digest["dg_crashed"]["num_attempts"] == 2
        assert ledger_by_digest["dg_never_started"]["num_attempts"] == 1


# ---------------------------------------------------------------------------
# Ledger corruption resilience
# ---------------------------------------------------------------------------


class TestLedgerCorruptionResilience:
    """compact() always fully rebuilds the ledger from attempt shards -- a
    crash that leaves OUT_LEDGER truncated or corrupted mid-write poses no
    risk because the next compact (whether invoked via --compact directly,
    or automatically at the end of --pilot/--full) overwrites it atomically
    with a complete, freshly rebuilt file. It never merges with, or is
    blocked by, stale/corrupt prior content.
    """

    @pytest.fixture(autouse=True)
    def _redirect(self, tmp_path, monkeypatch):
        self.ledger_path = tmp_path / "ledger.jsonl"
        monkeypatch.setattr(vcp, "ATTEMPTS_DIR", tmp_path / "verification_attempts")
        monkeypatch.setattr(vcp, "OUT_LEDGER", self.ledger_path)
        monkeypatch.setattr(vcp, "OUT_EXTENSION", tmp_path / "extension.jsonl")
        monkeypatch.setattr(vcp, "OUT_SUMMARY", tmp_path / "summary.json")

    def test_truncated_ledger_is_fully_overwritten_not_merged(self):
        row = _row("dg1", k=4)
        vcp.write_attempt_shard("dg1", "p1", 1, {
            "digest": "dg1", "protocol_hash": "p1", "attempt_number": 1,
            "verification_state": "complete", "n": row["n"], "k": row["k"],
            "selected_evidence": {"certainty": "exact", "weight": 6},
        })
        # Simulate a crash mid-write: a truncated/garbage previous ledger
        # file left behind for a digest that isn't even in this run's rows.
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger_path.write_text('{"digest": "some_stale_digest", "verification_st')

        vcp.compact([row], "p1", novelty_outcomes={})

        lines = self.ledger_path.read_text().splitlines()
        assert len(lines) == 1
        rebuilt = json.loads(lines[0])
        assert rebuilt["digest"] == "dg1"
        assert rebuilt["verification_state"] == "complete"

    def test_atomic_write_leaves_no_tmp_file_behind(self):
        row = _row("dg2", k=4)
        vcp.write_attempt_shard("dg2", "p1", 1, {
            "digest": "dg2", "protocol_hash": "p1", "attempt_number": 1,
            "verification_state": "complete", "n": row["n"], "k": row["k"],
            "selected_evidence": {"certainty": "exact", "weight": 6},
        })
        vcp.compact([row], "p1", novelty_outcomes={})
        leftover_tmp = list(self.ledger_path.parent.glob("*.tmp*"))
        assert leftover_tmp == []


# ---------------------------------------------------------------------------
# run_full: SystemExit guards + --watchdog-override-s
# ---------------------------------------------------------------------------


class TestRunFullGuards:
    @pytest.fixture(autouse=True)
    def _redirect(self, tmp_path, monkeypatch):
        self.plan_path = tmp_path / "plan.json"
        monkeypatch.setattr(vcp, "OUT_RESOURCE_PLAN", self.plan_path)

    def test_missing_resource_plan_raises_system_exit(self):
        with pytest.raises(SystemExit, match="run --pilot first"):
            vcp.run_full(vcp.solver_protocol_config(), "p1", vcp.DEFAULT_RETRY_LIMIT, None, [])

    def test_protocol_hash_mismatch_raises_system_exit(self):
        self.plan_path.write_text(json.dumps({
            "protocol_hash": "OLD_HASH",
            "frozen_plan": {"worker_count": 2, "watchdog_timeout_s": 999},
        }))
        with pytest.raises(SystemExit, match="re-run --pilot"):
            vcp.run_full(vcp.solver_protocol_config(), "NEW_HASH", vcp.DEFAULT_RETRY_LIMIT, None, [])

    def test_watchdog_override_is_in_memory_only(self, monkeypatch):
        self.plan_path.write_text(json.dumps({
            "protocol_hash": "p1",
            "frozen_plan": {"worker_count": 2, "watchdog_timeout_s": 999},
        }))
        captured = {}

        def _fake_run_pool(rows, config, protocol_hash, *, workers, retry_limit, watchdog_timeout_s):
            captured["watchdog_timeout_s"] = watchdog_timeout_s
            captured["workers"] = workers

        monkeypatch.setattr(vcp, "run_pool", _fake_run_pool)
        vcp.run_full(vcp.solver_protocol_config(), "p1", vcp.DEFAULT_RETRY_LIMIT, None, [], watchdog_override_s=42)

        assert captured["watchdog_timeout_s"] == 42
        on_disk = json.loads(self.plan_path.read_text())
        assert on_disk["frozen_plan"]["watchdog_timeout_s"] == 999

    def test_no_override_uses_frozen_watchdog(self, monkeypatch):
        self.plan_path.write_text(json.dumps({
            "protocol_hash": "p1",
            "frozen_plan": {"worker_count": 2, "watchdog_timeout_s": 999},
        }))
        captured = {}

        def _fake_run_pool(rows, config, protocol_hash, *, workers, retry_limit, watchdog_timeout_s):
            captured["watchdog_timeout_s"] = watchdog_timeout_s

        monkeypatch.setattr(vcp, "run_pool", _fake_run_pool)
        vcp.run_full(vcp.solver_protocol_config(), "p1", vcp.DEFAULT_RETRY_LIMIT, None, [])
        assert captured["watchdog_timeout_s"] == 999

    def test_workers_override_takes_precedence_over_frozen(self, monkeypatch):
        self.plan_path.write_text(json.dumps({
            "protocol_hash": "p1",
            "frozen_plan": {"worker_count": 2, "watchdog_timeout_s": 999},
        }))
        captured = {}

        def _fake_run_pool(rows, config, protocol_hash, *, workers, retry_limit, watchdog_timeout_s):
            captured["workers"] = workers

        monkeypatch.setattr(vcp, "run_pool", _fake_run_pool)
        vcp.run_full(vcp.solver_protocol_config(), "p1", vcp.DEFAULT_RETRY_LIMIT, 7, [])
        assert captured["workers"] == 7


# ---------------------------------------------------------------------------
# Real committed ledger/summary/extension: terminal-state invariants
# ---------------------------------------------------------------------------


class TestRealLedgerTerminalStateInvariants:
    def test_all_684_rows_complete_zero_retries(self):
        rows = _load_jsonl(LEDGER_PATH)
        assert len(rows) == 684
        states = collections.Counter(r["verification_state"] for r in rows)
        assert states == {"complete": 684}
        certs = collections.Counter(r["selected_evidence"]["certainty"] for r in rows)
        assert certs == {"exact": 681, "upper_bound": 3}
        assert all(r["num_attempts"] == 1 for r in rows)
        assert all(r["attempt_number"] == 1 for r in rows)

    def test_zero_permanent_error_zero_unresolved_zero_pending(self):
        rows = _load_jsonl(LEDGER_PATH)
        non_terminal_or_error_states = {"permanent_error", "unresolved", "pending", "retryable_error"}
        found = {r["verification_state"] for r in rows} & non_terminal_or_error_states
        assert found == set()

    def test_summary_file_matches_ledger(self):
        summary = json.loads(SUMMARY_PATH.read_text())
        assert summary["state_counts"] == {"complete": 684}
        assert summary["certainty_counts"] == {"exact": 681, "upper_bound": 3}
        assert summary["total_candidates"] == 684
        assert summary["M_promoted_css"] + summary["N_promoted_pbb"] == 684

    def test_verified_extension_matches_every_ledger_digest(self):
        ledger_digests = {r["digest"] for r in _load_jsonl(LEDGER_PATH)}
        ext_rows = _load_jsonl(EXTENSION_PATH)
        ext_digests = {r["digest"] for r in ext_rows}
        assert ext_digests == ledger_digests
        assert all(r["promoted"] is True for r in ext_rows)

    def test_frozen_resource_plan_watchdog_and_protocol_hash(self):
        plan = json.loads(RESOURCE_PLAN_PATH.read_text())
        watchdog = plan["frozen_plan"]["watchdog_timeout_s"]
        assert isinstance(watchdog, int)
        assert watchdog > 0
        ledger_rows = _load_jsonl(LEDGER_PATH)
        assert plan["protocol_hash"] == ledger_rows[0]["protocol_hash"]
        assert len({r["protocol_hash"] for r in ledger_rows}) == 1


# ---------------------------------------------------------------------------
# MILP timeout evidence classification: the historically fixed bug
# ---------------------------------------------------------------------------


class TestMilpTimeoutNeverPopulatesLowerBoundOrExact:
    """A MILP call that times out with zero incumbents explored sets
    ``details["bound_kind"] = "none"``. ``_finalize_milp_evidence`` must map
    that straight to ``certainty="none"``/``weight=None`` -- never
    "upper_bound", never "exact" -- and must never read
    ``details["rigorous_lower_bound"]`` into ``weight``/``certainty``. The
    solver now always leaves that field None on a no-incumbent timeout; the
    non-null case below is a defensive guard against a regression that
    reintroduced a fabricated value.
    """

    @staticmethod
    def _timeout_details(k: int, rigorous_lower_bound: int | None) -> dict:
        return {
            "d_x": 0, "d_z": 0, "k": k, "exact": False, "weight": None,
            "bound_kind": "none", "d_x_computed": True,
            "num_logicals_checked": 0, "logicals_optimal": 0, "logicals_incumbent": 0,
            "total_logicals": 2 * k, "time_s": 3600.0, "timeout_per_logical": 300,
            "all_timeout": True, "rigorous_lower_bound": rigorous_lower_bound,
            "witness": None,
        }

    def _code(self):
        return build_bb_code(12, 6, [(0, 0), (1, 3), (2, 3)], [(0, 0), (1, 2), (2, 1)])

    def test_all_timeout_with_early_stop_none_is_certainty_none(self):
        code = self._code()
        ev = _finalize_milp_evidence(
            0, self._timeout_details(k=code.dimension, rigorous_lower_bound=None),
            method="compute_distance_milp_evidence", protocol={}, t_start=0.0, code=code,
        )
        assert ev.certainty == "none"
        assert ev.weight is None
        assert ev.solver_status == "no_incumbent_timeout"

    def test_all_timeout_never_leaks_a_fabricated_lower_bound(self):
        code = self._code()
        ev = _finalize_milp_evidence(
            0, self._timeout_details(k=code.dimension, rigorous_lower_bound=5),
            method="compute_distance_milp_evidence", protocol={}, t_start=0.0, code=code,
        )
        assert ev.certainty == "none"
        assert ev.weight is None
        assert ev.weight != 5


class TestComputeDistanceMilpEvidenceAlwaysUsesEarlyStopNone:
    """compute_distance_milp_evidence must always forward early_stop=None to
    the raw solver regardless of that solver's own default (which is 4, not
    None -- an evolutionary-search screening default unrelated to evidence
    production). A future refactor that dropped the explicit override would
    silently corrupt evidence-production semantics without this guard."""

    def test_forwards_early_stop_none(self, monkeypatch):
        import evaluation.distance_evidence as de

        code = build_bb_code(12, 6, [(0, 0), (1, 3), (2, 3)], [(0, 0), (1, 2), (2, 1)])
        captured = {}

        def _fake_compute_distance_milp(code, *, timeout_per_logical, total_timeout, early_stop, capture_witness, verbose=False):
            captured["early_stop"] = early_stop
            return 0, {
                "d_x": 0, "d_z": 0, "k": code.dimension, "exact": False,
                "bound_kind": "none", "witness": None,
            }

        monkeypatch.setattr(de, "compute_distance_milp", _fake_compute_distance_milp)
        de.compute_distance_milp_evidence(code, timeout_per_logical=1, total_timeout=1)
        assert captured["early_stop"] is None


class TestMilpEvidenceClassificationAgainstRealFrozenPromotions:
    """Uses real, already witness-validated production details+witness pairs
    from results/preverified_css_promotions.jsonl (not fabricated, not
    re-solved) to confirm _finalize_milp_evidence correctly distinguishes a
    proven-optimal MILP result (certainty="exact") from an incumbent-only
    result (certainty="upper_bound" -- never "exact", never a bare lower
    bound). No solver call runs in this class."""

    @staticmethod
    def _promotion(recorded_exact: bool) -> dict:
        rows = _load_jsonl(PROMOTIONS_PATH)
        for r in rows:
            if r["recorded_exact"] == recorded_exact:
                return r
        pytest.skip("no matching promotion row in results/preverified_css_promotions.jsonl")

    def test_proven_optimal_is_certainty_exact(self):
        row = self._promotion(recorded_exact=True)
        code = build_bb_code(row["ell"], row["m"], row["A_terms"], row["B_terms"])
        assert "bound_kind" not in row["milp_evidence_source"]
        details = {**row["milp_evidence_source"], "witness": row["witness"]}
        ev = _finalize_milp_evidence(
            row["d"], details, method="compute_distance_milp_evidence",
            protocol={}, t_start=0.0, code=code,
        )
        assert ev.certainty == "exact"
        assert ev.weight == row["d"]
        assert ev.solver_status == "optimal"

    def test_incumbent_only_is_upper_bound_not_exact(self):
        row = self._promotion(recorded_exact=False)
        code = build_bb_code(row["ell"], row["m"], row["A_terms"], row["B_terms"])
        assert "bound_kind" not in row["milp_evidence_source"]
        details = {**row["milp_evidence_source"], "witness": row["witness"]}
        ev = _finalize_milp_evidence(
            row["d"], details, method="compute_distance_milp_evidence",
            protocol={}, t_start=0.0, code=code,
        )
        assert ev.certainty == "upper_bound"
        assert ev.weight == row["d"]
        assert ev.solver_status == "incumbent"
        assert ev.certainty != "exact"

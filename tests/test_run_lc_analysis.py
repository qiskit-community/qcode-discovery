"""Tests for scripts/run_lc_analysis.py (LC-equivalence-to-CSS audit v2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import run_lc_analysis as lca  # noqa: E402

from evaluation.clifford_equivalence import (  # noqa: E402
    verify_lc_bruteforce,
    verify_uniform_reduction_exact,
)

# Genuine, computationally-verified non-uniform-only counterexample at
# (ell=2, m=4): the GF(2) affine system parameterizing per-qubit {I,S}/{H,HS}
# patterns is consistent (some pattern makes the code group-CSS) but none of
# its solutions is uniform, and independently, none of the 36 uniform
# per-block Clifford assignments achieves group CSS either. Found by random
# search over small (ell=2, m=4) PBB tuples (634 tries -> 3 hits) rather than
# recovered from paper/2606.02418/theorem3_issues.md, whose own git history
# shows it was authored to fill a dangling doc reference and cites no
# reproducible fixture. This fixture is independent confirmation that the
# underlying Theorem 3 necessity-direction gap is real.
COUNTEREXAMPLE = dict(
    ell=2, m=4,
    A_terms=[(1, 1)], B_terms=[(0, 2), (1, 2)], C_terms=None, D_terms=[(0, 2)],
)


def _record(code_id, ell, m, A_terms, B_terms, C_terms, D_terms, n, k, digest="0" * 64):
    return {
        "code_id": code_id,
        "canonical_digest": digest,
        "primary_representation": {
            "ell": ell, "m": m,
            "A_terms": A_terms, "B_terms": B_terms, "C_terms": C_terms, "D_terms": D_terms,
        },
        "n": n,
        "k": k,
    }


class TestCounterexampleIsGenuine:
    """The fixture is verified directly against clifford_equivalence.py
    before anything else relies on it."""

    def test_consistent_but_no_uniform_solution(self):
        exact = verify_uniform_reduction_exact(**COUNTEREXAMPLE)
        assert exact["consistent"] is True
        assert exact["uniform_solutions"] == []
        # reduction_holds answers a different question (is every consistent
        # solution necessarily uniform) and is False here precisely because
        # this counterexample exists.
        assert exact["reduction_holds"] is False

    def test_no_uniform_assignment_achieves_group_css(self):
        bf = verify_lc_bruteforce(**COUNTEREXAMPLE)
        assert bf["group_css_assignments"] == []
        # All 36 uniform per-block assignments were exercised, not just the
        # four {I,H}x{I,H}-family cases the old helper covered.
        assert len(bf["all_results"]) == 36


class TestConsistentNotReductionHolds:
    """lc_nonuniform_is_hs_css must read `consistent`, never `reduction_holds`
    -- the confirmed bug in the pre-v2 script."""

    def test_counterexample_row(self):
        record = _record("counterexample", n=16, k=0, **COUNTEREXAMPLE)
        out = lca.lc_worker(json.dumps(record))
        assert out["lc_nonuniform_is_hs_css"] is True
        assert out["lc_uniform_36_css"] is False
        assert out["lc_hadamard_css"] is False
        assert out["lc_any"] is True
        assert out["lc_conclusion"] == "proved_css"
        assert out["lc_state"] == "complete"

    def test_reduction_holds_disagrees_with_consistent_on_this_fixture(self):
        exact = verify_uniform_reduction_exact(**COUNTEREXAMPLE)
        assert exact["reduction_holds"] != exact["consistent"]


class TestKleeneOr:
    def test_any_true_is_true(self):
        assert lca._kleene_or([True, False, False]) is True
        assert lca._kleene_or([True, None, False]) is True
        assert lca._kleene_or([True, True, True]) is True

    def test_all_false_is_false(self):
        assert lca._kleene_or([False, False, False]) is False

    def test_mix_of_false_and_none_without_true_is_none(self):
        assert lca._kleene_or([False, False, None]) is None
        assert lca._kleene_or([None, None, None]) is None


class TestLcState:
    def test_complete_when_all_three_are_booleans(self):
        record = _record(
            "css_pair", ell=6, m=6,
            A_terms=[(3, 0), (0, 1), (0, 2)], B_terms=[(0, 3), (1, 0), (2, 0)],
            C_terms=None, D_terms=None, n=72, k=None,
        )
        out = lca.lc_worker(json.dumps(record))
        assert out["lc_state"] == "complete"
        assert set(out) >= {
            "lc_hadamard_css", "lc_uniform_36_css", "lc_nonuniform_is_hs_css",
            "lc_any", "lc_conclusion", "lc_coverage_caveat",
        }


class TestRowEvidence:
    def test_counterexample_row_records_per_check_evidence_and_attempts(self):
        record = _record("counterexample", n=16, k=0, **COUNTEREXAMPLE)
        out = lca.lc_worker(json.dumps(record))
        ev = out["lc_evidence"]
        assert set(ev) == set(lca.CHECKS)
        assert ev["lc_nonuniform_is_hs_css"]["consistent"] is True
        assert ev["lc_nonuniform_is_hs_css"]["uniform_solutions"] == []
        assert ev["lc_nonuniform_is_hs_css"]["constraint_rank"] >= 0
        assert ev["lc_uniform_36_css"]["group_css_assignments"] == []
        assert ev["lc_hadamard_css"]["coloring"] is None
        for key in lca.CHECKS:
            history = out["lc_attempts"][key]
            assert [a["outcome"] for a in history] == ["ok"]
        json.dumps(out)  # every evidence value is plain JSON

    def test_a_failing_check_records_every_attempt(self):
        def _boom():
            raise RuntimeError("singular")

        value, evidence, history = lca._run_with_retries(_boom)
        assert value is None and evidence is None
        assert [a["attempt"] for a in history] == list(range(1, lca.RETRY_LIMIT + 1))
        assert all(a["outcome"] == "error" and "singular" in a["error"] for a in history)


_OK_ATTEMPT = {"attempt": 1, "outcome": "ok", "error": None, "wall_time_s": 0.0}


def _failed_attempts(count: int) -> list[dict]:
    return [{"attempt": i, "outcome": "error", "error": "RuntimeError: boom", "wall_time_s": 0.0}
            for i in range(1, count + 1)]


def _false_evidence(n: int) -> dict:
    return {
        "lc_hadamard_css": {"reason": "4/16 stabilizers have Y support", "num_y_qubits": 4, "coloring": None},
        "lc_uniform_36_css": {"group_css_assignments": [], "generator_css_assignments": [], "mixed_macro_group_css": []},
        "lc_nonuniform_is_hs_css": {"consistent": False, "constraint_rank": 3, "num_vars": n, "uniform_solutions": []},
    }


def _fake_worker(record_json: str) -> dict:
    """A well-formed all-False row: its evidence and attempt history agree
    with its check values, so row_problems() accepts it for reuse."""
    r = json.loads(record_json)
    out = {"code_id": r["code_id"], "canonical_digest": r["canonical_digest"], "family": "pbb",
           "n": r["n"], "k": r["k"], "lc_coverage_caveat": lca.COVERAGE_CAVEAT}
    for key in lca.CHECKS:
        out[key] = False
    out["lc_evidence"] = _false_evidence(r["n"])
    out["lc_attempts"] = {key: [dict(_OK_ATTEMPT)] for key in lca.CHECKS}
    lca._set_conclusion(out, [False] * len(lca.CHECKS))
    return out


class TestRowProblems:
    """P2-b: resume re-derives every check value and the conclusion from
    the row's own evidence instead of trusting the stored labels."""

    HASH = "f" * 64

    def _row(self):
        record = _record("c", 2, 4, [(1, 1)], [(0, 2)], None, None, n=16, k=0)
        return dict(_fake_worker(json.dumps(record)), lc_protocol_hash=self.HASH,
                    lc_worker_attempts=[dict(_OK_ATTEMPT)])

    def test_well_formed_row_has_no_problems(self):
        assert lca.row_problems(self._row(), self.HASH) == []

    def test_value_contradicting_its_evidence_is_flagged(self):
        row = self._row()
        row["lc_hadamard_css"] = True
        lca._set_conclusion(row, [row[k] for k in lca.CHECKS])
        assert "lc_hadamard_css=True contradicts its evidence" in lca.row_problems(row, self.HASH)

    def test_conclusion_not_following_from_the_values_is_flagged(self):
        row = self._row()
        row["lc_conclusion"] = "proved_css"
        assert any(p.startswith("lc_conclusion=") for p in lca.row_problems(row, self.HASH))

    def test_missing_evidence_or_attempts_is_flagged(self):
        row = self._row()
        del row["lc_evidence"]["lc_uniform_36_css"]
        assert lca.row_problems(row, self.HASH) == ["lc_evidence does not hold exactly the three checks"]
        row = self._row()
        row["lc_attempts"]["lc_uniform_36_css"] = _failed_attempts(lca.RETRY_LIMIT)
        assert "lc_uniform_36_css has a value but its last attempt did not succeed" in lca.row_problems(row, self.HASH)

    def test_values_without_a_successful_worker_attempt_are_flagged(self):
        row = self._row()
        row["lc_worker_attempts"] = []
        assert "lc_worker_attempts is empty" in lca.row_problems(row, self.HASH)
        row["lc_worker_attempts"] = _failed_attempts(lca.RETRY_LIMIT)
        problems = lca.row_problems(row, self.HASH)
        assert "check values present although every worker attempt failed" in problems
        assert "lc_attempts lc_hadamard_css is not empty although every worker attempt failed" in problems

    @pytest.mark.parametrize("field", ["lc_worker_attempts", "lc_attempts"])
    @pytest.mark.parametrize("history, message", [
        # Nine failures and a tenth success: more retries than the protocol allows.
        (_failed_attempts(9) + [dict(_OK_ATTEMPT, attempt=10)], "has more than 3 attempts"),
        # A failure that stopped before the last retry.
        (_failed_attempts(2), "ends in a failure before 3 attempts"),
        ([dict(_OK_ATTEMPT), dict(_OK_ATTEMPT, attempt=2)], "has an attempt after a success"),
        ([dict(_OK_ATTEMPT, attempt=2)], "attempts are not numbered 1, 2, ..."),
        ([dict(_OK_ATTEMPT, error="boom")], "attempt 1 outcome and error disagree"),
        ([dict(_OK_ATTEMPT, wall_time_s=-1.0)], "attempt 1 wall_time_s is not a non-negative number"),
        ([dict(_OK_ATTEMPT, wall_time_s=float("nan"))], "attempt 1 wall_time_s is not a non-negative number"),
        ([dict(_OK_ATTEMPT, wall_time_s=float("inf"))], "attempt 1 wall_time_s is not a non-negative number"),
        ([dict(_OK_ATTEMPT, wall_time_s=float("-inf"))], "attempt 1 wall_time_s is not a non-negative number"),
        ([{"attempt": 1, "outcome": "ok"}], "attempt 1 fields differ"),
    ])
    def test_attempt_histories_off_the_retry_protocol_are_flagged(self, field, history, message):
        row = self._row()
        if field == "lc_worker_attempts":
            row[field] = history
            name = "lc_worker_attempts"
        else:
            row[field]["lc_uniform_36_css"] = history
            name = "lc_attempts lc_uniform_36_css"
        assert f"{name} {message}" in lca.row_problems(row, self.HASH)

    def test_failures_then_a_success_within_the_limit_pass(self):
        row = self._row()
        history = _failed_attempts(lca.RETRY_LIMIT - 1) + [dict(_OK_ATTEMPT, attempt=lca.RETRY_LIMIT)]
        row["lc_worker_attempts"] = history
        row["lc_attempts"]["lc_uniform_36_css"] = [dict(a) for a in history]
        assert lca.row_problems(row, self.HASH) == []

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_journal_rejects_nonfinite_json_numbers(self, tmp_path, value):
        with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
            lca._append_journal(tmp_path / "audit.partial.jsonl", {"wall_time_s": value})

    def test_other_protocol_or_caveat_is_flagged(self):
        row = self._row()
        row["lc_coverage_caveat"] = "none"
        problems = lca.row_problems(row, "0" * 64)
        assert "lc_protocol_hash differs" in problems and "lc_coverage_caveat differs" in problems


class TestEvidenceShapes:
    """P2-3: a check value cannot rest on evidence of a shape the check never
    returns -- a short or non-binary coloring, an assignment name outside the
    36, a duplicate, or uniform solutions without consistency."""

    HASH = "f" * 64

    def _real_row(self):
        out = lca.lc_worker(json.dumps(_record("counterexample", n=16, k=0, **COUNTEREXAMPLE)))
        return dict(out, lc_protocol_hash=self.HASH, lc_worker_attempts=[dict(_OK_ATTEMPT)])

    def _true_row(self, key, evidence):
        row = TestRowProblems()._row()
        row[key] = True
        row["lc_evidence"][key] = evidence
        lca._set_conclusion(row, [row[k] for k in lca.CHECKS])
        return row

    def test_real_worker_rows_have_no_problems(self):
        assert lca.row_problems(self._real_row(), self.HASH) == []

    def test_coloring_of_the_wrong_length_or_values_is_flagged(self):
        reason = lca.HADAMARD_CSS_REASON
        for coloring in ([0] * 15, [0] * 15 + [2], [0] * 15 + [True]):
            row = self._true_row("lc_hadamard_css", {"reason": reason, "num_y_qubits": 0, "coloring": coloring})
            assert "lc_hadamard_css coloring is not one 0/1 entry per stabilizer" in lca.row_problems(row, self.HASH)
        row = self._true_row("lc_hadamard_css", {"reason": reason, "num_y_qubits": 2, "coloring": [0] * 16})
        assert "lc_hadamard_css has a coloring although generators have Y support" in lca.row_problems(row, self.HASH)
        row = self._true_row("lc_hadamard_css", {"reason": reason, "num_y_qubits": 0, "coloring": [0, 1] * 8})
        assert lca.row_problems(row, self.HASH) == []

    @pytest.mark.parametrize("reason, coloring, flagged", [
        ("Constraint conflict at qubit 3 (X-X)", None, False),
        ("Constraint conflict at qubit 15 (Z-Z)", None, False),
        ("Constraint conflict at qubit 0 (X-Z cross)", None, False),
        ("Constraint conflict at qubit 16 (X-X)", None, True),
        ("Constraint conflict at qubit 3 (Y-Y)", None, True),
        (lca.HADAMARD_CSS_REASON, None, True),
        # A zero Y count cannot carry a Y-support reason.
        ("8/16 stabilizers have Y support", None, True),
        ("ok", None, True),
    ])
    def test_zero_y_count_needs_a_conflict_or_coloring_reason(self, reason, coloring, flagged):
        row = TestRowProblems()._row()
        row["lc_evidence"]["lc_hadamard_css"] = {"reason": reason, "num_y_qubits": 0, "coloring": coloring}
        message = "lc_hadamard_css reason or num_y_qubits is malformed"
        assert (message in lca.row_problems(row, self.HASH)) is flagged

    def test_y_pair_count_outside_what_the_reason_allows_is_flagged(self):
        # num_y_qubits counts (generator, qubit) pairs: with s = 4 of the 16
        # generators carrying Y support it lies in [4, 4 * 16]. A count above
        # n is valid (31 committed rows have one).
        message = "lc_hadamard_css reason or num_y_qubits is malformed"
        cases = (
            ("4/16 stabilizers have Y support", 4, False),
            ("4/16 stabilizers have Y support", 17, False),
            ("4/16 stabilizers have Y support", 64, False),
            ("4/16 stabilizers have Y support", 65, True),
            ("4/16 stabilizers have Y support", 3, True),
            ("4/16 stabilizers have Y support", -1, True),
            ("4/15 stabilizers have Y support", 4, True),
            ("17/16 stabilizers have Y support", 17, True),
            ("ok", 4, True),
        )
        for reason, num_y, flagged in cases:
            row = TestRowProblems()._row()
            assert row["n"] == 16 and row["lc_evidence"]["lc_hadamard_css"]["coloring"] is None
            row["lc_evidence"]["lc_hadamard_css"].update(reason=reason, num_y_qubits=num_y)
            assert (message in lca.row_problems(row, self.HASH)) is flagged, (reason, num_y)

    def _uniform(self, group, generator=(), mixed=()):
        return {"group_css_assignments": list(group), "generator_css_assignments": list(generator),
                "mixed_macro_group_css": list(mixed)}

    def test_assignment_names_outside_the_36_or_duplicated_are_flagged(self):
        key = "lc_uniform_36_css"
        bad = {
            "X,Y": "holds a name that is not one",
            "I,I;I,I": "has duplicates",
        }
        for names, message in bad.items():
            row = self._true_row(key, self._uniform(names.split(";")))
            assert any(message in p for p in lca.row_problems(row, self.HASH)), names
        row = self._true_row(key, self._uniform(["H,I", "I,I"]))
        assert any("not in the 36-assignment order" in p for p in lca.row_problems(row, self.HASH))

    def test_mixed_macro_list_must_be_the_mixed_part_of_the_group_list(self):
        key = "lc_uniform_36_css"
        row = self._true_row(key, self._uniform(["I,I", "I,H"]))
        assert f"{key} mixed_macro_group_css is not the mixed-macro part of group_css_assignments" in lca.row_problems(row, self.HASH)
        row = self._true_row(key, self._uniform(["I,I", "I,H"], mixed=["I,H"]))
        assert lca.row_problems(row, self.HASH) == []
        row = self._true_row(key, self._uniform(["I,I"], generator=["H,H"]))
        assert f"{key} has a generator-CSS assignment that is not group-CSS" in lca.row_problems(row, self.HASH)

    def test_uniform_solutions_must_agree_with_consistent(self):
        key = "lc_nonuniform_is_hs_css"
        row = TestRowProblems()._row()
        row["lc_evidence"][key]["uniform_solutions"] = [[1, 1]]
        assert f"{key} has a uniform solution but is not consistent" in lca.row_problems(row, self.HASH)
        for solutions in ([[1, 1], [1, 1]], [[1, 0], [0, 1]], [[2, 0]]):
            row = TestRowProblems()._row()
            row["lc_evidence"][key]["uniform_solutions"] = solutions
            assert f"{key} uniform_solutions is not a list of distinct (s1, s2) bit pairs" in lca.row_problems(row, self.HASH)
        row = TestRowProblems()._row()
        row["lc_evidence"][key]["num_vars"] = 8
        assert f"{key} num_vars is not n or constraint_rank is out of range" in lca.row_problems(row, self.HASH)

    def test_extra_or_missing_evidence_fields_are_flagged(self):
        row = TestRowProblems()._row()
        row["lc_evidence"]["lc_hadamard_css"]["extra"] = 1
        assert "lc_hadamard_css evidence fields differ" in lca.row_problems(row, self.HASH)


class TestResume:
    """run_audit() reuses finished rows under the current protocol, never
    overwrites rows under another protocol without the flag, and recovers
    from the journal of an interrupted run."""

    @pytest.fixture
    def paths(self, tmp_path):
        return tmp_path / "audit.jsonl", tmp_path / "summary.json", tmp_path / "audit.partial.jsonl"

    @pytest.fixture
    def records(self):
        return [_record(f"c{i}", 2, 4, [(1, 1)], [(0, 2)], None, None, n=16, k=0, digest=f"{i:064x}")
                for i in (3, 1, 2)]

    def _run(self, records, paths, worker=_fake_worker, **kw):
        from concurrent.futures import ThreadPoolExecutor

        return lca.run_audit(records, *paths, workers=2, worker=worker, executor_cls=ThreadPoolExecutor, **kw)

    def test_rows_carry_the_protocol_hash_and_are_digest_sorted(self, records, paths):
        summary = self._run(records, paths)
        rows = lca._load_jsonl(paths[0])
        assert [r["canonical_digest"] for r in rows] == sorted(r["canonical_digest"] for r in records)
        assert all(r["lc_protocol_hash"] == summary["protocol_hash"] for r in rows)
        assert all([a["outcome"] for a in r["lc_worker_attempts"]] == ["ok"] for r in rows)
        assert summary["digest_sets_match"] and summary["missing_digests"] == []
        assert summary["rows_under_other_protocol"] == 0
        assert not paths[2].exists()

    def test_a_second_run_reuses_every_row_verbatim(self, records, paths):
        self._run(records, paths)
        first = paths[0].read_bytes()

        def _must_not_run(record_json):
            raise AssertionError("a finished row ran again")

        self._run(records, paths, worker=_must_not_run)
        assert paths[0].read_bytes() == first

    def test_a_row_contradicting_its_evidence_runs_again(self, records, paths):
        self._run(records, paths)
        rows = lca._load_jsonl(paths[0])
        rows[0]["lc_hadamard_css"] = True
        lca._set_conclusion(rows[0], [rows[0][k] for k in lca.CHECKS])
        paths[0].write_text("".join(json.dumps(r) + "\n" for r in rows))
        ran = []

        def _counting(record_json):
            ran.append(json.loads(record_json)["canonical_digest"])
            return _fake_worker(record_json)

        self._run(records, paths, worker=_counting)
        assert ran == [rows[0]["canonical_digest"]]
        fixed = {r["canonical_digest"]: r for r in lca._load_jsonl(paths[0])}[rows[0]["canonical_digest"]]
        assert fixed["lc_hadamard_css"] is False and fixed["lc_conclusion"] == "not_found_in_tested_families"

    def test_rows_under_another_protocol_are_not_overwritten_without_the_flag(self, records, paths):
        self._run(records, paths)
        rows = lca._load_jsonl(paths[0])
        rows[0]["lc_protocol_hash"] = "0" * 64
        paths[0].write_text("".join(json.dumps(r) + "\n" for r in rows))
        before = paths[0].read_bytes()
        with pytest.raises(SystemExit, match="another LC protocol hash"):
            self._run(records, paths)
        assert paths[0].read_bytes() == before
        self._run(records, paths, replace_protocol=True)
        assert {r["lc_protocol_hash"] for r in lca._load_jsonl(paths[0])} != {"0" * 64}

    def test_journal_rows_of_an_interrupted_run_are_reused(self, records, paths):
        protocol_hash = lca._protocol_hash(sorted(r["canonical_digest"] for r in records))
        journaled = dict(_fake_worker(json.dumps(records[0])), lc_protocol_hash=protocol_hash,
                         lc_worker_attempts=[dict(_OK_ATTEMPT)], marker="from_journal")
        paths[2].write_text(json.dumps(journaled) + "\n" + '{"torn')
        ran = []

        def _counting(record_json):
            ran.append(json.loads(record_json)["canonical_digest"])
            return _fake_worker(record_json)

        self._run(records, paths, worker=_counting)
        assert sorted(ran) == sorted(r["canonical_digest"] for r in records[1:])
        rows = {r["canonical_digest"]: r for r in lca._load_jsonl(paths[0])}
        assert rows[records[0]["canonical_digest"]]["marker"] == "from_journal"

    def test_a_worker_failing_every_attempt_becomes_a_permanent_error_row(self, records, paths):
        def _flaky(record_json):
            if json.loads(record_json)["code_id"] == "c1":
                raise RuntimeError("worker died")
            return _fake_worker(record_json)

        summary = self._run(records, paths, worker=_flaky)
        rows = {r["code_id"]: r for r in lca._load_jsonl(paths[0])}
        assert rows["c1"]["lc_state"] == "permanent_error"
        assert len(rows["c1"]["lc_worker_attempts"]) == lca.RETRY_LIMIT
        assert summary["lc_state_counts"] == {"complete": 2, "permanent_error": 1}


class TestFullManifestRecompute:
    """Every core PBB row is recomputed fresh, not read
    back from a stale historical artifact."""

    @pytest.mark.slow
    def test_all_368_core_pbb_rows_complete_and_digest_sets_match(self):
        manifest = json.loads((REPO_ROOT / "results" / "catalogue_manifest.json").read_text())
        # The final manifest also carries extension PBB rows; this test pins
        # the published core only (cf. test_catalogue_manifest.py).
        pbb_records = [
            r for r in manifest["records"]
            if r["family"] == "pbb" and r["origin"] == "published_core"
        ]
        assert len(pbb_records) == 368

        results = [lca.lc_worker(json.dumps(r)) for r in pbb_records]
        summary = lca._build_summary(pbb_records, results)

        assert summary["digest_sets_match"] is True
        assert summary["lc_state_counts"] == {"complete": 368}
        assert sum(summary["lc_conclusion_counts"].values()) == 368
        assert summary["lc_conclusion_counts"].get("proved_css", 0) >= 1

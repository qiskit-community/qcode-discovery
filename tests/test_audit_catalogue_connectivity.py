"""Tests for scripts/audit_catalogue_connectivity.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evaluation.connectivity import DecompositionResult  # noqa: E402

import audit_catalogue_connectivity as audit  # noqa: E402


def _manifest_record(
    *, ell, m, A, B, C=None, D=None, n, k, family, distance_value, distance_certainty,
    code_id="test", digest="0" * 64,
):
    return {
        "code_id": code_id,
        "canonical_digest": digest,
        "family": family,
        "n": n,
        "k": k,
        "distance_value": distance_value,
        "distance_certainty": distance_certainty,
        "primary_representation": {
            "ell": ell, "m": m, "A_terms": A, "B_terms": B, "C_terms": C, "D_terms": D,
        },
    }


class TestPartitionRefines:
    def test_true_when_fine_subdivides_coarse(self):
        fine = [[0, 1], [2, 3]]
        coarse = [[0, 1, 2, 3]]
        assert audit._partition_refines(fine, coarse) is True

    def test_false_when_fine_block_crosses_coarse_boundary(self):
        fine = [[0, 2], [1, 3]]
        coarse = [[0, 1], [2, 3]]
        assert audit._partition_refines(fine, coarse) is False

    def test_true_for_identical_partitions(self):
        fine = coarse = [[0, 1], [2, 3]]
        assert audit._partition_refines(fine, coarse) is True


class TestReconcileFastVsFull:
    def test_connected(self):
        assert audit._reconcile_fast_vs_full(True, [[0, 1, 2, 3]], [[0, 1, 2, 3]]) == "connected"

    def test_hidden_replica_fast_connected_full_decomposable(self):
        # Empirically confirmed shape in the extension pool (digests ee4aed49,
        # 4545a693): the translation screen alone is only a necessary, not
        # sufficient, connectivity test.
        assert audit._reconcile_fast_vs_full(True, [[0, 1, 2, 3]], [[0, 1], [2, 3]]) == "hidden_replica"

    def test_fail_fast_disconnected_full_connected_is_a_contradiction(self):
        result = audit._reconcile_fast_vs_full(False, [[0, 1], [2, 3]], [[0, 1, 2, 3]])
        assert result == "FAIL:fast_disconnected_full_connected"

    def test_fail_when_full_does_not_refine_fast(self):
        fast = [[0, 1], [2, 3]]
        full = [[0, 2], [1, 3]]  # crosses the fast boundary
        assert audit._reconcile_fast_vs_full(False, fast, full) == "FAIL:full_does_not_refine_fast"

    def test_consistent_disconnected_when_full_refines_fast(self):
        fast = [[0, 1, 2, 3], [4, 5, 6, 7]]
        full = [[0, 1], [2, 3], [4, 5], [6, 7]]
        assert audit._reconcile_fast_vs_full(False, fast, full) == "consistent_disconnected"

    def test_none_when_fast_screen_unavailable(self):
        assert audit._reconcile_fast_vs_full(None, None, [[0, 1, 2, 3]]) is None


class TestIsomorphismStatus:
    def _result(self, **overrides):
        base = dict(
            n_components=2, component_sizes=[4, 4], is_connected=False, homogeneous=True,
            component_k=[1, 1], k_additivity_ok=True, base_n=4, base_k=1, base_d=None,
            presentation_agrees=True,
        )
        base.update(overrides)
        return DecompositionResult(**base)

    def test_true_when_connected(self):
        result = self._result(n_components=1, component_sizes=[8], is_connected=True, component_k=None, k_additivity_ok=None)
        assert audit._isomorphism_status(result, []) is True

    def test_false_on_size_mismatch(self):
        result = self._result(component_sizes=[4, 6], homogeneous=False)
        assert audit._isomorphism_status(result, ["a", "b"]) is False

    def test_false_on_k_mismatch(self):
        result = self._result(component_k=[1, 2])
        assert audit._isomorphism_status(result, ["a", "b"]) is False

    def test_true_on_equal_digests(self):
        result = self._result()
        assert audit._isomorphism_status(result, ["a", "a"]) is True

    def test_none_on_unequal_digests_never_false(self):
        result = self._result()
        assert audit._isomorphism_status(result, ["a", "b"]) is None


class TestAuditEntryRealCodes:
    """Cross-checked against the same named fixtures used in
    tests/test_connectivity.py."""

    def test_288_24_12_is_certified_homogeneous_replica(self):
        record = _manifest_record(
            ell=24, m=6,
            A=[(6, 0), (0, 1), (0, 2)], B=[(0, 3), (2, 0), (4, 0)],
            n=288, k=24, family="css", distance_value=12, distance_certainty="exact",
        )
        row = audit.audit_entry(record, run_full=True)

        assert row["is_decomposable"] is True
        assert row["is_homogeneous_replica"] is True
        assert row["component_digest_schema"] == "component-presentation-v1"
        assert row["component_digests"][0] == row["component_digests"][1]
        assert row["base_component_digest"] == row["component_digests"][0]
        assert row["base_distance"] == 12
        assert row["base_distance_certainty"] == "exact"
        # The fast screen independently detects this disconnection too (not a
        # hidden replica): both partitions agree it's 2-way disconnected.
        assert row["fast_full_reconciliation"] == "consistent_disconnected"

    def test_base_distance_is_null_for_reported_certainty(self):
        record = _manifest_record(
            ell=24, m=6,
            A=[(6, 0), (0, 1), (0, 2)], B=[(0, 3), (2, 0), (4, 0)],
            n=288, k=24, family="css", distance_value=12, distance_certainty="reported",
        )
        row = audit.audit_entry(record, run_full=True)
        assert row["is_homogeneous_replica"] is True
        assert row["base_distance"] is None
        assert row["base_distance_certainty"] is None

    def test_180_4_14_is_connected(self):
        record = _manifest_record(
            ell=10, m=9,
            A=[(0, 0), (5, 1), (2, 2)], B=[(0, 0), (3, 3)],
            n=180, k=4, family="css", distance_value=14, distance_certainty="exact",
        )
        row = audit.audit_entry(record, run_full=True)
        assert row["is_decomposable"] is False
        assert row["isomorphism_status"] is True
        assert row["component_digest_schema"] == "component-presentation-v1"
        assert row["component_digest_method"] == "rref_tanner"
        assert isinstance(row["component_digests"], list)
        assert len(row["component_digests"]) == 1
        assert len(row["component_digests"][0]) == 64
        assert row["fast_full_reconciliation"] == "connected"
        assert row["component_k"] == [4]
        assert row["k_additivity_ok"] is True

    def test_432_16_9_four_components_all_agree(self):
        record = _manifest_record(
            ell=18, m=12,
            A=[(0, 0), (5, 4)], B=[(0, 0), (5, 0), (17, 8)],
            n=432, k=16, family="css", distance_value=9, distance_certainty="upper_bound",
        )
        row = audit.audit_entry(record, run_full=True)
        assert row["n_components"] == 4
        assert len(set(row["component_digests"])) == 1
        assert row["is_homogeneous_replica"] is True
        assert row["base_distance"] == 9

    def test_pbb_432_8_10_two_components_agree(self):
        record = _manifest_record(
            ell=18, m=12,
            A=[(0, 0), (4, 2)], B=[(0, 0), (2, 0), (1, 6)],
            C=None, D=[(0, 0), (2, 0)],
            n=432, k=8, family="pbb", distance_value=10, distance_certainty="exact",
        )
        row = audit.audit_entry(record, run_full=True)
        assert row["n_components"] == 2
        assert row["is_homogeneous_replica"] is True
        assert row["component_digest_method"] in ("supplied_tanner", "rref_tanner")

    def test_manifest_n_k_mismatch_raises(self):
        record = _manifest_record(
            ell=10, m=9,
            A=[(0, 0), (5, 1), (2, 2)], B=[(0, 0), (3, 3)],
            n=180, k=999, family="css", distance_value=14, distance_certainty="exact",
        )
        try:
            audit.audit_entry(record, run_full=True)
        except AssertionError as exc:
            assert "does not match manifest" in str(exc)
        else:
            raise AssertionError("expected an AssertionError for the k mismatch")

    def test_fast_only_skips_full_decomposition(self):
        record = _manifest_record(
            ell=24, m=6,
            A=[(6, 0), (0, 1), (0, 2)], B=[(0, 3), (2, 0), (4, 0)],
            n=288, k=24, family="css", distance_value=12, distance_certainty="exact",
        )
        row = audit.audit_entry(record, run_full=False)
        assert row["fast_connected"] is False
        assert "n_components" not in row
        assert "component_digests" not in row


class TestSummarize:
    def test_counts_and_per_n_breakdown(self):
        results = [
            {"family": "css", "n": 144, "k": 24, "is_decomposable": False},
            {"family": "css", "n": 144, "k": 12, "is_decomposable": True},
            {"family": "pbb", "n": 36, "k": 4, "is_decomposable": False},
        ]
        summary = audit._summarize(results)
        assert summary["css"]["total"] == 2
        assert summary["css"]["decomposable"] == 1
        assert summary["css"]["indecomposable"] == 1
        assert summary["css"]["by_n"]["144"] == {"decomposable": 1, "indecomposable": 1}
        assert summary["css"]["connected_k_max_by_n"]["144"] == 24
        assert summary["pbb"]["total"] == 1
        assert summary["overall"] == {"total": 3, "decomposable": 1, "indecomposable": 2}


class TestMainFailsClosed:
    """An erroring row aborts the run and leaves the artifact untouched."""

    def _run(self, tmp_path, monkeypatch, audit_entry):
        manifest = tmp_path / "manifest.json"
        record = _manifest_record(
            ell=10, m=9, A=[(0, 0), (5, 1), (2, 2)], B=[(0, 0), (3, 3)],
            n=180, k=4, family="css", distance_value=14, distance_certainty="exact",
        )
        manifest.write_text(json.dumps({"records": [record]}))
        out = tmp_path / "audit.jsonl"
        out.write_text("ORIGINAL\n")
        monkeypatch.setattr(audit, "audit_entry", audit_entry)
        monkeypatch.setattr(sys, "argv", ["audit", "--manifest", str(manifest), "--output", str(out)])
        return out

    def _row(self, **extra):
        return {"code_id": "test", "family": "css", "n": 180, "k": 4, **extra}

    def test_error_row_exits_nonzero_and_preserves_artifact(self, tmp_path, monkeypatch):
        out = self._run(tmp_path, monkeypatch,
                        lambda record, run_full: self._row(full_error="boom"))
        with pytest.raises(SystemExit) as exc:
            audit.main()
        assert exc.value.code == 1
        assert out.read_text() == "ORIGINAL\n"
        assert not (tmp_path / "audit.jsonl.tmp").exists()

    def test_fail_row_exits_nonzero_and_preserves_artifact(self, tmp_path, monkeypatch):
        out = self._run(tmp_path, monkeypatch, lambda record, run_full: self._row(
            fast_full_reconciliation="FAIL:fast_disconnected_full_connected"))
        with pytest.raises(SystemExit):
            audit.main()
        assert out.read_text() == "ORIGINAL\n"

    def test_clean_run_replaces_artifact(self, tmp_path, monkeypatch):
        out = self._run(tmp_path, monkeypatch, lambda record, run_full: self._row(
            fast_connected=True, fast_full_reconciliation="connected"))
        audit.main()
        assert json.loads(out.read_text())["code_id"] == "test"
        assert not (tmp_path / "audit.jsonl.tmp").exists()

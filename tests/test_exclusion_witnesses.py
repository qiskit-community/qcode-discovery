"""Artifact-wide audit of the witnessed FOM-ceiling exclusions (WS-A step 5).

Every ``reason == "fom_ceiling"`` row of ``results/candidate_exclusions.jsonl``
must carry a witness record written by ``scripts/witness_exclusions.py
--apply``. The fast tests check the records against each other; the slow
test rebuilds every code from its recorded representation, re-derives the
canonical digest and (n, k), and re-validates every stored witness.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))

import build_candidate_list as bcl  # noqa: E402
import witness_exclusions as we  # noqa: E402
from evaluation.distance_evidence import validate_witness  # noqa: E402

EXCLUSIONS_PATH = REPO_ROOT / "results/candidate_exclusions.jsonl"
ALLOWED = {we.WITNESSED_LE_U, we.CORRECTED_EXACT, we.CORRECTED_UPPER_BOUND, we.UNRESOLVED}


def _load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


@pytest.fixture(scope="module")
def fom_rows():
    return [r for r in _load_jsonl(EXCLUSIONS_PATH) if r["reason"] == "fom_ceiling"]


def test_ceiling_threshold_matches_the_scope_builder():
    assert we.FOM_CEILING_MIN == bcl.FOM_CEILING_MIN


def test_no_duplicate_digests(fom_rows):
    digests = [r["digest"] for r in fom_rows]
    assert len(digests) == len(set(digests)) == 4500


def test_every_row_carries_a_complete_witness_record(fom_rows):
    for r in fom_rows:
        missing = set(we.WITNESS_FIELDS) - set(r)
        assert not missing, (r["digest"], missing)
        assert r["witness_status"] in ALLOWED, (r["digest"], r["witness_status"])
        assert r["witness_schema_version"] == we.SCHEMA_VERSION
        assert r["witness_validator_reason"] == "ok"


def test_status_is_consistent_with_weight_and_bound(fom_rows):
    for r in fom_rows:
        sup = r["witness_support"]
        w = r["witness_weight"]
        assert len(set(sup["x"]) | set(sup["z"])) == w, r["digest"]
        assert r["recorded_bound_fom"] == bcl.ceiling_fom(r["n"], r["k"], w)
        status = r["witness_status"]
        if status == we.WITNESSED_LE_U:
            assert w <= r["u"], r["digest"]
        elif status == we.CORRECTED_EXACT:
            # Historical U was wrong; the proven d still keeps it excluded.
            assert w > r["u"] and r["witness_certainty"] == "exact", r["digest"]
            assert r["recorded_bound_fom"] < bcl.FOM_CEILING_MIN, r["digest"]
        elif status == we.CORRECTED_UPPER_BOUND:
            assert w > r["u"], r["digest"]
            assert r["recorded_bound_fom"] < bcl.FOM_CEILING_MIN, r["digest"]
        else:  # unresolved: no validated bound below the ceiling exists
            assert r["recorded_bound_fom"] >= bcl.FOM_CEILING_MIN, r["digest"]


def test_carry_forward_aborts_on_changed_parameters(fom_rows):
    prior = fom_rows[0]
    changed = {k: prior[k] for k in ("digest", "reason", "n", "k", "fom_ceiling")}
    changed["u"] = prior["u"] + 2
    with pytest.raises(ValueError, match="changed"):
        bcl.carry_exclusion_witnesses([changed], [prior])


def test_carry_forward_keeps_witness_fields(fom_rows):
    prior = fom_rows[0]
    bare = {k: prior[k] for k in ("digest", "reason", "n", "k", "u", "fom_ceiling")}
    (carried,) = bcl.carry_exclusion_witnesses([bare], [prior])
    assert carried == {**bare, **{k: prior[k] for k in we.WITNESS_FIELDS}}


@pytest.mark.slow
def test_every_witness_reconstructs_and_validates(fom_rows):
    for r in fom_rows:
        code = we.build_code(r)
        assert we.code_digest_n_k(code, r["code_kind"]) == (r["digest"], r["n"], r["k"])
        wx, wz = we.dense(r["witness_support"], r["n"])
        assert validate_witness(code, wx, wz, r["witness_weight"]) == (True, "ok"), r["digest"]

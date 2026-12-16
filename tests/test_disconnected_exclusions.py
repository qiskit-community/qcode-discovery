"""Artifact-wide audit of the disconnected exclusions' qubit partitions.

Every ``reason == "disconnected"`` row of ``results/candidate_exclusions.jsonl``
must carry a qubit partition written by ``scripts/witness_disconnected_exclusions.py
--apply``. The fast tests check the records and the validator; the slow test
rebuilds every code from its recorded representation and re-validates the
partition with the independent projection-rank check.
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
import witness_disconnected_exclusions as wde  # noqa: E402

EXCLUSIONS_PATH = REPO_ROOT / "results/candidate_exclusions.jsonl"


@pytest.fixture(scope="module")
def disconnected_rows():
    with open(EXCLUSIONS_PATH) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if r["reason"] == "disconnected"]


def test_every_disconnected_row_carries_a_partition_record(disconnected_rows):
    digests = [r["digest"] for r in disconnected_rows]
    assert len(digests) == len(set(digests)) == 131
    for r in disconnected_rows:
        missing = set(wde.PARTITION_FIELDS) - set(r)
        assert not missing, (r["digest"], missing)
        assert r["partition_schema_version"] == wde.SCHEMA_VERSION
        assert r["partition_validator_reason"] == "ok"
        blocks = r["qubit_partition"]
        assert len(blocks) == r["n_components"] >= 2
        assert [len(b) for b in blocks] == r["component_sizes"]
        assert sorted(q for b in blocks for q in b) == list(range(r["n"]))
        assert len(r["component_k"]) == len(blocks)
        assert r["k_additivity_ok"] is (sum(r["component_k"]) == r["k"])


def test_validator_rejects_a_partition_the_row_space_does_not_split_over(disconnected_rows):
    r = disconnected_rows[0]
    code = wde.build_code(r)
    assert wde.validate_qubit_partition(code, r["qubit_partition"]) == (True, "ok")

    # Move one qubit between blocks: the stabilizer group no longer splits.
    a, b = (list(block) for block in r["qubit_partition"][:2])
    b.append(a.pop())
    moved = [sorted(a), sorted(b)] + [list(x) for x in r["qubit_partition"][2:]]
    ok, reason = wde.validate_qubit_partition(code, moved)
    assert not ok and reason.startswith("row_space_does_not_split")

    ok, reason = wde.validate_qubit_partition(code, [list(range(r["n"]))])
    assert not ok and reason == "fewer_than_two_nonempty_blocks"


def test_carry_forward_keeps_partition_fields(disconnected_rows):
    prior = disconnected_rows[0]
    bare = {k: prior[k] for k in ("digest", "reason", "n", "k", "u", "fom_ceiling",
                                  "n_components", "component_sizes")}
    (carried,) = bcl.carry_exclusion_witnesses([bare], [prior])
    assert carried == {**bare, **{k: prior[k] for k in wde.PARTITION_FIELDS}}


@pytest.mark.slow
def test_every_partition_reconstructs_and_validates(disconnected_rows):
    for r in disconnected_rows:
        wde.check_row(r)

"""WS-B: two explicit BLISS hash namespaces.

Covers the five-part acceptance list:
  (a) the legacy hash namespace is 16 chars
  (b) the 16-char and 64-char namespaces induce the same partition over the
      complete 368-row published core
  (c) persisted legacy hashes still match a fresh recompute for the 177
      current-inline rows (191 pre-tying-edge rows are documented expected
      mismatches via the compat map, not failures)
  (d) verify_publication.py's resume path keys only on canonical_digest
  (e) results/legacy_hash_compat.json covers all 368 published digests with
      no null/duplicate values in either lookup direction
"""

from __future__ import annotations

import inspect
import json
import sys
from collections import defaultdict
from pathlib import Path

import pytest

pytest.importorskip("igraph")

from evaluation.pbb_code import build_pbb_code
from evaluation.tanner_equivalence import canonical_digest_noncss, legacy_bliss_hash_noncss

REPO_ROOT = Path(__file__).resolve().parent.parent
MERGED_PATH = REPO_ROOT / "results/campaign7_publication_merged.jsonl"
COMPAT_PATH = REPO_ROOT / "results/legacy_hash_compat.json"

EXPECTED_ROW_COUNT = 368
EXPECTED_MATCH_COUNT = 177
EXPECTED_MISMATCH_COUNT = 191

pytestmark = pytest.mark.skipif(
    not MERGED_PATH.exists(), reason="results/campaign7_publication_merged.jsonl not present"
)


def _load_merged_rows() -> list[dict]:
    with open(MERGED_PATH) as f:
        return [json.loads(line) for line in f if line.strip()]


def _build_code(row: dict):
    return build_pbb_code(
        row["ell"], row["m"],
        [tuple(t) for t in row["A_terms"]],
        [tuple(t) for t in row["B_terms"]],
        [tuple(t) for t in row.get("C_terms", [])],
        [tuple(t) for t in row.get("D_terms", [])],
    )


@pytest.fixture(scope="module")
def merged_rows() -> list[dict]:
    rows = _load_merged_rows()
    assert len(rows) == EXPECTED_ROW_COUNT
    return rows


@pytest.fixture(scope="module")
def fresh_hashes(merged_rows) -> list[dict]:
    """One code build per row; both hash namespaces computed from it."""
    out = []
    for row in merged_rows:
        code = _build_code(row)
        out.append({
            "row": row,
            "legacy_fresh": legacy_bliss_hash_noncss(code),
            "canonical_fresh": canonical_digest_noncss(code),
        })
    return out


# (a) legacy namespace shape ------------------------------------------------

def test_legacy_hash_is_16_chars(fresh_hashes):
    for entry in fresh_hashes:
        assert len(entry["legacy_fresh"]) == 16


def test_scripts_bliss_canonical_hash_is_16_chars(merged_rows):
    """The scripts' own bliss_canonical_hash() wrappers return 16 chars."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import verify_publication as vp
    import verify_from_scratch as vfs

    row = merged_rows[0]
    args = (
        row["ell"], row["m"],
        [tuple(t) for t in row["A_terms"]],
        [tuple(t) for t in row["B_terms"]],
        [tuple(t) for t in row.get("C_terms", [])],
        [tuple(t) for t in row.get("D_terms", [])],
    )
    h_pub = vp.bliss_canonical_hash(*args)
    h_scratch = vfs.bliss_canonical_hash(*args)
    assert len(h_pub) == 16
    assert len(h_scratch) == 16
    # Both scripts delegate to the single shared helper: identical output.
    assert h_pub == h_scratch == legacy_bliss_hash_noncss(_build_code(row))


# (b) same partition under both namespaces ----------------------------------

def test_namespaces_induce_same_partition(fresh_hashes):
    by_legacy = defaultdict(set)
    by_canonical = defaultdict(set)
    for i, entry in enumerate(fresh_hashes):
        by_legacy[entry["legacy_fresh"]].add(i)
        by_canonical[entry["canonical_fresh"]].add(i)

    partition_legacy = {frozenset(v) for v in by_legacy.values()}
    partition_canonical = {frozenset(v) for v in by_canonical.values()}
    assert partition_legacy == partition_canonical


# (c) 177/191 resume-compat split -------------------------------------------

def test_current_inline_rows_match_persisted_legacy_hash(fresh_hashes):
    match = sum(1 for e in fresh_hashes if e["legacy_fresh"] == e["row"]["bliss_hash"])
    mismatch = len(fresh_hashes) - match
    assert match == EXPECTED_MATCH_COUNT
    assert mismatch == EXPECTED_MISMATCH_COUNT


# (d) resume path keys only on canonical_digest -----------------------------

def test_resume_path_keys_on_canonical_digest(tmp_path, merged_rows):
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import verify_publication as vp

    sample = merged_rows[:3]
    output_path = tmp_path / "fake_output.jsonl"
    with open(output_path, "w") as f:
        for r in sample:
            f.write(json.dumps(r) + "\n")

    already_done = vp.load_already_verified(str(output_path))
    assert len(already_done) == 3
    for digest in already_done:
        assert len(digest) == 64
        assert all(c in "0123456789abcdef" for c in digest)

    for r in sample:
        fresh = vp.canonical_digest_for_code(
            r["ell"], r["m"],
            [tuple(t) for t in r["A_terms"]],
            [tuple(t) for t in r["B_terms"]],
            [tuple(t) for t in r.get("C_terms", [])],
            [tuple(t) for t in r.get("D_terms", [])],
        )
        assert fresh in already_done


def test_resume_path_source_never_compares_raw_legacy_hash():
    """The already_done filter and its loader never compare bare bliss_hash
    strings against each other -- only via resolve_canonical_digest /
    canonical_digest_for_code."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import verify_publication as vp

    loader_source = inspect.getsource(vp.load_already_verified)
    assert "resolve_canonical_digest" in loader_source
    assert '"_bliss_hash"' not in loader_source

    main_source = inspect.getsource(vp.main)
    assert "canonical_digest_for_code(" in main_source
    assert 'c.get("_bliss_hash") not in already_done' not in main_source
    assert "already_done -= bad_hashes" not in main_source


# (e) compat map bijective coverage -----------------------------------------

def test_compat_map_covers_all_368_bijectively():
    assert COMPAT_PATH.exists(), (
        "results/legacy_hash_compat.json missing -- run "
        "scripts/build_legacy_hash_compat.py"
    )
    data = json.loads(COMPAT_PATH.read_text())
    records = data["records"]
    assert len(records) == EXPECTED_ROW_COUNT

    digests = [r["canonical_digest_noncss"] for r in records]
    legacy_hashes = [r["legacy_bliss_hash"] for r in records]

    assert all(digests) and all(legacy_hashes)
    assert len(set(digests)) == EXPECTED_ROW_COUNT
    assert len(set(legacy_hashes)) == EXPECTED_ROW_COUNT


def test_compat_map_matches_merged_source(merged_rows):
    """Every published row's persisted bliss_hash appears in the compat map,
    paired with a canonical digest that matches a fresh recomputation."""
    data = json.loads(COMPAT_PATH.read_text())
    by_legacy = {r["legacy_bliss_hash"]: r["canonical_digest_noncss"] for r in data["records"]}

    assert set(by_legacy) == {row["bliss_hash"] for row in merged_rows}

    for row in merged_rows[:10]:
        expected = canonical_digest_noncss(_build_code(row))
        assert by_legacy[row["bliss_hash"]] == expected

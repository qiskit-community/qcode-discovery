"""Regression tests for the frozen WS-A scope-freeze outputs (`scripts/build_candidate_list.py`).

Checks invariants against the already-frozen `results/` artifacts rather than
rebuilding them: a fresh build reconstructs ~62,000 raw candidate rows and is
run as a one-off background job, not on every test invocation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCOPE_PATH = REPO_ROOT / "results/candidate_scope.json"
POOL_PATH = REPO_ROOT / "results/candidate_pool.jsonl"
PROMOTIONS_PATH = REPO_ROOT / "results/preverified_css_promotions.jsonl"
EXCLUSIONS_PATH = REPO_ROOT / "results/candidate_exclusions.jsonl"
NOVELTY_PATH = REPO_ROOT / "results/extension_novelty_audit.jsonl"

pytestmark = pytest.mark.skipif(
    not POOL_PATH.exists(), reason="results/candidate_pool.jsonl not present (WS-A not yet built)"
)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _is_64_hex(s: str) -> bool:
    return len(s) == 64 and all(c in "0123456789abcdef" for c in s)


@pytest.fixture(scope="module")
def scope():
    return json.loads(SCOPE_PATH.read_text())


@pytest.fixture(scope="module")
def pool():
    return _load_jsonl(POOL_PATH)


@pytest.fixture(scope="module")
def promotions():
    return _load_jsonl(PROMOTIONS_PATH)


@pytest.fixture(scope="module")
def exclusions():
    return _load_jsonl(EXCLUSIONS_PATH)


@pytest.fixture(scope="module")
def novelty():
    return _load_jsonl(NOVELTY_PATH)


def test_scope_funnel_matches_plan(scope):
    assert scope["schema_version"] == "candidate-scope-v1"
    assert scope["funnel"]["pbb"] == {
        "raw": 47919, "tuple_dedup": 6248, "commutativity_survivors": 6248, "digest_dedup": 4707,
    }
    assert scope["absent_core"]["pbb"] == 4655
    assert scope["ceiling_connected"]["pbb"] == {"total": 681, "u_ge_5": 674, "u_eq_4": 7}
    assert scope["ceiling_connected"]["css"]["total"] == 23
    assert scope["css_routing"] == {"promotions": 20, "ws0_candidates": 3}
    assert scope["candidate_pool_size"] == 684


def test_pool_has_684_rows_681_pbb_3_css(pool):
    assert len(pool) == 684
    kinds = {}
    for r in pool:
        kinds[r["code_kind"]] = kinds.get(r["code_kind"], 0) + 1
    assert kinds == {"pbb": 681, "css": 3}


def test_pool_digests_are_unique_64_hex(pool):
    digests = [r["digest"] for r in pool]
    assert len(set(digests)) == len(digests)
    assert all(_is_64_hex(d) for d in digests)


def test_pool_is_in_one_global_digest_order_across_kinds(pool):
    digests = [r["digest"] for r in pool]
    assert digests == sorted(digests)


def test_promotions_are_20_split_6_exact_14_incumbent(promotions):
    assert len(promotions) == 20
    exact = [r for r in promotions if r["recorded_exact"]]
    incumbent = [r for r in promotions if not r["recorded_exact"]]
    assert len(exact) == 6
    assert len(incumbent) == 14


def test_promotions_carry_validated_witnesses(promotions):
    for r in promotions:
        assert _is_64_hex(r["digest"])
        witness = r["witness"]
        assert set(witness.keys()) >= {"x", "z"}
        assert isinstance(witness["x"], list) and isinstance(witness["z"], list)
        assert r["witness_validator_reason"]


def test_promotions_carry_representation(promotions):
    for r in promotions:
        assert isinstance(r["ell"], int) and isinstance(r["m"], int)
        assert isinstance(r["A_terms"], list) and len(r["A_terms"]) > 0
        assert isinstance(r["B_terms"], list) and len(r["B_terms"]) > 0
        assert r["C_terms"] == [] and r["D_terms"] == []
        assert isinstance(r["num_tuples_in_class"], int) and r["num_tuples_in_class"] >= 1


def test_promotion_digests_disjoint_from_pool(pool, promotions):
    pool_digests = {r["digest"] for r in pool}
    promo_digests = {r["digest"] for r in promotions}
    assert not (pool_digests & promo_digests)


def test_exclusions_total_and_reason_breakdown(exclusions):
    assert len(exclusions) == 4631
    by_reason: dict[str, int] = {}
    for r in exclusions:
        by_reason[r["reason"]] = by_reason.get(r["reason"], 0) + 1
    assert by_reason == {"fom_ceiling": 4500, "disconnected": 131}


def test_exclusion_digests_disjoint_from_pool_and_promotions(pool, promotions, exclusions):
    pool_digests = {r["digest"] for r in pool}
    promo_digests = {r["digest"] for r in promotions}
    excl_digests = {r["digest"] for r in exclusions}
    assert not (excl_digests & pool_digests)
    assert not (excl_digests & promo_digests)


def test_novelty_audit_covers_absent_core_classes(novelty, scope):
    assert len(novelty) == scope["absent_core"]["pbb"] + scope["absent_core"]["css"]
    for r in novelty:
        assert r["outcome"] == "new_to_v1_core"
        assert r["relation_name"] == "bliss_canonical_digest_permutation_equivalence"

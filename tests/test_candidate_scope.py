"""WS-A scope-freeze coverage of scripts/build_candidate_list.py.

tests/test_build_candidate_list.py already pins the frozen output
artifacts' exact counts and top-level schemas (684-row pool, 20
promotions split 6/14, 4631 exclusions split fom_ceiling/disconnected,
etc.) by reading the committed files directly -- rebuilding the whole
~62,000-raw-row pipeline is a one-off background job, not something to
run on every test invocation.

This file complements that with:
  - unit coverage of the pure pipeline functions (tuple-key construction,
    commutativity reconstruction/recomputation, digest-level aggregation,
    the FOM-ceiling + connectivity screen, family classification, MILP
    evidence selection) against small, real (not fabricated-invalid) code
    inputs;
  - a real-data check that the core-identity routing step (drop any class
    already present in the frozen v1 core) behaves as documented, using
    the actual committed core digest sets;
  - re-derivation of the canonical BLISS digest from each row's own
    polynomial data for every row in the frozen candidate pool and every
    frozen CSS promotion, confirming it reproduces the stored digest
    (the assignment's fallback for the "684 rows" and "20 promotions"
    checkpoints, since replaying the full raw-input funnel is out of
    scope for a test file);
  - one full, real (non-mocked) run of ``recover_promotion_witness`` end
    to end on the cheapest real promotion candidate, confirming the
    witness-recovery path itself -- not just its frozen output -- is
    reproducible from raw polynomial data.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_candidate_list as bcl  # noqa: E402

from evaluation.bb_code import build_bb_code, get_code_params_fast  # noqa: E402
from evaluation.pbb_code import build_pbb_code, get_pbb_params_fast  # noqa: E402
from evaluation.tanner_equivalence import canonical_digest, canonical_digest_noncss  # noqa: E402

POOL_PATH = REPO_ROOT / "results/candidate_pool.jsonl"
PROMOTIONS_PATH = REPO_ROOT / "results/preverified_css_promotions.jsonl"
EXCLUSIONS_PATH = REPO_ROOT / "results/candidate_exclusions.jsonl"
SCOPE_PATH = REPO_ROOT / "results/candidate_scope.json"
NOVELTY_PATH = REPO_ROOT / "results/extension_novelty_audit.jsonl"

pytestmark = pytest.mark.skipif(
    not POOL_PATH.exists(), reason="results/candidate_pool.jsonl not present (WS-A not yet built)"
)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# cterms / tuple-key helpers
# ---------------------------------------------------------------------------


class TestCterms:
    def test_sorts_and_tuples(self):
        assert bcl.cterms([[3, 0], [0, 1]]) == ((0, 1), (3, 0))

    def test_none_becomes_empty_tuple(self):
        assert bcl.cterms(None) == ()

    def test_empty_list_becomes_empty_tuple(self):
        assert bcl.cterms([]) == ()

    def test_order_independent(self):
        assert bcl.cterms([[3, 0], [0, 1]]) == bcl.cterms([[0, 1], [3, 0]])


class TestTupleKeys:
    def test_pbb_key_includes_all_four_polynomials_and_lattice(self):
        row = {
            "A_terms": [[0, 1]], "B_terms": [[1, 0]],
            "C_terms": [[2, 2]], "D_terms": None,
            "ell": 6, "m": 3,
        }
        key = bcl.pbb_tuple_key(row)
        assert key == (((0, 1),), ((1, 0),), ((2, 2),), (), 6, 3)

    def test_css_key_forces_empty_c_d_regardless_of_input(self):
        row = {"A_terms": [[0, 1]], "B_terms": [[1, 0]], "ell": 6, "m": 3}
        key = bcl.css_tuple_key(row)
        assert key == (((0, 1),), ((1, 0),), (), (), 6, 3)

    def test_css_key_ignores_c_d_if_somehow_present(self):
        row = {
            "A_terms": [[0, 1]], "B_terms": [[1, 0]],
            "C_terms": [[9, 9]], "D_terms": [[8, 8]],
            "ell": 6, "m": 3,
        }
        assert bcl.css_tuple_key(row) == (((0, 1),), ((1, 0),), (), (), 6, 3)


# ---------------------------------------------------------------------------
# Step 1: reconstruction + recomputation of commutativity/(n,k)
# ---------------------------------------------------------------------------


class TestFilterCommutingTuples:
    def test_commuting_pbb_tuple_survives_with_recomputed_n_k(self):
        # Real pool row 0094eafae4b68e...: known n=36, k=4.
        key = (
            ((0, 1), (3, 2), (4, 1)),
            ((3, 1), (4, 0), (4, 1)),
            ((3, 0), (4, 2)),
            ((0, 1), (0, 2), (5, 1)),
            6, 3,
        )
        groups = {key: [{"d": 6, "_source": "x"}]}
        survivors = bcl.filter_commuting_tuples(groups, is_pbb=True)
        assert key in survivors
        assert survivors[key]["n"] == 36
        assert survivors[key]["k"] == 4
        assert survivors[key]["u"] == 6

    def test_noncommuting_pbb_tuple_is_dropped_not_raised(self):
        # Genuine non-commuting (A,B,C,D) at (ell=4, m=4): build_pbb_code
        # raises ValueError ("Commutativity violated") for this exact
        # tuple (found by random search over small PBB tuples and
        # confirmed directly against evaluation/pbb_code.py's
        # check_commutativity before being hardcoded here).
        key = (
            ((0, 2), (3, 3)), ((2, 3), (3, 3)),
            ((1, 2), (2, 1)), ((1, 0), (2, 1)),
            4, 4,
        )
        with pytest.raises(ValueError):
            build_pbb_code(4, 4, [(0, 2), (3, 3)], [(2, 3), (3, 3)], [(1, 2), (2, 1)], [(1, 0), (2, 1)])
        groups = {key: [{"d": 4}]}
        survivors = bcl.filter_commuting_tuples(groups, is_pbb=True)
        assert survivors == {}

    def test_css_tuple_always_survives_since_bb_commutativity_is_automatic(self):
        key = (
            ((3, 0), (0, 1), (0, 2)),
            ((0, 3), (1, 0), (2, 0)),
            (), (), 12, 6,
        )
        groups = {key: [{"d": 12}]}
        survivors = bcl.filter_commuting_tuples(groups, is_pbb=False)
        assert key in survivors
        assert survivors[key]["n"] == 144

    def test_u_is_min_over_rows_in_the_tuple_group(self):
        key = (
            ((3, 0), (0, 1), (0, 2)),
            ((0, 3), (1, 0), (2, 0)),
            (), (), 12, 6,
        )
        groups = {key: [{"d": 12}, {"d": 8}, {"d": 20}]}
        survivors = bcl.filter_commuting_tuples(groups, is_pbb=False)
        assert survivors[key]["u"] == 8


# ---------------------------------------------------------------------------
# Step 2: digest-level aggregation (min U on duplicates, (n,k) consistency)
# ---------------------------------------------------------------------------


class TestAggregateByDigest:
    """A=[(3,0),(0,1),(0,2)], B=[(0,3),(1,0),(2,0)] at (ell=12, m=6) has a
    genuine BLISS canonical-digest collision with its own (A,B)-swap -- two
    structurally distinct tuple keys, confirmed to map to the same
    canonical_digest by direct computation, exactly the kind of collision
    the tuple_dedup(6248) -> digest_dedup(4707) step is collapsing
    on the real corpus."""

    ELL, M = 12, 6
    A = ((3, 0), (0, 1), (0, 2))
    B = ((0, 3), (1, 0), (2, 0))

    def test_swap_collides_to_one_digest(self):
        assert canonical_digest(build_bb_code(self.ELL, self.M, list(self.A), list(self.B))) == \
            canonical_digest(build_bb_code(self.ELL, self.M, list(self.B), list(self.A)))

    def test_colliding_tuples_merge_with_min_u_and_correct_representative(self):
        key1 = (self.A, self.B, (), (), self.ELL, self.M)
        key2 = (self.B, self.A, (), (), self.ELL, self.M)
        code1 = build_bb_code(self.ELL, self.M, list(self.A), list(self.B))
        code2 = build_bb_code(self.ELL, self.M, list(self.B), list(self.A))
        n1, k1 = get_code_params_fast(code1)
        n2, k2 = get_code_params_fast(code2)
        survivors = {
            key1: {"code": code1, "n": n1, "k": k1, "u": 12, "rows": [{"d": 12}]},
            key2: {"code": code2, "n": n2, "k": k2, "u": 8, "rows": [{"d": 8}]},
        }
        classes = bcl.aggregate_by_digest(survivors, is_pbb=False)
        assert len(classes) == 1
        cls = next(iter(classes.values()))
        assert cls["u"] == 8
        assert cls["num_tuples"] == 2
        assert set(cls["tuple_keys"]) == {key1, key2}
        assert cls["representative_key"] == key2  # lower u wins the tiebreak

    def test_inconsistent_nk_across_colliding_tuples_raises(self):
        key1 = (self.A, self.B, (), (), self.ELL, self.M)
        key2 = (self.B, self.A, (), (), self.ELL, self.M)
        code1 = build_bb_code(self.ELL, self.M, list(self.A), list(self.B))
        survivors = {
            key1: {"code": code1, "n": 144, "k": 12, "u": 12, "rows": [{"d": 12}]},
            # Same code object (same digest) but a fabricated (n,k)
            # mismatch -- must raise, never silently pick one.
            key2: {"code": code1, "n": 999, "k": 1, "u": 8, "rows": [{"d": 8}]},
        }
        with pytest.raises(ValueError, match="inconsistent"):
            bcl.aggregate_by_digest(survivors, is_pbb=False)


# ---------------------------------------------------------------------------
# Step 3: core-identity routing (a matching digest is "already published")
# ---------------------------------------------------------------------------


class TestCoreIdentityRouting:
    def test_load_core_digests_returns_nonempty_64_hex_set(self):
        core_css = bcl.load_core_digests(bcl.CORE_CSS_PATH)
        core_pbb = bcl.load_core_digests(bcl.CORE_PBB_PATH)
        assert len(core_css) > 0 and len(core_pbb) > 0
        for d in list(core_css)[:20] + list(core_pbb)[:20]:
            assert len(d) == 64

    def test_real_core_digest_routes_as_already_published_not_absent(self):
        core_pbb = bcl.load_core_digests(bcl.CORE_PBB_PATH)
        sample_digest = next(iter(core_pbb))
        # Exactly the routing expression used inline in main():
        #   pbb_absent_core = {d: c for d, c in pbb_classes.items() if d not in core_pbb}
        classes = {sample_digest: {"n": 1, "k": 1}, "not_in_core_at_all": {"n": 1, "k": 1}}
        absent_core = {d: c for d, c in classes.items() if d not in core_pbb}
        assert sample_digest not in absent_core
        assert "not_in_core_at_all" in absent_core


# ---------------------------------------------------------------------------
# Step 4: FOM-ceiling (no distance floor) + connectivity screen
# ---------------------------------------------------------------------------


class TestCeilingFom:
    def test_exactly_at_ceiling_min_is_not_below_threshold(self):
        # n=36, k=1, u=12 -> fom = 1*144/36 = 4.0 exactly.
        assert bcl.ceiling_fom(36, 1, 12) == pytest.approx(4.0)
        assert not (bcl.ceiling_fom(36, 1, 12) < bcl.FOM_CEILING_MIN)

    def test_just_below_ceiling_min_is_excludable(self):
        assert bcl.ceiling_fom(36, 1, 11) < bcl.FOM_CEILING_MIN

    def test_no_distance_floor_low_u_high_k_can_still_pass(self):
        # The ceiling has no lower bound on u by itself -- a code with
        # small u but large k can still clear FOM_CEILING_MIN, confirming
        # this is a k/n-weighted upper-bound screen, not a distance floor.
        assert bcl.ceiling_fom(36, 100, 2) >= bcl.FOM_CEILING_MIN


class TestScreenCeilingAndConnectivity:
    """Real fixtures reused from tests/test_connectivity.py: a connected
    [[180,k]] CSS code and the known disconnected [[288,24,12]] =
    2x[[144,12,12]] gross-code decomposition."""

    def _connected_code(self):
        return build_bb_code(10, 9, [(0, 0), (5, 1), (2, 2)], [(0, 0), (3, 3)])

    def _disconnected_code(self):
        return build_bb_code(24, 6, [(6, 0), (0, 1), (0, 2)], [(0, 3), (2, 0), (4, 0)])

    def test_connected_high_fom_survives_both_gates(self):
        code = self._connected_code()
        n, k = get_code_params_fast(code)  # (180, 4)
        classes = {"dig_connected": {"representative_code": code, "n": n, "k": k, "u": 15}}
        ceiling, connected, exclusions = bcl.screen_ceiling_and_connectivity(classes)
        assert "dig_connected" in ceiling
        assert "dig_connected" in connected
        assert exclusions == []

    def test_disconnected_high_fom_passes_ceiling_but_excluded_with_component_metadata(self):
        code = self._disconnected_code()
        n, k = get_code_params_fast(code)  # (288, 24)
        classes = {"dig_disc": {"representative_code": code, "n": n, "k": k, "u": 12}}
        ceiling, connected, exclusions = bcl.screen_ceiling_and_connectivity(classes)
        assert "dig_disc" in ceiling
        assert "dig_disc" not in connected
        assert len(exclusions) == 1
        exc = exclusions[0]
        assert exc["reason"] == "disconnected"
        assert exc["digest"] == "dig_disc"
        assert exc["n_components"] == 2
        assert exc["component_sizes"] == [144, 144]

    def test_low_fom_excluded_before_reaching_connectivity(self):
        code = self._connected_code()
        n, k = get_code_params_fast(code)
        classes = {"dig_low_fom": {"representative_code": code, "n": n, "k": k, "u": 1}}
        ceiling, connected, exclusions = bcl.screen_ceiling_and_connectivity(classes)
        assert "dig_low_fom" not in ceiling
        assert "dig_low_fom" not in connected
        assert len(exclusions) == 1
        assert exclusions[0]["reason"] == "fom_ceiling"

    def test_screen_takes_no_is_pbb_flag_so_pbb_runs_the_identical_code_path(self):
        """screen_ceiling_and_connectivity has no is_pbb parameter -- CSS
        and PBB classes are screened by the exact same function body, not
        by parallel implementations that could silently diverge."""
        code = build_pbb_code(
            6, 3,
            [(0, 1), (3, 2), (4, 1)], [(3, 1), (4, 0), (4, 1)],
            [(3, 0), (4, 2)], [(0, 1), (0, 2), (5, 1)],
        )
        n, k = get_pbb_params_fast(code)  # real pool row: n=36, k=4
        classes = {"dig_pbb": {"representative_code": code, "n": n, "k": k, "u": 6}}
        ceiling, connected, exclusions = bcl.screen_ceiling_and_connectivity(classes)
        assert "dig_pbb" in connected
        assert exclusions == []


class TestExclusionSchemaAgainstRealFile:
    """The real committed exclusions file must be internally consistent
    with the screen's own semantics, not merely have the right row count
    (already pinned by tests/test_build_candidate_list.py)."""

    @pytest.fixture(scope="class")
    def exclusions(self):
        return _load_jsonl(EXCLUSIONS_PATH)

    def test_every_row_has_required_fields_and_a_known_reason(self, exclusions):
        for r in exclusions:
            assert set(r) >= {"digest", "reason", "n", "k", "u", "fom_ceiling"}
            assert r["reason"] in ("fom_ceiling", "disconnected")

    def test_fom_ceiling_rows_are_genuinely_below_threshold(self, exclusions):
        checked = 0
        for r in exclusions:
            if r["reason"] == "fom_ceiling":
                assert bcl.ceiling_fom(r["n"], r["k"], r["u"]) < bcl.FOM_CEILING_MIN
                checked += 1
        assert checked > 0

    def test_disconnected_rows_pass_ceiling_and_carry_consistent_component_metadata(self, exclusions):
        checked = 0
        for r in exclusions:
            if r["reason"] == "disconnected":
                assert bcl.ceiling_fom(r["n"], r["k"], r["u"]) >= bcl.FOM_CEILING_MIN
                assert r["n_components"] >= 2
                assert sum(r["component_sizes"]) == r["n"]
                checked += 1
        assert checked > 0


# ---------------------------------------------------------------------------
# Step 3 / WS-B: family classification (descriptive audit metadata only)
# ---------------------------------------------------------------------------


class TestClassifyFamily:
    def test_univariate_hgp(self):
        key = (((0, 1), (0, 2)), ((1, 0), (2, 0)), (), ())
        assert bcl.classify_family(key) == "univariate_hgp"

    def test_xy_swap(self):
        key = (((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0)), (), ())
        assert bcl.classify_family(key) == "xy_swap"

    def test_non_css_pbb_whenever_c_or_d_present(self):
        key = (((0, 1),), ((1, 0),), ((2, 2),), ())
        assert bcl.classify_family(key) == "non_css_pbb"

    def test_mixed_monomial_for_4_to_6_terms(self):
        a = tuple((i, 0) for i in range(4))
        key = (a, ((0, 1), (1, 0), (2, 0)), (), ())
        assert bcl.classify_family(key) == "mixed_monomial"

    def test_other_is_the_fallback(self):
        key = (((1, 1),), ((2, 2),), (), ())
        assert bcl.classify_family(key) == "other"


class TestWriteNoveltyAudit:
    def test_writes_one_row_per_class_with_expected_schema(self):
        classes = {
            "digA": {"tuple_keys": [(((0, 1),), ((1, 0),), ((2, 2),), ())]},
        }
        buf = io.StringIO()
        bcl.write_novelty_audit(classes, "corehash123", is_pbb=True, out_f=buf)
        lines = [json.loads(line) for line in buf.getvalue().splitlines()]
        assert len(lines) == 1
        row = lines[0]
        assert row["digest"] == "digA"
        assert row["code_kind"] == "pbb"
        assert row["core_digest_set_sha256"] == "corehash123"
        assert row["outcome"] == "new_to_v1_core"
        assert row["relation_name"] == bcl.TANNER_EQUIVALENCE_RELATION
        assert row["relation_version"] == bcl.TANNER_EQUIVALENCE_RELATION_VERSION
        assert row["family_checks"] == ["non_css_pbb"]


# ---------------------------------------------------------------------------
# Step 6: CSS pre-verified promotions -- evidence selection + witness recovery
# ---------------------------------------------------------------------------


class TestPickMilpEvidence:
    def test_returns_none_when_no_row_has_milp_details(self):
        assert bcl.pick_milp_evidence([{"d": 8}, {"d": 10}]) is None

    def test_prefers_exact_over_incumbent(self):
        incumbent = {"d": 10, "milp_details": {"exact": False}}
        exact = {"d": 8, "milp_details": {"exact": True}}
        assert bcl.pick_milp_evidence([incumbent, exact]) is exact

    def test_falls_back_to_first_evidenced_row_if_none_exact(self):
        r1 = {"d": 10, "milp_details": {"exact": False}}
        r2 = {"d": 12, "milp_details": {"exact": False}}
        assert bcl.pick_milp_evidence([r1, r2]) is r1


class TestRecoverPromotionWitnessRealEndToEnd:
    """One full, real (non-mocked) run of the witness-recovery step on the
    cheapest real promotion candidate (smallest n among the 20) -- confirms
    the recovery path is reproducible from raw polynomial data, not merely
    that the frozen output file looks self-consistent."""

    @pytest.fixture(scope="class")
    def cheapest_promotion(self):
        rows = _load_jsonl(PROMOTIONS_PATH)
        return min(rows, key=lambda r: r["n"])

    def test_witness_recovery_reproduces_the_frozen_row(self, cheapest_promotion):
        r = cheapest_promotion
        code = build_bb_code(r["ell"], r["m"], r["A_terms"], r["B_terms"])
        c = {
            "representative_code": code,
            "representative_key": (
                tuple(map(tuple, r["A_terms"])), tuple(map(tuple, r["B_terms"])),
                (), (), r["ell"], r["m"],
            ),
            "n": r["n"], "k": r["k"],
            "num_tuples": r["num_tuples_in_class"],
            "fom_ceiling": r["fom_ceiling"],
        }
        evidence_row = {"d": r["recorded_d"], "milp_details": r["milp_evidence_source"]}
        result = bcl.recover_promotion_witness(r["digest"], c, evidence_row)
        assert result.recorded_exact == r["recorded_exact"]
        assert result.fresh_d == r["d"]
        if r["recorded_exact"]:
            assert result.fresh_d == r["recorded_d"]
        else:
            assert result.fresh_d <= r["recorded_d"]


# ---------------------------------------------------------------------------
# Digest recompute against the real frozen pool + promotions files
# ---------------------------------------------------------------------------


class TestDigestRecomputeAgainstRealPromotions:
    @pytest.fixture(scope="class")
    def promotions(self):
        return _load_jsonl(PROMOTIONS_PATH)

    def test_recomputed_digest_matches_stored_digest_for_every_promotion(self, promotions):
        assert len(promotions) == 20
        for r in promotions:
            code = build_bb_code(r["ell"], r["m"], r["A_terms"], r["B_terms"])
            assert canonical_digest(code) == r["digest"]

    def test_recomputed_n_k_matches_stored_n_k_for_every_promotion(self, promotions):
        for r in promotions:
            code = build_bb_code(r["ell"], r["m"], r["A_terms"], r["B_terms"])
            n, k = get_code_params_fast(code)
            assert (n, k) == (r["n"], r["k"])


class TestDigestRecomputeAgainstRealPool:
    @pytest.fixture(scope="class")
    def pool(self):
        return _load_jsonl(POOL_PATH)

    def test_recomputed_digest_matches_stored_digest_for_every_pool_row(self, pool):
        assert len(pool) == 684
        for r in pool:
            if r["code_kind"] == "pbb":
                code = build_pbb_code(
                    r["ell"], r["m"], r["A_terms"], r["B_terms"],
                    r["C_terms"] or None, r["D_terms"] or None,
                )
                digest = canonical_digest_noncss(code)
            else:
                code = build_bb_code(r["ell"], r["m"], r["A_terms"], r["B_terms"])
                digest = canonical_digest(code)
            assert digest == r["digest"], f"digest mismatch for {r['digest']}"


# ---------------------------------------------------------------------------
# Output existence/schema smoke checks
# ---------------------------------------------------------------------------


class TestOutputFilesExistWithExpectedSchema:
    def test_scope_json_has_expected_top_level_keys(self):
        scope = json.loads(SCOPE_PATH.read_text())
        assert set(scope) >= {
            "schema_version", "sources", "core", "funnel", "absent_core",
            "ceiling_connected", "css_routing", "candidate_pool_size",
        }
        assert scope["schema_version"] == bcl.SCHEMA_VERSION

    def test_pool_jsonl_rows_have_expected_fields(self):
        pool = _load_jsonl(POOL_PATH)
        required = {
            "digest", "code_kind", "ell", "m", "A_terms", "B_terms",
            "C_terms", "D_terms", "n", "k", "u", "fom_ceiling", "num_tuples_in_class",
        }
        for r in pool:
            assert required <= set(r)
            assert r["code_kind"] in ("pbb", "css")

    def test_pool_and_exclusions_are_in_one_global_digest_order(self):
        for path in (POOL_PATH, REPO_ROOT / "results/candidate_exclusions.jsonl"):
            digests = [r["digest"] for r in _load_jsonl(path)]
            assert digests == sorted(digests), f"{path.name} is not in global digest order"
            assert len(set(digests)) == len(digests)

    def test_promotions_jsonl_rows_have_expected_fields(self):
        promotions = _load_jsonl(PROMOTIONS_PATH)
        required = {
            "digest", "ell", "m", "A_terms", "B_terms", "C_terms", "D_terms",
            "n", "k", "num_tuples_in_class", "recorded_d", "recorded_exact",
            "d", "fom_ceiling", "witness", "witness_validator_reason", "milp_evidence_source",
        }
        for r in promotions:
            assert required <= set(r)

    def test_exclusions_jsonl_rows_have_expected_fields(self):
        exclusions = _load_jsonl(EXCLUSIONS_PATH)
        required = {"digest", "reason", "n", "k", "u", "fom_ceiling"}
        for r in exclusions:
            assert required <= set(r)

    def test_novelty_audit_jsonl_rows_have_expected_fields(self):
        novelty = _load_jsonl(NOVELTY_PATH)
        required = {
            "digest", "code_kind", "core_digest_set_sha256",
            "family_checks", "relation_name", "relation_version", "outcome",
        }
        for r in novelty:
            assert required <= set(r)

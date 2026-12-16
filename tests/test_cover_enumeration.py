"""Tests for scripts/cover_enumeration.py's pure combinatorial/aggregation
helpers -- fast, no MILP/BLISS-heavy loops. Modeled on
tests/test_audit_catalogue_connectivity.py's fixture style."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import cover_enumeration as ce  # noqa: E402


class TestCoverPresentationKey:
    def test_translation_invariant(self):
        """Shifting every exponent by the same (dx, dy) must not change
        the canonical key -- that's the entire point of the key: it
        reproduces the paper's "polynomials related by monomial
        multiplication are equivalent" counting rule."""
        terms = [(3, 0), (0, 1), (0, 2)]
        base_key = ce.cover_presentation_key(terms, 6, 6)
        shifted = [((ax + 2) % 6, (ay + 4) % 6) for ax, ay in terms]
        assert ce.cover_presentation_key(shifted, 6, 6) == base_key

    def test_distinguishes_non_equivalent_polynomials(self):
        a = ce.cover_presentation_key([(0, 0), (1, 0), (2, 0)], 6, 6)
        b = ce.cover_presentation_key([(0, 0), (1, 0), (3, 0)], 6, 6)
        assert a != b

    def test_72_12_6_h2_has_16_unique_presentations(self):
        """Direct reproduction of the paper's own calibration number
        (Symons/Rajput/Browne tab:numbers-of-covers, h=2 row) via pure
        exponent combinatorics -- no code construction. This is the exact
        count the Stage 1 gate asserts at runtime; pinning it as a real
        pytest means a regression is caught by the fast test suite, not
        only by a manual `--stage 1` invocation."""
        ell, m = 6, 6
        A = [(3, 0), (0, 1), (0, 2)]
        B = [(0, 3), (1, 0), (2, 0)]
        presentations = list(ce.enumerate_unique_cover_presentations(ell, m, A, B, 2, 1))
        assert len(presentations) == 16


class TestDivisorPairs:
    def test_prime(self):
        assert ce.divisor_pairs(5) == [(1, 5), (5, 1)]

    def test_perfect_square(self):
        assert set(ce.divisor_pairs(4)) == {(1, 4), (2, 2), (4, 1)}

    def test_one(self):
        assert ce.divisor_pairs(1) == [(1, 1)]


class TestReduceBijective:
    def test_bijective_reduction_succeeds(self):
        # mod 3: (0,0)->(0,0), (1,0)->(1,0), (2,0)->(2,0) -- no collision
        terms = [(0, 0), (1, 0), (2, 0)]
        assert ce._reduce_bijective(terms, 3, 3) == [(0, 0), (1, 0), (2, 0)]

    def test_colliding_reduction_returns_none(self):
        # mod 2: (0,0)->(0,0), (2,0)->(0,0) -- collision, not a valid cover-ancestry
        terms = [(0, 0), (2, 0)]
        assert ce._reduce_bijective(terms, 2, 2) is None

    def test_single_term_never_collides(self):
        assert ce._reduce_bijective([(5, 5)], 2, 2) == [(1, 1)]


def _cover_record(
    *, n, k, d, d_is_exact, d_symplectic, canonical_digest="deadbeef",
    evidence_source=None,
):
    return {
        "n": n, "k": k, "d": d, "d_is_exact": d_is_exact,
        "d_symplectic": d_symplectic, "canonical_digest": canonical_digest,
        "evidence_source": evidence_source,
    }


class TestStage2Summarize:
    def test_best_exact_excludes_unresolved_from_ceiling(self):
        """An already-exact candidate's own (often much larger) raw
        symplectic bound must NOT inflate global_fom_ceiling_* -- that was
        the original P0 bug this aggregation exists to fix. Build one
        exact candidate with a huge d_symplectic and one unresolved
        candidate with a small ceiling; the reported ceiling must come
        only from the unresolved one."""
        exact = _cover_record(n=100, k=10, d=4, d_is_exact=True, d_symplectic=50)
        unresolved = _cover_record(n=100, k=10, d=None, d_is_exact=False, d_symplectic=6)
        summary = ce._stage2_summarize([exact, unresolved], "test")
        assert summary["best_exact_fom"] == ce.compute_fom(100, 10, 4)
        assert summary["n_unresolved"] == 1
        # Ceiling must reflect the unresolved candidate's bound (6), not
        # the exact candidate's much larger symplectic bound (50).
        assert summary["global_fom_ceiling_raw_symplectic"] == ce.compute_fom(100, 10, 6)

    def test_effective_ceiling_tightened_by_incumbent(self):
        """An unresolved candidate with a MILP incumbent upper bound
        tighter than its raw symplectic bound must use the tighter value
        in the effective ceiling, but the raw ceiling must still reflect
        only the symplectic bound (the two numbers answer different
        questions and must never collapse into one)."""
        incumbent = _cover_record(n=100, k=10, d=8, d_is_exact=False, d_symplectic=20)
        summary = ce._stage2_summarize([incumbent], "test")
        assert summary["global_fom_ceiling_raw_symplectic"] == ce.compute_fom(100, 10, 20)
        assert summary["global_fom_ceiling_effective"] == ce.compute_fom(100, 10, 8)

    def test_empty_subset_gives_zero_ceilings_and_none_best(self):
        summary = ce._stage2_summarize([], "test")
        assert summary["best_exact_fom"] is None
        assert summary["best_upper_bound_fom"] is None
        assert summary["global_fom_ceiling_raw_symplectic"] == 0.0
        assert summary["global_fom_ceiling_effective"] == 0.0

    def test_best_exact_picks_highest_fom_not_highest_d(self):
        low_d_high_k = _cover_record(n=100, k=40, d=4, d_is_exact=True, d_symplectic=4,
                                      canonical_digest="a")
        high_d_low_k = _cover_record(n=100, k=2, d=10, d_is_exact=True, d_symplectic=10,
                                      canonical_digest="b")
        summary = ce._stage2_summarize([low_d_high_k, high_d_low_k], "test")
        # fom(100,40,4)=6.4 vs fom(100,2,10)=2.0 -- the k=40 candidate wins
        assert summary["best_exact_cover"]["canonical_digest"] == "a"


def _css_record(
    *, code_id, canonical_digest, n, k, exact_fom, distance_certainty="exact",
    is_bravyi_rediscovery=False,
):
    return {
        "code_id": code_id, "canonical_digest": canonical_digest,
        "n": n, "k": k, "exact_fom": exact_fom,
        "distance_certainty": distance_certainty,
        "is_bravyi_rediscovery": is_bravyi_rediscovery,
    }


class TestStage3SelectBest:
    def test_connectivity_filter_changes_novel_only_selection(self):
        """Reproduces, on a minimal synthetic fixture, the exact
        structural situation found in the real catalogue: the unfiltered
        novel-only maximum is a disconnected code, while the
        connected-only novel maximum is a different, lower-FOM code."""
        disconnected_novel = _css_record(
            code_id="novel-high", canonical_digest="d1", n=288, k=24, exact_fom=12.0,
        )
        connected_novel = _css_record(
            code_id="novel-connected", canonical_digest="d2", n=288, k=50, exact_fom=11.11,
        )
        rediscovery = _css_record(
            code_id="rediscovery", canonical_digest="d3", n=144, k=12, exact_fom=12.0,
            is_bravyi_rediscovery=True,
        )
        records = [disconnected_novel, connected_novel, rediscovery]
        connectivity = {
            "d1": {"is_connected": False},
            "d2": {"is_connected": True},
            "d3": {"is_connected": True},
        }

        # disconnected_novel and rediscovery tie at fom=12.0 for the
        # unfiltered "all" selection -- which one wins is just list-order
        # tie-breaking (Python max() keeps the first-seen max), not
        # something this test should pin down. Assert only the value.
        best_all = ce._stage3_select_best(records, connectivity, novel_only=False, connected_only=False)
        assert best_all["exact_fom"] == 12.0

        best_novel = ce._stage3_select_best(records, connectivity, novel_only=True, connected_only=False)
        assert best_novel["code_id"] == "novel-high"

        best_novel_connected = ce._stage3_select_best(
            records, connectivity, novel_only=True, connected_only=True
        )
        assert best_novel_connected["code_id"] == "novel-connected"

    def test_excludes_non_exact_classes(self):
        upper_bound_only = _css_record(
            code_id="unresolved", canonical_digest="d1", n=100, k=50, exact_fom=50.0,
            distance_certainty="upper_bound",
        )
        exact = _css_record(code_id="resolved", canonical_digest="d2", n=100, k=10, exact_fom=4.0)
        best = ce._stage3_select_best(
            [upper_bound_only, exact], {}, novel_only=False, connected_only=False
        )
        assert best["code_id"] == "resolved"

    def test_empty_input_returns_none(self):
        assert ce._stage3_select_best([], {}, novel_only=False, connected_only=False) is None


class TestFomRelationNote:
    def test_tie_is_reported_as_tie_not_as_does_not_reach(self):
        """The exact bug the review flagged: a hardcoded "does not reach"
        string is false when the two FOMs tie. The note must describe the
        real relation."""
        note = ce._fom_relation_note(12.0, 12.0, connected=False)
        assert "TIES" in note
        assert "does not reach" not in note

    def test_cover_exceeding_llm_is_reported_as_exceeds(self):
        note = ce._fom_relation_note(12.0, 11.11, connected=True)
        assert "EXCEEDS" in note

    def test_missing_fom_reports_unavailable(self):
        note = ce._fom_relation_note(None, 12.0, connected=False)
        assert "unavailable" in note.lower()


class TestLoadDistanceCache:
    def _write_rows(self, tmp_path, monkeypatch, rows):
        import json
        path = tmp_path / "cache.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        monkeypatch.setattr(ce, "DISTANCE_CACHE_PATH", path)

    def _row(self, digest, **overrides):
        row = {"canonical_digest": digest, "d": 6, "d_is_exact": True,
               **ce._milp_config(2)}
        row.update(overrides)
        return row

    def test_matching_config_is_a_hit(self, tmp_path, monkeypatch):
        self._write_rows(tmp_path, monkeypatch, [self._row("a")])
        cache, n_stale = ce._load_distance_cache(2)
        assert set(cache) == {"a"} and n_stale == 0

    def test_different_milp_settings_are_misses(self, tmp_path, monkeypatch):
        """A row produced under another early-stop or timeout config must
        not satisfy a run with the current settings."""
        self._write_rows(tmp_path, monkeypatch, [
            self._row("ok"),
            self._row("es", milp_early_stop=3),
            self._row("tpl", milp_timeout_per_logical=ce.MILP_TIMEOUT_PER_LOGICAL + 1),
            self._row("tot", milp_total_timeout=ce.MILP_TOTAL_TIMEOUT + 1),
            self._row("ver", cascade_version="old"),
        ])
        cache, n_stale = ce._load_distance_cache(2)
        assert set(cache) == {"ok"}
        assert n_stale == 4

    def test_early_stop_argument_selects_rows(self, tmp_path, monkeypatch):
        self._write_rows(tmp_path, monkeypatch, [self._row("a")])
        cache, n_stale = ce._load_distance_cache(3)
        assert cache == {} and n_stale == 1

    def test_missing_settings_are_misses(self, tmp_path, monkeypatch):
        row = self._row("a")
        del row["milp_total_timeout"]
        self._write_rows(tmp_path, monkeypatch, [row])
        cache, n_stale = ce._load_distance_cache(2)
        assert cache == {} and n_stale == 1

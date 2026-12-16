"""Tests for scripts/generate_cover_seeds.py's screen logic and
evolve/run_evolution.py's --cover-seeds patching, fast and offline (no
MILP/BLISS, no LiteLLM proxy). Modeled on tests/test_cover_enumeration.py's
fixture style."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT))

import generate_cover_seeds as gcs  # noqa: E402
from evolve.run_evolution import (  # noqa: E402
    _patch_file_append,
    _write_cover_seeded_program,
)


def _row(ell, m, a, b, *, d=None, d_is_exact=False, fom_ceiling=10.0,
         connected=True, n=None, k=4, digest="deadbeef"):
    return {
        "ell": ell, "m": m, "A_terms": a, "B_terms": b,
        "n": n if n is not None else 2 * ell * m,
        "k": k, "d": d, "d_is_exact": d_is_exact,
        "fom_ceiling": fom_ceiling, "connected": connected,
        "canonical_digest": digest, "cover_witnesses": [],
    }


class TestScreenLattice:
    def test_certified_rows_ranked_by_fom_descending(self):
        rows = [
            _row(6, 6, [[1, 0]], [[0, 1]], d=4, k=4, n=72),   # fom = 4*16/72 ≈ 0.89
            _row(6, 6, [[2, 0]], [[0, 2]], d=12, k=4, n=72),  # fom = 4*144/72 = 8.0
        ]
        selected = gcs._screen_lattice(rows)
        # Only the second row clears MIN_SEED_FOM=6.0.
        assert [r["canonical_digest"] for r in selected] == [rows[1]["canonical_digest"]]

    def test_exact_preferred_over_upper_bound_at_equal_fom(self):
        exact = _row(6, 6, [[1, 0]], [[0, 1]], d=12, k=4, n=72, d_is_exact=True, digest="exact")
        upper = _row(6, 6, [[2, 0]], [[0, 2]], d=12, k=4, n=72, d_is_exact=False, digest="upper")
        selected = gcs._screen_lattice([upper, exact])
        assert [r["canonical_digest"] for r in selected] == ["exact", "upper"]

    def test_unresolved_rows_fill_remaining_slots_by_ceiling(self):
        certified = _row(6, 6, [[1, 0]], [[0, 1]], d=12, k=4, n=72, d_is_exact=True, digest="c")
        unresolved_lo = _row(6, 6, [[2, 0]], [[0, 2]], d=None, fom_ceiling=5.0, digest="lo")
        unresolved_hi = _row(6, 6, [[3, 0]], [[0, 3]], d=None, fom_ceiling=50.0, digest="hi")
        selected = gcs._screen_lattice([certified, unresolved_lo, unresolved_hi])
        assert [r["canonical_digest"] for r in selected] == ["c", "hi", "lo"]

    def test_caps_at_max_per_lattice(self):
        rows = [
            _row(6, 6, [[i, 0]], [[0, i]], d=12, k=4, n=72, d_is_exact=True, digest=f"d{i}")
            for i in range(1, gcs.MAX_PER_LATTICE + 3)
        ]
        selected = gcs._screen_lattice(rows)
        assert len(selected) == gcs.MAX_PER_LATTICE

    def test_below_threshold_and_no_unresolved_gives_empty(self):
        rows = [_row(6, 6, [[1, 0]], [[0, 1]], d=2, k=1, n=72, d_is_exact=True)]
        assert gcs._screen_lattice(rows) == []

    def test_tied_rows_select_deterministically_regardless_of_input_order(self):
        """Selection at the MAX_PER_LATTICE cap boundary must not depend
        on input row order when rows tie on (fom, d_is_exact) or on
        fom_ceiling -- regression for the gap where ties fell back to
        whatever order results/cover_prellm_baseline.jsonl happened to
        list them in."""
        tied_qualifying = [
            _row(6, 6, [[i, 0]], [[0, i]], d=12, k=4, n=72, d_is_exact=True, digest=f"q{i}")
            for i in range(gcs.MAX_PER_LATTICE + 2)  # all tie at the same fom
        ]
        forward = gcs._screen_lattice(tied_qualifying)
        backward = gcs._screen_lattice(list(reversed(tied_qualifying)))
        assert [r["canonical_digest"] for r in forward] == [r["canonical_digest"] for r in backward]

        tied_unresolved = [
            _row(6, 6, [[i, 0]], [[0, i]], d=None, fom_ceiling=10.0, digest=f"u{i}")
            for i in range(gcs.MAX_PER_LATTICE + 2)  # all tie at the same ceiling
        ]
        forward_u = gcs._screen_lattice(tied_unresolved)
        backward_u = gcs._screen_lattice(list(reversed(tied_unresolved)))
        assert [r["canonical_digest"] for r in forward_u] == [r["canonical_digest"] for r in backward_u]


class TestBuildSeedList:
    def test_full_pipeline_against_real_baseline(self):
        """Smoke test against the actual committed baseline file --
        regresses if the screen's shape changes unexpectedly."""
        seeds = gcs.build_seed_list()
        assert len(seeds) > 0
        lattices = {(s["ell"], s["m"]) for s in seeds}
        from evolve.openevolve_evaluator import STAGE1_LATTICES, STAGE2_LATTICES
        eval_lattices = set(STAGE1_LATTICES) | set(STAGE2_LATTICES)
        assert lattices <= eval_lattices

    def test_excludes_known_codes_duplicates(self):
        from evolve.seed_solution import KNOWN_CODES
        seeds = gcs.build_seed_list()
        known_keys = {
            (c["ell"], c["m"], gcs._term_key(c["A_terms"]), gcs._term_key(c["B_terms"]))
            for c in KNOWN_CODES
        }
        for s in seeds:
            key = (s["ell"], s["m"], gcs._term_key(s["A_terms"]), gcs._term_key(s["B_terms"]))
            assert key not in known_keys

    def test_at_most_max_per_lattice_each(self):
        seeds = gcs.build_seed_list()
        from collections import Counter
        counts = Counter((s["ell"], s["m"]) for s in seeds)
        assert all(c <= gcs.MAX_PER_LATTICE for c in counts.values())

    def test_excludes_known_codes_duplicates_under_different_presentation(self):
        """Dedup against KNOWN_CODES/REFERENCE_CODES is by canonical_digest
        (BLISS class), not literal exponent tuples -- regression for the
        gap where a cover class that is the SAME code as an existing
        known code, just under a different (A,B) presentation, slipped
        through a literal-tuple comparison."""
        from evolve.seed_solution import KNOWN_CODES
        from evaluation.bb_code_general import build_css_general
        from evaluation.tanner_equivalence import canonical_digest

        known_digests = {
            canonical_digest(build_css_general(c["ell"], c["m"], c["A_terms"], c["B_terms"]))
            for c in KNOWN_CODES
        }
        seeds = gcs.build_seed_list()
        for s in seeds:
            seed_digest = canonical_digest(
                build_css_general(s["ell"], s["m"], s["A_terms"], s["B_terms"])
            )
            assert seed_digest == s["canonical_digest"]
            assert seed_digest not in known_digests


class TestCheckMatchesOnDisk:
    def test_check_passes_against_committed_file(self):
        """evolve/cover_seeds.json must already be up to date with the
        baseline on disk -- this is the --check gate's own assertion,
        run here so a stale commit fails the test suite too."""
        assert gcs.run_check() is True

    def test_check_catches_stale_metadata_even_when_seeds_match(self, monkeypatch, tmp_path):
        """run_check must fail if the committed min_seed_fom/max_per_lattice
        metadata disagrees with the live constants, even when the seeds
        array itself still matches -- regression for the gap where only
        the seeds array was diffed."""
        real_seeds = gcs.build_seed_list()
        payload = {
            "min_seed_fom": gcs.MIN_SEED_FOM + 1.0,  # stale on purpose
            "max_per_lattice": gcs.MAX_PER_LATTICE,
            "seeds": real_seeds,
        }
        stale_path = tmp_path / "cover_seeds.json"
        with open(stale_path, "w") as f:
            json.dump(payload, f)
        monkeypatch.setattr(gcs, "OUTPUT_PATH", stale_path)
        assert gcs.run_check() is False


class TestWriteCoverSeededProgram:
    def _patched_module(self, tmp_path, cover_seeds):
        seed_src = (
            "candidates_log = []\n\n"
            "def generate_candidates(ell, m):\n"
            "    candidates_log.append((ell, m))\n"
            "    return [([[1, 0]], [[0, 1]])] if (ell, m) == (6, 6) else []\n"
        )
        seed_path = tmp_path / "seed.py"
        seed_path.write_text(seed_src)
        out_path = tmp_path / "patched.py"
        _write_cover_seeded_program(str(seed_path), cover_seeds, str(out_path))
        spec = importlib.util.spec_from_file_location("patched", str(out_path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_cover_seed_added_on_matching_lattice(self, tmp_path):
        cover_seeds = [{"ell": 6, "m": 6, "A_terms": [[2, 0]], "B_terms": [[0, 2]]}]
        module = self._patched_module(tmp_path, cover_seeds)
        result = module.generate_candidates(6, 6)
        # Cover seeds come FIRST, not last: this is what lets them survive
        # the evaluator's per-lattice candidate cap, which truncates from
        # the end of the list (see _write_cover_seeded_program's docstring).
        assert ([[2, 0]], [[0, 2]]) == tuple(result[0])
        assert len(result) == 2  # cover seed + base candidate

    def test_duplicate_cover_seed_not_double_added(self, tmp_path):
        cover_seeds = [{"ell": 6, "m": 6, "A_terms": [[1, 0]], "B_terms": [[0, 1]]}]
        module = self._patched_module(tmp_path, cover_seeds)
        result = module.generate_candidates(6, 6)
        assert len(result) == 1  # already produced by the base generator

    def test_other_lattice_untouched(self, tmp_path):
        cover_seeds = [{"ell": 6, "m": 6, "A_terms": [[2, 0]], "B_terms": [[0, 2]]}]
        module = self._patched_module(tmp_path, cover_seeds)
        result = module.generate_candidates(12, 12)
        assert result == []

    def test_base_generator_still_called(self, tmp_path):
        """The wrapper must call through to the original strategy, not
        replace it -- cover seeds are additions, not a substitute."""
        cover_seeds = []
        module = self._patched_module(tmp_path, cover_seeds)
        module.generate_candidates(9, 9)
        assert (9, 9) in module.candidates_log

    def test_cover_seeds_survive_downstream_truncation(self, tmp_path):
        """Cover seeds must be placed ahead of the base strategy's own
        candidates so they survive a [:N] truncation applied to the
        combined list (evaluate_batch/evaluate_batch_milp truncate from
        the end at 5000/20000) -- regression for the bug where appending
        them at the end let a large base strategy push them past the cap."""
        seed_src = (
            "def generate_candidates(ell, m):\n"
            "    return [([[i, 0]], [[0, i]]) for i in range(1, 50)]\n"
        )
        seed_path = tmp_path / "seed.py"
        seed_path.write_text(seed_src)
        out_path = tmp_path / "patched.py"
        cover_seeds = [{"ell": 6, "m": 6, "A_terms": [[99, 0]], "B_terms": [[0, 99]]}]
        _write_cover_seeded_program(str(seed_path), cover_seeds, str(out_path))
        spec = importlib.util.spec_from_file_location("patched", str(out_path))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result = module.generate_candidates(6, 6)
        truncated = result[:3]  # simulate a tight downstream cap
        assert ([[99, 0]], [[0, 99]]) in [tuple(c) for c in truncated]

    def test_double_patching_is_rejected(self, tmp_path):
        """Patching an already-cover-seeded file must fail loudly rather
        than produce a wrapper that calls itself recursively."""
        seed_src = "def generate_candidates(ell, m):\n    return []\n"
        seed_path = tmp_path / "seed.py"
        seed_path.write_text(seed_src)
        once_path = tmp_path / "once.py"
        cover_seeds = [{"ell": 6, "m": 6, "A_terms": [[1, 0]], "B_terms": [[0, 1]]}]
        _write_cover_seeded_program(str(seed_path), cover_seeds, str(once_path))
        twice_path = tmp_path / "twice.py"
        with pytest.raises(ValueError, match="already cover-seeded"):
            _write_cover_seeded_program(str(once_path), cover_seeds, str(twice_path))

    def test_noncss_seed_shape_is_rejected(self, tmp_path):
        """--cover-seeds assumes CSS (A_terms, B_terms) 2-tuples; a
        non-CSS seed returning 4-tuples must fail fast with a clear
        message, not a late unpack error deep in the wrapper."""
        seed_src = (
            "def generate_candidates(ell, m):\n"
            "    return [([[1, 0]], [[0, 1]], [[2, 0]], [[0, 2]])]\n"
        )
        seed_path = tmp_path / "noncss_seed.py"
        seed_path.write_text(seed_src)
        out_path = tmp_path / "patched.py"
        with pytest.raises(ValueError, match="4-tuples"):
            _write_cover_seeded_program(str(seed_path), [], str(out_path))

    def test_degrades_gracefully_if_base_rebinding_removed(self, tmp_path):
        """Simulates an LLM diff deleting the one rebinding line outside
        the cover-seed literal: the wrapper must fall back to
        cover-seeds-only output for that lattice, not crash with
        NameError, since OpenEvolve's diff-mutation pipeline is not
        actually restricted to the EVOLVE-BLOCK region."""
        cover_seeds = [{"ell": 6, "m": 6, "A_terms": [[1, 0]], "B_terms": [[0, 1]]}]
        module = self._patched_module(tmp_path, cover_seeds)
        # _patched_module already exec'd the real patched file; now
        # strip the rebinding line from its source and re-exec to
        # simulate the mutation.
        import evolve.run_evolution as re_mod
        patched_path = tmp_path / "patched.py"
        source = patched_path.read_text()
        marker = "_generate_candidates_base_for_cover_seeds = generate_candidates\n"
        assert marker in source
        mutated_path = tmp_path / "mutated.py"
        mutated_path.write_text(source.replace(marker, ""))
        spec = importlib.util.spec_from_file_location("mutated", str(mutated_path))
        mutated = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mutated)  # must not raise
        result = mutated.generate_candidates(6, 6)
        assert result == [([[1, 0]], [[0, 1]])]  # cover seed only, no crash


class TestPatchFileAppend:
    def test_appends_trailer_to_copy_leaving_source_untouched(self, tmp_path):
        source_path = tmp_path / "source.py"
        source_path.write_text("x = 1\n")
        out_path = tmp_path / "out.py"
        _patch_file_append(str(source_path), "y = 2\n", str(out_path))
        assert source_path.read_text() == "x = 1\n"
        assert out_path.read_text() == "x = 1\ny = 2\n"

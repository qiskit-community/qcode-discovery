"""h-cover enumeration ablation (Symons/Rajput/Browne, arXiv:2511.13560).

A reviewer of paper 2606.02418 v1 noted that our best code [[288,16,12]] is a
2-cover of the gross code [[144,12,12]], itself a 2-cover of [[72,12,6]], and
asked whether exhausting the small h-cover search space over known small
base codes should be a cheap first step before using LLMs for code
discovery. This script answers that with real data, in three stages:

  Stage 1 (calibration, GATE) -- reproduce the paper's own exact counts of
      unique h-cover presentations (and k-splits) for the three base codes
      it tabulates ([[72,12,6]], [[18,8,2]], [[14,6,2]]), at the paper's own
      fixed (u,t) factorization per row. Pure combinatorics for the counts;
      construction only for the k-split / identity / sequence checks. This
      is a hard gate: a mismatch means the enumerator does not match the
      paper's construction and nothing downstream can be trusted.

  Stage 2 (pre-LLM baseline) -- fully exhaust the h-cover space (every
      factorization of h, every per-monomial offset) of the 9 bases that
      were externally known *before* this project's evolutionary search
      (arXiv:2308.07915), up to n <= 360. This measures what pure
      cover-exhaustion of pre-LLM bases would have found, without needing
      an LLM at all.

  Stage 3 (ancestry audit) -- for every CSS class in the project's own
      discovered catalogue (results/catalogue_manifest.json), check by
      reverse projection whether it is itself an h-cover of some smaller
      code (in the catalogue, or externally known, or novel-and-smaller).
      This is a complete audit, not a forward search from a fixed base
      list, so it also catches covers of bases outside Stage 2's registry.

Two distinct equivalence relations are used throughout and must never be
conflated (see module docstring sections below):

  * cover_presentation_key -- canonicalizes A and B *independently* under
    translation (cyclic shift), reproducing the paper's own "check
    polynomials related by monomial multiplication are equivalent" counting
    rule. Pure exponent combinatorics, no code construction.
  * canonical_digest (evaluation.tanner_equivalence) -- the BLISS Tanner-
    graph permutation-equivalence class. Much coarser: [[72,12,6]] h=2 has
    16 Symons presentations but only 3 BLISS classes.

Scope: CSS BB only. The h-cover construction (Theorem 3.1 of the paper) is
defined for CSS trinomial/mixed-monomial BB codes; the project's 1049 PBB
(non-CSS) classes are structurally outside it and are not touched here.

Distance/FOM terminology (see evaluation/evaluator.py, evaluation/
distance_milp.py):
  * symplectic_weight_bound(code) -> a rigorous *upper bound* on d from
    Gaussian elimination, instant, no solver. compute_fom(n, k, d_symp) is
    therefore a rigorous FOM *ceiling*, never an "achieved" FOM.
  * A FOM is only "exact"/certified when d_is_exact is True: either
    d_symp <= 2 (provably exact for a BB code with k>0) or MILP's own
    details["exact"] is True. "milp_incumbent" and "symplectic_low_d" (for
    d > 2) are valid upper bounds only, not certified values.
  * The h-cover distance bound d_h <= h*d_base is PROVEN only for odd h and
    CONJECTURED in general (Symons et al.) -- never used here to prune or
    filter even-h covers, only reported as an annotation.

Why evaluate_candidate_milp() (evaluation/evaluator.py) is NOT called
directly: it internally calls build_bb_code via _validate_and_build, which
raises/rejects on the symbol-degenerate lattices this script routinely
produces (literal m=1 or l=1 bases such as [[14,6,2]], and "offset-induced"
degeneracy where every lifted exponent along one axis happens to coincide).
Stage 2 instead builds codes via evaluation.bb_code_general.build_css_general
(backed by qldpc.codes.QCCode, a verified strict superset of BBCode) and
replicates evaluate_candidate_milp's symplectic-prefilter-then-MILP cascade
locally against the already-built code object.

Usage:
    uv run python scripts/cover_enumeration.py --stage all --max-h 5 -v
    uv run python scripts/cover_enumeration.py --stage 1 -v
    uv run python scripts/cover_enumeration.py --stage all --check
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.bb_code import get_code_params_fast  # noqa: E402
from evaluation.bb_code_general import build_css_general  # noqa: E402
from evaluation.connectivity import (  # noqa: E402
    bicycle_translation_is_connected,
    decompose,
)
from evaluation.distance_milp import compute_distance_milp, symplectic_weight_bound  # noqa: E402
from evaluation.evaluator import compute_fom  # noqa: E402
from evaluation.tanner_equivalence import canonical_digest  # noqa: E402
from evolve.seed_solution import KNOWN_CODES  # noqa: E402

logger = logging.getLogger("cover_enumeration")

RESULTS_DIR = Path(PROJECT_ROOT) / "results"
CALIBRATION_PATH = RESULTS_DIR / "cover_calibration.jsonl"
PRELLM_BASELINE_PATH = RESULTS_DIR / "cover_prellm_baseline.jsonl"
PRELLM_SUMMARY_PATH = RESULTS_DIR / "cover_prellm_summary.json"
DISTANCE_CACHE_PATH = RESULTS_DIR / "cover_distance_cache.jsonl"
ANCESTRY_AUDIT_PATH = RESULTS_DIR / "cover_ancestry_audit.jsonl"
SUMMARY_PATH = RESULTS_DIR / "cover_summary.json"

MANIFEST_PATH = RESULTS_DIR / "catalogue_manifest.json"
CONNECTIVITY_AUDIT_PATH = RESULTS_DIR / "catalogue_connectivity_audit.jsonl"

MAX_N_STAGE2 = 360  # n = 2*ell_tilde*m_tilde cutoff for the pre-LLM baseline

# Bumped whenever the Stage 2 evidence-gathering logic changes in a way that
# invalidates previously-cached cover_distance_cache.jsonl rows (e.g. the
# manifest-join fix below). Stored on every cache row so a stale row from an
# older cascade can be told apart from a fresh one instead of being silently
# reused.
CASCADE_VERSION = "stage2-v2-manifest-join"
MILP_TIMEOUT_PER_LOGICAL = 30
MILP_TOTAL_TIMEOUT = 120


# ---------------------------------------------------------------------------
# Base code registry
# ---------------------------------------------------------------------------

# The three base codes the paper itself tabulates h-covers for
# (tab:k-12-codes, tab:k-8-codes, tab:k-6-codes; tab:numbers-of-covers),
# transcribed directly from /tmp/arxiv_2511_13560/main.tex.
PAPER_BASES = {
    "[[72,12,6]]": {"ell": 6, "m": 6,
                    "A": [(3, 0), (0, 1), (0, 2)],
                    "B": [(0, 3), (1, 0), (2, 0)]},
    "[[18,8,2]]": {"ell": 3, "m": 3,
                   "A": [(0, 0), (0, 1), (0, 2)],
                   "B": [(0, 0), (1, 0), (2, 0)]},
    "[[14,6,2]]": {"ell": 7, "m": 1,
                   "A": [(0, 0), (2, 0), (3, 0)],
                   "B": [(0, 0), (2, 0), (3, 0)]},
}

# Stage 1 calibration fixtures: (base_label, h, u, t, expected_total,
# expected_k_split or None). One fixed factorization per row, exactly as
# the paper's tab:numbers-of-covers table lists it (NOT every factorization
# of h -- e.g. [[72,12,6]] h=4 uses (u,t)=(2,2), but [[18,8,2]] and
# [[14,6,2]] use (4,1) and (1,4) respectively at h=4).
CALIBRATION_FIXTURES = [
    ("[[72,12,6]]", 2, 2, 1, 16, {12: 16}),
    ("[[72,12,6]]", 3, 3, 1, 81, {12: 81}),
    ("[[72,12,6]]", 4, 2, 2, 256, {12: 192, 16: 48, 20: 16}),
    ("[[72,12,6]]", 5, 5, 1, 625, {12: 624, 60: 1}),
    ("[[18,8,2]]", 2, 2, 1, 4, {8: 3, 16: 1}),
    ("[[18,8,2]]", 3, 3, 1, 15, {8: 15}),
    ("[[18,8,2]]", 4, 4, 1, 36, {8: 32, 16: 3, 32: 1}),
    ("[[18,8,2]]", 5, 5, 1, 81, {8: 80, 40: 1}),
    ("[[14,6,2]]", 2, 1, 2, 16, {6: 15, 12: 1}),
    ("[[14,6,2]]", 3, 1, 3, 81, {6: 76, 10: 4, 18: 1}),
    ("[[14,6,2]]", 4, 1, 4, 256, {6: 240, 12: 15, 24: 1}),
    ("[[14,6,2]]", 5, 1, 5, 625, {6: 624, 30: 1}),
]

# Sequence checks (tab:k-12-codes / tab:k-8-codes / tab:k-6-codes): exact
# (ell, m, A, B, n, k, d) at each h for the fixed-k sequences the paper
# reports, used as an additional cross-check beyond the raw counts.
SEQUENCE_K12_72 = [
    # (h, ell, m, A, B, n, k, d)
    (1, 6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], 72, 12, 6),
    (2, 12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], 144, 12, 12),
    (3, 18, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], 216, 12, 12),
    (4, 12, 12, [(3, 0), (0, 2), (0, 7)], [(0, 3), (1, 0), (2, 0)], 288, 12, 18),
    (5, 30, 6, [(9, 0), (0, 1), (0, 2)], [(0, 3), (25, 0), (26, 0)], 360, 12, 24),
]


def cover_presentation_key(
    terms: list[tuple[int, int]], ell_tilde: int, m_tilde: int
) -> tuple:
    """Canonicalize a single polynomial's exponents under cyclic translation.

    Brute-force over all (ell_tilde * m_tilde) shifts; returns the
    lexicographically-minimal sorted exponent tuple. This is pure exponent
    combinatorics over a single polynomial -- no code is constructed. It
    reproduces the paper's own counting rule ("check polynomials related
    by monomial multiplication are equivalent", main.tex line ~1366):
    multiplying a polynomial by any monomial x^i y^j is exactly a cyclic
    shift of its exponent set by (i, j) mod (ell_tilde, m_tilde).

    A and B are canonicalized *independently* -- this is coarser-grained
    counting than canonical_digest (the BLISS Tanner-graph class), which
    additionally quotients by joint qubit permutations. See module
    docstring: [[72,12,6]] h=2 has 16 presentation keys but only 3 BLISS
    classes.
    """
    best = None
    for dx in range(ell_tilde):
        for dy in range(m_tilde):
            shifted = tuple(
                sorted(((ax + dx) % ell_tilde, (ay + dy) % m_tilde) for ax, ay in terms)
            )
            if best is None or shifted < best:
                best = shifted
    return best


def enumerate_term_lifts(
    ell: int, m: int, terms: list[tuple[int, int]], u: int, t: int
):
    """Yield every h=u*t lift of one polynomial (Thm 3.1 / eq. cover-poly-explicit).

    Each monomial (ax, ay) lifts to (ax + ell*p1, ay + m*p2) for p1 in
    {0..u-1}, p2 in {0..t-1} -- h = u*t choices per monomial, independent
    across the polynomial's terms (itertools.product).
    """
    options_per_term = [
        [(ax + ell * p1, ay + m * p2) for p1 in range(u) for p2 in range(t)]
        for ax, ay in terms
    ]
    for combo in itertools.product(*options_per_term):
        yield list(combo)


def unique_presentation_lifts(
    ell: int, m: int, terms: list[tuple[int, int]], u: int, t: int
) -> list[list[tuple[int, int]]]:
    """Deduplicate enumerate_term_lifts by cover_presentation_key.

    Returns one representative lift per distinct presentation key -- the
    "unique instances" the paper counts in tab:numbers-of-covers.
    """
    ell_tilde, m_tilde = u * ell, t * m
    reps: dict[tuple, list[tuple[int, int]]] = {}
    for lift in enumerate_term_lifts(ell, m, terms, u, t):
        key = cover_presentation_key(lift, ell_tilde, m_tilde)
        reps.setdefault(key, lift)
    return list(reps.values())


def enumerate_unique_cover_presentations(
    ell: int, m: int, A_terms: list[tuple[int, int]], B_terms: list[tuple[int, int]],
    u: int, t: int,
):
    """Yield ((key_a, key_b), A_lift, B_lift) for every unique h=u*t cover presentation.

    A and B are deduplicated independently by cover_presentation_key, then
    the Cartesian product is taken -- matching the paper's own counting
    (each distinct A times each distinct B is a distinct "unique instance").
    """
    ell_tilde, m_tilde = u * ell, t * m
    a_lifts = unique_presentation_lifts(ell, m, A_terms, u, t)
    b_lifts = unique_presentation_lifts(ell, m, B_terms, u, t)
    for a_lift in a_lifts:
        key_a = cover_presentation_key(a_lift, ell_tilde, m_tilde)
        for b_lift in b_lifts:
            key_b = cover_presentation_key(b_lift, ell_tilde, m_tilde)
            yield (key_a, key_b), a_lift, b_lift


def divisor_pairs(h: int) -> list[tuple[int, int]]:
    """All (u, t) with u*t == h, u,t >= 1."""
    return [(u, h // u) for u in range(1, h + 1) if h % u == 0]


# ---------------------------------------------------------------------------
# Local MILP cascade (replicates evaluate_candidate_milp's logic directly
# against a pre-built code object, since that function cannot be called on
# symbol-degenerate candidates -- see module docstring).
# ---------------------------------------------------------------------------

def local_distance_cascade(
    code, n: int, k: int, *, milp_early_stop: int = 2,
    milp_timeout_per_logical: int = MILP_TIMEOUT_PER_LOGICAL,
    milp_total_timeout: int = MILP_TOTAL_TIMEOUT,
) -> dict:
    """Symplectic-prefilter-then-MILP cascade, mirroring evaluate_candidate_milp.

    Returns a dict with: d, d_is_exact, d_symplectic, fom (ceiling if not
    exact), stage, milp_details (None if MILP was skipped).
    """
    d_symp, _, _ = symplectic_weight_bound(code)
    out = {"d_symplectic": d_symp, "milp_details": None}

    if d_symp <= milp_early_stop:
        out["d"] = d_symp
        out["d_is_exact"] = d_symp <= 2
        out["fom"] = compute_fom(n, k, d_symp)
        out["stage"] = "symplectic_low_d"
        return out

    d, details = compute_distance_milp(
        code,
        timeout_per_logical=milp_timeout_per_logical,
        total_timeout=milp_total_timeout,
        early_stop=milp_early_stop,
    )
    out["milp_details"] = details

    if details.get("all_timeout"):
        out["d"] = None
        out["d_is_exact"] = False
        out["fom"] = None
        out["stage"] = "milp_promising_timeout"
        return out

    out["d"] = d
    out["d_is_exact"] = details["exact"]
    out["fom"] = compute_fom(n, k, d)
    if d <= milp_early_stop:
        out["stage"] = "milp_low_d"
    elif details["exact"]:
        out["stage"] = "milp_exact"
    else:
        out["stage"] = "milp_incumbent"
    return out


def _stage2_milp_worker(args: tuple) -> dict:
    """Worker for parallel fresh-MILP resolution in run_stage2.

    Args is a plain tuple of primitives (digest, ell, m, A_terms, B_terms,
    n, k, milp_early_stop) -- not a qldpc code object, matching the
    ProcessPoolExecutor pattern in evaluation/evaluator.py's _milp_worker
    (code objects are not reliably picklable/efficient to ship across a
    process boundary; rebuilding from primitives in the worker is cheap).
    Returns a plain dict (no qldpc objects) suitable for both the cache
    row and merging back into the cover record.
    """
    digest, ell, m, A_terms, B_terms, n, k, milp_early_stop = args
    code = build_css_general(ell, m, A_terms, B_terms)
    cascade = local_distance_cascade(code, n, k, milp_early_stop=milp_early_stop)
    return {
        "canonical_digest": digest,
        "d": cascade["d"],
        "d_is_exact": cascade["d_is_exact"],
        "milp_stage": cascade["stage"],
        "d_symplectic": cascade["d_symplectic"],
        "milp_details": cascade["milp_details"],
    }


# ---------------------------------------------------------------------------
# Stage 1 -- Symons calibration (GATE)
# ---------------------------------------------------------------------------

def _stage1_compute(verbose: bool) -> tuple[bool, list[dict]]:
    """Pure computation half of Stage 1 -- no file I/O.

    Separated from ``run_stage1`` so ``--check`` can recompute and diff
    against the on-disk calibration file without overwriting it (a
    recompute-and-compare check must never mutate the artifact it is
    validating).
    """
    all_ok = True
    records = []

    for base_label, h, u, t, expected_total, expected_k_split in CALIBRATION_FIXTURES:
        base = PAPER_BASES[base_label]
        ell, m = base["ell"], base["m"]
        A_terms, B_terms = base["A"], base["B"]
        ell_tilde, m_tilde = u * ell, t * m

        presentations = list(
            enumerate_unique_cover_presentations(ell, m, A_terms, B_terms, u, t)
        )
        actual_total = len(presentations)
        matches_count = actual_total == expected_total

        k_split: Counter = Counter()
        bliss_digests: set[str] = set()
        for _, a_lift, b_lift in presentations:
            code = build_css_general(ell_tilde, m_tilde, a_lift, b_lift)
            _, k = get_code_params_fast(code)
            k_split[k] += 1
            bliss_digests.add(canonical_digest(code))

        matches_ksplit = dict(k_split) == expected_k_split
        if not matches_count or not matches_ksplit:
            all_ok = False
            logger.error(
                "MISMATCH %s h=%d (u=%d,t=%d): count=%d expected=%d; "
                "k_split=%s expected=%s",
                base_label, h, u, t, actual_total, expected_total,
                dict(k_split), expected_k_split,
            )
        elif verbose:
            logger.info(
                "%s h=%d (u=%d,t=%d): presentations=%d (matches paper), "
                "k_split=%s, bliss_classes=%d",
                base_label, h, u, t, actual_total, dict(k_split), len(bliss_digests),
            )

        records.append({
            "base": base_label, "h": h, "u": u, "t": t,
            "presentation_count": actual_total,
            "expected_presentation_count": expected_total,
            "k_split": dict(k_split),
            "expected_k_split": expected_k_split,
            "bliss_class_count": len(bliss_digests),
            "matches_paper": matches_count and matches_ksplit,
        })

    # Identity check: zero-offset (u,t)=(2,2) 4-cover of [[72,12,6]] must
    # equal the catalogue's [[288,16,12]] record (css-a8d294ccb52c).
    base = PAPER_BASES["[[72,12,6]]"]
    zero_offset_code = build_css_general(12, 12, base["A"], base["B"])
    n, k = get_code_params_fast(zero_offset_code)
    identity_digest = canonical_digest(zero_offset_code)
    expected_identity_digest = (
        "a8d294ccb52cce6ba62dce30bd84630e3c662e16897d5a5eecc4a05377d07007"
    )
    identity_ok = (n, k) == (288, 16) and identity_digest == expected_identity_digest
    if not identity_ok:
        all_ok = False
        logger.error(
            "Identity check FAILED: (n,k)=(%d,%d) digest=%s expected digest=%s",
            n, k, identity_digest, expected_identity_digest,
        )
    elif verbose:
        logger.info(
            "Identity check OK: zero-offset (2,2) 4-cover of [[72,12,6]] "
            "== catalogue [[288,16,12]] (digest %s)", identity_digest[:16],
        )

    # m=1 construction test: build_css_general(7,1,...) -> [[14,6,2]].
    base14 = PAPER_BASES["[[14,6,2]]"]
    code14 = build_css_general(7, 1, base14["A"], base14["B"])
    n14, k14 = get_code_params_fast(code14)
    cascade14 = local_distance_cascade(code14, n14, k14)
    m1_ok = (n14, k14, cascade14["d"]) == (14, 6, 2)
    if not m1_ok:
        all_ok = False
        logger.error(
            "m=1 construction test FAILED: got (n,k,d)=(%d,%d,%s), expected (14,6,2)",
            n14, k14, cascade14["d"],
        )
    elif verbose:
        logger.info("m=1 construction test OK: [[14,6,2]] via build_css_general(7,1,...)")

    # Sequence check: k=12 sequence 72 -> 144 -> 216 -> 288 -> 360.
    for h, ell, m, A, B, n_exp, k_exp, d_exp in SEQUENCE_K12_72:
        code = build_css_general(ell, m, A, B)
        n, k = get_code_params_fast(code)
        seq_ok = (n, k) == (n_exp, k_exp)
        if not seq_ok:
            all_ok = False
            logger.error(
                "Sequence check FAILED at h=%d: got (n,k)=(%d,%d), expected (%d,%d)",
                h, n, k, n_exp, k_exp,
            )
        elif verbose:
            logger.info(
                "Sequence check OK at h=%d: [[%d,%d,%s]] (n,k) matches paper",
                h, n, k, d_exp,
            )

    return all_ok, records


def run_stage1(verbose: bool) -> bool:
    """Reproduce the paper's exact presentation counts and k-splits, and
    persist the calibration records.

    Hard gate: returns False (and the caller must exit nonzero) on any
    count mismatch. Also reports BLISS canonical_digest class counts
    alongside the presentation counts, to document the (much coarser)
    relation gap discussed in the module docstring.
    """
    logger.info("=== Stage 1: Symons calibration (GATE) ===")
    all_ok, records = _stage1_compute(verbose)

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(CALIBRATION_PATH, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    logger.info("Wrote %s", CALIBRATION_PATH)

    if all_ok:
        logger.info("Stage 1 GATE: PASSED")
    else:
        logger.error("Stage 1 GATE: FAILED")
    return all_ok


# ---------------------------------------------------------------------------
# Stage 2 -- Pre-LLM exhaustive baseline
# ---------------------------------------------------------------------------

def external_bases() -> list[dict]:
    """The 9 arXiv:2308.07915 entries in KNOWN_CODES -- externally known
    *before* this project's evolutionary search. Excludes all 5 "this work"
    entries (those are themselves LLM discoveries)."""
    return [c for c in KNOWN_CODES if c["source"] == "arXiv:2308.07915"]


def _stage2_enumerate_covers(bases: list[dict], max_h: int) -> dict[str, dict]:
    """Pure enumeration half of Stage 2 -- no distance evidence, no
    connectivity, no file I/O.

    Dedups by canonical_digest (a cover class can arise from multiple
    (base, u, t, offset) choices) into records carrying a cover_witnesses
    list keyed by the structural relation (base, h, u, t). Separated from
    ``run_stage2`` so ``--check`` can recompute the exact same digest/
    witness set and diff it against the on-disk baseline without touching
    distance evidence (expensive) or the file itself.
    """
    covers: dict[str, dict] = {}
    for base in bases:
        ell, m = base["ell"], base["m"]
        A_terms, B_terms = base["A_terms"], base["B_terms"]
        for h in range(2, max_h + 1):
            for u, t in divisor_pairs(h):
                ell_tilde, m_tilde = u * ell, t * m
                n = 2 * ell_tilde * m_tilde
                if n > MAX_N_STAGE2:
                    continue
                for _, a_lift, b_lift in enumerate_unique_cover_presentations(
                    ell, m, A_terms, B_terms, u, t
                ):
                    code = build_css_general(ell_tilde, m_tilde, a_lift, b_lift)
                    n_actual, k = get_code_params_fast(code)
                    digest = canonical_digest(code)
                    # Dedup key is the structural relation (base, h, u, t) --
                    # NOT the individual presentation. Many presentations
                    # (distinct A/B lifts) collapse to the same cover class
                    # AND the same relation; only the first witness per
                    # relation is kept, with a presentation_count so the
                    # collapsed multiplicity is still visible.
                    rel_key = (base["name"], h, u, t)
                    if digest in covers:
                        rec = covers[digest]
                        if rel_key not in rec["_witness_keys"]:
                            rec["_witness_keys"].add(rel_key)
                            rec["cover_witnesses"].append({
                                "base_label": base["name"], "h": h, "u": u, "t": t,
                                "presentation_count": 1,
                                "example_A_terms": a_lift, "example_B_terms": b_lift,
                            })
                        else:
                            for w in rec["cover_witnesses"]:
                                if (w["base_label"], w["h"], w["u"], w["t"]) == rel_key:
                                    w["presentation_count"] += 1
                                    break
                        continue
                    d_symp, _, _ = symplectic_weight_bound(code)
                    translation_connected = bicycle_translation_is_connected(
                        ell_tilde, m_tilde, a_lift, b_lift
                    )
                    covers[digest] = {
                        "canonical_digest": digest,
                        "n": n_actual,
                        "k": k,
                        "ell": ell_tilde,
                        "m": m_tilde,
                        "A_terms": a_lift,
                        "B_terms": b_lift,
                        "_witness_keys": {rel_key},
                        "cover_witnesses": [{
                            "base_label": base["name"], "h": h, "u": u, "t": t,
                            "presentation_count": 1,
                            "example_A_terms": a_lift, "example_B_terms": b_lift,
                        }],
                        "fom_ceiling": compute_fom(n_actual, k, d_symp),
                        "d_symplectic": d_symp,
                        "translation_connected": translation_connected,
                        "connected": None,  # filled in below (expensive)
                        "d": None,
                        "d_is_exact": False,
                        "milp_stage": None,
                    }
    for rec in covers.values():
        del rec["_witness_keys"]
    logger.info("Enumerated %d unique covers (by canonical_digest)", len(covers))
    return covers


def _load_manifest_evidence() -> dict[str, dict]:
    """canonical_digest -> {d, d_is_exact, code_id} for every CSS catalogue-
    manifest record carrying a distance value.

    A cover enumerated in Stage 2 can itself already be a catalogued
    project code (e.g. the Gross code [[144,12,12]], or [[288,16,12]])
    whose distance was already certified by the project's own (often much
    more thorough) MILP audit. Using that evidence directly -- instead of
    re-deriving it from scratch with this script's cheap 120s-budget local
    cascade -- is strictly better (never worse) and is required for the
    Stage 2 headline to be correct: without this join, already-exact
    catalogue codes were being re-measured locally and landing as mere
    "milp_incumbent" rows. Shared by ``run_stage2`` and ``run_check`` so
    the join logic cannot drift between the two.
    """
    manifest_evidence: dict[str, dict] = {}
    if MANIFEST_PATH.exists():
        with open(MANIFEST_PATH) as f:
            manifest = json.load(f)
        for r in manifest["records"]:
            if r["family"] != "css" or r.get("distance_value") is None:
                continue
            manifest_evidence[r["canonical_digest"]] = {
                "d": r["distance_value"],
                "d_is_exact": r["distance_certainty"] == "exact",
                "code_id": r["code_id"],
            }
        logger.info(
            "Loaded %d CSS catalogue-manifest evidence rows for join", len(manifest_evidence)
        )
    else:
        logger.warning("No catalogue manifest at %s -- join skipped", MANIFEST_PATH)
    return manifest_evidence


def _milp_config(milp_early_stop: int) -> dict:
    """The MILP settings a cache row must match to count as a hit."""
    return {
        "cascade_version": CASCADE_VERSION,
        "milp_early_stop": milp_early_stop,
        "milp_timeout_per_logical": MILP_TIMEOUT_PER_LOGICAL,
        "milp_total_timeout": MILP_TOTAL_TIMEOUT,
    }


def _load_distance_cache(milp_early_stop: int) -> tuple[dict[str, dict], int]:
    """canonical_digest -> cached distance-cascade row, plus a count of
    stale-version rows that were ignored (treated as cache misses).

    Rows carry a cascade_version so a change to the local MILP cascade's
    timeout/early-stop config cannot be silently satisfied by a stale
    cached result. A version mismatch -- including a row with no version
    at all, which includes every row from before cascade_version existed
    -- is a hard cache MISS, not a compatibility-tagged hit: there is no
    way to confirm an unversioned row used this run's MILP timeout/
    early-stop constants, so Stage 2 cannot cite it as evidence (a prior
    "legacy-compat" exception that accepted unversioned rows made 139/164
    Stage 2 baseline rows, including 8 claimed-exact results, rest on
    unverifiable provenance -- removed). The same rule applies to the
    stored early-stop/timeout settings: a row produced under a different
    ``--milp-early-stop`` or timeout config is a miss, so a rerun with
    other settings cannot silently reuse it. Shared by ``run_stage2`` and
    ``run_check``.
    """
    expected = _milp_config(milp_early_stop)
    cache: dict[str, dict] = {}
    n_stale_rows = 0
    if DISTANCE_CACHE_PATH.exists():
        with open(DISTANCE_CACHE_PATH) as f:
            for line in f:
                rec = json.loads(line)
                if any(rec.get(key) != val for key, val in expected.items()):
                    n_stale_rows += 1
                    continue
                cache[rec["canonical_digest"]] = rec
        logger.info(
            "Loaded %d cached distance results (%d stale-version/config rows "
            "ignored as cache misses)",
            len(cache), n_stale_rows,
        )
    return cache, n_stale_rows


def _stage2_best(records, key_fn, predicate):
    candidates = [r for r in records if predicate(r)]
    if not candidates:
        return None
    return max(candidates, key=key_fn)


def _stage2_summarize(subset: list[dict], label: str) -> dict:
    """Aggregate a subset of Stage 2 cover records into the headline
    summary block (best exact/upper-bound FOM, unresolved-only ceilings).

    Shared by ``run_stage2`` (fresh evidence) and ``run_check`` (replaying
    purely from the on-disk baseline rows), so the aggregation logic
    cannot drift between a live run and a --check faithfulness diff.
    """
    best_exact = _stage2_best(
        subset, lambda r: compute_fom(r["n"], r["k"], r["d"]) if r["d"] else -1,
        lambda r: r["d_is_exact"] and r["d"],
    )
    best_upper = _stage2_best(
        subset, lambda r: compute_fom(r["n"], r["k"], r["d"]) if r["d"] else -1,
        lambda r: r["d"] is not None,
    )
    # The remaining-uncertainty ceiling must be computed only over
    # candidates that are NOT already exact -- an exact candidate
    # contributes zero remaining uncertainty, so including its (often much
    # larger) raw symplectic bound in the max would inflate the reported
    # ceiling with stale slack on an already-solved candidate. Two
    # variants are reported: the raw ceiling (symplectic bound alone, what
    # cover-exhaustion guarantees with no MILP at all) and the effective
    # ceiling (tightened by any MILP incumbent found), since the two
    # answer different questions and collapsing them into one number was
    # itself part of the original bug.
    unresolved = [r for r in subset if not (r["d_is_exact"] and r["d"])]
    global_ceiling_raw_fom = max(
        (compute_fom(r["n"], r["k"], r["d_symplectic"]) for r in unresolved), default=0.0
    )

    def _effective_d(r):
        if r["d"] is not None:
            return min(r["d_symplectic"], r["d"])
        return r["d_symplectic"]

    global_ceiling_effective_fom = max(
        (compute_fom(r["n"], r["k"], _effective_d(r)) for r in unresolved), default=0.0
    )
    return {
        "label": label,
        "n_covers": len(subset),
        "n_unresolved": len(unresolved),
        "best_exact_fom": (
            compute_fom(best_exact["n"], best_exact["k"], best_exact["d"])
            if best_exact else None
        ),
        "best_exact_cover": (
            {"n": best_exact["n"], "k": best_exact["k"], "d": best_exact["d"],
             "canonical_digest": best_exact["canonical_digest"],
             "evidence_source": best_exact.get("evidence_source")}
            if best_exact else None
        ),
        "best_upper_bound_fom": (
            compute_fom(best_upper["n"], best_upper["k"], best_upper["d"])
            if best_upper else None
        ),
        "global_fom_ceiling_raw_symplectic": global_ceiling_raw_fom,
        "global_fom_ceiling_effective": global_ceiling_effective_fom,
    }


def run_stage2(
    verbose: bool, max_h: int, milp_early_stop: int, *, max_workers: int | None = None,
) -> dict:
    """Exhaustively cover the 9 external bases up to n <= MAX_N_STAGE2.

    Dedups by canonical_digest (a cover class can arise from multiple
    (base, u, t, offset) choices) into records carrying a cover_witnesses
    list. Scores by rigorous FOM ceiling (symplectic bound), then runs the
    MILP cascade in descending-ceiling order with a resumable per-digest
    cache, stopping once the best certified FOM dominates every remaining
    ceiling (branch-and-bound).
    """
    import os
    from concurrent.futures import ProcessPoolExecutor

    logger.info("=== Stage 2: pre-LLM exhaustive baseline ===")
    bases = external_bases()
    logger.info("Using %d external (arXiv:2308.07915) bases", len(bases))

    covers = _stage2_enumerate_covers(bases, max_h)
    manifest_evidence = _load_manifest_evidence()
    cache, _n_stale_rows = _load_distance_cache(milp_early_stop)

    # --- Connectivity (definitive decompose().is_connected) ---
    for digest, rec in covers.items():
        code = build_css_general(rec["ell"], rec["m"], rec["A_terms"], rec["B_terms"])
        rec["connected"] = decompose(code).is_connected

    # --- Phase 1: resolve every cover from manifest join or compatible
    # cache (both free -- no solver calls), tracking best_exact_fom and
    # collecting the covers that remain unresolved for Phase 2. ---
    ordered = sorted(covers.values(), key=lambda r: -r["fom_ceiling"])
    best_exact_fom = 0.0
    unresolved = []
    for rec in ordered:
        digest = rec["canonical_digest"]
        man = manifest_evidence.get(digest)
        if man is not None:
            rec["d"] = man["d"]
            rec["d_is_exact"] = man["d_is_exact"]
            rec["milp_stage"] = "manifest_exact" if man["d_is_exact"] else "manifest_upper_bound"
            rec["evidence_source"] = f"catalogue_manifest:{man['code_id']}"
        elif digest in cache:
            cached = cache[digest]
            rec["d"] = cached["d"]
            rec["d_is_exact"] = cached["d_is_exact"]
            rec["milp_stage"] = cached["milp_stage"]
            rec["evidence_source"] = "fresh_milp"
        else:
            unresolved.append(rec)
            continue

        if rec["d_is_exact"] and rec["d"]:
            best_exact_fom = max(best_exact_fom, compute_fom(rec["n"], rec["k"], rec["d"]))

    # --- Phase 2: fresh MILP on whatever remains, in descending-ceiling
    # WAVES of max_workers candidates run via ProcessPoolExecutor. Wave
    # granularity (rather than per-candidate, as a sequential loop would)
    # is the price of real parallelism: best_exact_fom only updates
    # between waves, so a wave can include a candidate whose ceiling a
    # same-wave sibling's result would have pruned sequentially -- this
    # trades a bounded amount of possibly-wasted work for ~10x wall-clock
    # speedup on the ~100+ candidates that need an actual solver call. ---
    if max_workers is None:
        max_workers = min((os.cpu_count() or 4) - 2, 10)
    max_workers = max(1, max_workers)

    cache_file = open(DISTANCE_CACHE_PATH, "a")
    try:
        pending = unresolved
        while pending:
            survivors = []
            for rec in pending:
                if rec["fom_ceiling"] > best_exact_fom:
                    survivors.append(rec)
                else:
                    # Branch-and-bound cutoff: this cover's rigorous
                    # symplectic ceiling can no longer beat the best
                    # certified FOM found so far. d/d_is_exact remain
                    # None/False (unresolved).
                    rec["evidence_source"] = "ceiling_dominated_skip"
            if not survivors:
                break
            wave, still_pending = survivors[:max_workers], survivors[max_workers:]

            worker_args = [
                (r["canonical_digest"], r["ell"], r["m"], r["A_terms"], r["B_terms"],
                 r["n"], r["k"], milp_early_stop)
                for r in wave
            ]
            by_digest = {r["canonical_digest"]: r for r in wave}
            try:
                with ProcessPoolExecutor(max_workers=max_workers) as pool:
                    results = list(pool.map(_stage2_milp_worker, worker_args))
            except OSError as exc:
                # ProcessPoolExecutor allocates multiprocessing semaphores
                # even before submitting work. Constrained macOS/CI hosts
                # can exhaust that finite resource (errno 28); preserve
                # correctness with a deterministic sequential fallback
                # rather than failing the whole Stage 2 run, matching the
                # existing fallback in evaluate_batch_milp_parallel
                # (evaluation/evaluator.py:526).
                logger.warning(
                    "Parallel MILP wave unavailable (%s); falling back to "
                    "sequential evaluation for this wave", exc,
                )
                results = [_stage2_milp_worker(args) for args in worker_args]

            for result in results:
                digest = result["canonical_digest"]
                rec = by_digest[digest]
                rec["d"] = result["d"]
                rec["d_is_exact"] = result["d_is_exact"]
                rec["milp_stage"] = result["milp_stage"]
                rec["evidence_source"] = "fresh_milp"
                cache_rec = {
                    "canonical_digest": digest, "d": rec["d"],
                    "d_is_exact": rec["d_is_exact"], "milp_stage": rec["milp_stage"],
                    "evidence_source": "fresh_milp",
                    **_milp_config(milp_early_stop),
                    "d_symplectic": result["d_symplectic"],
                    "milp_details": result["milp_details"],
                }
                cache_file.write(json.dumps(cache_rec) + "\n")
                cache_file.flush()
                cache[digest] = cache_rec

                if rec["d_is_exact"] and rec["d"]:
                    exact_fom = compute_fom(rec["n"], rec["k"], rec["d"])
                    best_exact_fom = max(best_exact_fom, exact_fom)
                    if verbose:
                        logger.info(
                            "Certified exact: n=%d k=%d d=%d fom=%.2f digest=%s source=fresh_milp",
                            rec["n"], rec["k"], rec["d"], exact_fom, digest[:16],
                        )

            logger.info(
                "Stage 2 MILP wave done: %d candidates, best_exact_fom now %.2f, "
                "%d still pending",
                len(wave), best_exact_fom, len(still_pending),
            )
            pending = still_pending
    finally:
        cache_file.close()

    # --- Write per-cover baseline ---
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(PRELLM_BASELINE_PATH, "w") as f:
        for rec in ordered:
            f.write(json.dumps(rec) + "\n")
    logger.info("Wrote %s", PRELLM_BASELINE_PATH)

    # --- Summary ---
    all_covers = list(covers.values())
    connected_covers = [r for r in all_covers if r["connected"]]

    summary = {
        "n_external_bases": len(bases),
        "max_h": max_h,
        "max_n": MAX_N_STAGE2,
        "all_covers": _stage2_summarize(all_covers, "all"),
        "connected_covers": _stage2_summarize(connected_covers, "connected"),
    }
    with open(PRELLM_SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote %s", PRELLM_SUMMARY_PATH)
    logger.info(
        "Stage 2 summary: %d covers total (%d connected); "
        "best exact FOM (all)=%s; unresolved ceiling (all) raw=%.2f effective=%.2f",
        len(all_covers), len(connected_covers),
        summary["all_covers"]["best_exact_fom"],
        summary["all_covers"]["global_fom_ceiling_raw_symplectic"],
        summary["all_covers"]["global_fom_ceiling_effective"],
    )
    return summary


# ---------------------------------------------------------------------------
# Stage 3 -- Complete ancestry audit via reverse projection
# ---------------------------------------------------------------------------

def _reduce_bijective(
    terms: list[list[int]], ell_b: int, m_b: int
) -> list[tuple[int, int]] | None:
    """Reduce exponents mod (ell_b, m_b); return None if not bijective
    (i.e. two distinct monomials collide after reduction -- then this
    (u,t) divisor pair is not a valid cover-ancestry projection for this
    polynomial)."""
    reduced = [(ax % ell_b, ay % m_b) for ax, ay in terms]
    if len(set(reduced)) != len(terms):
        return None
    return reduced


def _external_registry_digests() -> dict[str, str]:
    """canonical_digest -> label for the external pre-catalogue registry:
    the 9 arXiv:2308.07915 KNOWN_CODES bases plus the 3 small paper bases."""
    registry = {}
    for base in external_bases():
        code = build_css_general(base["ell"], base["m"], base["A_terms"], base["B_terms"])
        registry[canonical_digest(code)] = base["name"]
    for label, base in PAPER_BASES.items():
        code = build_css_general(base["ell"], base["m"], base["A"], base["B"])
        registry[canonical_digest(code)] = label
    return registry


def _stage3_compute_audit_records(
    css_records: list[dict],
    catalogue_digests: dict[str, str],
    external_digests: dict[str, str],
    connectivity_by_digest: dict[str, dict],
) -> list[dict]:
    """Pure computation half of Stage 3 -- the reverse-projection ancestry
    search over every CSS class's representations, with no file I/O and no
    aggregate summary.

    Separated from ``run_stage3`` so ``--check`` can recompute the exact
    same per-class witness/ancestry records and diff them against the
    on-disk ancestry audit without rewriting anything.
    """
    audit_records = []

    for rec in css_records:
        digest = rec["canonical_digest"]
        # Dedup key is the structural reduction (u, t, base_canonical_digest)
        # -- NOT (presentation, u, t). The same class typically has many
        # stored representations that reduce to the same base under the
        # same (u,t), which previously produced one witness per
        # presentation instead of one per distinct underlying ancestry
        # relation (observed: 2684 raw witnesses vs. 1753 distinct
        # relations across the catalogue). Each kept witness retains the
        # reducing presentation's exponents for reconstructibility.
        witnesses_by_key: dict[tuple, dict] = {}
        best_reduction_order = 0  # how many successive reductions stack

        for pres_idx, presentation in enumerate(rec["representations"]):
            ell, m = presentation["ell"], presentation["m"]
            A_terms, B_terms = presentation["A_terms"], presentation["B_terms"]
            if presentation.get("C_terms") or presentation.get("D_terms"):
                continue  # CSS-only; defensive, manifest CSS rows have none
            for u in range(1, ell + 1):
                if ell % u:
                    continue
                for t in range(1, m + 1):
                    if m % t:
                        continue
                    if u * t == 1:
                        continue
                    ell_b, m_b = ell // u, m // t
                    A_b = _reduce_bijective(A_terms, ell_b, m_b)
                    B_b = _reduce_bijective(B_terms, ell_b, m_b)
                    if A_b is None or B_b is None:
                        continue
                    try:
                        base_code = build_css_general(ell_b, m_b, A_b, B_b)
                    except Exception as e:
                        logger.debug(
                            "Reduction (u=%d,t=%d) of %s failed to construct: %s",
                            u, t, rec["code_id"], e,
                        )
                        continue
                    base_digest = canonical_digest(base_code)
                    if base_digest == digest:
                        continue  # trivial (u,t)=(1,1)-equivalent reduction
                    origin = "unknown"
                    if base_digest in catalogue_digests:
                        origin = "in_catalog"
                    elif base_digest in external_digests:
                        origin = "external"
                    else:
                        origin = "novel_smaller"
                    rel_key = (u, t, base_digest)
                    if rel_key in witnesses_by_key:
                        witnesses_by_key[rel_key]["presentation_count"] += 1
                    else:
                        witnesses_by_key[rel_key] = {
                            "u": u, "t": t, "ell_b": ell_b, "m_b": m_b,
                            "base_canonical_digest": base_digest,
                            "origin": origin,
                            "origin_label": catalogue_digests.get(base_digest)
                            or external_digests.get(base_digest),
                            "presentation_count": 1,
                            "source_representation_index": pres_idx,
                            "example_A_terms": A_terms, "example_B_terms": B_terms,
                            "example_base_A_terms": A_b, "example_base_B_terms": B_b,
                        }
                    best_reduction_order = max(best_reduction_order, u * t)

        witnesses = list(witnesses_by_key.values())
        for w in witnesses:
            w["is_maximal_reduction"] = (w["u"] * w["t"] == best_reduction_order)

        # NOTE on interpreting is_cover: a bijective mod-(ell_b,m_b) reduction
        # exists for almost any sparse (3-6 term) polynomial over almost any
        # composite lattice -- it is the exact algebraic inverse of the
        # Theorem 3.1 lift, not a heuristic, but on a dense catalogue of
        # mostly-coprime-dimension codes it is satisfied so often that
        # "is_cover" alone is not informative. has_known_ancestor (whether
        # any witness's implied base matches something in the catalogue or
        # the external pre-project registry) is the number that actually
        # answers the reviewer's question: is this class explainable as a
        # cover of something *recognizable*, not just of *some smaller
        # object produced by formally running the reduction*.
        is_cover = len(witnesses) > 0
        is_primitive = not is_cover
        has_known_ancestor = any(
            w["origin"] in ("in_catalog", "external") for w in witnesses
        )
        conn = connectivity_by_digest.get(digest, {})

        audit_records.append({
            "code_id": rec["code_id"],
            "canonical_digest": digest,
            "n": rec["n"],
            "k": rec["k"],
            "is_cover": is_cover,
            "is_primitive": is_primitive,
            "has_known_ancestor": has_known_ancestor,
            "best_reduction_order": best_reduction_order,
            "cover_witnesses": witnesses,
            "is_connected": conn.get("is_connected"),
            "is_decomposable": conn.get("is_decomposable"),
            "origin": rec["origin"],
            "n_representations": len(rec["representations"]),
            "exact_fom": rec["exact_fom"],
            "fom_ceiling": rec["fom_ceiling"],
            "distance_certainty": rec["distance_certainty"],
        })

    return audit_records


def _stage3_select_best(
    css_records: list[dict],
    connectivity_by_digest: dict[str, dict],
    *, novel_only: bool, connected_only: bool,
) -> dict | None:
    """Best exactly-certified-FOM CSS class, optionally restricted to
    classes NOT rediscovering an externally-known (Bravyi) code and/or to
    classes whose Tanner graph is connected.

    A single shared selector for all four all/novel x all/connected
    combinations the Stage 3 summary reports, used identically by
    ``run_stage3`` and ``_check_stage3`` so the two cannot drift. Needed
    because the "LLM-discovered" (novel) maximum is NOT connectivity-
    invariant on current data: the unfiltered novel-only maximum is a
    disconnected [[288,24,12]], while the connected-only novel maximum is
    the much lower [[288,50,8]] (FOM 11.11 vs 12.0) -- reporting only the
    unfiltered number lets a disconnected code stand in for "the" LLM
    result in a comparison about discovery quality.
    """
    candidates = [r for r in css_records if r["distance_certainty"] == "exact"
                  and r.get("exact_fom") is not None]
    if novel_only:
        candidates = [r for r in candidates if not r.get("is_bravyi_rediscovery")]
    if connected_only:
        candidates = [
            r for r in candidates
            if connectivity_by_digest.get(r["canonical_digest"], {}).get("is_connected")
        ]
    return max(candidates, key=lambda r: r["exact_fom"], default=None)


def _stage3_summarize(
    css_records: list[dict], audit_records: list[dict],
    best_catalogue: dict | None, best_catalogue_connected: dict | None,
    best_catalogue_novel: dict | None, best_catalogue_novel_connected: dict | None,
) -> dict:
    """Aggregate per-class Stage 3 audit records into the headline summary.

    Separated from ``run_stage3`` so ``--check`` can recompute the same
    aggregates from a freshly-recomputed (or the on-disk) record list.
    """
    def _fom_ref(r):
        return None if r is None else {
            "code_id": r["code_id"], "n": r["n"], "k": r["k"],
            "exact_fom": r["exact_fom"],
        }

    n_core = sum(1 for r in css_records if r["origin"] == "published_core")
    n_extension = sum(1 for r in css_records if r["origin"] == "verified_extension")
    n_covers = sum(1 for r in audit_records if r["is_cover"])
    n_primitive = sum(1 for r in audit_records if r["is_primitive"])
    n_known_ancestor = sum(1 for r in audit_records if r["has_known_ancestor"])
    n_only_novel_smaller = sum(
        1 for r in audit_records if r["is_cover"] and not r["has_known_ancestor"]
    )
    n_connected_covers = sum(
        1 for r in audit_records if r["is_cover"] and r.get("is_connected")
    )
    n_known_ancestor_connected = sum(
        1 for r in audit_records if r["has_known_ancestor"] and r.get("is_connected")
    )

    summary = {
        "n_css_classes": len(css_records),
        "n_css_classes_core": n_core,
        "n_css_classes_extension": n_extension,
        # Headline number: a class that reduces to a RECOGNIZABLE smaller
        # code (catalogued or pre-project-known). This -- not the raw
        # "admits some bijective reduction" count below -- is what answers
        # the reviewer's question, since the raw reduction exists for
        # almost any sparse polynomial over almost any composite lattice
        # (see the NOTE above) and is not informative on its own.
        "n_covers_with_known_ancestor": n_known_ancestor,
        "n_covers_with_known_ancestor_and_connected": n_known_ancestor_connected,
        "n_covers_with_only_novel_smaller_ancestor": n_only_novel_smaller,
        "n_primitive": n_primitive,
        # Raw reduction-exists counts, reported for completeness only --
        # see the NOTE above on why these are not the headline.
        "n_covers_any_reduction": n_covers,
        "n_connected_covers_any_reduction": n_connected_covers,
        "best_exact_fom_catalogue_all": _fom_ref(best_catalogue),
        "best_exact_fom_catalogue_all_connected": _fom_ref(best_catalogue_connected),
        "best_exact_fom_catalogue_llm_discovered": _fom_ref(best_catalogue_novel),
        "best_exact_fom_catalogue_llm_discovered_connected": _fom_ref(best_catalogue_novel_connected),
    }
    logger.info(
        "Stage 3 summary: %d/%d CSS classes reduce to a KNOWN (catalogued or "
        "externally pre-known) smaller code (%d of those connected). "
        "%d classes reduce only to unrecognized smaller codes, and %d are "
        "fully primitive (no bijective reduction at all). [For reference: "
        "%d/%d classes admit SOME bijective reduction, informative only "
        "jointly with has_known_ancestor -- see module docstring.]",
        n_known_ancestor, len(css_records), n_known_ancestor_connected,
        n_only_novel_smaller, n_primitive,
        n_covers, len(css_records),
    )
    return summary


def run_stage3(verbose: bool) -> dict:
    """Reverse-project every CSS catalogue representation onto every proper
    divisor lattice to find smaller ancestors; join against the catalogue
    itself, the external registry, and the connectivity audit."""
    logger.info("=== Stage 3: complete ancestry audit (reverse projection) ===")

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    css_records = [r for r in manifest["records"] if r["family"] == "css"]
    logger.info("Loaded %d CSS classes from catalogue manifest", len(css_records))

    catalogue_digests = {r["canonical_digest"]: r["code_id"] for r in css_records}
    external_digests = _external_registry_digests()

    connectivity_by_digest: dict[str, dict] = {}
    with open(CONNECTIVITY_AUDIT_PATH) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("family") == "css":
                connectivity_by_digest[rec["canonical_digest"]] = rec

    # Best-cover-vs-LLM comparison: the best exactly-certified FOM among
    # ALL 122 catalogue CSS classes vs. among only the ones that are NOT
    # Bravyi rediscoveries (i.e. were actually found by this project's own
    # LLM-driven search, not merely re-derived from an externally-known
    # code) -- each also restricted to connected-only, since the novel
    # (LLM-discovered) maximum is NOT connectivity-invariant (see
    # _stage3_select_best's docstring). Threaded into the top-level
    # summary alongside Stage 2's best pure-cover-exhaustion FOM so the
    # paper can state the comparison directly instead of leaving the
    # reader to cross-reference artifacts.
    best_catalogue = _stage3_select_best(
        css_records, connectivity_by_digest, novel_only=False, connected_only=False
    )
    best_catalogue_connected = _stage3_select_best(
        css_records, connectivity_by_digest, novel_only=False, connected_only=True
    )
    best_catalogue_novel = _stage3_select_best(
        css_records, connectivity_by_digest, novel_only=True, connected_only=False
    )
    best_catalogue_novel_connected = _stage3_select_best(
        css_records, connectivity_by_digest, novel_only=True, connected_only=True
    )

    audit_records = _stage3_compute_audit_records(
        css_records, catalogue_digests, external_digests, connectivity_by_digest
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(ANCESTRY_AUDIT_PATH, "w") as f:
        for rec in audit_records:
            f.write(json.dumps(rec) + "\n")
    logger.info("Wrote %s", ANCESTRY_AUDIT_PATH)

    return _stage3_summarize(
        css_records, audit_records,
        best_catalogue, best_catalogue_connected,
        best_catalogue_novel, best_catalogue_novel_connected,
    )


# ---------------------------------------------------------------------------
# Top-level summary + --check mode
# ---------------------------------------------------------------------------

def _fom_relation_note(cover_fom, llm_fom, *, connected: bool) -> str:
    """A note describing the actual numeric relation between the two FOMs
    -- never a fixed string, since a hardcoded "does not reach" claim is
    false whenever the two happen to tie or cover-exhaustion wins (both
    occur on real data: unfiltered they tie at 12.0; connectivity-filtered
    cover-exhaustion wins 12.0 vs 11.11 -- see _stage3_select_best)."""
    scope = "connected-only" if connected else "unfiltered"
    if cover_fom is None or llm_fom is None:
        return f"Comparison unavailable ({scope}): one side has no exactly-certified FOM."
    if cover_fom > llm_fom:
        verb = "EXCEEDS"
    elif cover_fom == llm_fom:
        verb = "TIES"
    else:
        verb = "does not reach"
    return (
        f"Pure h-cover exhaustion of the 9 pre-project bases (arXiv:2308.07915) "
        f"up to n<=360 certifies a best exact FOM of {cover_fom:.4g} ({scope}), "
        f"which {verb} this project's best LLM-discovered exact FOM of "
        f"{llm_fom:.4g} ({scope})."
    )


def _compute_overall_summary(
    stage1_ok: bool | None, stage2: dict | None, stage3: dict | None,
) -> dict:
    """Pure aggregation of the three stage summaries into the top-level
    headline, including the cover-exhaustion-vs-LLM comparison.

    Separated from ``write_overall_summary`` so ``--check`` can recompute
    the exact same top-level summary from freshly-recomputed stage
    summaries and diff it against cover_summary.json without writing
    anything.
    """
    comparison = None
    if stage2 is not None and stage3 is not None:
        all_covers = stage2["all_covers"]
        cover_fom = all_covers["best_exact_fom"]
        llm_fom_all = (
            stage3["best_exact_fom_catalogue_llm_discovered"]["exact_fom"]
            if stage3["best_exact_fom_catalogue_llm_discovered"] else None
        )
        llm_fom_connected = (
            stage3["best_exact_fom_catalogue_llm_discovered_connected"]["exact_fom"]
            if stage3["best_exact_fom_catalogue_llm_discovered_connected"] else None
        )
        cover_fom_connected = stage2["connected_covers"]["best_exact_fom"]
        comparison = {
            "best_exact_fom_prellm_cover_exhaustion": cover_fom,
            "best_exact_fom_prellm_cover_exhaustion_connected": cover_fom_connected,
            "best_exact_fom_catalogue_llm_discovered": llm_fom_all,
            "best_exact_fom_catalogue_llm_discovered_connected": llm_fom_connected,
            "note": _fom_relation_note(cover_fom, llm_fom_all, connected=False),
            "note_connected": _fom_relation_note(
                cover_fom_connected, llm_fom_connected, connected=True
            ),
            "resolution_caveat": (
                f"{all_covers['n_unresolved']}/{all_covers['n_covers']} Stage 2 covers "
                f"remain uncertified, with ceilings up to "
                f"{all_covers['global_fom_ceiling_raw_symplectic']:.4g} raw "
                f"({all_covers['global_fom_ceiling_effective']:.4g} after any MILP "
                f"incumbent tightening). The cover-exhaustion FOM above is the best "
                f"CERTIFIED result found so far, not a proof of exhaustive optimality "
                f"over the full search space."
            ),
        }
    return {
        "stage1_calibration_gate_passed": stage1_ok,
        "stage2_prellm_baseline": stage2,
        "stage3_ancestry_audit": stage3,
        "cover_exhaustion_vs_llm_discovery": comparison,
        "scope_note": (
            "CSS BB only. All 1049 PBB classes in the catalogue are outside "
            "the h-cover construction (Theorem 3.1 of arXiv:2511.13560) and "
            "are not included in any count above."
        ),
    }


def write_overall_summary(stage1_ok: bool | None, stage2: dict | None, stage3: dict | None):
    summary = _compute_overall_summary(stage1_ok, stage2, stage3)
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Wrote %s", SUMMARY_PATH)


# Evidence-source tags a freshly-computed Stage 2 row with a non-null
# distance is allowed to carry (see run_stage2's resolution loop). A row
# with none of these -- including the historical schema that had no
# evidence_source field at all, or the retired "fresh_milp_legacy_compat"
# tag that used to accept unversioned cache rows without being able to
# confirm their MILP settings -- fails --check's provenance diff rather
# than being silently accepted.
_EXPECTED_EVIDENCE_SOURCES = ("fresh_milp",)


def _check_stage1() -> tuple[bool, bool | None]:
    """Recompute Stage 1 purely (no file write) and diff against the
    on-disk calibration file. Fails both if the recomputation no longer
    matches the paper's own counts, and if it no longer matches what is
    currently persisted (artifact drift).

    Returns (check_ok, recomputed_gate_value). check_ok is False on any
    failure (missing artifact, stale artifact, or a failed calibration
    gate) -- a missing artifact must not look like a vacuous pass.
    recomputed_gate_value is the actual Stage 1 GATE result (matching
    cover_summary.json's own stage1_calibration_gate_passed semantics,
    NOT folded with the artifact-freshness check) so run_check can feed
    it into _compute_overall_summary; it is None only when the artifact
    was missing, since there is then nothing to recompute a comparison
    against.
    """
    if not CALIBRATION_PATH.exists():
        logger.error(
            "--check: no Stage 1 calibration file on disk -- run "
            "`--stage all` (or `--stage 1`) first"
        )
        return False, None

    gate_ok, records = _stage1_compute(verbose=False)
    if not gate_ok:
        logger.error("--check: Stage 1 recomputation does not match the paper's counts")

    # Round-trip the fresh records through JSON before comparing: k_split/
    # expected_k_split are dicts with int keys in memory, but the on-disk
    # file (like any JSON) only has string keys -- comparing the raw
    # in-memory dict against the loaded JSON would report a spurious
    # mismatch on every row for a purely cosmetic serialization artifact.
    records = [json.loads(json.dumps(rec)) for rec in records]

    with open(CALIBRATION_PATH) as f:
        on_disk = [json.loads(line) for line in f]

    key_fn = lambda r: (r["base"], r["h"], r["u"], r["t"])
    recomputed_sorted = sorted(records, key=key_fn)
    on_disk_sorted = sorted(on_disk, key=key_fn)
    if recomputed_sorted != on_disk_sorted:
        logger.error(
            "--check: Stage 1 recomputed calibration records differ from "
            "cover_calibration.jsonl on disk (artifact is stale)"
        )
        return False, gate_ok
    logger.info("--check: Stage 1 matches paper's counts and on-disk artifact (%d rows)", len(on_disk))
    return gate_ok, gate_ok


def _check_stage2(max_h: int, milp_early_stop: int) -> tuple[bool, dict | None]:
    """Recompute Stage 2's cover set, witnesses, connectivity, distance
    evidence and summary purely (no file write) and diff each against
    what is currently persisted. Does NOT run fresh MILP: distance
    evidence is checked for equality/provenance against the manifest join
    and the existing distance cache, not recomputed from scratch.

    Returns (ok, recomputed_summary) -- recomputed_summary is None only
    when the artifact was missing, in which case ok is also False (a
    missing artifact is a failure, not a vacuous pass)."""
    if not PRELLM_BASELINE_PATH.exists():
        logger.error(
            "--check: no Stage 2 baseline on disk -- run `--stage all` "
            "(or `--stage 2`) first"
        )
        return False, None

    ok = True
    bases = external_bases()
    covers = _stage2_enumerate_covers(bases, max_h)
    for digest, rec in covers.items():
        code = build_css_general(rec["ell"], rec["m"], rec["A_terms"], rec["B_terms"])
        rec["connected"] = decompose(code).is_connected
    # Round-trip through JSON: A_terms/B_terms are tuples in memory but
    # lists once persisted (and reloaded) as JSON, which would otherwise
    # register as a spurious structural mismatch on every single cover.
    covers = {digest: json.loads(json.dumps(rec)) for digest, rec in covers.items()}

    with open(PRELLM_BASELINE_PATH) as f:
        on_disk = {rec["canonical_digest"]: rec for rec in (json.loads(line) for line in f)}

    recomputed_digests = set(covers)
    on_disk_digests = set(on_disk)
    if recomputed_digests != on_disk_digests:
        missing = recomputed_digests - on_disk_digests
        extra = on_disk_digests - recomputed_digests
        logger.error(
            "--check: Stage 2 digest set mismatch (missing=%d, extra=%d)",
            len(missing), len(extra),
        )
        ok = False
    else:
        logger.info("--check: Stage 2 digest set matches (%d covers)", len(on_disk))

    # Structural fields + full-dict witness multiset, for every digest
    # common to both. "fresh" doesn't yet carry d/d_is_exact/milp_stage/
    # evidence_source (those are joined in below from on-disk evidence),
    # so the cover-level comparison names its field list explicitly --
    # but the witness comparison uses full-dict equality (via a canonical
    # JSON sort key) rather than a hand-picked key tuple, so no witness
    # field can silently drift unnoticed.
    n_structural_mismatches = 0
    for digest in recomputed_digests & on_disk_digests:
        fresh, disk = covers[digest], on_disk[digest]
        structural_fields = ("n", "k", "ell", "m", "A_terms", "B_terms",
                              "fom_ceiling", "d_symplectic", "translation_connected",
                              "connected")
        mismatch = any(fresh[field] != disk[field] for field in structural_fields)
        fresh_w = sorted(json.dumps(w, sort_keys=True) for w in fresh["cover_witnesses"])
        disk_w = sorted(json.dumps(w, sort_keys=True) for w in disk["cover_witnesses"])
        if mismatch or fresh_w != disk_w:
            n_structural_mismatches += 1
            if n_structural_mismatches <= 5:
                logger.error(
                    "--check: Stage 2 structural/witness mismatch at digest %s",
                    digest[:16],
                )
    if n_structural_mismatches:
        logger.error("--check: %d Stage 2 covers have structural/witness drift", n_structural_mismatches)
        ok = False

    # Distance evidence: equality + provenance, not just presence. Every
    # on-disk row with a non-null distance must be backed by either the
    # catalogue manifest (tagged "catalogue_manifest:<code_id>") or a
    # version-matched distance cache row (tagged "fresh_milp"), and the
    # backing evidence's own d/d_is_exact/milp_stage must agree with what
    # the row claims -- a stale or hand-edited row is a failure, not a
    # pass-by-presence.
    manifest_evidence = _load_manifest_evidence()
    cache, _ = _load_distance_cache(milp_early_stop)
    n_evidence_mismatches = 0
    for digest, row in on_disk.items():
        if row.get("d") is None:
            continue
        source = row.get("evidence_source")
        if isinstance(source, str) and source.startswith("catalogue_manifest:"):
            man = manifest_evidence.get(digest)
            if man is None or man["d"] != row["d"] or man["d_is_exact"] != row["d_is_exact"]:
                n_evidence_mismatches += 1
                continue
        elif source in _EXPECTED_EVIDENCE_SOURCES:
            cached = cache.get(digest)
            if (cached is None or cached["d"] != row["d"]
                    or cached["d_is_exact"] != row["d_is_exact"]
                    or cached["milp_stage"] != row["milp_stage"]):
                n_evidence_mismatches += 1
                continue
        else:
            logger.error(
                "--check: baseline row %s has a distance but an unexpected or "
                "missing evidence_source=%r",
                digest[:16], source,
            )
            n_evidence_mismatches += 1
    if n_evidence_mismatches:
        logger.error(
            "--check: %d Stage 2 baseline rows have unverifiable or inconsistent "
            "distance evidence", n_evidence_mismatches,
        )
        ok = False
    else:
        logger.info("--check: all Stage 2 distance evidence verified (equality + provenance)")

    # Summary: recompute from the freshly-joined records (reusing on-disk
    # distance evidence where resolvable, exactly like run_stage2 would
    # for a cached/manifest-backed cover) and diff against
    # cover_prellm_summary.json.
    for digest, rec in covers.items():
        row = on_disk.get(digest)
        if row is not None:
            rec["d"] = row["d"]
            rec["d_is_exact"] = row["d_is_exact"]
            rec["evidence_source"] = row.get("evidence_source")
    all_covers = list(covers.values())
    connected_covers = [r for r in all_covers if r["connected"]]
    recomputed_summary = {
        "n_external_bases": len(bases),
        "max_h": max_h,
        "max_n": MAX_N_STAGE2,
        "all_covers": _stage2_summarize(all_covers, "all"),
        "connected_covers": _stage2_summarize(connected_covers, "connected"),
    }
    if PRELLM_SUMMARY_PATH.exists():
        with open(PRELLM_SUMMARY_PATH) as f:
            on_disk_summary = json.load(f)
        if recomputed_summary != on_disk_summary:
            logger.error("--check: Stage 2 summary (cover_prellm_summary.json) is stale")
            ok = False
        else:
            logger.info("--check: Stage 2 summary matches on-disk artifact")
    else:
        logger.error("--check: no Stage 2 summary (cover_prellm_summary.json) on disk")
        ok = False

    return ok, recomputed_summary


def _check_stage3() -> tuple[bool, dict | None]:
    """Recompute Stage 3's ancestry audit purely (no file write) and diff
    both the per-class records and the summary against what is currently
    persisted.

    Returns (ok, recomputed_summary) -- recomputed_summary is None only
    when the artifact was missing, in which case ok is also False."""
    if not ANCESTRY_AUDIT_PATH.exists():
        logger.error(
            "--check: no Stage 3 ancestry audit on disk -- run `--stage all` "
            "(or `--stage 3`) first"
        )
        return False, None

    with open(MANIFEST_PATH) as f:
        manifest = json.load(f)
    css_records = [r for r in manifest["records"] if r["family"] == "css"]
    catalogue_digests = {r["canonical_digest"]: r["code_id"] for r in css_records}
    external_digests = _external_registry_digests()

    connectivity_by_digest: dict[str, dict] = {}
    with open(CONNECTIVITY_AUDIT_PATH) as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("family") == "css":
                connectivity_by_digest[rec["canonical_digest"]] = rec

    best_catalogue = _stage3_select_best(
        css_records, connectivity_by_digest, novel_only=False, connected_only=False
    )
    best_catalogue_connected = _stage3_select_best(
        css_records, connectivity_by_digest, novel_only=False, connected_only=True
    )
    best_catalogue_novel = _stage3_select_best(
        css_records, connectivity_by_digest, novel_only=True, connected_only=False
    )
    best_catalogue_novel_connected = _stage3_select_best(
        css_records, connectivity_by_digest, novel_only=True, connected_only=True
    )

    recomputed_records = _stage3_compute_audit_records(
        css_records, catalogue_digests, external_digests, connectivity_by_digest
    )
    recomputed_summary = _stage3_summarize(
        css_records, recomputed_records,
        best_catalogue, best_catalogue_connected,
        best_catalogue_novel, best_catalogue_novel_connected,
    )
    # Round-trip through JSON: cover_witnesses/example_* fields contain
    # tuples in memory but lists once persisted and reloaded as JSON,
    # which would otherwise register as a spurious mismatch on every
    # record with a witness.
    recomputed_records = [json.loads(json.dumps(rec)) for rec in recomputed_records]

    with open(ANCESTRY_AUDIT_PATH) as f:
        on_disk_records = {rec["code_id"]: rec for rec in (json.loads(line) for line in f)}

    ok = True
    recomputed_by_id = {r["code_id"]: r for r in recomputed_records}
    missing = set(recomputed_by_id) - set(on_disk_records)
    extra = set(on_disk_records) - set(recomputed_by_id)
    if missing or extra:
        logger.error(
            "--check: Stage 3 code_id set mismatch (missing=%d, extra=%d)",
            len(missing), len(extra),
        )
        ok = False

    # Full-dict equality on the whole record (not a hand-picked field
    # subset) -- a narrower comparison can't catch drift in a field no
    # one remembered to add to a key function (this is exactly how the
    # earlier _stage3_witness_key missed example_A_terms/
    # source_representation_index/origin_label).
    n_record_mismatches = 0
    for code_id in set(recomputed_by_id) & set(on_disk_records):
        fresh, disk = recomputed_by_id[code_id], on_disk_records[code_id]
        if fresh != disk:
            n_record_mismatches += 1
            if n_record_mismatches <= 5:
                logger.error("--check: Stage 3 ancestry mismatch for %s", code_id)
    if n_record_mismatches:
        logger.error(
            "--check: %d Stage 3 ancestry records have drifted from the on-disk audit",
            n_record_mismatches,
        )
        ok = False
    elif not missing and not extra:
        logger.info(
            "--check: Stage 3 ancestry audit matches on-disk artifact (%d classes)",
            len(on_disk_records),
        )

    if SUMMARY_PATH.exists():
        with open(SUMMARY_PATH) as f:
            on_disk_overall = json.load(f)
        on_disk_stage3_summary = on_disk_overall.get("stage3_ancestry_audit")
        if recomputed_summary != on_disk_stage3_summary:
            logger.error("--check: Stage 3 summary (cover_summary.json) is stale")
            ok = False
        else:
            logger.info("--check: Stage 3 summary matches on-disk artifact")
    else:
        logger.error("--check: no overall summary (cover_summary.json) on disk")
        ok = False

    return ok, recomputed_summary


def run_check(max_h: int, milp_early_stop: int = 2) -> bool:
    """Recompute every deterministic artifact (Stage 1 counts, Stage 2's
    cover set/witnesses/connectivity/summary, Stage 3's ancestry
    records/summary, and the top-level cover_summary.json comparison)
    purely in memory and diff each against what's on disk, without
    rewriting anything. Does NOT rerun fresh MILP (expensive) -- Stage 2
    distance evidence is instead checked for equality and provenance
    against the catalogue manifest and the existing distance cache, not
    recomputed from scratch."""
    logger.info("=== --check: recomputing deterministic artifacts (read-only) ===")

    ok_stage1, stage1_gate = _check_stage1()
    ok_stage2, stage2_summary = _check_stage2(max_h, milp_early_stop)
    ok_stage3, stage3_summary = _check_stage3()
    ok = ok_stage1 and ok_stage2 and ok_stage3

    # Top-level cover_summary.json comparison/note: only checkable when
    # every stage artifact existed (a real comparison needs all three
    # recomputed summaries fed into the SAME aggregation
    # write_overall_summary itself uses -- a missing stage already failed
    # ok above, so this is a bonus check, not an extra failure mode).
    if stage1_gate is not None and stage2_summary is not None and stage3_summary is not None:
        recomputed_overall = _compute_overall_summary(stage1_gate, stage2_summary, stage3_summary)
        if SUMMARY_PATH.exists():
            with open(SUMMARY_PATH) as f:
                on_disk_overall = json.load(f)
            if recomputed_overall != on_disk_overall:
                logger.error("--check: top-level cover_summary.json is stale")
                ok = False
            else:
                logger.info("--check: top-level cover_summary.json matches recomputed overall summary")
        else:
            logger.error("--check: no cover_summary.json on disk")
            ok = False

    logger.info("--check: %s", "PASSED" if ok else "FAILED")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["1", "2", "3", "all"], default="all")
    parser.add_argument("--max-h", type=int, default=5)
    parser.add_argument("--milp-early-stop", type=int, default=2)
    parser.add_argument(
        "--max-workers", type=int, default=None,
        help="Parallel MILP workers for Stage 2 (default: min(cpu_count-2, 10))",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    logger.setLevel(logging.DEBUG if args.verbose else logging.INFO)

    if args.check:
        ok = run_check(args.max_h, args.milp_early_stop)
        sys.exit(0 if ok else 1)

    stage1_ok = None
    stage2_summary = None
    stage3_summary = None

    t0 = time.time()
    if args.stage in ("1", "all"):
        stage1_ok = run_stage1(args.verbose)
        if not stage1_ok and args.stage == "all":
            logger.error("Stage 1 gate failed -- aborting before Stage 2/3")
            write_overall_summary(stage1_ok, None, None)
            sys.exit(1)

    if args.stage in ("2", "all"):
        stage2_summary = run_stage2(
            args.verbose, args.max_h, args.milp_early_stop, max_workers=args.max_workers
        )

    if args.stage in ("3", "all"):
        stage3_summary = run_stage3(args.verbose)

    write_overall_summary(stage1_ok, stage2_summary, stage3_summary)
    logger.info("Done in %.1fs", time.time() - t0)

    if stage1_ok is False:
        sys.exit(1)


if __name__ == "__main__":
    main()

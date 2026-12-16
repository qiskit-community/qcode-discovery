"""Screen Stage 2's h-cover baseline into a seed list for evolve/.

cover_enumeration.py's Stage 2 (see its module docstring) exhaustively
covers the 9 pre-LLM external bases and writes every unique cover class
to results/cover_prellm_baseline.jsonl, resolved or not. This script
screens that file down to a short, auditable list of classes worth
feeding to the evolutionary search as seed candidates
(evolve/run_evolution.py's --cover-seeds flag), separate from the
paper-analysis use of the same baseline file.

Screen (see _screen_lattice docstring for the per-lattice rule):
  * connected only (decompose().is_connected -- a disconnected cover is
    two independent smaller codes, not a useful seed)
  * only on lattices evolve/openevolve_evaluator.py actually evaluates
    (STAGE1_LATTICES | STAGE2_LATTICES) -- a seed the evaluator never
    runs at is dead weight
  * excludes codes already in evolve/seed_solution.py KNOWN_CODES /
    evolve/seed_solution_ansatz.py REFERENCE_CODES, matched by
    canonical_digest (BLISS Tanner-graph class) so a different
    presentation of an already-known code is still caught
  * capped at MAX_PER_LATTICE per lattice, ranked by certified FOM first
    (exact-d preferred over upper-bound-d at equal FOM, matching
    cover_enumeration.compute_fom's convention), then by FOM ceiling for
    any remaining slots when a lattice has fewer than MAX_PER_LATTICE
    certified classes

Usage::

    uv run python scripts/generate_cover_seeds.py
    uv run python scripts/generate_cover_seeds.py --check  # read-only diff
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.bb_code_general import build_css_general  # noqa: E402
from evaluation.evaluator import compute_fom  # noqa: E402
from evaluation.tanner_equivalence import canonical_digest  # noqa: E402
from evolve.openevolve_evaluator import STAGE1_LATTICES, STAGE2_LATTICES  # noqa: E402
from evolve.seed_solution import KNOWN_CODES  # noqa: E402
from evolve.seed_solution_ansatz import REFERENCE_CODES  # noqa: E402

logger = logging.getLogger("generate_cover_seeds")

RESULTS_DIR = Path(PROJECT_ROOT) / "results"
PRELLM_BASELINE_PATH = RESULTS_DIR / "cover_prellm_baseline.jsonl"
OUTPUT_PATH = Path(PROJECT_ROOT) / "evolve" / "cover_seeds.json"

# MIN_SEED_FOM is NOT the same bar as the evaluator's MIN_RELEVANT_D=6 (a
# distance floor): FOM = k*d^2/n also depends on n and k, so a resolved
# row with d >= 6 can still fail to clear MIN_SEED_FOM (e.g. a sparse
# high-n code the evaluator would still call "relevant"). This is a
# separate, FOM-based "worth the LLM's time as a seed" bar, deliberately
# stricter along the n,k axes than MIN_RELEVANT_D is.
MIN_SEED_FOM = 6.0
MAX_PER_LATTICE = 5


def _term_key(terms: list) -> tuple:
    return tuple(sorted(tuple(t) for t in terms))


def _existing_seed_digests() -> set[str]:
    """canonical_digest (BLISS Tanner-graph class) of every code already
    present as a literal seed somewhere in evolve/ -- these would be
    redundant, not wrong, to add again.

    Digest-based, not literal-tuple-based: two different (A,B)
    presentations can be the same code under monomial-translation /
    relabeling, and canonical_digest is the project's standard class
    identifier for exactly that reason (see tanner_equivalence.py).
    """
    digests = set()
    for c in KNOWN_CODES:
        code = build_css_general(c["ell"], c["m"], c["A_terms"], c["B_terms"])
        digests.add(canonical_digest(code))
    for r in REFERENCE_CODES:
        code = build_css_general(r["ell"], r["m"], r["A"], r["B"])
        digests.add(canonical_digest(code))
    return digests


def _screen_lattice(rows: list[dict]) -> list[dict]:
    """Rank one lattice's connected cover rows and keep the top
    MAX_PER_LATTICE.

    Certified classes (any resolved d, exact or upper-bound) are ranked
    by FOM and always preferred over unresolved classes -- an upper-bound
    d still means BP-OSD/MILP looked at the code and found a ceiling,
    which is more than an unresolved class has. Only once certified
    classes run out do unresolved classes (ranked by FOM ceiling) fill
    the remaining slots, as a "this might be worth the LLM's time"
    signal rather than a certified one.

    Both sort keys end in canonical_digest as a final tiebreak: without
    it, rows tied on (fom, d_is_exact) or on fom_ceiling select whichever
    happens to come first in results/cover_prellm_baseline.jsonl, making
    which codes land at the MAX_PER_LATTICE cap boundary depend on that
    file's row order (itself a side effect of cover_enumeration.py's
    internal iteration order) rather than on any criterion documented
    here. The digest has no ranking meaning -- it only makes the choice
    among ties deterministic and independent of input order.
    """
    resolved = [r for r in rows if r.get("d") is not None]
    unresolved = [r for r in rows if r.get("d") is None]

    def _fom(r):
        return compute_fom(r["n"], r["k"], r["d"])

    qualifying = [r for r in resolved if _fom(r) >= MIN_SEED_FOM]
    qualifying.sort(key=lambda r: (-_fom(r), not r["d_is_exact"], r["canonical_digest"]))
    unresolved.sort(key=lambda r: (-r["fom_ceiling"], r["canonical_digest"]))

    selected = qualifying[:MAX_PER_LATTICE]
    if len(selected) < MAX_PER_LATTICE:
        selected += unresolved[: MAX_PER_LATTICE - len(selected)]
    return selected


def build_seed_list() -> list[dict]:
    if not PRELLM_BASELINE_PATH.exists():
        raise FileNotFoundError(
            f"{PRELLM_BASELINE_PATH} not found -- run "
            "scripts/cover_enumeration.py --stage 2 (or --stage all) first."
        )

    eval_lattices = set(STAGE1_LATTICES) | set(STAGE2_LATTICES)
    existing_digests = _existing_seed_digests()

    with open(PRELLM_BASELINE_PATH) as f:
        rows = [json.loads(line) for line in f]

    by_lattice: dict[tuple, list[dict]] = {}
    n_off_lattice = 0
    n_disconnected = 0
    n_duplicate = 0
    for r in rows:
        lattice = (r["ell"], r["m"])
        if lattice not in eval_lattices:
            n_off_lattice += 1
            continue
        if not r.get("connected"):
            n_disconnected += 1
            continue
        # canonical_digest, not a literal-tuple key: the baseline row
        # already carries the BLISS digest computed by cover_enumeration.py,
        # so this is a direct equality check against _existing_seed_digests(),
        # catching codes that are the same class under a different
        # presentation (see _existing_seed_digests' docstring).
        if r["canonical_digest"] in existing_digests:
            n_duplicate += 1
            continue
        by_lattice.setdefault(lattice, []).append(r)

    logger.info(
        "Screened %d baseline rows: %d off eval-lattice, %d disconnected, "
        "%d duplicate of existing seed, %d candidate rows across %d lattices",
        len(rows), n_off_lattice, n_disconnected, n_duplicate,
        sum(len(v) for v in by_lattice.values()), len(by_lattice),
    )

    seeds = []
    for lattice in sorted(by_lattice):
        selected = _screen_lattice(by_lattice[lattice])
        for r in selected:
            seeds.append({
                "ell": r["ell"],
                "m": r["m"],
                "A_terms": r["A_terms"],
                "B_terms": r["B_terms"],
                "n": r["n"],
                "k": r["k"],
                "d": r.get("d"),
                "d_is_exact": r.get("d_is_exact"),
                "fom": compute_fom(r["n"], r["k"], r["d"]) if r.get("d") is not None else None,
                "fom_ceiling": r["fom_ceiling"],
                "canonical_digest": r["canonical_digest"],
                "cover_witnesses": r["cover_witnesses"],
            })
    seeds.sort(key=lambda s: (s["ell"], s["m"], -(s["fom"] or 0.0)))
    return seeds


def write_seed_file(seeds: list[dict]) -> None:
    payload = {
        "_comment": (
            "Generated by scripts/generate_cover_seeds.py from "
            "results/cover_prellm_baseline.jsonl. Do not hand-edit -- "
            "regenerate instead so the screen stays reproducible."
        ),
        "min_seed_fom": MIN_SEED_FOM,
        "max_per_lattice": MAX_PER_LATTICE,
        "seeds": seeds,
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    logger.info("Wrote %d cover seeds to %s", len(seeds), OUTPUT_PATH)


def run_check() -> bool:
    """Read-only: recompute the seed list and diff against what's on disk.

    Checks the min_seed_fom/max_per_lattice metadata fields against the
    live constants too, not just the seeds array -- a constant change
    that happens not to alter the recomputed seeds (e.g. a small FOM
    threshold bump that crosses no value present in the current
    baseline) would otherwise leave the committed metadata silently
    lying about what threshold actually produced the file.
    """
    recomputed = build_seed_list()
    if not OUTPUT_PATH.exists():
        logger.error("--check: no %s on disk", OUTPUT_PATH)
        return False
    with open(OUTPUT_PATH) as f:
        on_disk = json.load(f)
    ok = True
    if on_disk.get("min_seed_fom") != MIN_SEED_FOM:
        logger.error(
            "--check: on-disk min_seed_fom=%r != live MIN_SEED_FOM=%r",
            on_disk.get("min_seed_fom"), MIN_SEED_FOM,
        )
        ok = False
    if on_disk.get("max_per_lattice") != MAX_PER_LATTICE:
        logger.error(
            "--check: on-disk max_per_lattice=%r != live MAX_PER_LATTICE=%r",
            on_disk.get("max_per_lattice"), MAX_PER_LATTICE,
        )
        ok = False
    if on_disk.get("seeds") != recomputed:
        logger.error("--check: %s seeds are stale relative to the baseline", OUTPUT_PATH)
        ok = False
    if ok:
        logger.info("--check: PASSED (%d seeds match)", len(recomputed))
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read-only diff, no write.")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    if args.check:
        sys.exit(0 if run_check() else 1)

    seeds = build_seed_list()
    write_seed_file(seeds)


if __name__ == "__main__":
    main()

"""WS-A scope freeze: build the frozen WS0 verification cohort.

Implements workstream WS-A. Pipeline, applied
uniformly to the PBB pool (campaign7d + campaign7e) and the CSS pool
(campaign4 ansatz + campaign4_milp_verified + campaign4_reverified):

  1. Reconstruct + recompute: build the code from each *unique tuple*
     (commutativity is a pure function of the tuple, so grouping by tuple
     before building is equivalent to -- and far cheaper than -- checking
     every raw row) and recompute (n, k) from the matrices. Drop tuples that
     fail commutativity (PBB only; CSS never fails).
  2. Aggregate by sorted ``cterms`` tuple key first, then by BLISS canonical
     digest, collecting every upper bound ``d`` seen and taking the class
     minimum U. (n, k) must agree across every tuple mapping to one digest.
  3. Identity comparison: drop digests already present in the frozen v1
     core (``css_label_map_v1.json`` / ``pbb_label_map_v1.json``) -- those
     are handled by WS-C, not the extension pipeline.
  4. FOM-ceiling (k*U^2/n >= 4, no distance floor) then connectivity
     (``decompose(...).is_connected``) screen on the absent-core survivors.
  6. CSS-only: absent-core + ceiling + connected classes with terminal
     validated MILP evidence (a ``milp_details`` dict on some raw row) are
     routed to direct promotion; a witness matching the recorded
     exact/incumbent value is recovered (bounded MILP call with
     ``early_stop`` at that value -- explicitly not a full re-optimization)
     and independently validated. A witness failure aborts the whole scope
     freeze.

Step 5 (witnessed ceiling-exclusions, potentially thousands of classes) is
deliberately deferred to ``scripts/witness_exclusions.py`` -- connectivity
exclusions need no witness (only the component partition already computed
here), so only ceiling-exclusions are that script's concern. A re-run of
this script carries those witness fields forward (``carry_exclusion_witnesses``).

Outputs (``results/``): candidate_scope.json, candidate_pool.jsonl (684 rows:
681 PBB + 3 CSS), preverified_css_promotions.jsonl (20 rows),
candidate_exclusions.jsonl, extension_novelty_audit.jsonl.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from evaluation.bb_code import build_bb_code, get_code_params_fast
from evaluation.connectivity import decompose
from evaluation.distance_evidence import (
    recover_bounded_witness_css,
    recover_bounded_witness_pbb,
    symplectic_weight_witness_pbb,
    validate_witness,
)
from evaluation.distance_milp import compute_distance_milp, symplectic_weight_bound
from evaluation.pbb_code import build_pbb_code, get_pbb_params_fast
from evaluation.tanner_equivalence import canonical_digest, canonical_digest_noncss

SCHEMA_VERSION = "candidate-scope-v1"
TANNER_EQUIVALENCE_RELATION = "bliss_canonical_digest_permutation_equivalence"
TANNER_EQUIVALENCE_RELATION_VERSION = 1

PBB_SOURCES = [
    REPO_ROOT / "results/evolution/campaign7d/all_codes_noncss.jsonl",
    REPO_ROOT / "results/evolution/campaign7e/all_codes_noncss.jsonl",
]
CSS_SOURCES = [
    REPO_ROOT / "results/evolution_ansatz_campaign4/all_codes.jsonl",
    REPO_ROOT / "results/campaign4_milp_verified.jsonl",
    REPO_ROOT / "results/campaign4_reverified.jsonl",
]
CORE_CSS_PATH = REPO_ROOT / "results/css_label_map_v1.json"
CORE_PBB_PATH = REPO_ROOT / "results/pbb_label_map_v1.json"

OUT_SCOPE = REPO_ROOT / "results/candidate_scope.json"
OUT_POOL = REPO_ROOT / "results/candidate_pool.jsonl"
OUT_PROMOTIONS = REPO_ROOT / "results/preverified_css_promotions.jsonl"
OUT_EXCLUSIONS = REPO_ROOT / "results/candidate_exclusions.jsonl"
OUT_NOVELTY_AUDIT = REPO_ROOT / "results/extension_novelty_audit.jsonl"
# Diagnostic-only (--diagnose-exclusion-witnesses); never an authoritative
# scope file.
OUT_EXCLUSION_DIAGNOSIS = REPO_ROOT / "results/diagnostics/exclusion_witness_diagnosis.json"

# Pinned funnel counts (independently reproduced before the freeze).
# Fail-closed: any mismatch aborts before writing outputs.
#   47,919 raw -> 6,248 tuple-unique -> 4,707 BLISS-distinct ->
#   4,655 absent-from-core -> 747 FOM-ceiling>=4 -> 681 full-RREF connected
#   (= 674 U>=5 + 7 U=4).
# The campaign generator only ever emits already-commuting (A,B,C,D)
# tuples, so the "drop commutativity failures" step is a no-op on this
# dataset (commutativity_survivors == tuple_dedup, not a separately pinned
# plan number) -- kept as a genuine check, not fabricated to match a count.
EXPECTED_PBB_RAW = 47_919
EXPECTED_PBB_TUPLE_DEDUP = 6_248
EXPECTED_PBB_DIGEST_DEDUP = 4_707
EXPECTED_PBB_ABSENT_CORE = 4_655
EXPECTED_PBB_CEILING = 747
EXPECTED_PBB_CEILING_CONNECTED = 681
EXPECTED_PBB_U_GE_5 = 674
EXPECTED_PBB_U_EQ_4 = 7

EXPECTED_CSS_CANDIDATES = 3
EXPECTED_CSS_PROMOTIONS = 20
EXPECTED_CSS_PROMOTIONS_EXACT = 6
EXPECTED_CSS_PROMOTIONS_INCUMBENT = 14

FOM_CEILING_MIN = 4

# Bounded, non-optimizing witness-recovery budget for the 20 promotions
# (early_stop makes this a feasibility check at the recorded value, not a
# re-proof of optimality).
PROMOTION_WITNESS_TIMEOUT_PER_LOGICAL = 300
PROMOTION_WITNESS_TOTAL_TIMEOUT = 1800


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cterms(terms: list | None) -> tuple:
    return tuple(sorted(tuple(t) for t in (terms or [])))


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def pbb_tuple_key(row: dict) -> tuple:
    return (
        cterms(row.get("A_terms")), cterms(row.get("B_terms")),
        cterms(row.get("C_terms")), cterms(row.get("D_terms")),
        row["ell"], row["m"],
    )


def css_tuple_key(row: dict) -> tuple:
    return (
        cterms(row.get("A_terms")), cterms(row.get("B_terms")),
        (), (), row["ell"], row["m"],
    )


def load_core_digests(path: Path) -> set[str]:
    with open(path) as f:
        data = json.load(f)
    return {r["digest"] for r in data}


# ---------------------------------------------------------------------------
# Steps 1-2: reconstruct + recompute, tuple-level then digest-level aggregate
# ---------------------------------------------------------------------------


def group_raw_rows_by_tuple(sources: list[Path], key_fn) -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for path in sources:
        for row in load_jsonl(path):
            row = {**row, "_source": path.name}
            groups[key_fn(row)].append(row)
    return groups


def filter_commuting_tuples(tuple_groups: dict[tuple, list[dict]], is_pbb: bool) -> dict[tuple, dict]:
    """Build each unique tuple's code once; drop commutativity failures.

    Returns {tuple_key: {"code", "n", "k", "u", "rows"}}.
    """
    survivors: dict[tuple, dict] = {}
    for key, rows in tuple_groups.items():
        a, b, c, d, ell, m = key
        try:
            if is_pbb:
                code = build_pbb_code(ell, m, list(a), list(b), list(c) or None, list(d) or None)
                n, k = get_pbb_params_fast(code)
            else:
                code = build_bb_code(ell, m, list(a), list(b))
                n, k = get_code_params_fast(code)
        except ValueError:
            continue
        u = min(row["d"] for row in rows)
        survivors[key] = {"code": code, "n": n, "k": k, "u": u, "rows": rows}
    return survivors


def aggregate_by_digest(tuple_survivors: dict[tuple, dict], is_pbb: bool) -> dict[str, dict]:
    """Group tuple survivors by canonical digest; take min U; assert (n,k) agree."""
    digest_fn = canonical_digest_noncss if is_pbb else canonical_digest
    digest_groups: dict[str, list[tuple[tuple, dict]]] = defaultdict(list)
    for key, info in tuple_survivors.items():
        digest = digest_fn(info["code"])
        digest_groups[digest].append((key, info))

    classes: dict[str, dict] = {}
    for digest, entries in digest_groups.items():
        ns = {info["n"] for _, info in entries}
        ks = {info["k"] for _, info in entries}
        if len(ns) != 1 or len(ks) != 1:
            keys = [key for key, _ in entries]
            raise ValueError(
                f"digest {digest} has inconsistent (n,k) across colliding tuples: "
                f"n={ns} k={ks} tuple_keys={keys}"
            )
        n, k = ns.pop(), ks.pop()
        rep_key, rep_info = min(entries, key=lambda kv: (kv[1]["u"], kv[0]))
        classes[digest] = {
            "digest": digest,
            "n": n,
            "k": k,
            "u": min(info["u"] for _, info in entries),
            "representative_key": rep_key,
            "representative_code": rep_info["code"],
            "tuple_keys": [key for key, _ in entries],
            "num_tuples": len(entries),
            "rows": [row for _, info in entries for row in info["rows"]],
        }
    return classes


# ---------------------------------------------------------------------------
# Step 4: FOM-ceiling then connectivity screen
# ---------------------------------------------------------------------------


def ceiling_fom(n: int, k: int, u: int) -> float:
    return k * u * u / n


def screen_ceiling_and_connectivity(
    classes: dict[str, dict],
) -> tuple[dict[str, dict], dict[str, dict], list[dict]]:
    """Cheap FOM-ceiling prefilter, then connectivity (only on survivors).

    Order is a performance choice, not a semantic one: both are independent
    necessary conditions, so the final survivor set is the same either way
    -- it avoids running the O(n^3) GF(2) RREF connectivity check (via
    ``decompose``, the required full-RREF method -- NOT the fast
    translation-subgroup heuristic, which misses 2 known disconnected
    codes) on classes that the cheap ceiling check would
    have excluded anyway.

    Returns (ceiling_survivors, ceiling_and_connected_survivors, exclusions)
    so callers can check the two separate pinned checkpoints (747
    ceiling, then 681 connected) rather than only the combined final count.
    """
    ceiling_survivors: dict[str, dict] = {}
    connected_survivors: dict[str, dict] = {}
    exclusions: list[dict] = []
    for digest, c in classes.items():
        fom = ceiling_fom(c["n"], c["k"], c["u"])
        if fom < FOM_CEILING_MIN:
            exclusions.append({
                "digest": digest, "reason": "fom_ceiling",
                "n": c["n"], "k": c["k"], "u": c["u"], "fom_ceiling": fom,
            })
            continue
        ceiling_survivors[digest] = {**c, "fom_ceiling": fom}
        decomp = decompose(c["representative_code"])
        if not decomp.is_connected:
            exclusions.append({
                "digest": digest, "reason": "disconnected",
                "n": c["n"], "k": c["k"], "u": c["u"], "fom_ceiling": fom,
                "n_components": decomp.n_components,
                "component_sizes": decomp.component_sizes,
            })
            continue
        connected_survivors[digest] = ceiling_survivors[digest]
    return ceiling_survivors, connected_survivors, exclusions


# ---------------------------------------------------------------------------
# Step 3 + WS-B "family checks" (descriptive audit metadata, not a filter)
# ---------------------------------------------------------------------------


def classify_family(key: tuple) -> str:
    """Best-effort structural classification for the novelty audit trail.

    Purely descriptive metadata (CLAUDE.md's four named structural
    families) -- the actual novelty determination is the BLISS digest
    identity comparison against the frozen core, done separately.
    """
    a, b, c, d = key[0], key[1], key[2], key[3]
    if c or d:
        return "non_css_pbb"
    a_univariate_y = bool(a) and all(x == 0 for x, _ in a)
    b_univariate_x = bool(b) and all(y == 0 for _, y in b)
    if a_univariate_y and b_univariate_x:
        return "univariate_hgp"
    if len(a) == 3 and len(b) == 3:
        a_x = sum(1 for x, y in a if y == 0 and x != 0)
        a_y = sum(1 for x, y in a if x == 0 and y != 0)
        b_x = sum(1 for x, y in b if y == 0 and x != 0)
        b_y = sum(1 for x, y in b if x == 0 and y != 0)
        if (a_x, a_y, b_x, b_y) in {(1, 2, 2, 1), (2, 1, 1, 2)}:
            return "xy_swap"
    if 4 <= len(a) <= 6 or 4 <= len(b) <= 6:
        return "mixed_monomial"
    return "other"


def write_novelty_audit(classes: dict[str, dict], core_hash: str, is_pbb: bool, out_f) -> None:
    for digest, c in classes.items():
        families = sorted({classify_family(k) for k in c["tuple_keys"]})
        row = {
            "digest": digest,
            "code_kind": "pbb" if is_pbb else "css",
            "core_digest_set_sha256": core_hash,
            "family_checks": families,
            "relation_name": TANNER_EQUIVALENCE_RELATION,
            "relation_version": TANNER_EQUIVALENCE_RELATION_VERSION,
            "outcome": "new_to_v1_core",
        }
        out_f.write(json.dumps(row) + "\n")


# ---------------------------------------------------------------------------
# Step 6: CSS pre-verified promotions (evidence-aware routing + witness recovery)
# ---------------------------------------------------------------------------


def pick_milp_evidence(rows: list[dict]) -> dict | None:
    """Terminal validated evidence = any raw row carrying a milp_details dict.

    Returns the whole raw row (not just the sub-dict) since the row's own
    top-level ``d`` is the authoritative recorded distance -- never
    ``milp_details["d_x"]``/``["d_z"]`` directly (those are presentation
    details of *how* d was computed, not necessarily equal to it e.g. when
    ``d_x_computed`` is False). Prefers an ``exact:true`` row over an
    incumbent one when both exist.
    """
    evidenced = [r for r in rows if r.get("milp_details") is not None]
    if not evidenced:
        return None
    exact = [r for r in evidenced if r["milp_details"].get("exact")]
    return exact[0] if exact else evidenced[0]


@dataclass
class PromotionResult:
    row: dict
    fresh_d: int
    recorded_exact: bool


def recover_promotion_witness(digest: str, c: dict, evidence_row: dict) -> PromotionResult:
    """Recover + validate a witness at the recorded exact/incumbent value.

    Uses ``early_stop`` at the recorded value: this is a bounded feasibility
    check ("does a logical of this weight or better exist"), never a fresh
    optimality proof -- promotions enter without rerunning
    optimality. Because ``early_stop`` makes the search stop at the first
    logical found with weight <= early_stop, a successful fresh_d can only
    come back <= recorded_d, never >.

    A row recorded as exact requires fresh_d == recorded_d exactly (any
    mismatch means the historical "exact" claim was wrong -- a real problem,
    not a case to silently accept). A row recorded as incumbent accepts any
    fresh_d <= recorded_d (finding something tighter is a legitimate
    improvement, not a failure).
    """
    recorded_d = evidence_row["d"]
    recorded_exact = bool(evidence_row["milp_details"].get("exact"))
    code = c["representative_code"]
    d, details = compute_distance_milp(
        code,
        timeout_per_logical=PROMOTION_WITNESS_TIMEOUT_PER_LOGICAL,
        total_timeout=PROMOTION_WITNESS_TOTAL_TIMEOUT,
        early_stop=recorded_d,
        capture_witness=True,
    )
    if details.get("bound_kind") == "none" or details.get("witness") is None:
        raise RuntimeError(
            f"promotion witness recovery failed for digest {digest}: "
            f"no incumbent found at early_stop={recorded_d} "
            f"(details={details})"
        )
    wx = details["witness"]["x"]
    wz = details["witness"]["z"]
    accepted, reason = validate_witness(code, wx, wz, d)
    if not accepted:
        raise RuntimeError(
            f"promotion witness rejected for digest {digest}: {reason} "
            f"(recorded_d={recorded_d}, fresh_d={d})"
        )
    if recorded_exact and d != recorded_d:
        raise RuntimeError(
            f"promotion witness contradicts recorded exact value for digest {digest}: "
            f"recorded_d={recorded_d} (exact) but fresh validated witness has weight {d}"
        )
    if d > recorded_d:
        raise RuntimeError(
            f"promotion witness weight {d} exceeds recorded_d={recorded_d} for digest "
            f"{digest} -- should be unreachable given early_stop semantics"
        )
    key = c["representative_key"]
    row = {
        "digest": digest,
        "ell": key[4], "m": key[5],
        "A_terms": list(key[0]), "B_terms": list(key[1]),
        "C_terms": [], "D_terms": [],
        "n": c["n"], "k": c["k"],
        "num_tuples_in_class": c["num_tuples"],
        "recorded_d": recorded_d,
        "recorded_exact": recorded_exact,
        "d": d,
        "fom_ceiling": c["fom_ceiling"],
        "witness": {"x": wx, "z": wz},
        "witness_validator_reason": reason,
        "milp_evidence_source": evidence_row["milp_details"],
    }
    return PromotionResult(row=row, fresh_d=d, recorded_exact=recorded_exact)


# ---------------------------------------------------------------------------
# Diagnostic: can each FOM-ceiling exclusion be witnessed at weight <= U?
# ---------------------------------------------------------------------------

DIAG_CHEAP = "cheaply_witnessed"
DIAG_NEEDS_MILP = "bounded_milp_required"
DIAG_ERROR = "construction_validation_error"


def _representation(key: tuple, is_pbb: bool) -> dict:
    """The exact (A, B, C, D) tuple the witness coordinates refer to."""
    return {
        "code_kind": "pbb" if is_pbb else "css",
        "ell": key[4], "m": key[5],
        "A_terms": [list(t) for t in key[0]], "B_terms": [list(t) for t in key[1]],
        "C_terms": [list(t) for t in key[2]], "D_terms": [list(t) for t in key[3]],
    }


def diagnose_exclusion_witness(digest: str, c: dict, is_pbb: bool) -> dict:
    """Gaussian-elimination pass only: one cheap logical, validated, vs U.

    Never assigns "unresolved" -- a cheap logical heavier than U only means
    bounded MILP recovery (``recover_bounded_witness_*``) is required.
    """
    u = c["u"]
    row = {"digest": digest, **_representation(c["representative_key"], is_pbb),
           "n": c["n"], "k": c["k"], "u": u, "fom_ceiling": ceiling_fom(c["n"], c["k"], u)}
    code = c["representative_code"]
    try:
        if is_pbb:
            weight, wx, wz = symplectic_weight_witness_pbb(code)
        else:
            weight, _, _, wx, wz = symplectic_weight_bound(code, return_witness=True)
        if wx is None:
            return {**row, "bucket": DIAG_ERROR, "error": "no_logicals"}
        weight = int(weight)
        accepted, reason = validate_witness(code, wx, wz, weight)
    except Exception as e:  # construction/validation failures are a bucket, not a crash
        return {**row, "bucket": DIAG_ERROR, "error": f"{type(e).__name__}: {e}"}
    row.update({"cheap_weight": weight, "validator_reason": reason})
    if not accepted:
        return {**row, "bucket": DIAG_ERROR, "error": f"witness_rejected:{reason}"}
    return {**row, "bucket": DIAG_CHEAP if weight <= u else DIAG_NEEDS_MILP}


def run_exclusion_diagnosis(
    pbb_classes: dict[str, dict], css_classes: dict[str, dict],
    exclusions: list[dict], *, milp_sample: int, milp_timeout_per_logical: int,
    milp_total_timeout: int, out_path: Path,
) -> dict:
    """Bucket every FOM-ceiling exclusion; optionally time bounded recovery
    on a deterministic sample of the MILP-required bucket. Writes only the
    diagnostic report at ``out_path``."""
    rows = []
    for ex in sorted(exclusions, key=lambda r: r["digest"]):
        if ex["reason"] != "fom_ceiling":
            continue
        is_pbb = ex["digest"] in pbb_classes
        c = (pbb_classes if is_pbb else css_classes)[ex["digest"]]
        rows.append(diagnose_exclusion_witness(ex["digest"], c, is_pbb))
        if len(rows) % 500 == 0:
            print(f"  diagnosed {len(rows)} ...", flush=True)

    # Stratified by kind (up to ``milp_sample`` each): CSS rows are few but
    # larger, so a digest-order prefix would under-sample the costly tail.
    needs_milp = [r for r in rows if r["bucket"] == DIAG_NEEDS_MILP]
    to_sample = [r for kind in ("pbb", "css")
                 for r in [x for x in needs_milp if x["code_kind"] == kind][:milp_sample]]
    sample = []
    for r in to_sample:
        classes = pbb_classes if r["code_kind"] == "pbb" else css_classes
        recover = recover_bounded_witness_pbb if r["code_kind"] == "pbb" else recover_bounded_witness_css
        ev = recover(classes[r["digest"]]["representative_code"], r["u"],
                     timeout_per_logical=milp_timeout_per_logical,
                     total_timeout=milp_total_timeout)
        sample.append({"digest": r["digest"], "code_kind": r["code_kind"], "n": r["n"],
                       "u": r["u"], "solver_status": ev.solver_status, "weight": ev.weight,
                       "time_s": ev.timing.get("time_s")})
        print(f"  bounded MILP {r['digest'][:16]}... n={r['n']} U={r['u']} "
              f"-> {ev.solver_status} w={ev.weight} ({ev.timing.get('time_s', 0):.1f}s)", flush=True)

    def counts(rs):
        out = {b: 0 for b in (DIAG_CHEAP, DIAG_NEEDS_MILP, DIAG_ERROR)}
        for r in rs:
            out[r["bucket"]] += 1
        return out

    summary = {
        "total_fom_ceiling_exclusions": len(rows),
        "buckets": counts(rows),
        "buckets_by_kind": {
            kind: counts([r for r in rows if r["code_kind"] == kind]) for kind in ("pbb", "css")
        },
        "bounded_milp_sample": {
            "size": len(sample),
            "timeout_per_logical": milp_timeout_per_logical,
            "total_timeout": milp_total_timeout,
            "statuses": {s: sum(1 for x in sample if x["solver_status"] == s)
                         for s in sorted({x["solver_status"] for x in sample})},
            "total_time_s": sum(x["time_s"] or 0 for x in sample),
            "rows": sample,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"schema_version": "exclusion-witness-diagnosis-v1",
                   "authoritative": False, "summary": summary, "rows": rows}, f, indent=2)
        f.write("\n")
    return summary


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def carry_exclusion_witnesses(new_rows: list[dict], prior_rows: list[dict]) -> list[dict]:
    """Keep the step-5 witness fields (``witness_exclusions.py --apply``)
    across a re-run of this script, so a rebuild never silently drops them.

    A prior witness is carried only onto a fom_ceiling row with the same
    digest and (n, k, U); a mismatch means the cohort changed, and aborts.
    The same holds for the qubit-partition fields of a disconnected row
    (``witness_disconnected_exclusions.py --apply``).
    """
    from witness_disconnected_exclusions import PARTITION_FIELDS
    from witness_exclusions import WITNESS_FIELDS

    carried = {"fom_ceiling": ("witness_status", WITNESS_FIELDS, "witness_exclusions.py"),
               "disconnected": ("qubit_partition", PARTITION_FIELDS, "witness_disconnected_exclusions.py")}
    prior = {r["digest"]: r for r in prior_rows}
    out = []
    for row in new_rows:
        p = prior.get(row["digest"])
        marker, fields, script = carried[row["reason"]]
        if p is not None and p["reason"] == row["reason"] and marker in p:
            if (p["n"], p["k"], p["u"]) != (row["n"], row["k"], row["u"]):
                raise ValueError(
                    f"exclusion {row['digest']} changed (n,k,U) since it was witnessed; "
                    f"re-run scripts/{script} instead of carrying a stale witness"
                )
            row = {**row, **{key: p[key] for key in fields}}
        out.append(row)
    return out


def build_pool(sources: list[Path], key_fn, is_pbb: bool, funnel: dict[str, Any]) -> dict[str, dict]:
    raw_count = sum(len(load_jsonl(p)) for p in sources)
    funnel["raw"] = raw_count

    tuple_groups = group_raw_rows_by_tuple(sources, key_fn)
    funnel["tuple_dedup"] = len(tuple_groups)

    tuple_survivors = filter_commuting_tuples(tuple_groups, is_pbb)
    funnel["commutativity_survivors"] = len(tuple_survivors)

    classes = aggregate_by_digest(tuple_survivors, is_pbb)
    funnel["digest_dedup"] = len(classes)
    return classes


def main() -> None:
    parser = argparse.ArgumentParser(description="WS-A scope freeze: build the frozen WS0 candidate cohort")
    parser.add_argument("--check-only", action="store_true", help="Validate funnel counts, write nothing")
    parser.add_argument("--skip-promotion-witness", action="store_true",
                         help="Skip step-6 MILP witness recovery (writes an empty promotions file)")
    parser.add_argument("--diagnose-exclusion-witnesses", action="store_true",
                        help="Bucket every FOM-ceiling exclusion by witnessability at weight <= U; "
                             "writes only a diagnostic report, never authoritative scope files")
    parser.add_argument("--diagnose-milp-sample", type=int, default=0,
                        help="With --diagnose-exclusion-witnesses: time bounded MILP recovery on "
                             "this many MILP-required rows per code kind (cost estimate)")
    parser.add_argument("--diagnose-milp-timeout-per-logical", type=int, default=60)
    parser.add_argument("--diagnose-milp-total-timeout", type=int, default=600)
    parser.add_argument("--diagnose-output", type=Path, default=OUT_EXCLUSION_DIAGNOSIS)
    args = parser.parse_args()

    print("=== PBB pool ===")
    pbb_funnel: dict[str, Any] = {}
    pbb_classes = build_pool(PBB_SOURCES, pbb_tuple_key, is_pbb=True, funnel=pbb_funnel)
    for k, v in pbb_funnel.items():
        print(f"  {k}: {v}")
    if pbb_funnel["raw"] != EXPECTED_PBB_RAW:
        raise ValueError(f"PBB raw count {pbb_funnel['raw']} != expected {EXPECTED_PBB_RAW}")
    if pbb_funnel["tuple_dedup"] != EXPECTED_PBB_TUPLE_DEDUP:
        raise ValueError(f"PBB tuple-dedup count {pbb_funnel['tuple_dedup']} != expected {EXPECTED_PBB_TUPLE_DEDUP}")
    if pbb_funnel["commutativity_survivors"] != pbb_funnel["tuple_dedup"]:
        raise ValueError(
            f"PBB commutativity-survivor count {pbb_funnel['commutativity_survivors']} != "
            f"tuple-dedup count {pbb_funnel['tuple_dedup']} -- the campaign generator is "
            f"expected to have already enforced commutativity on every persisted row, so "
            f"any drop here means the raw-pool composition has changed since the funnel was "
            f"pinned and its pinned funnel numbers need re-deriving, not blindly trusting"
        )
    if pbb_funnel["digest_dedup"] != EXPECTED_PBB_DIGEST_DEDUP:
        raise ValueError(f"PBB digest-dedup count {pbb_funnel['digest_dedup']} != expected {EXPECTED_PBB_DIGEST_DEDUP}")

    print("\n=== CSS pool ===")
    css_funnel: dict[str, Any] = {}
    css_classes = build_pool(CSS_SOURCES, css_tuple_key, is_pbb=False, funnel=css_funnel)
    for k, v in css_funnel.items():
        print(f"  {k}: {v}")

    core_pbb = load_core_digests(CORE_PBB_PATH)
    core_css = load_core_digests(CORE_CSS_PATH)
    core_pbb_hash = _sha256_file(CORE_PBB_PATH)
    core_css_hash = _sha256_file(CORE_CSS_PATH)

    pbb_absent_core = {d: c for d, c in pbb_classes.items() if d not in core_pbb}
    css_absent_core = {d: c for d, c in css_classes.items() if d not in core_css}
    print(f"\nPBB absent-from-core: {len(pbb_absent_core)}")
    print(f"CSS absent-from-core: {len(css_absent_core)}")
    if len(pbb_absent_core) != EXPECTED_PBB_ABSENT_CORE:
        raise ValueError(f"PBB absent-core count {len(pbb_absent_core)} != expected {EXPECTED_PBB_ABSENT_CORE}")

    pbb_ceiling, pbb_survivors, pbb_exclusions = screen_ceiling_and_connectivity(pbb_absent_core)
    css_ceiling, css_survivors, css_exclusions = screen_ceiling_and_connectivity(css_absent_core)
    print(f"\nPBB FOM-ceiling survivors: {len(pbb_ceiling)}")
    print(f"PBB ceiling+connected survivors: {len(pbb_survivors)}")
    print(f"CSS FOM-ceiling survivors: {len(css_ceiling)}")
    print(f"CSS ceiling+connected survivors: {len(css_survivors)}")

    if len(pbb_ceiling) != EXPECTED_PBB_CEILING:
        raise ValueError(f"PBB FOM-ceiling survivor count {len(pbb_ceiling)} != expected {EXPECTED_PBB_CEILING}")
    if len(pbb_survivors) != EXPECTED_PBB_CEILING_CONNECTED:
        raise ValueError(
            f"PBB ceiling+connected survivor count {len(pbb_survivors)} "
            f"!= expected {EXPECTED_PBB_CEILING_CONNECTED}"
        )
    u_ge_5 = sum(1 for c in pbb_survivors.values() if c["u"] >= 5)
    u_eq_4 = sum(1 for c in pbb_survivors.values() if c["u"] == 4)
    print(f"  split: U>=5: {u_ge_5}  U==4: {u_eq_4}")
    if u_ge_5 != EXPECTED_PBB_U_GE_5 or u_eq_4 != EXPECTED_PBB_U_EQ_4:
        raise ValueError(
            f"PBB U-split ({u_ge_5}, {u_eq_4}) != expected "
            f"({EXPECTED_PBB_U_GE_5}, {EXPECTED_PBB_U_EQ_4})"
        )

    # Step 6: CSS evidence-aware routing among ceiling+connected survivors.
    css_promotion_candidates: dict[str, dict] = {}
    css_pool_candidates: dict[str, dict] = {}
    for digest, c in css_survivors.items():
        evidence = pick_milp_evidence(c["rows"])
        if evidence is not None:
            css_promotion_candidates[digest] = {**c, "evidence": evidence}
        else:
            css_pool_candidates[digest] = c

    print(f"\nCSS promotion candidates (terminal MILP evidence): {len(css_promotion_candidates)}")
    print(f"CSS WS0 candidates (no terminal evidence): {len(css_pool_candidates)}")
    if len(css_promotion_candidates) != EXPECTED_CSS_PROMOTIONS:
        raise ValueError(
            f"CSS promotion-candidate count {len(css_promotion_candidates)} "
            f"!= expected {EXPECTED_CSS_PROMOTIONS}"
        )
    if len(css_pool_candidates) != EXPECTED_CSS_CANDIDATES:
        raise ValueError(
            f"CSS WS0-candidate count {len(css_pool_candidates)} != expected {EXPECTED_CSS_CANDIDATES}"
        )

    if args.check_only:
        print("\n--check-only: funnel counts validated, no files written.")
        return

    if args.diagnose_exclusion_witnesses:
        print("\n=== Diagnosing FOM-ceiling exclusion witnesses ===")
        summary = run_exclusion_diagnosis(
            pbb_absent_core, css_absent_core, pbb_exclusions + css_exclusions,
            milp_sample=args.diagnose_milp_sample,
            milp_timeout_per_logical=args.diagnose_milp_timeout_per_logical,
            milp_total_timeout=args.diagnose_milp_total_timeout,
            out_path=args.diagnose_output,
        )
        print(json.dumps({k: v for k, v in summary.items() if k != "bounded_milp_sample"}, indent=2))
        bm = summary["bounded_milp_sample"]
        print(f"bounded MILP sample: {bm['size']} rows, {bm['statuses']}, {bm['total_time_s']:.1f}s")
        print(f"Wrote diagnostic report {args.diagnose_output} (no authoritative files written)")
        return

    # --- Step 6 continued: recover + validate a witness for every promotion.
    promotion_rows: list[dict] = []
    if not args.skip_promotion_witness:
        n_exact, n_incumbent = 0, 0
        for digest, c in css_promotion_candidates.items():
            result = recover_promotion_witness(digest, c, c["evidence"])
            promotion_rows.append(result.row)
            if result.recorded_exact:
                n_exact += 1
            else:
                n_incumbent += 1
            print(f"  promoted {digest[:16]}...  d={result.fresh_d}  exact={result.recorded_exact}")
        print(f"\nPromotions: {len(promotion_rows)} ({n_exact} exact, {n_incumbent} incumbent)")
        if n_exact != EXPECTED_CSS_PROMOTIONS_EXACT or n_incumbent != EXPECTED_CSS_PROMOTIONS_INCUMBENT:
            raise ValueError(
                f"CSS promotion exact/incumbent split ({n_exact}, {n_incumbent}) != expected "
                f"({EXPECTED_CSS_PROMOTIONS_EXACT}, {EXPECTED_CSS_PROMOTIONS_INCUMBENT})"
            )

    # --- Write outputs ---
    OUT_POOL.parent.mkdir(parents=True, exist_ok=True)

    with open(OUT_POOL, "w") as f:
        pool_rows = []
        for digest, c in sorted(pbb_survivors.items()):
            key = c["representative_key"]
            pool_rows.append({
                "digest": digest, "code_kind": "pbb",
                "ell": key[4], "m": key[5],
                "A_terms": list(key[0]), "B_terms": list(key[1]),
                "C_terms": list(key[2]), "D_terms": list(key[3]),
                "n": c["n"], "k": c["k"], "u": c["u"], "fom_ceiling": c["fom_ceiling"],
                "num_tuples_in_class": c["num_tuples"],
            })
        for digest, c in sorted(css_pool_candidates.items()):
            key = c["representative_key"]
            pool_rows.append({
                "digest": digest, "code_kind": "css",
                "ell": key[4], "m": key[5],
                "A_terms": list(key[0]), "B_terms": list(key[1]),
                "C_terms": [], "D_terms": [],
                "n": c["n"], "k": c["k"], "u": c["u"], "fom_ceiling": c["fom_ceiling"],
                "num_tuples_in_class": c["num_tuples"],
            })
        # One global digest order across both code kinds, like every other
        # scope artifact (sorting each kind on its own leaves an inversion
        # at the PBB/CSS boundary).
        pool_rows.sort(key=lambda r: r["digest"])
        for row in pool_rows:
            f.write(json.dumps(row) + "\n")
    print(f"\nWrote {len(pool_rows)} rows to {OUT_POOL}")

    with open(OUT_PROMOTIONS, "w") as f:
        for row in sorted(promotion_rows, key=lambda r: r["digest"]):
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(promotion_rows)} rows to {OUT_PROMOTIONS}")

    exclusion_rows = carry_exclusion_witnesses(
        sorted(pbb_exclusions + css_exclusions, key=lambda r: r["digest"]),
        load_jsonl(OUT_EXCLUSIONS) if OUT_EXCLUSIONS.exists() else [],
    )
    with open(OUT_EXCLUSIONS, "w") as f:
        for row in exclusion_rows:
            f.write(json.dumps(row) + "\n")
    print(f"Wrote {len(pbb_exclusions) + len(css_exclusions)} rows to {OUT_EXCLUSIONS}")

    with open(OUT_NOVELTY_AUDIT, "w") as f:
        write_novelty_audit(pbb_absent_core, core_pbb_hash, is_pbb=True, out_f=f)
        write_novelty_audit(css_absent_core, core_css_hash, is_pbb=False, out_f=f)
    print(f"Wrote {len(pbb_absent_core) + len(css_absent_core)} rows to {OUT_NOVELTY_AUDIT}")

    scope = {
        "schema_version": SCHEMA_VERSION,
        "sources": {
            "pbb": [{"path": str(p.relative_to(REPO_ROOT)), "sha256": _sha256_file(p)} for p in PBB_SOURCES],
            "css": [{"path": str(p.relative_to(REPO_ROOT)), "sha256": _sha256_file(p)} for p in CSS_SOURCES],
        },
        "core": {
            "pbb": {"path": str(CORE_PBB_PATH.relative_to(REPO_ROOT)), "sha256": core_pbb_hash, "count": len(core_pbb)},
            "css": {"path": str(CORE_CSS_PATH.relative_to(REPO_ROOT)), "sha256": core_css_hash, "count": len(core_css)},
        },
        "funnel": {"pbb": pbb_funnel, "css": css_funnel},
        "absent_core": {"pbb": len(pbb_absent_core), "css": len(css_absent_core)},
        "ceiling_connected": {
            "pbb": {"total": len(pbb_survivors), "u_ge_5": u_ge_5, "u_eq_4": u_eq_4},
            "css": {"total": len(css_survivors)},
        },
        "css_routing": {
            "promotions": len(css_promotion_candidates),
            "ws0_candidates": len(css_pool_candidates),
        },
        "candidate_pool_size": len(pool_rows),
        "recoverability_limitation": (
            "Raw source rows do not persist explicit logical-operator witnesses; "
            "every accepted weight in this pipeline's outputs is either (a) an "
            "aggregate historical upper bound U with no persisted witness "
            "(candidate_pool.jsonl entries, verified downstream by WS0), or "
            "(b) a freshly regenerated and independently validated witness "
            "(preverified_css_promotions.jsonl)."
        ),
    }
    with open(OUT_SCOPE, "w") as f:
        json.dump(scope, f, indent=2)
    print(f"Wrote {OUT_SCOPE}")


if __name__ == "__main__":
    main()

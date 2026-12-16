"""Build results/catalogue_manifest.json (WS-C).

One row per canonical-digest-distinct BLISS-equivalence class across the
published CSS (99 classes / 225 representations) and PBB (368 classes / 368
representations) catalogues, with a normalized distance-provenance vocabulary
(``distance_certainty`` in {exact, upper_bound, reported}, ``distance_method``
in {milp, milp_audit, low_weight_exhaustive, structural, exact_w6, bposd,
legacy_table}) so downstream tooling (the connectivity audit, the manuscript
impact report) never has to re-derive it from five different raw source
schemas.

CSS distance evidence is joined in strict source precedence:
    1. results/milp_optimality_audit_v2.json (re-audited, all logicals
       checked for optimality) -- wins unconditionally for the 4 digests it
       covers, even when campaign4 also covers them.
    2. results/campaign4_milp_verified.jsonl + results/campaign4_reverified.jsonl,
       joined by recomputed canonical_digest (not by (ell, m) presentation,
       since the same class can appear under multiple presentations).
    3. results/milp_reported_css_audit.jsonl (scripts/milp_audit_reported_css.py:
       per-logical MILP re-audit of the 32 Campaign 1-3 classes the first two
       sources do not cover), joined by its recomputed canonical_digest.
    4. results/css_catalog_universe.json's own reported d/fom, labeled
       distance_certainty="reported", distance_method="legacy_table". With
       source 3 in place no core class falls through to this fallback.

This precedence, and the stage/method classification rule for campaign4 rows,
were both validated against the real 99-class core: sources 1-2 give 45 exact
[34 milp + 8 low_weight_exhaustive + 3 milp_audit] and 22 upper_bound [17 milp
+ 5 structural]; source 3 adds 32 exact [milp_audit], for 77 exact, 22
upper_bound, 0 reported.

PBB distance provenance is a clean 1:1 digest join against
results/campaign7_publication_merged.jsonl (already one row per class) --
d_method is normalized per a fixed table (see _normalize_pbb_method).

``is_bravyi_rediscovery`` is computed by comparing each CSS class's digest
against the 3 hardcoded baseline codes in tests/verify_bravyi_codes.py
(BRAVYI_CODES), not by trusting any pre-existing label -- exactly 2 of 99
match, resolving the "97 novel CSS classes" count. PBB has no analogous
check: canonical_digest and canonical_digest_noncss are different digest
namespaces over different graph colorings, and all 368 published PBB codes
are already pre-vetted as genuinely non-CSS (evaluation/clifford_equivalence.py).

Every record also carries the separate evidence fields ``exact_distance``,
``upper_bound``, ``rigorous_lower_bound`` (non-null only for exact rows: no
source here proves a lower bound short of exactness) and
``reported_distance`` (the source's own historical claim, never certified by
itself). A ceiling (``upper_bound``) must never be read as a distance floor.

--final runs WS-D gates 1, 2, 4 (scripts/verify_ws0_gates.py) before it
builds, revalidates every extension witness with the common validator,
requires every non-promoted WS0 candidate to be terminal unresolved /
permanent_error (excluded from the catalogue, counted in ``counts``), runs
gate 3 (the LC audit must cover exactly its PBB records), and writes
atomically. The LC audit needs the PBB records first, so --lc-input builds
the same records without gate 3 into results/catalogue_manifest.lc_input.json
(mode ``final_pending_lc``, never authoritative).

Usage:
    uv run python scripts/build_catalogue_manifest.py --core-only
    uv run python scripts/build_catalogue_manifest.py --core-only --check-only
    uv run python scripts/build_catalogue_manifest.py --lc-input
    uv run python scripts/run_lc_analysis.py --manifest results/catalogue_manifest.lc_input.json
    uv run python scripts/build_catalogue_manifest.py --final
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA_VERSION = "catalogue-manifest-v1"

CSS_UNIVERSE_PATH = REPO_ROOT / "results/css_catalog_universe.json"
CSS_LABEL_MAP_PATH = REPO_ROOT / "results/css_label_map_v1.json"
PBB_LABEL_MAP_PATH = REPO_ROOT / "results/pbb_label_map_v1.json"
AUDIT_V2_PATH = REPO_ROOT / "results/milp_optimality_audit_v2.json"
REPORTED_CSS_AUDIT_PATH = REPO_ROOT / "results/milp_reported_css_audit.jsonl"
CAMPAIGN4_PATH = REPO_ROOT / "results/campaign4_milp_verified.jsonl"
CAMPAIGN4_REVERIFIED_PATH = REPO_ROOT / "results/campaign4_reverified.jsonl"
CAMPAIGN7_PATH = REPO_ROOT / "results/campaign7_publication_merged.jsonl"
BRAVYI_SOURCE_PATH = REPO_ROOT / "tests/verify_bravyi_codes.py"
LEGACY_HASH_COMPAT_PATH = REPO_ROOT / "results/legacy_hash_compat.json"

EXTENSION_VERIFIED_PATH = REPO_ROOT / "results/verified_extension.jsonl"
EXTENSION_PROMOTIONS_PATH = REPO_ROOT / "results/preverified_css_promotions.jsonl"
CANDIDATE_SCOPE_PATH = REPO_ROOT / "results/candidate_scope.json"
VERIFICATION_SUMMARY_PATH = REPO_ROOT / "results/verification_summary.json"
VERIFICATION_LEDGER_PATH = REPO_ROOT / "results/verification_ledger.jsonl"
CANDIDATE_POOL_PATH = REPO_ROOT / "results/candidate_pool.jsonl"
NOVELTY_AUDIT_PATH = REPO_ROOT / "results/extension_novelty_audit.jsonl"
EXTENSION_PROVENANCE_PATH = REPO_ROOT / "results/extension_provenance.json"
SHARD_INDEX_PATH = REPO_ROOT / "results/verification_attempts_index.json"

OUTPUT_PATH = REPO_ROOT / "results/catalogue_manifest.json"
LC_INPUT_PATH = REPO_ROOT / "results/catalogue_manifest.lc_input.json"

EXPECTED_CSS_CLASSES = 99
EXPECTED_CSS_NOVEL = 97
EXPECTED_PBB_CLASSES = 368
EXPECTED_STRUCTURAL_WITNESSES = 5

CORE_SOURCE_FILES = [
    CSS_UNIVERSE_PATH, CSS_LABEL_MAP_PATH, PBB_LABEL_MAP_PATH, AUDIT_V2_PATH,
    REPORTED_CSS_AUDIT_PATH,
    CAMPAIGN4_PATH, CAMPAIGN4_REVERIFIED_PATH, CAMPAIGN7_PATH, BRAVYI_SOURCE_PATH,
    LEGACY_HASH_COMPAT_PATH,
]

EXPECTED_REPORTED_CSS_AUDIT_CLASSES = 32

EXTENSION_SOURCE_FILES = [
    EXTENSION_VERIFIED_PATH, EXTENSION_PROMOTIONS_PATH,
    CANDIDATE_SCOPE_PATH, VERIFICATION_SUMMARY_PATH, VERIFICATION_LEDGER_PATH,
    CANDIDATE_POOL_PATH, NOVELTY_AUDIT_PATH, EXTENSION_PROVENANCE_PATH, SHARD_INDEX_PATH,
]

# Raw evidence-function names WS0 (scripts/verify_candidate_pool.py) records in
# selected_evidence["method"] -> the manifest's normalized distance_method
# vocabulary: the MILP primaries (Hamming-weight for CSS, symplectic for PBB)
# and the BP-OSD fallbacks WS0 may select when MILP is not exact. An
# unrecognized method fails closed rather than being silently mislabeled.
EXTENSION_METHOD_MAP = {
    "compute_distance_milp_evidence": "milp",
    "compute_distance_milp_symplectic_evidence": "milp",
    "run_css_bposd_150k_evidence": "bposd",
    "estimate_distance_noncss_evidence": "bposd",
}

# WS0 terminal states that keep a candidate out of the catalogue. A candidate
# in neither the extension nor one of these states fails the build.
NON_PROMOTED_TERMINAL_STATES = ("unresolved", "permanent_error")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_files_block(paths: list[Path]) -> dict[str, str]:
    return {str(p.relative_to(REPO_ROOT)): _sha256_file(p) for p in paths}


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _cterms(terms) -> tuple:
    return tuple(sorted(tuple(t) for t in (terms or [])))


def _validate_reported_css_audit(records: list[dict], expected_digests: set[str]) -> None:
    """Fail closed before audit rows can promote a reported distance to exact."""
    if len(records) != EXPECTED_REPORTED_CSS_AUDIT_CLASSES:
        raise ValueError(
            f"expected {EXPECTED_REPORTED_CSS_AUDIT_CLASSES} reported-CSS audit rows, "
            f"got {len(records)}"
        )
    digests = [rec.get("canonical_digest") for rec in records]
    if len(set(digests)) != len(digests):
        raise ValueError("duplicate canonical_digest in reported-CSS audit")
    if set(digests) != expected_digests:
        missing = sorted(expected_digests - set(digests))
        extra = sorted(set(digests) - expected_digests)
        raise ValueError(
            f"reported-CSS audit domain mismatch: missing={missing[:3]}, extra={extra[:3]}"
        )

    for rec in records:
        code_id = rec.get("code_id", rec["canonical_digest"][:12])
        if rec.get("schema_version") != "milp-reported-css-audit-v1":
            raise ValueError(f"{code_id}: invalid reported-CSS audit schema")
        if rec.get("distance_certainty") != "exact" or rec.get("distance_method") != "milp_audit":
            raise ValueError(f"{code_id}: reported-CSS audit is not exact/milp_audit")
        d = rec.get("d")
        k = rec.get("k")
        if not isinstance(d, int) or d <= 0 or not isinstance(k, int) or k <= 0:
            raise ValueError(f"{code_id}: invalid d or k in reported-CSS audit")
        if rec.get("n") != 2 * rec.get("ell", 0) * rec.get("m", 0):
            raise ValueError(f"{code_id}: n != 2*ell*m in reported-CSS audit")

        z_rows = rec.get("z_logicals")
        x_rows = rec.get("x_logicals")
        if not isinstance(z_rows, list) or not isinstance(x_rows, list):
            raise ValueError(f"{code_id}: missing per-logical audit rows")
        logical_rows = [("z", row) for row in z_rows] + [("x", row) for row in x_rows]
        if len(logical_rows) != 2 * k or rec.get("logicals_total") != 2 * k:
            raise ValueError(f"{code_id}: reported-CSS audit must contain exactly 2k logicals")
        for side, rows in (("z", z_rows), ("x", x_rows)):
            if [row.get("idx") for row in rows] != list(range(k)):
                raise ValueError(f"{code_id}: non-contiguous {side}-logical indices")

        weights = [row.get("weight") for _, row in logical_rows if row.get("weight") is not None]
        if not weights or min(weights) != d:
            raise ValueError(f"{code_id}: d does not equal the minimum retained logical weight")
        if rec.get("d_z") != min(row["weight"] for row in z_rows if row.get("weight") is not None):
            raise ValueError(f"{code_id}: inconsistent d_z")
        if rec.get("d_x") != min(row["weight"] for row in x_rows if row.get("weight") is not None):
            raise ValueError(f"{code_id}: inconsistent d_x")
        if rec.get("match_reported") is not True or rec.get("reported_d") != d:
            raise ValueError(f"{code_id}: audited distance does not match the reported distance")

        unresolved = {
            (side, row["idx"])
            for side, row in logical_rows
            if row.get("weight") is None or row.get("optimal") is not True
        }
        if rec.get("all_optimal") is True:
            if unresolved:
                raise ValueError(f"{code_id}: all_optimal row contains unresolved logicals")
        else:
            gap = rec.get("gap_closure")
            solves = gap.get("solves") if isinstance(gap, dict) else None
            if not isinstance(solves, list) or not solves:
                raise ValueError(f"{code_id}: exact non-optimal row lacks gap-closure solves")
            solved_keys = {(s["side"], s["idx"]) for s in solves}
            if solved_keys != unresolved:
                raise ValueError(
                    f"{code_id}: gap-closure solves {sorted(solved_keys)} != "
                    f"unresolved logicals {sorted(unresolved)}"
                )
            if not all(s.get("proven_infeasible") for s in solves):
                raise ValueError(f"{code_id}: gap closure has an unproven solve")
            if rec.get("gap_closure", {}).get("timeout") is None:
                raise ValueError(f"{code_id}: gap closure missing its timeout")
            for s in solves:
                if s.get("weight_cap") != d - 1:
                    raise ValueError(f"{code_id}: gap-closure weight_cap != d-1")


# ---------------------------------------------------------------------------
# CSS core ingestion
# ---------------------------------------------------------------------------

def load_css_core() -> dict[str, dict]:
    """Group the 225 css_catalog_universe.json representations into 99
    canonical-digest classes, matching results/css_label_map_v1.json."""
    from evaluation.bb_code import build_bb_code
    from evaluation.tanner_equivalence import canonical_digest

    rows = json.loads(CSS_UNIVERSE_PATH.read_text())
    label_map = {r["digest"]: r for r in json.loads(CSS_LABEL_MAP_PATH.read_text())}

    by_digest: dict[str, list[dict]] = defaultdict(list)
    for idx, row in enumerate(rows):
        A = [tuple(t) for t in row["A"]]
        B = [tuple(t) for t in row["B"]]
        code = build_bb_code(row["ell"], row["m"], A, B)
        if code.num_qudits != row["n"] or code.dimension != row["k"]:
            raise ValueError(
                f"css row {idx} ({row['table']} {row['cl']}): recomputed (n,k)="
                f"({code.num_qudits},{code.dimension}) != stored ({row['n']},{row['k']})"
            )
        digest = canonical_digest(code)
        by_digest[digest].append({**row, "_source_row": idx, "_A": A, "_B": B})

    if len(by_digest) != EXPECTED_CSS_CLASSES:
        raise ValueError(f"expected {EXPECTED_CSS_CLASSES} CSS classes, got {len(by_digest)}")
    if set(by_digest) != set(label_map):
        raise ValueError("CSS digest set does not match results/css_label_map_v1.json")

    return {digest: build_css_class(digest, reps, label_map[digest]) for digest, reps in by_digest.items()}


def build_css_class(digest: str, reps: list[dict], label_row: dict) -> dict:
    ds = {r["d"] for r in reps}
    foms = {r["fom"] for r in reps}
    ks = {r["k"] for r in reps}
    ns = {r["n"] for r in reps}
    if len(ds) > 1 or len(ks) > 1 or len(ns) > 1:
        raise ValueError(f"digest {digest[:12]}: representations disagree on n/k/d")

    def sort_key(r):
        return (
            r["ell"], r["m"], _cterms(r["_A"]), _cterms(r["_B"]), (), (),
            str(CSS_UNIVERSE_PATH.relative_to(REPO_ROOT)), r["_source_row"],
        )

    sorted_reps = sorted(reps, key=sort_key)
    representations = [{
        "ell": r["ell"], "m": r["m"],
        "A_terms": [list(t) for t in r["_A"]],
        "B_terms": [list(t) for t in r["_B"]],
        "C_terms": None, "D_terms": None,
        "table": r["table"], "cl": r["cl"],
        "pattern": r.get("pattern"),
        "campaigns": r.get("campaigns", []),
        "source_path": str(CSS_UNIVERSE_PATH.relative_to(REPO_ROOT)),
        "source_row": r["_source_row"],
        "is_published": True,
    } for r in sorted_reps]

    primary = representations[0]
    campaigns = sorted({c for r in representations for c in r["campaigns"]})

    return {
        "code_id": f"css-{digest[:12]}",
        "canonical_digest": digest,
        "family": "css",
        "origin": "published_core",
        "n": next(iter(ns)), "k": next(iter(ks)),
        "reported_d": next(iter(ds)), "reported_table_fom": next(iter(foms)),
        "label": label_row["label"],
        "table": label_row["table"],
        "representations": representations,
        "primary_representation": primary,
        "primary_family": primary["pattern"],
        "families": sorted({r["pattern"] for r in representations if r["pattern"]}),
        "campaigns": campaigns,
        "untrusted": any(r.get("untrusted") for r in reps),
    }


# ---------------------------------------------------------------------------
# CSS distance-provenance join
# ---------------------------------------------------------------------------

def _classify_campaign4_row(row: dict) -> tuple[str, str]:
    stage = row.get("stage")
    md = row.get("milp_details") or {}
    if stage in ("milp_exact", "milp_low_d") and md.get("exact") is True:
        return "exact", "milp"
    if stage == "milp_incumbent":
        return "upper_bound", "milp"
    if stage == "symplectic_low_d" and row.get("d_is_exact") is True:
        return "exact", "low_weight_exhaustive"
    if stage == "symplectic_low_d" and row.get("d_is_exact") is False:
        return "upper_bound", "structural"
    raise ValueError(f"unrecognized campaign4 row shape: stage={stage!r}")


def build_css_distance_evidence(core_digests: set[str]) -> dict[str, dict]:
    """Join audit_v2 and the campaign4 term-canonicalized digest join, then
    nothing (caller falls back to the legacy table value).

    An exact result wins over any upper bound, whichever source holds it;
    between two exact results audit_v2 is the label, and the two must agree
    on d. Between upper bounds only, the smallest validated bound over all
    sources wins, and audit_v2 wins a tie. Any exact d above an upper
    bound for the same digest is a contradiction and aborts."""
    from evaluation.bb_code import build_bb_code
    from evaluation.tanner_equivalence import canonical_digest
    from evaluation.distance_evidence import validate_witness
    from evaluation.distance_milp import symplectic_weight_bound

    evidence: dict[str, dict] = {}

    audit_evidence: dict[str, dict] = {}
    audit = json.loads(AUDIT_V2_PATH.read_text())
    for rec in audit["records"]:
        digest = rec["canonical_digest"]
        if digest not in core_digests:
            continue
        audit_evidence[digest] = {
            "distance_certainty": rec["distance_certainty"],
            "distance_method": rec["distance_method"],
            "d": rec["d"],
            "evidence_source": "milp_optimality_audit_v2",
        }

    campaign4_rows = _load_jsonl(CAMPAIGN4_PATH) + _load_jsonl(CAMPAIGN4_REVERIFIED_PATH)
    by_digest: dict[str, list[dict]] = defaultdict(list)
    for row in campaign4_rows:
        A = [tuple(t) for t in row["A_terms"]]
        B = [tuple(t) for t in row["B_terms"]]
        code = build_bb_code(row["ell"], row["m"], A, B)
        digest = canonical_digest(code)
        if digest in core_digests:
            by_digest[digest].append(row)

    structural_checks = 0
    for digest in sorted(set(audit_evidence) | set(by_digest)):
        audited = audit_evidence.get(digest)
        classified = [(_classify_campaign4_row(r), r) for r in by_digest.get(digest, [])]
        exacts = [(c, r) for c, r in classified if c[0] == "exact"]
        ubs = [(c, r) for c, r in classified if c[0] == "upper_bound"]

        exact_ds = {r["d"] for c, r in exacts}
        upper_ds = {r["d"] for c, r in ubs}
        if audited is not None:
            (exact_ds if audited["distance_certainty"] == "exact" else upper_ds).add(audited["d"])
        if len(exact_ds) > 1:
            raise ValueError(f"digest {digest[:12]}: disagreeing exact d across audit_v2/campaign4: {exact_ds}")
        if exact_ds and upper_ds and min(upper_ds) < min(exact_ds):
            raise ValueError(
                f"digest {digest[:12]}: upper bound {min(upper_ds)} is below the exact d={min(exact_ds)}"
            )

        # The audit row wins when it is exact, or when no source is exact and
        # its ceiling is the tightest (it also wins a tie). A looser audit
        # ceiling never hides a tighter Campaign 4 one.
        if audited is not None and (
            audited["distance_certainty"] == "exact"
            or (not exacts and audited["d"] <= min(upper_ds))
        ):
            evidence[digest] = audited
            continue

        if exacts:
            methods = {c[1] for c, r in exacts}
            method = "milp" if "milp" in methods else sorted(methods)[0]
            evidence[digest] = {
                "distance_certainty": "exact", "distance_method": method,
                "d": next(iter(exact_ds)), "evidence_source": "campaign4_milp_verified+reverified",
            }
            continue

        best_d = min(r["d"] for c, r in ubs)
        tightest = [(c, r) for c, r in ubs if r["d"] == best_d]
        methods = {c[1] for c, r in tightest}
        method = "milp" if "milp" in methods else sorted(methods)[0]

        witness_fields = {}
        if method == "structural":
            witness_row = next(r for c, r in tightest if c[1] == "structural")
            A = [tuple(t) for t in witness_row["A_terms"]]
            B = [tuple(t) for t in witness_row["B_terms"]]
            code = build_bb_code(witness_row["ell"], witness_row["m"], A, B)
            d_upper, _, _, wx, wz = symplectic_weight_bound(code, return_witness=True)
            if d_upper != best_d:
                raise ValueError(
                    f"digest {digest[:12]}: structural witness regeneration mismatch: "
                    f"stored d={best_d}, regenerated d_upper={d_upper}"
                )
            if wx is None:
                accepted, reason = False, "no_logicals"
            else:
                accepted, reason = validate_witness(code, wx, wz, d_upper)
            if not accepted:
                raise ValueError(
                    f"digest {digest[:12]}: structural witness rejected by validator: {reason}"
                )
            # The witness coordinates refer to this exact representation (the
            # qubit order of build_bb_code on these terms), which may differ
            # from the record's primary_representation.
            witness_fields = {
                "witness": {"x": [int(v) for v in wx], "z": [int(v) for v in wz]},
                "witness_validator_reason": reason,
                "witness_representation": {
                    "ell": witness_row["ell"], "m": witness_row["m"],
                    "A_terms": [list(t) for t in A], "B_terms": [list(t) for t in B],
                },
            }
            structural_checks += 1

        evidence[digest] = {
            "distance_certainty": "upper_bound", "distance_method": method,
            "d": best_d, "evidence_source": "campaign4_milp_verified+reverified",
            **witness_fields,
        }

    if structural_checks != EXPECTED_STRUCTURAL_WITNESSES:
        raise ValueError(
            f"expected exactly {EXPECTED_STRUCTURAL_WITNESSES} structural witnesses "
            f"to regenerate, got {structural_checks}"
        )

    reported_css_audit = _load_jsonl(REPORTED_CSS_AUDIT_PATH)
    expected_audit_digests = core_digests - set(evidence)
    _validate_reported_css_audit(reported_css_audit, expected_audit_digests)
    for rec in reported_css_audit:
        digest = rec["canonical_digest"]
        evidence[digest] = {
            "distance_certainty": rec["distance_certainty"],
            "distance_method": rec["distance_method"],
            "d": rec["d"],
            "evidence_source": "milp_reported_css_audit",
        }

    return evidence


def attach_css_distance_fields(classes: dict[str, dict]) -> None:
    from evaluation.evaluator import compute_fom

    evidence = build_css_distance_evidence(set(classes))
    for digest, cls in classes.items():
        ev = evidence.get(digest)
        if ev is None:
            cls["distance_certainty"] = "reported"
            cls["distance_method"] = "legacy_table"
            cls["distance_evidence_source"] = "css_catalog_universe"
            cls["distance_value"] = cls["reported_d"]
            cls["exact_fom"] = None
            cls["fom_ceiling"] = None
            cls["reported_fom"] = cls["reported_table_fom"]
        else:
            cls["distance_certainty"] = ev["distance_certainty"]
            cls["distance_method"] = ev["distance_method"]
            cls["distance_evidence_source"] = ev["evidence_source"]
            cls["distance_value"] = ev["d"]
            fom = compute_fom(cls["n"], cls["k"], ev["d"])
            cls["exact_fom"] = fom if ev["distance_certainty"] == "exact" else None
            cls["fom_ceiling"] = fom if ev["distance_certainty"] == "upper_bound" else None
            cls["reported_fom"] = None
            # The field set above is fixed; structural witnesses must be
            # copied explicitly or they are silently dropped.
            for key in ("witness", "witness_validator_reason", "witness_representation"):
                if key in ev:
                    cls[key] = ev[key]
        del cls["reported_table_fom"]


def attach_bravyi_rediscovery(classes: dict[str, dict]) -> None:
    from evaluation.bb_code import build_bb_code
    from evaluation.tanner_equivalence import canonical_digest

    sys.path.insert(0, str(REPO_ROOT))
    from tests.verify_bravyi_codes import BRAVYI_CODES

    bravyi_digests = set()
    for entry in BRAVYI_CODES:
        code = build_bb_code(entry["ell"], entry["m"], entry["A_terms"], entry["B_terms"])
        bravyi_digests.add(canonical_digest(code))

    for digest, cls in classes.items():
        cls["is_bravyi_rediscovery"] = digest in bravyi_digests

    novel = sum(1 for cls in classes.values() if not cls["is_bravyi_rediscovery"])
    if novel != EXPECTED_CSS_NOVEL:
        raise ValueError(f"expected {EXPECTED_CSS_NOVEL} novel CSS classes, got {novel}")


# ---------------------------------------------------------------------------
# PBB core ingestion (distance provenance is a 1:1 join, done inline)
# ---------------------------------------------------------------------------

def _normalize_pbb_method(d_method: str, d_is_exact: bool) -> tuple[str, str]:
    if d_method == "exact_w6":
        return "exact", "exact_w6"
    if d_method == "milp_exact":
        return "exact", "milp"
    if d_method == "deep_milp":
        return ("exact" if d_is_exact else "upper_bound"), "milp"
    if d_method in ("milp+bposd", "bposd"):
        return "upper_bound", "bposd"
    raise ValueError(f"unrecognized PBB d_method: {d_method!r}")


def load_pbb_core() -> dict[str, dict]:
    from evaluation.evaluator import compute_fom
    from evaluation.pbb_code import build_pbb_code
    from evaluation.tanner_equivalence import canonical_digest_noncss

    label_map = {r["digest"]: r for r in json.loads(PBB_LABEL_MAP_PATH.read_text())}
    rows = _load_jsonl(CAMPAIGN7_PATH)
    # Read-only provenance bridge (CLAUDE.md "Two BLISS hash namespaces"):
    # canonical digest -> the 16-char legacy bliss_hash persisted in campaign7.
    legacy_by_digest = {
        r["canonical_digest_noncss"]: r["legacy_bliss_hash"]
        for r in json.loads(LEGACY_HASH_COMPAT_PATH.read_text())["records"]
    }

    classes: dict[str, dict] = {}
    for idx, row in enumerate(rows):
        A = [tuple(t) for t in row["A_terms"]]
        B = [tuple(t) for t in row["B_terms"]]
        C = [tuple(t) for t in row["C_terms"]] if row.get("C_terms") else None
        D = [tuple(t) for t in row["D_terms"]] if row.get("D_terms") else None
        code = build_pbb_code(row["ell"], row["m"], A, B, C, D)
        if code.num_qudits != row["n"] or code.dimension != row["k"]:
            raise ValueError(
                f"pbb row {idx}: recomputed (n,k)=({code.num_qudits},{code.dimension}) "
                f"!= stored ({row['n']},{row['k']})"
            )
        digest = canonical_digest_noncss(code)
        if digest in classes:
            raise ValueError(f"duplicate PBB digest {digest[:12]} at row {idx}")
        if digest not in label_map:
            raise ValueError(f"pbb row {idx}: digest {digest[:12]} not in results/pbb_label_map_v1.json")
        if legacy_by_digest.get(digest) != row["bliss_hash"]:
            raise ValueError(
                f"pbb row {idx}: persisted bliss_hash {row['bliss_hash']!r} != "
                f"legacy_hash_compat.json entry {legacy_by_digest.get(digest)!r} for {digest[:12]}"
            )

        certainty, method = _normalize_pbb_method(row["d_method"], row["d_is_exact"])
        d_value = row["d"]
        fom = compute_fom(row["n"], row["k"], d_value)

        representation = {
            "ell": row["ell"], "m": row["m"],
            "A_terms": [list(t) for t in A], "B_terms": [list(t) for t in B],
            "C_terms": [list(t) for t in C] if C else None,
            "D_terms": [list(t) for t in D] if D else None,
            "table": None, "cl": None, "pattern": None, "campaigns": [],
            "source_path": str(CAMPAIGN7_PATH.relative_to(REPO_ROOT)),
            "source_row": idx, "is_published": True,
        }

        classes[digest] = {
            "code_id": f"pbb-{digest[:12]}",
            "canonical_digest": digest,
            "legacy_bliss_hash": row["bliss_hash"],
            "legacy_code_id": row.get("code_id"),
            "family": "pbb",
            "origin": "published_core",
            "n": row["n"], "k": row["k"],
            "reported_d": d_value,
            "label": label_map[digest]["label"],
            "table": None,
            "representations": [representation],
            "primary_representation": representation,
            "primary_family": None,
            "families": [],
            "campaigns": [],
            # trust_level (scripts/verify_publication.py): EXACT = proven,
            # TRUSTED = upper bound with d/sqrt(n) < 1.5, PARTIAL = upper bound
            # with 1.5 <= d/sqrt(n) < 2.5, UNTRUSTED = beyond that. Only those
            # last two are low-confidence estimates; EXACT is never "untrusted".
            "untrusted": row.get("trust_level") in ("PARTIAL", "UNTRUSTED"),
            "trust_level": row.get("trust_level"),
            "is_bravyi_rediscovery": False,
            "distance_certainty": certainty,
            "distance_method": method,
            "distance_evidence_source": "campaign7_publication_merged",
            "distance_value": d_value,
            "exact_fom": fom if certainty == "exact" else None,
            "fom_ceiling": fom if certainty == "upper_bound" else None,
            "reported_fom": None,
        }

    if len(classes) != EXPECTED_PBB_CLASSES:
        raise ValueError(f"expected {EXPECTED_PBB_CLASSES} PBB classes, got {len(classes)}")
    if set(classes) != set(legacy_by_digest):
        raise ValueError("PBB digest set does not match results/legacy_hash_compat.json")

    return classes


# ---------------------------------------------------------------------------
# Separate evidence fields
# ---------------------------------------------------------------------------

def attach_distance_evidence_fields(records: list[dict]) -> None:
    """Split distance_value into what is actually certified.

    exact       -> exact_distance = upper_bound = rigorous_lower_bound = d
    upper_bound -> upper_bound = d; exact_distance, rigorous_lower_bound null
    reported    -> all three null (an uncertified legacy claim)
    reported_distance is always the source's own historical claim.
    """
    for r in records:
        certainty, d = r["distance_certainty"], r["distance_value"]
        r["exact_distance"] = d if certainty == "exact" else None
        r["upper_bound"] = d if certainty in ("exact", "upper_bound") else None
        r["rigorous_lower_bound"] = d if certainty == "exact" else None
        r["reported_distance"] = r["reported_d"]


# ---------------------------------------------------------------------------
# Self-checks
# ---------------------------------------------------------------------------

def run_self_checks(records: list[dict]) -> None:
    code_ids = [r["code_id"] for r in records]
    if len(code_ids) != len(set(code_ids)) or any(not cid for cid in code_ids):
        raise ValueError("duplicate or null code_id in manifest")

    digests = [r["canonical_digest"] for r in records]
    if any(not d for d in digests):
        raise ValueError("empty canonical_digest in manifest")
    if len(set(digests)) != len(digests):
        raise ValueError("duplicate canonical_digest in manifest (core/extension not disjoint)")

    css_digests = {r["canonical_digest"] for r in records if r["family"] == "css"}
    pbb_digests = {r["canonical_digest"] for r in records if r["family"] == "pbb"}
    if css_digests & pbb_digests:
        raise ValueError(f"digest shared between CSS and PBB families: {css_digests & pbb_digests}")

    for r in records:
        if r["distance_certainty"] not in ("exact", "upper_bound", "reported"):
            raise ValueError(f"{r['code_id']}: invalid distance_certainty {r['distance_certainty']!r}")
        if r["distance_certainty"] == "reported" and r["distance_method"] != "legacy_table":
            raise ValueError(f"{r['code_id']}: reported certainty must use legacy_table method")
        if r["distance_certainty"] == "exact" and r["exact_fom"] is None:
            raise ValueError(f"{r['code_id']}: exact certainty missing exact_fom")
        expected_fields = {
            "exact": (r["distance_value"], r["distance_value"], r["distance_value"]),
            "upper_bound": (None, r["distance_value"], None),
            "reported": (None, None, None),
        }[r["distance_certainty"]]
        actual_fields = (r.get("exact_distance"), r.get("upper_bound"), r.get("rigorous_lower_bound"))
        if actual_fields != expected_fields or r.get("reported_distance") is None:
            raise ValueError(
                f"{r['code_id']}: (exact_distance, upper_bound, rigorous_lower_bound)={actual_fields} "
                f"inconsistent with certainty {r['distance_certainty']!r}, or reported_distance missing"
            )
        if r["distance_method"] == "bposd" and r["distance_certainty"] == "exact":
            raise ValueError(f"{r['code_id']}: a BP-OSD method can never certify an exact distance")
        if r["family"] == "pbb" and r["origin"] == "published_core" and not r.get("legacy_bliss_hash"):
            raise ValueError(f"{r['code_id']}: core PBB record missing legacy_bliss_hash")
        if r["origin"] == "verified_extension" and not (r.get("campaigns") and r.get("novelty")):
            raise ValueError(f"{r['code_id']}: extension record missing campaign or novelty provenance")


def run_core_count_checks(records: list[dict]) -> None:
    """The published core's own counts are invariant regardless of mode."""
    core = [r for r in records if r["origin"] == "published_core"]
    css_count = sum(1 for r in core if r["family"] == "css")
    novel_count = sum(1 for r in core if r["family"] == "css" and not r["is_bravyi_rediscovery"])
    pbb_count = sum(1 for r in core if r["family"] == "pbb")
    if css_count != EXPECTED_CSS_CLASSES:
        raise ValueError(f"expected {EXPECTED_CSS_CLASSES} core CSS classes in manifest, got {css_count}")
    if novel_count != EXPECTED_CSS_NOVEL:
        raise ValueError(f"expected {EXPECTED_CSS_NOVEL} novel core CSS classes in manifest, got {novel_count}")
    if pbb_count != EXPECTED_PBB_CLASSES:
        raise ValueError(f"expected {EXPECTED_PBB_CLASSES} core PBB classes in manifest, got {pbb_count}")


def _counts_for(records: list[dict]) -> dict:
    css = [r for r in records if r["family"] == "css"]
    pbb = [r for r in records if r["family"] == "pbb"]
    return {
        "css_classes": len(css),
        "css_novel_classes": sum(1 for r in css if not r["is_bravyi_rediscovery"]),
        "css_bravyi_rediscoveries": sum(1 for r in css if r["is_bravyi_rediscovery"]),
        "pbb_classes": len(pbb),
        "by_distance_certainty": {
            certainty: sum(1 for r in records if r["distance_certainty"] == certainty)
            for certainty in ("exact", "upper_bound", "reported")
        },
        "by_distance_method": dict(sorted(
            {m: sum(1 for r in records if r["distance_method"] == m) for m in {r["distance_method"] for r in records}}.items()
        )),
    }


# ---------------------------------------------------------------------------
# Core build (shared by --core-only and --final)
# ---------------------------------------------------------------------------

def _build_core_records() -> list[dict]:
    css_classes = load_css_core()
    attach_css_distance_fields(css_classes)
    attach_bravyi_rediscovery(css_classes)

    pbb_classes = load_pbb_core()

    records = sorted(css_classes.values(), key=lambda r: r["canonical_digest"]) + \
        sorted(pbb_classes.values(), key=lambda r: r["canonical_digest"])
    attach_distance_evidence_fields(records)
    return records


def build_manifest_core_only() -> dict:
    records = _build_core_records()
    run_self_checks(records)
    run_core_count_checks(records)

    return {
        "schema_version": SCHEMA_VERSION,
        "mode": "core-only",
        "source_files": _source_files_block(CORE_SOURCE_FILES),
        "counts": _counts_for(records),
        "records": records,
    }


# ---------------------------------------------------------------------------
# Verified-extension ingestion (WS0) -- final mode only
# ---------------------------------------------------------------------------

def _extension_representation(
    *, ell: int, m: int, A_terms: list, B_terms: list, C_terms: list | None, D_terms: list | None,
    source_path: Path, source_row: int, campaigns: list[str],
) -> dict:
    return {
        "ell": ell, "m": m,
        "A_terms": [list(t) for t in A_terms], "B_terms": [list(t) for t in B_terms],
        "C_terms": [list(t) for t in C_terms] if C_terms else None,
        "D_terms": [list(t) for t in D_terms] if D_terms else None,
        "table": None, "cl": None, "pattern": None, "campaigns": list(campaigns),
        "source_path": str(source_path.relative_to(REPO_ROOT)), "source_row": source_row,
        "is_published": False,
    }


def _load_extension_provenance() -> tuple[dict[str, dict], dict[str, dict]]:
    """(raw-campaign provenance by digest, novelty-audit row by digest)."""
    provenance = {r["digest"]: r for r in json.loads(EXTENSION_PROVENANCE_PATH.read_text())["records"]}
    novelty = {r["digest"]: r for r in _load_jsonl(NOVELTY_AUDIT_PATH)}
    return provenance, novelty


def _novelty_block(digest: str, novelty: dict[str, dict]) -> dict:
    row = novelty.get(digest)
    if row is None or row["outcome"] != "new_to_v1_core":
        raise ValueError(f"extension digest {digest[:12]}: no new_to_v1_core row in extension_novelty_audit.jsonl")
    return {
        "outcome": row["outcome"],
        "relation_name": row["relation_name"],
        "relation_version": row["relation_version"],
        "core_digest_set_sha256": row["core_digest_set_sha256"],
        "family_checks": row["family_checks"],
        "source_path": str(NOVELTY_AUDIT_PATH.relative_to(REPO_ROOT)),
    }


def _campaign_block(digest: str, provenance: dict[str, dict]) -> dict:
    row = provenance.get(digest)
    if row is None or not row["campaigns"]:
        raise ValueError(f"extension digest {digest[:12]}: no raw-campaign provenance in extension_provenance.json")
    return {
        "campaigns": row["campaigns"],
        "source_files": row["source_files"],
        "raw_rows_by_source": row["raw_rows_by_source"],
        "num_tuples": row["num_tuples"],
    }


def _validated_witness_fields(code, digest: str, witness: dict | None, weight: int, where: str) -> dict:
    """Revalidate a persisted witness with the common validator; abort on failure."""
    from evaluation.distance_evidence import validate_witness

    if not witness or witness.get("x") is None or witness.get("z") is None:
        raise ValueError(f"{where}: digest {digest[:12]} has no persisted witness")
    accepted, reason = validate_witness(code, witness["x"], witness["z"], weight)
    if not accepted:
        raise ValueError(f"{where}: digest {digest[:12]} witness rejected by validator: {reason}")
    return {
        "witness": {"x": [int(v) for v in witness["x"]], "z": [int(v) for v in witness["z"]]},
        "witness_validator_reason": reason,
    }


def _extension_class(
    *, digest: str, family: str, subtype: str, n: int, k: int,
    distance_certainty: str, distance_method: str, distance_value: int, reported_distance: int,
    representation: dict, campaign_block: dict, novelty_block: dict, witness_fields: dict,
    evidence_source: str,
) -> dict:
    from evaluation.evaluator import compute_fom

    fom = compute_fom(n, k, distance_value)
    return {
        "code_id": f"{family}-{digest[:12]}",
        "canonical_digest": digest,
        "family": family,
        "origin": "verified_extension",
        "subtype": subtype,
        "n": n, "k": k,
        # The raw campaigns' own historical claim for this class (the pool's
        # aggregate U, or the promotion's recorded MILP d), not the certified value.
        "reported_d": reported_distance,
        "label": None,
        "table": None,
        "representations": [representation],
        "primary_representation": representation,
        "primary_family": None,
        "families": [],
        "campaigns": campaign_block["campaigns"],
        "campaign_provenance": campaign_block,
        "novelty": novelty_block,
        "untrusted": False,
        "is_bravyi_rediscovery": False,
        "distance_certainty": distance_certainty,
        "distance_method": distance_method,
        "distance_evidence_source": evidence_source,
        "distance_value": distance_value,
        "exact_fom": fom if distance_certainty == "exact" else None,
        "fom_ceiling": fom if distance_certainty == "upper_bound" else None,
        "reported_fom": None,
        **witness_fields,
    }


def load_verified_extension_records() -> list[dict]:
    """WS0's verified_extension.jsonl: 681 PBB + 3 CSS, promoted-only rows.

    Each row already carries a full recomputed (ell, m, A/B/C/D terms, n, k,
    digest) and a selected_evidence block from the production distance-
    evidence API (evaluation/distance_evidence.py) -- reconstruct the code
    from terms and cross-check (n, k, digest) rather than trusting the row.
    Each row must equal its WS0 ledger row (which gate 1 ties to its attempt
    shard), and its certainty is re-derived from its own evidence.
    """
    from evaluation.bb_code import build_bb_code, get_code_params_fast
    from evaluation.pbb_code import build_pbb_code, get_pbb_params_fast
    from evaluation.tanner_equivalence import canonical_digest, canonical_digest_noncss

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import verify_ws0_gates

    rows = _load_jsonl(EXTENSION_VERIFIED_PATH)
    ledger = {r["digest"]: r for r in _load_jsonl(VERIFICATION_LEDGER_PATH)}
    pool_u = {r["digest"]: r["u"] for r in _load_jsonl(CANDIDATE_POOL_PATH)}
    provenance, novelty = _load_extension_provenance()
    records = []
    for idx, row in enumerate(rows):
        is_pbb = row["code_kind"] == "pbb"
        A = [tuple(t) for t in row["A_terms"]]
        B = [tuple(t) for t in row["B_terms"]]
        C = [tuple(t) for t in row["C_terms"]] if row.get("C_terms") else None
        D = [tuple(t) for t in row["D_terms"]] if row.get("D_terms") else None
        if is_pbb:
            code = build_pbb_code(row["ell"], row["m"], A, B, C, D)
            n, k = get_pbb_params_fast(code)
            digest = canonical_digest_noncss(code)
        else:
            code = build_bb_code(row["ell"], row["m"], A, B)
            n, k = get_code_params_fast(code)
            digest = canonical_digest(code)
        if (n, k, digest) != (row["n"], row["k"], row["digest"]):
            raise ValueError(
                f"verified_extension.jsonl row {idx}: recomputed (n,k,digest)="
                f"({n},{k},{digest[:12]}) != stored ({row['n']},{row['k']},{row['digest'][:12]})"
            )
        if not row["promoted"] or row["verification_state"] != "complete":
            raise ValueError(f"verified_extension.jsonl row {idx}: not a terminal promoted row")
        if {k: v for k, v in row.items() if k != "promoted"} != ledger.get(digest):
            raise ValueError(f"verified_extension.jsonl row {idx}: differs from its verification_ledger.jsonl row")

        ev = row["selected_evidence"]
        problems = verify_ws0_gates.evidence_problems(ev)
        if problems:
            raise ValueError(f"verified_extension.jsonl row {idx}: inconsistent evidence: {problems}")
        method = EXTENSION_METHOD_MAP.get(ev["method"])
        if method is None:
            raise ValueError(f"verified_extension.jsonl row {idx}: unrecognized evidence method {ev['method']!r}")
        if ev["certainty"] not in ("exact", "upper_bound"):
            raise ValueError(f"verified_extension.jsonl row {idx}: unexpected certainty {ev['certainty']!r}")
        if method == "bposd" and ev["certainty"] != "upper_bound":
            raise ValueError(f"verified_extension.jsonl row {idx}: BP-OSD evidence must be an upper bound")
        if digest not in pool_u:
            raise ValueError(f"verified_extension.jsonl row {idx}: digest {digest[:12]} not in candidate_pool.jsonl")

        campaign_block = _campaign_block(digest, provenance)
        representation = _extension_representation(
            ell=row["ell"], m=row["m"], A_terms=A, B_terms=B, C_terms=C, D_terms=D,
            source_path=EXTENSION_VERIFIED_PATH, source_row=idx, campaigns=campaign_block["campaigns"],
        )
        records.append(_extension_class(
            digest=digest, family="pbb" if is_pbb else "css", subtype="campaign_verified",
            n=n, k=k, distance_certainty=ev["certainty"], distance_method=method,
            distance_value=ev["weight"], reported_distance=pool_u[digest],
            representation=representation, campaign_block=campaign_block,
            novelty_block=_novelty_block(digest, novelty),
            witness_fields=_validated_witness_fields(
                code, digest, ev.get("witness"), ev["weight"], f"verified_extension.jsonl row {idx}",
            ),
            evidence_source="ws0_verify_candidate_pool",
        ))
    return records


def load_preverified_css_promotion_records() -> list[dict]:
    """WS-A's preverified_css_promotions.jsonl: 20 CSS classes promoted directly
    from historical MILP evidence, with a freshly regenerated and independently
    validated witness (never a re-proof of optimality)."""
    from evaluation.bb_code import build_bb_code, get_code_params_fast
    from evaluation.tanner_equivalence import canonical_digest

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import verify_ws0_gates

    rows = _load_jsonl(EXTENSION_PROMOTIONS_PATH)
    provenance, novelty = _load_extension_provenance()
    records = []
    for idx, row in enumerate(rows):
        A = [tuple(t) for t in row["A_terms"]]
        B = [tuple(t) for t in row["B_terms"]]
        code = build_bb_code(row["ell"], row["m"], A, B)
        n, k = get_code_params_fast(code)
        digest = canonical_digest(code)
        if (n, k, digest) != (row["n"], row["k"], row["digest"]):
            raise ValueError(
                f"preverified_css_promotions.jsonl row {idx}: recomputed (n,k,digest)="
                f"({n},{k},{digest[:12]}) != stored ({row['n']},{row['k']},{row['digest'][:12]})"
            )

        # Re-derive certainty from the source MILP details, never from the
        # recorded_exact label alone (gate 4 ties those details to their
        # Campaign 4 source row).
        source_exact = bool(row["milp_evidence_source"].get("exact"))
        problems = verify_ws0_gates.milp_details_exact_problems(row["milp_evidence_source"])
        if row["recorded_exact"] is not source_exact or problems:
            raise ValueError(
                f"preverified_css_promotions.jsonl row {idx}: recorded_exact={row['recorded_exact']!r} "
                f"is not supported by milp_evidence_source (exact={source_exact}, {problems})"
            )
        if source_exact and row["d"] != row["recorded_d"]:
            raise ValueError(f"preverified_css_promotions.jsonl row {idx}: exact d != recorded_d")
        certainty = "exact" if source_exact else "upper_bound"
        campaign_block = _campaign_block(digest, provenance)
        representation = _extension_representation(
            ell=row["ell"], m=row["m"], A_terms=A, B_terms=B, C_terms=None, D_terms=None,
            source_path=EXTENSION_PROMOTIONS_PATH, source_row=idx, campaigns=campaign_block["campaigns"],
        )
        records.append(_extension_class(
            digest=digest, family="css", subtype="pre_verified_css",
            n=n, k=k, distance_certainty=certainty, distance_method="milp",
            distance_value=row["d"], reported_distance=row["recorded_d"],
            representation=representation, campaign_block=campaign_block,
            novelty_block=_novelty_block(digest, novelty),
            witness_fields=_validated_witness_fields(
                code, digest, row.get("witness"), row["d"], f"preverified_css_promotions.jsonl row {idx}",
            ),
            evidence_source="historical_campaign4_milp+regenerated_witness",
        ))
    return records


def check_extension_counts_against_ws_reports(extension_records: list[dict]) -> dict:
    """Cross-check the manifest's own extension counts against what WS-A
    (candidate_scope.json), the WS0 ledger and WS0's verification_summary.json
    independently report -- never a literal count hardcoded in this script.

    Every WS0 ledger row must be accounted for: either it is promoted (its
    digest is an extension record) or it ended in a declared non-promoted
    terminal state (unresolved / permanent_error). A row that is neither is a
    silent drop and aborts the build. Returns the excluded-row counts for the
    manifest's ``counts`` block.
    """
    scope = json.loads(CANDIDATE_SCOPE_PATH.read_text())
    summary = json.loads(VERIFICATION_SUMMARY_PATH.read_text())
    ledger = _load_jsonl(VERIFICATION_LEDGER_PATH)

    ws0_extension_digests = {
        r["canonical_digest"] for r in extension_records if r["subtype"] == "campaign_verified"
    }
    excluded: dict[str, dict[str, int]] = {
        kind: {state: 0 for state in NON_PROMOTED_TERMINAL_STATES} for kind in ("css", "pbb")
    }
    ledger_digests = set()
    for row in ledger:
        ledger_digests.add(row["digest"])
        if row["digest"] in ws0_extension_digests:
            continue
        state = row["verification_state"]
        if state not in NON_PROMOTED_TERMINAL_STATES:
            raise ValueError(
                f"WS0 ledger digest {row['digest'][:12]} is neither promoted nor in a declared "
                f"non-promoted terminal state (state={state!r}) -- the extension would be silently incomplete"
            )
        excluded[row["code_kind"]][state] += 1
    if ws0_extension_digests - ledger_digests:
        raise ValueError(
            f"{len(ws0_extension_digests - ledger_digests)} WS0 extension digests have no ledger row"
        )

    excluded_css = sum(excluded["css"].values())
    excluded_pbb = sum(excluded["pbb"].values())

    summary_css_promoted = summary["M_promoted_css"]
    if scope["css_routing"]["ws0_candidates"] != summary_css_promoted + excluded_css:
        raise ValueError(
            f"WS-A candidate_scope.json hands {scope['css_routing']['ws0_candidates']} CSS candidates "
            f"to WS0, but WS0 promoted {summary_css_promoted} and excluded {excluded_css} "
            f"(unresolved/permanent_error) -- these independent counts must agree"
        )
    promo_row_count = len(_load_jsonl(EXTENSION_PROMOTIONS_PATH))
    if scope["css_routing"]["promotions"] != promo_row_count:
        raise ValueError(
            f"WS-A candidate_scope.json declares {scope['css_routing']['promotions']} CSS promotions, "
            f"but preverified_css_promotions.jsonl has {promo_row_count} rows"
        )

    scope_pbb_pool = scope["ceiling_connected"]["pbb"]["total"]
    summary_pbb_promoted = summary["N_promoted_pbb"]
    if scope_pbb_pool != summary_pbb_promoted + excluded_pbb:
        raise ValueError(
            f"WS-A candidate_scope.json hands {scope_pbb_pool} PBB candidates to WS0, but "
            f"verification_summary.json reports N_promoted_pbb={summary_pbb_promoted} and the "
            f"ledger excludes {excluded_pbb} (unresolved/permanent_error) -- these must agree"
        )

    manifest_css_extension = sum(1 for r in extension_records if r["family"] == "css")
    manifest_pbb_extension = sum(1 for r in extension_records if r["family"] == "pbb")
    if manifest_css_extension != promo_row_count + summary_css_promoted:
        raise ValueError(
            f"manifest built {manifest_css_extension} extension CSS records, "
            f"WS-A/WS0 reports declare {promo_row_count + summary_css_promoted}"
        )
    if manifest_pbb_extension != summary_pbb_promoted:
        raise ValueError(
            f"manifest built {manifest_pbb_extension} extension PBB records, "
            f"WS0's verification_summary.json declares {summary_pbb_promoted}"
        )
    return {"ws0_excluded_by_state": excluded}


def build_manifest_final(check_lc: bool = True) -> dict:
    """Build the final manifest. With ``check_lc`` (the --final default) the
    LC artifacts must already cover exactly this manifest's PBB records
    (gate 3); without it (--lc-input) the result is the input the LC audit
    runs on, and is never the authoritative manifest."""
    missing = [p for p in (EXTENSION_VERIFIED_PATH, EXTENSION_PROMOTIONS_PATH) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "--final mode requires WS-A/WS0 outputs that don't exist yet: "
            + ", ".join(str(p.relative_to(REPO_ROOT)) for p in missing)
        )

    # WS-D gates 1, 2, 4 do not depend on the manifest; run them before trusting
    # any WS0 output. Gate 3 (LC) runs on the built manifest below, so --final
    # fails until run_lc_analysis.py has covered it (run on the --lc-input file).
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import verify_ws0_gates

    verify_ws0_gates.run_pre_manifest_gates()

    core_records = _build_core_records()
    core_digests = {r["canonical_digest"] for r in core_records}

    verified_extension_records = load_verified_extension_records()
    promotion_records = load_preverified_css_promotion_records()

    verified_digests = {r["canonical_digest"] for r in verified_extension_records}
    promotion_digests = {r["canonical_digest"] for r in promotion_records}
    if verified_digests & promotion_digests:
        raise ValueError(
            "digest shared between verified_extension.jsonl and "
            f"preverified_css_promotions.jsonl (routing error): {verified_digests & promotion_digests}"
        )
    extension_digests = verified_digests | promotion_digests
    if extension_digests & core_digests:
        raise ValueError(
            f"digest shared between the published core and the verified extension: "
            f"{extension_digests & core_digests}"
        )

    extension_records = verified_extension_records + promotion_records
    attach_distance_evidence_fields(extension_records)
    ws0_exclusions = check_extension_counts_against_ws_reports(extension_records)

    records = core_records + sorted(extension_records, key=lambda r: r["canonical_digest"])
    run_self_checks(records)
    run_core_count_checks(records)

    counts = _counts_for(records)
    counts["extension_css_classes"] = sum(1 for r in extension_records if r["family"] == "css")
    counts["extension_pbb_classes"] = sum(1 for r in extension_records if r["family"] == "pbb")
    counts["extension_by_subtype"] = {
        subtype: sum(1 for r in extension_records if r["subtype"] == subtype)
        for subtype in sorted({r["subtype"] for r in extension_records})
    }
    counts["extension_by_method"] = {
        method: sum(1 for r in extension_records if r["distance_method"] == method)
        for method in sorted({r["distance_method"] for r in extension_records})
    }
    counts.update(ws0_exclusions)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "mode": "final" if check_lc else "final_pending_lc",
        "source_files": _source_files_block(CORE_SOURCE_FILES + EXTENSION_SOURCE_FILES),
        "counts": counts,
        "records": records,
    }
    if check_lc:
        verify_ws0_gates.check_gate3_lc_digest_set(manifest)
    else:
        verify_ws0_gates.check_manifest_pbb_digest_set(manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--core-only", action="store_true", help="Build the 99 CSS + 368 PBB published core only")
    mode.add_argument("--final", action="store_true", help="Merge in the verified extension (requires WS-A/WS0 outputs)")
    mode.add_argument(
        "--lc-input",
        action="store_true",
        help=f"Build the final records without gate 3 and write them to results/{LC_INPUT_PATH.name}",
    )
    parser.add_argument("--check-only", action="store_true", help="Validate without writing the output file")
    args = parser.parse_args()

    if args.final:
        manifest = build_manifest_final()
    elif args.lc_input:
        manifest = build_manifest_final(check_lc=False)
    else:
        manifest = build_manifest_core_only()
    output_path = LC_INPUT_PATH if args.lc_input else OUTPUT_PATH

    print(f"mode={manifest['mode']}")
    for key, value in manifest["counts"].items():
        print(f"  {key}: {value}")

    if args.check_only:
        print("\n--check-only: manifest validated, no file written.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".json.tmp")
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    tmp.replace(output_path)
    print(f"\nWrote {output_path} ({len(manifest['records'])} records)")


if __name__ == "__main__":
    main()

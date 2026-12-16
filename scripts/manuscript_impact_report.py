"""Map every paper.tex claim the connectivity/LC/LER audits found incorrect
to its computed corrected value, joining the catalogue manifest against the
connectivity artifact, the PBB LC audit v2 summary, and the LER identity
sidecar (the WS-C impact report).

Every corrected number is recomputed here from the artifacts, never
hardcoded, so a future manifest/connectivity re-run changes this report's
output automatically. The twelve `tab:codes` rows and eight `tab:pbb_best`
rows are transcribed from the current paper.tex tables as polynomial specs
(ell, m, A_terms, B_terms[, C_terms, D_terms]) -- exactly what the paper
prints -- and their *decomposability*, *connectivity*, and *replica
structure* are then computed from the audit artifacts, not transcribed.

This is the WS-C **core-only** invocation: it runs against the current
core-only manifest (99 CSS + 368 PBB classes, no verification extension
merged), so its regression numbers are the pre-WS0 baseline. WS-D re-runs this exact script after WS0's post-hoc verification
completes and the extension is merged into the manifest; that run's numbers
supersede these (e.g. promoting connected [[288,74,<=4]] would change the
n=288 connected-k maximum) and must never be presented as final-v2 values.

Writes results/manuscript_impact.json (machine-readable) and
results/manuscript_impact.md (human-readable, mirrors the JSON).

Example:
    uv run python scripts/manuscript_impact_report.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_ler_code_identity as bli  # noqa: E402

RESULT_SCHEMA_VERSION = "manuscript-impact-v1"
MANIFEST_PATH = REPO_ROOT / "results" / "catalogue_manifest.json"
CONNECTIVITY_PATH = REPO_ROOT / "results" / "catalogue_connectivity_audit.jsonl"
LC_SUMMARY_PATH = REPO_ROOT / "results" / "pbb_lc_audit_v2_summary.json"
LER_IDENTITY_PATH = REPO_ROOT / "results" / "ler_code_identity.json"
LER_FIGURE_INDEX_PATH = REPO_ROOT / "results" / "ler_figure_index.json"
JSON_OUTPUT_PATH = REPO_ROOT / "results" / "manuscript_impact.json"
MD_OUTPUT_PATH = REPO_ROOT / "results" / "manuscript_impact.md"

GROSS_CODE_K = 12  # [[144,12,12]], the paper's fixed reference point throughout.

# The 12 rows of tab:codes (paper.tex:516-528), in table order. Polynomial
# terms are transcribed directly from the printed A(x,y)/B(x,y) columns;
# `already_flagged_decomposable` records only whether the CURRENT paper text
# already carries a decomposability footnote on that row (true for row 0's
# $^\S$ "Direct sum of two gross codes" only) -- not a claim about whether it
# actually is decomposable, which is computed below.
TAB_CODES_ROWS = [
    {"label": "[[288,24,12]]", "ell": 12, "m": 12,
     "A_terms": [(6, 0), (0, 1), (0, 2)], "B_terms": [(0, 3), (2, 0), (4, 0)],
     "already_flagged_decomposable": True},
    {"label": "[[288,50,8]]", "ell": 18, "m": 8,
     "A_terms": [(0, 0), (0, 5), (1, 0), (1, 5)], "B_terms": [(0, 0), (0, 1), (5, 0), (5, 1)],
     "already_flagged_decomposable": False},
    {"label": "[[360,20,<=14]]", "ell": 30, "m": 6,
     "A_terms": [(0, 0), (1, 0), (3, 4), (6, 2)], "B_terms": [(0, 0), (0, 2), (3, 2), (6, 4)],
     "already_flagged_decomposable": False},
    {"label": "[[360,16,<=14]]", "ell": 15, "m": 12,
     "A_terms": [(0, 2), (0, 4), (3, 0)], "B_terms": [(0, 6), (2, 0), (4, 0)],
     "already_flagged_decomposable": False},
    {"label": "[[288,16,12]]", "ell": 12, "m": 12,
     "A_terms": [(3, 0), (0, 1), (0, 2)], "B_terms": [(0, 3), (1, 0), (2, 0)],
     "already_flagged_decomposable": False},
    {"label": "[[144,8,12]]", "ell": 12, "m": 6,
     "A_terms": [(0, 0), (1, 2), (1, 3)], "B_terms": [(0, 0), (2, 3), (3, 2)],
     "already_flagged_decomposable": False},
    {"label": "[[144,24,6]]", "ell": 12, "m": 6,
     "A_terms": [(6, 0), (0, 1), (0, 2)], "B_terms": [(0, 3), (2, 0), (4, 0)],
     "already_flagged_decomposable": False},
    {"label": "[[288,32,6]]", "ell": 12, "m": 12,
     "A_terms": [(3, 0), (0, 2), (0, 10)], "B_terms": [(0, 6), (1, 0), (11, 0)],
     "already_flagged_decomposable": False},
    {"label": "[[144,54,4]]", "ell": 12, "m": 6,
     "A_terms": [(0, 0), (0, 3), (3, 0), (3, 3)], "B_terms": [(0, 0), (0, 3), (3, 0), (9, 3)],
     "already_flagged_decomposable": False},
    {"label": "[[360,40,4]]", "ell": 30, "m": 6,
     "A_terms": [(0, 0), (0, 1), (0, 2)], "B_terms": [(0, 0), (5, 0), (25, 0)],
     "already_flagged_decomposable": False},
    {"label": "[[144,32,2]]", "ell": 12, "m": 6,
     "A_terms": [(4, 0), (0, 0), (0, 2)], "B_terms": [(0, 2), (0, 0), (4, 0)],
     "already_flagged_decomposable": False},
    {"label": "[[360,40,2]]", "ell": 15, "m": 12,
     "A_terms": [(0, 0), (0, 1), (0, 2)], "B_terms": [(0, 0), (5, 0), (10, 0)],
     "already_flagged_decomposable": False},
]

# The 8 rows of tab:pbb_best (paper.tex:470-477), transcribed the same way.
PBB_BEST_ROWS = [
    {"label": "[[360,12,<=24]]", "ell": 30, "m": 6,
     "A_terms": [(1, 2), (4, 3), (4, 4)], "B_terms": [(0, 0), (1, 5), (5, 4)],
     "C_terms": [(1, 0), (4, 0)], "D_terms": [(1, 2), (4, 2)]},
    {"label": "[[360,12,<=20]]", "ell": 30, "m": 6,
     "A_terms": [(13, 4), (22, 2), (22, 3)], "B_terms": [(0, 0), (5, 2), (13, 1)],
     "C_terms": [(13, 3), (22, 3)], "D_terms": [(13, 1), (22, 1)]},
    {"label": "[[144,12,12]]", "ell": 12, "m": 6,
     "A_terms": [(0, 1), (0, 2), (3, 0)], "B_terms": [(0, 3), (1, 0), (2, 0)],
     "C_terms": [(0, 1), (3, 1)], "D_terms": [(0, 3), (3, 3)]},
    {"label": "[[180,6,<=20]]", "ell": 15, "m": 6,
     "A_terms": [(8, 1), (12, 4), (1, 4)], "B_terms": [(0, 0), (5, 1), (1, 5)],
     "C_terms": [(8, 1), (12, 4)], "D_terms": [(8, 2), (12, 5)]},
    {"label": "[[72,12,6]]", "ell": 6, "m": 6,
     "A_terms": [(1, 2), (4, 3), (4, 4)], "B_terms": [(0, 0), (1, 5), (5, 4)],
     "C_terms": [(1, 3), (4, 3)], "D_terms": [(1, 5), (4, 5)]},
    {"label": "[[108,8,10]]", "ell": 9, "m": 6,
     "A_terms": [(0, 1), (0, 2), (3, 0)], "B_terms": [(0, 3), (1, 0), (2, 0)],
     "C_terms": [(6, 4)], "D_terms": [(6, 0)]},
    {"label": "[[36,4,6]] (3,6)", "ell": 3, "m": 6,
     "A_terms": [(1, 3), (1, 5), (2, 0)], "B_terms": [(1, 2), (2, 2), (2, 3)],
     "C_terms": [(0, 4)], "D_terms": [(0, 1)]},
    {"label": "[[36,4,6]] (6,3)", "ell": 6, "m": 3,
     "A_terms": [(0, 1), (3, 2), (4, 1)], "B_terms": [(3, 1), (4, 0), (4, 1)],
     "C_terms": [(0, 1)], "D_terms": [(1, 1)]},
]


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_bytes())


def load_connectivity() -> dict:
    rows = {}
    with CONNECTIVITY_PATH.open() as f:
        for line in f:
            row = json.loads(line)
            rows[row["canonical_digest"]] = row
    return rows


def join_row(spec: dict, digest_to_record: dict, conn_by_digest: dict) -> dict:
    """Recomputes a transcribed table row's digest and joins it against the
    manifest and connectivity artifact. Raises KeyError with the offending
    label if the digest isn't found in either -- a transcription bug must
    fail loudly, never silently produce a wrong join."""
    family, digest = bli._family_and_digest(spec)
    record = digest_to_record.get(digest)
    if record is None:
        raise KeyError(f"{spec['label']}: digest {digest} not in manifest")
    conn = conn_by_digest.get(digest)
    if conn is None:
        raise KeyError(f"{spec['label']}: digest {digest} not in connectivity audit")
    return {"spec": spec, "family": family, "digest": digest, "record": record, "conn": conn}


def _d_text(value: int | None, certainty: str | None) -> str:
    if value is None:
        return "?"
    return str(value) if certainty == "exact" else f"<={value}"


def _replica_summary(conn: dict) -> dict | None:
    if not conn.get("is_homogeneous_replica"):
        return None
    return {
        "multiplicity": conn["n"] // conn["component_sizes"][0],
        "base_n": conn["component_sizes"][0],
        "base_k": conn["component_k"][0],
        "base_distance": conn["base_distance"],
        "base_distance_certainty": conn["base_distance_certainty"],
        "base_distance_unavailable": conn["base_distance"] is None,
        "base_label": (
            f"[[{conn['component_sizes'][0]},{conn['component_k'][0]},"
            f"{_d_text(conn['base_distance'], conn['base_distance_certainty'])}]]"
        ),
    }


def compute_tab_codes_decomposability(digest_to_record: dict, conn_by_digest: dict) -> dict:
    rows = []
    for spec in TAB_CODES_ROWS:
        joined = join_row(spec, digest_to_record, conn_by_digest)
        conn = joined["conn"]
        rows.append({
            "label": spec["label"],
            "canonical_digest": joined["digest"],
            "already_flagged_decomposable": spec["already_flagged_decomposable"],
            "is_decomposable": conn["is_decomposable"],
            "n_components": conn["n_components"],
            "is_homogeneous_replica": conn.get("is_homogeneous_replica", False),
            "replica": _replica_summary(conn),
            "newly_flagged": conn["is_decomposable"] and not spec["already_flagged_decomposable"],
        })
    decomposable_count = sum(1 for r in rows if r["is_decomposable"])
    return {
        "claim_id": "tab_codes_decomposability",
        "paper_anchor": "paper.tex:499-531 (tab:codes)",
        "paper_claim": "12 selected CSS codes; only row 1 ([[288,24,12]]) is footnoted as decomposable.",
        "computed": {
            "total_rows": len(rows),
            "decomposable_count": decomposable_count,
            "newly_flagged_count": sum(1 for r in rows if r["newly_flagged"]),
            "rows": rows,
        },
        "verdict": "corrected",
    }


def compute_n360_replicas(tab_codes_claim: dict) -> dict:
    rows = tab_codes_claim["computed"]["rows"]
    by_label = {r["label"]: r for r in rows}
    targets = ["[[360,16,<=14]]", "[[360,20,<=14]]"]
    replicas = []
    for label in targets:
        row = by_label[label]
        if not row["is_homogeneous_replica"]:
            raise AssertionError(f"{label}: expected a homogeneous replica, connectivity says otherwise")
        replicas.append({"label": label, **row["replica"]})
    return {
        "claim_id": "n360_simulated_css_replicas",
        "paper_anchor": "results/threshold_simulation_milp.json rows 4-5; fig_ler_curves.py",
        "paper_claim": "Both n=360 simulated CSS codes presented without replica disclosure.",
        "computed": {"replicas": replicas},
        "verdict": "corrected",
    }


def compute_max_k_connected_simulated(conn_by_digest: dict) -> dict:
    identity = json.loads(LER_IDENTITY_PATH.read_bytes())
    seen_digests = set()
    connected_d12plus_css = []
    for raw in identity["raw_curves"].values():
        digest = raw["manifest_digest"]
        if digest in seen_digests:
            continue
        seen_digests.add(digest)
        conn = conn_by_digest[digest]
        if conn["family"] == "css" and conn["is_connected"] and conn["distance_value"] >= 12:
            connected_d12plus_css.append(conn)
    best = max(connected_d12plus_css, key=lambda c: c["k"])
    return {
        "claim_id": "max_k_connected_simulated_d12plus",
        "paper_anchor": "paper.tex:660,767 (\"1.7x as many logical qubits\")",
        "paper_claim": "Indecomposable codes with d>=12 encode up to 1.7x the gross code's k ([[360,20,<=14]], k=20 vs k=12).",
        "computed": {
            "gross_code_k": GROSS_CODE_K,
            "old_cited_code": "[[360,20,<=14]]",
            "old_cited_k": 20,
            "old_ratio": 20 / GROSS_CODE_K,
            "corrected_best_n": best["n"],
            "corrected_best_k": best["k"],
            "corrected_best_d": best["distance_value"],
            "corrected_ratio": best["k"] / GROSS_CODE_K,
            "note": (
                "The old cited code is a homogeneous replica (see n360_simulated_css_replicas); "
                "restricted to connected, simulated, d>=12 CSS codes the true maximum is "
                f"k={best['k']} at n={best['n']}."
            ),
        },
        "verdict": "corrected",
    }


def compute_144_54_4_replica(tab_codes_claim: dict) -> dict:
    row = next(r for r in tab_codes_claim["computed"]["rows"] if r["label"] == "[[144,54,4]]")
    if row["replica"] is None or row["replica"]["multiplicity"] != 9:
        raise AssertionError(f"[[144,54,4]]: expected a 9-fold replica, got {row['replica']}")
    return {
        "claim_id": "144_54_4_ninefold_replica",
        "paper_anchor": "paper.tex:447,525 (\"highest-k Campaign 4 codes\", tab:codes row)",
        "paper_claim": "[[144,54,4]] presented without replica disclosure.",
        "computed": {"replica": row["replica"]},
        "verdict": "corrected",
    }


def compute_univariate_css_decomposability(manifest: dict, conn_by_digest: dict) -> dict:
    uv_records = [r for r in manifest["records"] if r["family"] == "css" and r["primary_family"] == "UV"]
    decomposable = [r for r in uv_records if conn_by_digest[r["canonical_digest"]]["is_decomposable"]]
    return {
        "claim_id": "univariate_css_decomposability",
        "paper_anchor": "paper.tex:553 (envelope discussion of univariate codes)",
        "paper_claim": "Univariate CSS codes achieve k=8*ell/3 but d<=4; decomposability not discussed.",
        "computed": {
            "total_univariate_css": len(uv_records),
            "decomposable_univariate_css": len(decomposable),
            "all_decomposable": len(decomposable) == len(uv_records),
        },
        "verdict": "corrected" if len(decomposable) == len(uv_records) and uv_records else "flagged_for_review",
    }


def compute_connected_css_k_maxima(manifest: dict, conn_by_digest: dict) -> dict:
    maxima: dict[int, int] = {}
    for record in manifest["records"]:
        if record["family"] != "css":
            continue
        conn = conn_by_digest[record["canonical_digest"]]
        if conn["is_connected"]:
            maxima[conn["n"]] = max(maxima.get(conn["n"], 0), conn["k"])
    return {
        "claim_id": "connected_css_k_maxima",
        "paper_anchor": "paper.tex:571,580-582 (tab:comparison \"Ours CSS (max k)\")",
        "paper_claim": "Max-k CSS comparison at n=144/288/360 does not exclude decomposable codes.",
        "computed": {"connected_k_maxima_by_n": {str(n): k for n, k in sorted(maxima.items())}},
        "verdict": "corrected",
    }


def compute_360_60_6_replica(manifest: dict, conn_by_digest: dict) -> dict:
    candidates = [
        r for r in manifest["records"]
        if r["family"] == "pbb" and r["n"] == 360 and r["k"] == 60 and r["distance_value"] == 6
    ]
    if len(candidates) != 1:
        raise AssertionError(f"expected exactly one [[360,60,6]] PBB record, found {len(candidates)}")
    conn = conn_by_digest[candidates[0]["canonical_digest"]]
    replica = _replica_summary(conn)
    if replica is None or replica["multiplicity"] != 5:
        raise AssertionError(f"[[360,60,6]]: expected a 5-fold replica, got {replica}")
    return {
        "claim_id": "360_60_6_fivefold_pbb_replica",
        "paper_anchor": "paper.tex:492 (\"highest encoding rate among all non-CSS codes with d>=6\")",
        "paper_claim": "[[360,60,6]] presented as the highest-rate non-CSS code with d>=6, without replica disclosure.",
        "computed": {"replica": replica},
        "verdict": "corrected",
    }


def compute_max_connected_pbb_k(manifest: dict, conn_by_digest: dict) -> dict:
    best = None
    for record in manifest["records"]:
        if record["family"] != "pbb":
            continue
        conn = conn_by_digest[record["canonical_digest"]]
        if conn["is_connected"] and (best is None or conn["k"] > best["k"]):
            best = conn
    return {
        "claim_id": "max_connected_pbb_k",
        "paper_anchor": "paper.tex:492 (highest-rate non-CSS claim, same anchor as the 360,60,6 replica)",
        "paper_claim": "[[360,60,6]] (k=60) implicitly presented as the highest-k non-CSS code with d>=6.",
        "computed": {
            "corrected_max_connected_pbb_k": best["k"],
            "corrected_max_connected_pbb_n": best["n"],
            "corrected_max_connected_pbb_d": best["distance_value"],
        },
        "verdict": "corrected",
    }


def compute_pbb_best_rows_connected(digest_to_record: dict, conn_by_digest: dict) -> dict:
    rows = []
    for spec in PBB_BEST_ROWS:
        joined = join_row(spec, digest_to_record, conn_by_digest)
        conn = joined["conn"]
        rows.append({"label": spec["label"], "is_connected": conn["is_connected"]})
    all_connected = all(r["is_connected"] for r in rows)
    return {
        "claim_id": "tab_pbb_best_rows_connected",
        "paper_anchor": "paper.tex:457-482 (tab:pbb_best)",
        "paper_claim": "8 representative PBB codes, one per lattice, presented without a connectivity check.",
        "computed": {"rows": rows, "all_connected": all_connected},
        "verdict": "confirmed" if all_connected else "flagged_for_review",
    }


def compute_highest_k_connected_exact_d12(manifest: dict, conn_by_digest: dict) -> dict:
    candidates = []
    for record in manifest["records"]:
        if record["family"] != "css":
            continue
        conn = conn_by_digest[record["canonical_digest"]]
        if conn["is_connected"] and conn["distance_value"] == 12 and conn["distance_certainty"] == "exact":
            n_terms_a = len(record["primary_representation"]["A_terms"])
            n_terms_b = len(record["primary_representation"]["B_terms"])
            candidates.append({
                "n": conn["n"], "k": conn["k"],
                "weight6": n_terms_a == 3 and n_terms_b == 3,
            })
    weight6_only = [c for c in candidates if c["weight6"]]
    best_unrestricted = max(candidates, key=lambda c: c["k"])
    best_weight6 = max(weight6_only, key=lambda c: c["k"])
    scope_matches_original = best_weight6["n"] == 288 and best_weight6["k"] == 16
    unrestricted_exceeds_weight6 = best_unrestricted["k"] > best_weight6["k"]
    return {
        "claim_id": "highest_k_connected_exact_d12",
        "paper_anchor": "paper.tex:458,568 (Sec. families text and fig:pareto caption, \"highest-k indecomposable weight-6 CSS code at d=12\")",
        "paper_claim": (
            "Among weight-6 codes the highest-k indecomposable code at d=12 is [[288,16,12]] (k=16); "
            "across all check weights a weight-8 [[360,18,12]] reaches k=18."
        ),
        "computed": {
            "weight6_scoped_best": best_weight6,
            "unrestricted_best": best_unrestricted,
            "weight6_scope_matches_original_k16_claim": scope_matches_original,
            "unrestricted_exceeds_weight6_scoped": unrestricted_exceeds_weight6,
            "note": (
                "Reframed as 'highest-k CONNECTED CSS code with certified EXACT d=12'. "
                "Restricted to weight-6 (trinomial A,B) codes -- matching the caption's own "
                "weight-6/weight-8 breakdown in the following sentence -- the original k=16 "
                "value at [[288,16,12]] holds. Restricted to NO weight bound across the full "
                "current CSS manifest, a weight-8 (mixed-monomial) code exceeds it: "
                f"n={best_unrestricted['n']}, k={best_unrestricted['k']}. The paper states "
                "both scopes, so the verdict is 'corrected' while the paper's two numbers "
                "match these computed values."
            ),
        },
        "verdict": (
            "corrected"
            if scope_matches_original and (best_unrestricted["n"], best_unrestricted["k"]) == (360, 18)
            else "flagged_for_review"
        ),
    }


def compute_ler_replica_relabeling() -> dict:
    figure_index = json.loads(LER_FIGURE_INDEX_PATH.read_bytes())
    relabeled = [c for c in figure_index["curves"] if c["is_relabeled_replica"]]
    return {
        "claim_id": "ler_figure_replica_relabeling",
        "paper_anchor": "paper.tex figures/fig_ler_curves.pdf legend",
        "paper_claim": "LER curves for replica codes were labeled with their full (n,k,d), not their base component.",
        "computed": {
            "total_curves": len(figure_index["curves"]),
            "relabeled_curves": [
                {"curve_id": c["curve_id"], "displayed_label": c["displayed_label"]}
                for c in relabeled
            ],
        },
        "verdict": "corrected",
    }


def compute_lc_counts_passthrough() -> dict:
    summary = json.loads(LC_SUMMARY_PATH.read_bytes())
    return {
        "claim_id": "lc_equivalence_counts",
        "paper_anchor": "paper.tex:462,488 (11/357 LC-equivalence split)",
        "paper_claim": "11 of 368 PBB codes are CSS-equivalent under tested single-qubit Clifford patterns (10 non-uniform Hadamard, 1 uniform S); 357 are not.",
        "computed": {
            "proved_css": summary["lc_conclusion_counts"]["proved_css"],
            "not_found_in_tested_families": summary["lc_conclusion_counts"]["not_found_in_tested_families"],
            "total": summary["expected_digest_count"],
        },
        "verdict": "confirmed",
    }


def build_report() -> dict:
    manifest = load_manifest()
    conn_by_digest = load_connectivity()
    digest_to_record = {r["canonical_digest"]: r for r in manifest["records"]}

    tab_codes_claim = compute_tab_codes_decomposability(digest_to_record, conn_by_digest)

    claims = [
        tab_codes_claim,
        compute_n360_replicas(tab_codes_claim),
        compute_max_k_connected_simulated(conn_by_digest),
        compute_144_54_4_replica(tab_codes_claim),
        compute_univariate_css_decomposability(manifest, conn_by_digest),
        compute_connected_css_k_maxima(manifest, conn_by_digest),
        compute_360_60_6_replica(manifest, conn_by_digest),
        compute_max_connected_pbb_k(manifest, conn_by_digest),
        compute_pbb_best_rows_connected(digest_to_record, conn_by_digest),
        compute_highest_k_connected_exact_d12(manifest, conn_by_digest),
        compute_ler_replica_relabeling(),
        compute_lc_counts_passthrough(),
    ]

    mode = manifest["mode"]
    mode_note = (
        (
            "Computed against the current core-only manifest (99 CSS + 368 PBB classes). "
            "WS0's post-hoc verification has not yet run and its extension is not merged. "
            "WS-D re-runs this script after that completes; these are NOT final-v2 values."
        )
        if mode == "core-only"
        else (
            "Computed against the final merged manifest (published core plus WS0's verified "
            "extension). These are the final-v2 values."
        )
    )

    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "mode": mode,
        "mode_note": mode_note,
        "manifest_counts": manifest["counts"],
        "claims": claims,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Manuscript impact report",
        "",
        f"Mode: **{report['mode']}**. {report['mode_note']}",
        "",
        f"Manifest counts: {json.dumps(report['manifest_counts'])}",
        "",
    ]
    for claim in report["claims"]:
        lines.append(f"## {claim['claim_id']}")
        lines.append("")
        lines.append(f"- Anchor: {claim['paper_anchor']}")
        lines.append(f"- Paper claim: {claim['paper_claim']}")
        lines.append(f"- Verdict: **{claim['verdict']}**")
        lines.append("- Computed:")
        lines.append("```json")
        lines.append(json.dumps(claim["computed"], indent=2, sort_keys=True))
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-output", default=str(JSON_OUTPUT_PATH))
    parser.add_argument("--md-output", default=str(MD_OUTPUT_PATH))
    args = parser.parse_args()

    report = build_report()

    Path(args.json_output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    Path(args.md_output).write_text(render_markdown(report).rstrip("\n") + "\n")

    print(f"Wrote {len(report['claims'])} claims to {args.json_output} and {args.md_output}")
    for claim in report["claims"]:
        print(f"  [{claim['verdict']:20s}] {claim['claim_id']}")


if __name__ == "__main__":
    main()

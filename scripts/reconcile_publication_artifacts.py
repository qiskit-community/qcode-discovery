"""Final exhaustive reconciliation gate for the arXiv v2 connectivity/
decomposability correction.

This is the last check before publication. It cross-references every generated
artifact (catalogue manifest, connectivity audit, PBB LC audit v2, the
catalogue render index, the pareto and LER figure indexes, the extension
label map, and the manuscript impact report) against every other -- by
digest, never by row order or label text -- and separately checks that the
named historical prose anchors in paper.tex/supplemental.tex actually
carry the corrected (or, for the three consistency-only anchors, still
unchanged) text. Anchors are matched by content, not by their original
line numbers: the WS5 prose pass substantially rewrote both files, so most
anchors now sit at different line numbers than they first did.

Nothing here re-derives the audits themselves (that would defeat the point
of a reconciliation gate duplicating, and potentially diverging from, the
logic under test) -- each check either recomputes a value from raw artifacts
using an independently-confirmed rule (e.g. the pareto figure panels' exact
filter predicates, read directly out of figures/plot_pareto_frontier.py) or
asserts two already-computed artifacts agree with each other.

Exit code is 0 iff every check passes, 1 otherwise -- the same fail-closed
convention as scripts/audit_catalogue_connectivity.py's own reconciliation
gate.

Example:
    uv run python scripts/reconcile_publication_artifacts.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import manuscript_impact_report as mir  # noqa: E402

RESULT_SCHEMA_VERSION = "publication-reconciliation-v1"

RESULTS_DIR = REPO_ROOT / "results"
PAPER_DIR = REPO_ROOT / "paper" / "2606.02418"
PAPER_TEX_PATH = PAPER_DIR / "paper.tex"
SUPPLEMENTAL_TEX_PATH = PAPER_DIR / "supplemental.tex"

MANIFEST_PATH = RESULTS_DIR / "catalogue_manifest.json"
LC_ROWS_PATH = RESULTS_DIR / "pbb_lc_audit_v2.jsonl"
LC_SUMMARY_PATH = RESULTS_DIR / "pbb_lc_audit_v2_summary.json"
RENDER_INDEX_PATH = RESULTS_DIR / "catalogue_render_index.json"
PARETO_INDEX_PATH = RESULTS_DIR / "pareto_figure_index.json"
LER_FIGURE_INDEX_PATH = RESULTS_DIR / "ler_figure_index.json"
EXTENSION_LABEL_MAP_PATH = RESULTS_DIR / "catalogue_extension_label_map_v2.json"
CSS_LABEL_MAP_V1_PATH = RESULTS_DIR / "css_label_map_v1.json"
PBB_LABEL_MAP_V1_PATH = RESULTS_DIR / "pbb_label_map_v1.json"
MANUSCRIPT_IMPACT_PATH = RESULTS_DIR / "manuscript_impact.json"

JSON_OUTPUT_PATH = RESULTS_DIR / "publication_reconciliation.json"
MD_OUTPUT_PATH = RESULTS_DIR / "publication_reconciliation.md"

PY_SCAN_DIRS = ["evaluation", "scripts", "evolve", "tests"]


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def load_label_lookup(extension_map: dict) -> dict[str, dict[str, str]]:
    """digest -> displayed label, per family: the frozen v1 maps for the
    published core, the v2 extension map for the verification extension."""
    labels: dict[str, dict[str, str]] = {"css": {}, "pbb": {}}
    for family, path in (("css", CSS_LABEL_MAP_V1_PATH), ("pbb", PBB_LABEL_MAP_V1_PATH)):
        for entry in load_json(path):
            labels[family][entry["digest"]] = entry["label"]
    # A v1 digest keeps its v1 label; check_extension_label_map_bijects_manifest
    # fails on any extension record that reuses a v1 digest or label.
    for entry in extension_map["records"]:
        labels[entry["code_type"]].setdefault(entry["digest"], entry["label"])
    return labels


def _check(check_id: str, description: str, passed: bool, details: dict) -> dict:
    return {
        "check_id": check_id,
        "description": description,
        "status": "pass" if passed else "fail",
        "details": details,
    }


# ---------------------------------------------------------------------------
# Cross-artifact digest/representation-set checks
# ---------------------------------------------------------------------------

def check_render_index_source_hashes_fresh(render_index: dict) -> dict:
    mismatches = {}
    for rel_name, expected_hash in render_index["source_hashes"].items():
        actual_hash = _sha256_file(RESULTS_DIR / rel_name)
        if actual_hash != expected_hash:
            mismatches[rel_name] = {"expected": expected_hash, "actual": actual_hash}
    return _check(
        "render_index_source_hashes_fresh",
        "catalogue_render_index.json's recorded source-file hashes match the "
        "current committed artifacts (no stale render since a source last changed).",
        not mismatches,
        {"checked": sorted(render_index["source_hashes"]), "mismatches": mismatches},
    )


def check_manifest_connectivity_digest_sets_match(manifest: dict, conn_by_digest: dict) -> dict:
    manifest_digests = {r["canonical_digest"] for r in manifest["records"]}
    conn_digests = set(conn_by_digest)
    only_manifest = manifest_digests - conn_digests
    only_conn = conn_digests - manifest_digests
    return _check(
        "manifest_connectivity_digest_sets_match",
        "Every manifest record has a connectivity-audit row and vice versa.",
        not only_manifest and not only_conn,
        {
            "only_in_manifest": sorted(only_manifest),
            "only_in_connectivity": sorted(only_conn),
            "manifest_count": len(manifest_digests),
            "connectivity_count": len(conn_digests),
        },
    )


def check_lc_audit_covers_all_pbb_digests(manifest: dict, lc_rows: list[dict]) -> dict:
    pbb_digests = {r["canonical_digest"] for r in manifest["records"] if r["family"] == "pbb"}
    lc_digests = {r["canonical_digest"] for r in lc_rows}
    only_manifest = pbb_digests - lc_digests
    only_lc = lc_digests - pbb_digests
    return _check(
        "lc_audit_covers_all_pbb_digests",
        "pbb_lc_audit_v2.jsonl's digest set exactly equals the manifest's PBB digest set.",
        not only_manifest and not only_lc,
        {
            "only_in_manifest_pbb": sorted(only_manifest),
            "only_in_lc_audit": sorted(only_lc),
            "pbb_count": len(pbb_digests),
            "lc_row_count": len(lc_digests),
        },
    )


def check_lc_summary_counts_match_rows(lc_rows: list[dict], lc_summary: dict) -> dict:
    from collections import Counter

    conclusion_counts = Counter(r["lc_conclusion"] for r in lc_rows)
    expected = {
        "proved_css": conclusion_counts.get("proved_css", 0),
        "not_found_in_tested_families": conclusion_counts.get("not_found_in_tested_families", 0),
    }
    actual = lc_summary["lc_conclusion_counts"]
    return _check(
        "lc_summary_counts_match_rows",
        "pbb_lc_audit_v2_summary.json's lc_conclusion_counts match a fresh "
        "tally of pbb_lc_audit_v2.jsonl.",
        expected == actual and lc_summary["actual_digest_count"] == len(lc_rows),
        {"expected": expected, "recorded": actual, "row_count": len(lc_rows)},
    )


def check_core_lc_counts_match_paper_11_357(manifest: dict, lc_rows: list[dict]) -> dict:
    core_pbb_digests = {
        r["canonical_digest"]
        for r in manifest["records"]
        if r["family"] == "pbb" and r["origin"] == "published_core"
    }
    core_rows = [r for r in lc_rows if r["canonical_digest"] in core_pbb_digests]
    proved = [r for r in core_rows if r["lc_conclusion"] == "proved_css"]
    not_found = sum(1 for r in core_rows if r["lc_conclusion"] == "not_found_in_tested_families")
    hadamard = sum(1 for r in proved if r.get("lc_hadamard_css"))
    uniform_s = sum(1 for r in proved if r.get("lc_uniform_36_css"))
    ok = (
        len(core_rows) == 368
        and len(proved) == 11
        and not_found == 357
        and hadamard == 10
        and uniform_s == 1
    )
    return _check(
        "core_pbb_lc_counts_match_paper_claim",
        "Filtering pbb_lc_audit_v2.jsonl to origin=='published_core' PBB "
        "digests reproduces the paper's 11/357 (10 non-uniform Hadamard + "
        "1 uniform S) core LC split (paper.tex old lines 193, 462, 488, 1029, 1083).",
        ok,
        {
            "core_row_count": len(core_rows),
            "proved_css": len(proved),
            "not_found_in_tested_families": not_found,
            "hadamard": hadamard,
            "uniform_s": uniform_s,
        },
    )


def check_full_v2_lc_counts_match_61_988(lc_summary: dict) -> dict:
    counts = lc_summary["lc_conclusion_counts"]
    ok = counts.get("proved_css") == 61 and counts.get("not_found_in_tested_families") == 988
    return _check(
        "full_v2_lc_counts_match_paper_claim",
        "pbb_lc_audit_v2_summary.json's full-catalogue LC split matches the "
        "paper's 61/988 full-v2 figure (paper.tex old lines 1029, 1083; current 194, 1113).",
        ok,
        {"lc_conclusion_counts": counts},
    )


def check_pareto_panels_match_filter_rules(manifest: dict, conn_by_digest: dict, pareto_index: dict) -> dict:
    """Re-derives each panel's expected digest set from the manifest +
    connectivity audit using the exact predicates read directly out of
    figures/plot_pareto_frontier.py (kd panels = all connected records of
    that family; fom panels additionally require d>=4 for CSS, d>=6 for
    PBB), then asserts set-equality against what's actually in the
    committed figure index -- never re-implements replica/frontier logic."""
    panel_digests: dict[str, set[str]] = {"kd_css": set(), "fom_css": set(), "kd_pbb": set(), "fom_pbb": set()}
    for point in pareto_index["points"]:
        panel_digests[point["panel"]].add(point["digest"])

    expected: dict[str, set[str]] = {k: set() for k in panel_digests}
    for record in manifest["records"]:
        conn = conn_by_digest[record["canonical_digest"]]
        if not conn["is_connected"]:
            continue
        digest = record["canonical_digest"]
        d_value = conn.get("distance_value")
        if record["family"] == "css":
            expected["kd_css"].add(digest)
            if d_value is not None and d_value >= 4:
                expected["fom_css"].add(digest)
        elif record["family"] == "pbb":
            expected["kd_pbb"].add(digest)
            if d_value is not None and d_value >= 6:
                expected["fom_pbb"].add(digest)

    mismatches = {}
    for panel in expected:
        only_expected = expected[panel] - panel_digests[panel]
        only_actual = panel_digests[panel] - expected[panel]
        if only_expected or only_actual or not panel_digests[panel]:
            mismatches[panel] = {
                "missing_from_index": sorted(only_expected),
                "unexpected_in_index": sorted(only_actual),
                "empty_panel": not panel_digests[panel],
            }

    content_problems = pareto_point_content_problems(manifest, pareto_index)

    return _check(
        "pareto_panels_match_filter_rules",
        "pareto_figure_index.json's 4 panels are non-empty and exactly match "
        "the connected/distance-threshold filter rules in "
        "plot_pareto_frontier.py, re-derived independently from the manifest "
        "+ connectivity audit; every point's coordinates, evidence tier, "
        "marker, frontier flag and d_min status match the manifest record.",
        not mismatches and not content_problems,
        {
            "panel_counts": {k: len(v) for k, v in panel_digests.items()},
            "mismatches": mismatches,
            "content_problems": content_problems,
        },
    )


EVIDENCE_MARKERS = {"exact": "o", "lower_bound": "^", "upper_bound": "s", "reported": "D"}
# The figure palette, pinned here so a recolored family fails the gate.
CSS_FAMILY_COLORS = {
    "xy-swap": "#2196F3", "constant": "#FF9800", "mixed": "#9C27B0",
    "univariate": "#4CAF50", "other": "#757575",
}
PBB_POINT_COLOR = "#0072B2"


def _css_structural_family(A_terms, B_terms) -> str:
    """The Pareto figure's structural family of a CSS code from its primary
    (A, B) terms (a second copy of plot_pareto_frontier.classify_structure):
    constant monomials are dropped first; any x^a y^b term with a, b > 0 is
    mixed; an empty polynomial is constant; A and B each with both pure-x
    and pure-y terms is xy-swap; A and B each in one variable is univariate."""
    A_var = [tuple(t) for t in A_terms if tuple(t) != (0, 0)]
    B_var = [tuple(t) for t in B_terms if tuple(t) != (0, 0)]
    if any(a > 0 and b > 0 for a, b in A_var + B_var):
        return "mixed"
    if not A_var or not B_var:
        return "constant"

    def pure(var, axis):
        return [t for t in var if t[1 - axis] == 0]

    if all(pure(v, 0) and pure(v, 1) for v in (A_var, B_var)):
        return "xy-swap"
    if all(len(pure(v, 0)) == len(v) or len(pure(v, 1)) == len(v) for v in (A_var, B_var)):
        return "univariate"
    return "other"


def _expected_family_and_color(record: dict) -> tuple[str | None, str]:
    if record["family"] == "css":
        rep = record["primary_representation"]
        family = _css_structural_family(rep["A_terms"], rep["B_terms"])
        return family, CSS_FAMILY_COLORS[family]
    return None, PBB_POINT_COLOR
FOM_PANEL_D_MIN = {"fom_css": 4, "fom_pbb": 6}
FRONTIER_TIERS = ("exact", "lower_bound")


def _expected_fom(record: dict) -> float | None:
    certainty = record["distance_certainty"]
    if certainty == "exact":
        return record["exact_fom"]
    if certainty == "upper_bound":
        return record["fom_ceiling"]
    if certainty == "reported":
        return record["reported_fom"]
    return None


def _strict_frontier_digests(points: list[dict]) -> set[str]:
    """A point is on its tier's (d, k) frontier iff no point of the same tier
    has d' >= d and k' >= k at a different (d', k'). Pairwise, so it does not
    share code with plot_pareto_frontier._frontier's sweep."""
    on_frontier = set()
    for tier in FRONTIER_TIERS:
        tier_points = [p for p in points if p["evidence_tier"] == tier]
        for p in tier_points:
            dominated = any(
                q["d"] >= p["d"] and q["k"] >= p["k"] and (q["d"], q["k"]) != (p["d"], p["k"])
                for q in tier_points
            )
            if not dominated:
                on_frontier.add(p["digest"])
    return on_frontier


def pareto_point_content_problems(manifest: dict, pareto_index: dict) -> list[dict]:
    """Per-point content check: each plotted point must carry the manifest
    record's n/k/d, the FOM for its evidence tier (and, for exact/upper-bound
    tiers, k*d^2/n), the tier's marker, the structural family re-derived from
    the primary representation (None for PBB) with its pinned palette color,
    a re-derived frontier flag on the kd
    panels, and the re-derived d_min/d_min_status on the FOM panels."""
    import math

    records = {r["canonical_digest"]: r for r in manifest["records"]}
    problems: list[dict] = []
    by_panel: dict[str, list[dict]] = {}
    for point in pareto_index["points"]:
        by_panel.setdefault(point["panel"], []).append(point)

    for panel, points in sorted(by_panel.items()):
        seen: set[str] = set()
        for point in points:
            digest = point["digest"]
            if digest in seen:
                problems.append({"panel": panel, "digest": digest, "field": "digest", "reason": "duplicate point"})
            seen.add(digest)
            record = records.get(digest)
            if record is None:
                problems.append({"panel": panel, "digest": digest, "field": "digest", "reason": "not in manifest"})
                continue
            expected = {
                "n": record["n"],
                "k": record["k"],
                "d": record["distance_value"],
                "fom": _expected_fom(record),
                "evidence_tier": record["distance_certainty"],
                "marker": EVIDENCE_MARKERS.get(record["distance_certainty"]),
            }
            expected["structural_family"], expected["color"] = _expected_family_and_color(record)
            for field, value in expected.items():
                if point.get(field) != value:
                    problems.append({
                        "panel": panel, "digest": digest, "field": field,
                        "index_value": point.get(field), "expected": value,
                    })
            if record["distance_certainty"] in ("exact", "upper_bound") and record["distance_value"] is not None:
                derived = record["k"] * record["distance_value"] ** 2 / record["n"]
                if point.get("fom") is None or not math.isclose(point["fom"], derived, rel_tol=1e-9):
                    problems.append({
                        "panel": panel, "digest": digest, "field": "fom",
                        "index_value": point.get("fom"), "expected_k_d2_over_n": derived,
                    })

        if panel.startswith("kd_"):
            frontier = _strict_frontier_digests(points)
            for point in points:
                expected_flag = point["digest"] in frontier
                if point.get("in_frontier") != expected_flag:
                    problems.append({
                        "panel": panel, "digest": point["digest"], "field": "in_frontier",
                        "index_value": point.get("in_frontier"), "expected": expected_flag,
                    })
        else:
            d_min = FOM_PANEL_D_MIN[panel]
            for point in points:
                tier = point.get("evidence_tier")
                expected_status = "certified" if tier in FRONTIER_TIERS else "not_excluded"
                expected_fields = {"in_frontier": False, "d_min": d_min, "d_min_status": expected_status}
                for field, value in expected_fields.items():
                    if point.get(field) != value:
                        problems.append({
                            "panel": panel, "digest": point["digest"], "field": field,
                            "index_value": point.get(field), "expected": value,
                        })
    return problems


def _ler_d_text(value, certainty: str) -> str | None:
    """LER legends show exact d plainly and an upper bound as "$\\leq$d".
    Legacy "reported" values have no LER rendering rule (they are not
    proven upper bounds), so None makes such a curve fail the check."""
    if certainty == "exact":
        return str(value)
    if certainty == "upper_bound":
        return f"$\\leq${value}"
    return None


def ler_curve_content_problems(manifest: dict, conn_by_digest: dict, ler_figure_index: dict) -> list[dict]:
    """Per-curve content check: family, displayed [[n,k,d]] label (and the
    base-component label for a relabeled replica) against the manifest and
    connectivity audit, a raw source row, and non-empty plotted samples that
    all point at this curve."""
    records = {r["canonical_digest"]: r for r in manifest["records"]}
    problems: list[dict] = []
    seen_ids: set[str] = set()
    source_cache: dict[Path, list[dict]] = {}
    for curve in ler_figure_index["curves"]:
        curve_id = curve["curve_id"]
        if curve_id in seen_ids:
            problems.append({"curve_id": curve_id, "reason": "duplicate curve_id"})
        seen_ids.add(curve_id)
        record = records.get(curve["manifest_digest"])
        if record is None:
            problems.append({"curve_id": curve_id, "reason": "manifest_digest not in manifest"})
            continue
        if curve["family"] != record["family"]:
            problems.append({"curve_id": curve_id, "reason": "family mismatch",
                             "figure_index_value": curve["family"], "manifest_value": record["family"]})
        d_text = _ler_d_text(record["distance_value"], record["distance_certainty"])
        if d_text is None:
            problems.append({"curve_id": curve_id, "reason": "no LER label rule for distance_certainty",
                             "distance_certainty": record["distance_certainty"]})
            continue
        expected = f"[[{record['n']},{record['k']},{d_text}]]"
        if record["family"] == "pbb":
            expected = f"PBB {expected}"
        if curve["is_relabeled_replica"]:
            conn = conn_by_digest.get(curve["manifest_digest"], {})
            multiplicity = curve.get("replica_multiplicity")
            sizes, ks = conn.get("component_sizes") or [], conn.get("component_k") or []
            base_d_text = _ler_d_text(conn.get("base_distance"), conn.get("base_distance_certainty"))
            if not sizes or not ks or base_d_text is None or not isinstance(multiplicity, int) \
                    or multiplicity < 2 or sizes[0] * multiplicity != record["n"] or ks[0] * multiplicity != record["k"]:
                problems.append({"curve_id": curve_id, "reason": "replica multiplicity/base component inconsistent with connectivity audit",
                                 "replica_multiplicity": multiplicity, "component_sizes": sizes, "component_k": ks})
                continue
            expected = f"{expected} $=$ [[{sizes[0]},{ks[0]},{base_d_text}]]$^{{\\oplus{multiplicity}}}$"
        if curve["displayed_label"] != expected:
            problems.append({"curve_id": curve_id, "reason": "displayed_label mismatch",
                             "figure_index_value": curve["displayed_label"], "expected": expected})
        if curve.get("raw_or_derived") != "raw" or not curve.get("source_path") or not isinstance(curve.get("source_row_index"), int):
            problems.append({"curve_id": curve_id, "reason": "curve is not bound to a raw source row"})
            continue
        sample_keys = curve.get("sample_keys") or []
        if not sample_keys:
            problems.append({"curve_id": curve_id, "reason": "no plotted samples"})
            continue
        if any(key[0] != curve_id for key in sample_keys):
            problems.append({"curve_id": curve_id, "reason": "sample_keys point at another curve"})
            continue
        source_path = REPO_ROOT / curve["source_path"]
        if source_path not in source_cache:
            data = load_json(source_path) if source_path.exists() else None
            source_cache[source_path] = [data] if isinstance(data, dict) else (data or [])
        rows = source_cache[source_path]
        if not 0 <= curve["source_row_index"] < len(rows):
            problems.append({"curve_id": curve_id, "reason": "source_row_index out of range", "source_path": curve["source_path"]})
            continue
        error_rates = rows[curve["source_row_index"]].get("error_rates") or []
        expected_indices = [i for i, e in enumerate(error_rates) if e["logical_error_rate"] > 0]
        if [key[1] for key in sample_keys] != expected_indices:
            problems.append({"curve_id": curve_id, "reason": "sample_keys != the source row's nonzero-LER samples",
                             "figure_index_indices": [key[1] for key in sample_keys], "expected": expected_indices})
    return problems


LER_IDENTITY_FILE = "results/ler_code_identity.json"
LER_IDENTITY_FIELDS = ("source_path", "source_row_index", "manifest_digest", "family", "noise_model")


def ler_identity_problems(ler_figure_index: dict, identity: dict, fresh_identity: dict | None) -> list[dict]:
    """Each LER curve must come from ler_code_identity.json, which must equal
    a fresh rebuild from the raw sources and generator scripts: the curve's
    source row, digest, family and noise model equal its identity entry,
    its source file still has the recorded sha256, and a relabeled replica
    has the derived base curve with the same base digest and multiplicity."""
    problems: list[dict] = []
    if ler_figure_index.get("source_identity_file") != LER_IDENTITY_FILE:
        problems.append({"reason": "figure index does not name the identity file",
                         "source_identity_file": ler_figure_index.get("source_identity_file")})
    if fresh_identity is None:
        problems.append({"reason": "fresh identity rebuild had join errors"})
    elif fresh_identity != identity:
        problems.append({"reason": "ler_code_identity.json differs from a fresh rebuild"})
    raw, derived = identity.get("raw_curves") or {}, identity.get("derived_curves") or {}
    for curve in ler_figure_index["curves"]:
        curve_id = curve["curve_id"]
        entry = raw.get(curve_id)
        if entry is None:
            problems.append({"curve_id": curve_id, "reason": "curve_id not in the identity file"})
            continue
        for field in LER_IDENTITY_FIELDS:
            if curve.get(field) != entry.get(field):
                problems.append({"curve_id": curve_id, "field": field,
                                 "figure_index_value": curve.get(field), "identity_value": entry.get(field)})
        source = REPO_ROOT / entry["source_path"]
        if not source.exists() or _sha256_file(source) != entry.get("source_sha256"):
            problems.append({"curve_id": curve_id, "reason": "source file sha256 differs from the identity file"})
        base = derived.get(f"{curve_id}:base")
        if curve["is_relabeled_replica"]:
            if base is None or base.get("parent_curve_id") != curve_id \
                    or base.get("base_component_digest") != curve.get("base_component_digest") \
                    or base.get("replica_multiplicity") != curve.get("replica_multiplicity"):
                problems.append({"curve_id": curve_id, "reason": "replica does not match its derived base curve",
                                 "derived": base})
        elif base is not None:
            problems.append({"curve_id": curve_id, "reason": "identity file derives a base curve for a non-replica"})
    return problems


def check_ler_figure_bound_to_code_identity(ler_figure_index: dict, identity: dict, fresh_identity: dict | None) -> dict:
    problems = ler_identity_problems(ler_figure_index, identity, fresh_identity)
    return _check(
        "ler_figure_bound_to_code_identity",
        "ler_code_identity.json equals a fresh rebuild; every LER figure curve "
        "is an identity raw curve with the same source row, digest, family and "
        "noise model, its source file has the recorded sha256, and each "
        "relabeled replica matches its derived base curve.",
        not problems,
        {"curve_count": len(ler_figure_index["curves"]), "problems": problems},
    )


def check_ler_replica_relabeling_matches_connectivity(manifest: dict, conn_by_digest: dict, ler_figure_index: dict) -> dict:
    mismatches = []
    if not ler_figure_index["curves"]:
        mismatches.append({"reason": "ler_figure_index.json has no curves"})
    for curve in ler_figure_index["curves"]:
        digest = curve["manifest_digest"]
        conn = conn_by_digest.get(digest)
        if conn is None:
            mismatches.append({"curve_id": curve["curve_id"], "reason": "manifest_digest not in connectivity audit"})
            continue
        expected_relabeled = bool(conn.get("is_homogeneous_replica"))
        if curve["is_relabeled_replica"] != expected_relabeled:
            mismatches.append({
                "curve_id": curve["curve_id"],
                "reason": "is_relabeled_replica mismatch",
                "figure_index_value": curve["is_relabeled_replica"],
                "connectivity_value": expected_relabeled,
            })
            continue
        if expected_relabeled and curve["base_component_digest"] != conn.get("base_component_digest"):
            mismatches.append({
                "curve_id": curve["curve_id"],
                "reason": "base_component_digest mismatch",
                "figure_index_value": curve["base_component_digest"],
                "connectivity_value": conn.get("base_component_digest"),
            })
    content_problems = ler_curve_content_problems(manifest, conn_by_digest, ler_figure_index)
    return _check(
        "ler_replica_relabeling_matches_connectivity",
        "ler_figure_index.json has at least one curve; per curve, "
        "is_relabeled_replica/base_component_digest match the connectivity "
        "audit's is_homogeneous_replica/base_component_digest, and the "
        "family, displayed [[n,k,d]] label and plotted samples match the "
        "manifest record and the curve's raw source row.",
        not mismatches and not content_problems,
        {
            "curve_count": len(ler_figure_index["curves"]),
            "mismatches": mismatches,
            "content_problems": content_problems,
        },
    )


def check_extension_label_map_bijects_manifest(
    manifest: dict, extension_map: dict, v1_maps: dict[str, list[dict]] | None = None
) -> dict:
    """Labels are append-only per (code_type, block length n) -- e.g. PBB
    label '48' is reused once at n=36 and once at n=72 -- so the bijection
    is scoped to (code_type, n, label), not (code_type, label) alone. The
    scope covers the frozen v1 labels too: an extension label must not
    reuse a v1 label at the same n, and no extension digest may be a v1 one."""
    if v1_maps is None:
        v1_maps = {"css": load_json(CSS_LABEL_MAP_V1_PATH), "pbb": load_json(PBB_LABEL_MAP_V1_PATH)}
    manifest_ext = {
        "css": {r["canonical_digest"] for r in manifest["records"] if r["family"] == "css" and r["origin"] == "verified_extension"},
        "pbb": {r["canonical_digest"] for r in manifest["records"] if r["family"] == "pbb" and r["origin"] == "verified_extension"},
    }
    map_digests: dict[str, set[str]] = {"css": set(), "pbb": set()}
    label_by_key: dict[str, dict[tuple, set[str]]] = {"css": {}, "pbb": {}}
    for code_type, entries in v1_maps.items():
        for entry in entries:
            label_by_key[code_type].setdefault((entry["n"], entry["label"]), set()).add(entry["digest"])
    v1_digests = {code_type: {e["digest"] for e in entries} for code_type, entries in v1_maps.items()}
    ext_counts: dict[str, dict[str, int]] = {"css": {}, "pbb": {}}
    for rec in extension_map["records"]:
        code_type = rec["code_type"]
        map_digests[code_type].add(rec["digest"])
        ext_counts[code_type][rec["digest"]] = ext_counts[code_type].get(rec["digest"], 0) + 1
        key = (rec["n"], rec["label"])
        label_by_key[code_type].setdefault(key, set()).add(rec["digest"])

    mismatches = {}
    for code_type in ("css", "pbb"):
        only_manifest = manifest_ext[code_type] - map_digests[code_type]
        only_map = map_digests[code_type] - manifest_ext[code_type]
        dup_labels = [
            {"n": key[0], "label": key[1], "digests": sorted(digests)}
            for key, digests in label_by_key[code_type].items()
            if len(digests) > 1
        ]
        dup_records = sorted(d for d, c in ext_counts[code_type].items() if c > 1)
        in_v1 = sorted(map_digests[code_type] & v1_digests[code_type])
        if only_manifest or only_map or dup_labels or dup_records or in_v1:
            mismatches[code_type] = {
                "only_in_manifest_extension": sorted(only_manifest),
                "only_in_label_map": sorted(only_map),
                "duplicate_labels": dup_labels,
                "duplicate_extension_records": dup_records,
                "extension_digests_in_v1": in_v1,
            }

    # A bijection still holds when two labels are swapped: the records must
    # be exactly the ones the renderer's minting rules give.
    import render_catalogue_tables

    minting_error, differing = None, []
    try:
        expected = render_catalogue_tables.expected_extension_records(manifest, v1_maps["css"], v1_maps["pbb"])
    except render_catalogue_tables.RenderError as exc:
        expected, minting_error = None, str(exc)
    else:
        differing = sorted(
            f"{r['code_type']}:{r['n']}:{r['digest']}:{r['label']}"
            for r in [r for r in extension_map["records"] if r not in expected]
            + [r for r in expected if r not in extension_map["records"]]
        )
    records_equal = expected is not None and extension_map["records"] == expected
    metadata_problems = render_catalogue_tables.extension_map_metadata_problems(extension_map)

    return _check(
        "extension_label_map_bijects_manifest",
        "catalogue_extension_label_map_v2.json's digest set is a label-"
        "bijection with the manifest's origin=='verified_extension' records, "
        "split by CSS/PBB, with labels scoped per block length n and unique "
        "across the frozen v1 maps and the extension map; its records "
        "equal the renderer's minting rules (expected_extension_records); and "
        "its schema/encoder versions, counts and v1-map hashes equal what the "
        "freeze writes (extension_map_metadata_problems).",
        not mismatches and records_equal and not metadata_problems,
        {
            "metadata_problems": metadata_problems,
            "manifest_extension_counts": {k: len(v) for k, v in manifest_ext.items()},
            "label_map_counts": {k: len(v) for k, v in map_digests.items()},
            "mismatches": mismatches,
            "minting_error": minting_error,
            "records_differing_from_minting_rules": differing,
            "records_equal_minting_rules": records_equal,
        },
    )


def check_render_index_covers_manifest_once(manifest: dict, render_index: dict) -> dict:
    """CSS rows are per-representation (one row per BLISS-distinct
    polynomial presentation of a class, keyed by representation_fingerprint;
    248 rows / 122 classes), so digest coverage -- not row count -- is the
    invariant there. PBB rows have no representation concept: exactly one
    row per manifest digest."""
    from collections import Counter

    manifest_digests = {r["canonical_digest"] for r in manifest["records"]}
    css_rows = [row for rows in render_index["css_table"].values() for row in rows]
    pbb_rows = [row for rows in render_index["pbb_table"].values() for row in rows]
    all_digests = {row["digest"] for row in css_rows} | {row["digest"] for row in pbb_rows}

    fp_counts = Counter(row["representation_fingerprint"] for row in css_rows)
    duplicate_css_fingerprints = sorted(fp for fp, n in fp_counts.items() if n > 1)

    pbb_digest_counts = Counter(row["digest"] for row in pbb_rows)
    duplicate_pbb_digests = sorted(d for d, n in pbb_digest_counts.items() if n > 1)

    only_manifest = manifest_digests - all_digests
    only_render = all_digests - manifest_digests

    return _check(
        "render_index_covers_manifest_exactly_once",
        "catalogue_render_index.json's css_table+pbb_table rows exactly "
        "cover the (non-empty) manifest's digest set; every PBB row is a "
        "distinct digest and every CSS row a distinct representation_fingerprint.",
        bool(manifest_digests) and not duplicate_css_fingerprints and not duplicate_pbb_digests
        and not only_manifest and not only_render,
        {
            "css_row_count": len(css_rows),
            "pbb_row_count": len(pbb_rows),
            "unique_digests": len(all_digests),
            "empty_manifest": not manifest_digests,
            "duplicate_css_fingerprints": duplicate_css_fingerprints,
            "duplicate_pbb_digests": duplicate_pbb_digests,
            "only_in_manifest": sorted(only_manifest),
            "only_in_render_index": sorted(only_render),
        },
    )


def _render_d_text(value, certainty: str) -> str | None:
    """The catalogue tables' distance cell: plain exact d, "$\\leq$d" for an
    upper bound, "d$^{*}$" for a legacy reported value, "?" for no value."""
    if value is None:
        return "?"
    if certainty == "exact":
        return str(value)
    if certainty == "upper_bound":
        return f"$\\leq${value}"
    if certainty == "reported":
        return f"{value}$^{{*}}$"
    return None


def render_row_content_problems(
    manifest: dict, conn_by_digest: dict, lc_by_digest: dict, labels: dict[str, dict[str, str]], render_index: dict
) -> list[dict]:
    """Per-row content check of catalogue_render_index.json: each row sits in
    its record's n-bucket, carries its record's label (frozen v1 map for the
    core, v2 extension map otherwise), distance cell, connectivity flags and
    (PBB) LC conclusion, and each CSS class has one row per representation."""
    from collections import Counter

    records = {r["canonical_digest"]: r for r in manifest["records"]}
    problems: list[dict] = []
    css_rows_per_digest: Counter = Counter()
    for family, table_key in (("css", "css_table"), ("pbb", "pbb_table")):
        rows = [(n_key, row) for n_key, bucket in render_index[table_key].items() for row in bucket]
        if any(r["family"] == family for r in records.values()) and not rows:
            problems.append({"table": table_key, "reason": "table has no rows"})
        for n_key, row in rows:
            digest = row["digest"]
            record = records.get(digest)
            if record is None or record["family"] != family:
                problems.append({"table": table_key, "digest": digest, "reason": "row digest is not a manifest record of this family"})
                continue
            if family == "css":
                css_rows_per_digest[digest] += 1
            conn = conn_by_digest.get(digest, {})
            expected = {
                "n_bucket": str(record["n"]),
                "label": labels[family].get(digest),
                "distance_value_text": _render_d_text(record["distance_value"], record["distance_certainty"]),
                "is_connected": conn.get("is_connected"),
                "is_decomposable": conn.get("is_decomposable"),
            }
            if family == "pbb":
                expected["lc_conclusion"] = lc_by_digest.get(digest, {}).get("lc_conclusion")
            actual = dict(row, n_bucket=str(n_key))
            for field, value in expected.items():
                if value is None or actual.get(field) != value:
                    problems.append({
                        "table": table_key, "digest": digest, "field": field,
                        "index_value": actual.get(field), "expected": value,
                    })
    for digest, record in records.items():
        if record["family"] == "css" and css_rows_per_digest[digest] != len(record["representations"]):
            problems.append({
                "table": "css_table", "digest": digest, "reason": "row count != representation count",
                "rows": css_rows_per_digest[digest], "representations": len(record["representations"]),
            })
    rendered_fps: dict[str, list[str]] = {}
    for bucket in render_index["css_table"].values():
        for row in bucket:
            rendered_fps.setdefault(row["digest"], []).append(row.get("representation_fingerprint"))
    for digest, record in records.items():
        if record["family"] != "css":
            continue
        expected_fps = sorted(_representation_fingerprint(rep) for rep in record["representations"])
        if sorted(rendered_fps.get(digest, []), key=str) != expected_fps:
            problems.append({
                "table": "css_table", "digest": digest, "field": "representation_fingerprint",
                "index_value": sorted(rendered_fps.get(digest, []), key=str), "expected": expected_fps,
            })
    return problems


def _representation_fingerprint(rep: dict) -> str:
    """The render index's fingerprint of one polynomial presentation,
    recomputed here from the manifest representation (a second copy of the
    rule in render_catalogue_tables._representation_fingerprint)."""
    payload = {
        "ell": rep["ell"], "m": rep["m"],
        "A_terms": [list(t) for t in rep["A_terms"]],
        "B_terms": [list(t) for t in rep["B_terms"]],
    }
    if rep.get("C_terms") is not None or rep.get("D_terms") is not None:
        payload["C_terms"] = [list(t) for t in (rep.get("C_terms") or [])]
        payload["D_terms"] = [list(t) for t in (rep.get("D_terms") or [])]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def check_render_index_row_values_match_sources(
    manifest: dict, conn_by_digest: dict, lc_by_digest: dict, labels: dict[str, dict[str, str]], render_index: dict
) -> dict:
    problems = render_row_content_problems(manifest, conn_by_digest, lc_by_digest, labels, render_index)
    return _check(
        "render_index_row_values_match_sources",
        "Every catalogue_render_index.json row carries its manifest record's "
        "block length, label, distance cell text, connectivity-audit "
        "is_connected/is_decomposable and (PBB) LC-audit lc_conclusion; each "
        "CSS class has one row per manifest representation; no table is empty.",
        not problems,
        {"problem_count": len(problems), "problems": problems[:50]},
    )


def check_manuscript_impact_report_fresh(fresh_report: dict) -> dict:
    persisted = load_json(MANUSCRIPT_IMPACT_PATH)
    matches = fresh_report == persisted
    return _check(
        "manuscript_impact_report_fresh",
        "results/manuscript_impact.json exactly matches a fresh re-run of "
        "scripts/manuscript_impact_report.py's build_report() against the "
        "current artifacts (no stale, unregenerated report).",
        matches,
        {} if matches else {"note": "persisted report differs from a fresh rebuild; re-run scripts/manuscript_impact_report.py"},
    )


# ---------------------------------------------------------------------------
# tab:codes footnote/decomposability consistency
# ---------------------------------------------------------------------------

# Non-greedy .+? (not [^}]+) because some labels contain a nested brace
# group -- e.g. [[360,20,<=14]] renders as $\code{360,20,{\leq}14}$ -- and
# [^}]+ would stop at that inner "}" instead of the macro's true close.
_TABLE_ROW_PATTERN = re.compile(r"\$\\code\{(.+?)\}\$([^&]*)&")

# [[144,54,4]] was itself corrected in this revision to [[144,54,2]] (a
# 9-fold homogeneous replica of [[16,6,2]], base d=2) -- the rendered table
# row uses the corrected label, not the originally-reported one.
_TAB_CODES_LABEL_PROSE_OVERRIDES = {"[[144,54,4]]": "[[144,54,2]]"}


def _paper_code_macro_arg(label: str) -> str:
    inner = label.strip("[]")
    return inner.replace("<=", "{\\leq}")


def _extract_tab_codes_table_text(paper_tex_text: str) -> str:
    label_idx = paper_tex_text.index("\\label{tab:codes}")
    begin_idx = paper_tex_text.index("\\begin{tabular}", label_idx)
    end_idx = paper_tex_text.index("\\end{tabular}", begin_idx)
    return paper_tex_text[begin_idx:end_idx]


def check_tab_codes_footnotes_match_decomposability(tab_codes_claim: dict, paper_tex_text: str) -> dict:
    table_text = _extract_tab_codes_table_text(paper_tex_text)
    footnote_by_macro_arg = {
        match.group(1): "otimes" in match.group(2)
        for match in _TABLE_ROW_PATTERN.finditer(table_text)
    }

    mismatches = []
    for row in tab_codes_claim["computed"]["rows"]:
        rendered_label = _TAB_CODES_LABEL_PROSE_OVERRIDES.get(row["label"], row["label"])
        macro_arg = _paper_code_macro_arg(rendered_label)
        if macro_arg not in footnote_by_macro_arg:
            mismatches.append({"label": row["label"], "reason": f"macro arg {macro_arg!r} not found in tab:codes"})
            continue
        has_footnote = footnote_by_macro_arg[macro_arg]
        if has_footnote != row["is_decomposable"]:
            mismatches.append({
                "label": row["label"],
                "rendered_as": rendered_label,
                "is_decomposable": row["is_decomposable"],
                "has_otimes_footnote": has_footnote,
            })

    return _check(
        "tab_codes_footnotes_match_decomposability",
        "Every tab:codes row's otimes (homogeneous-direct-sum) footnote "
        "marker is present iff the connectivity audit flags that row's "
        "digest decomposable.",
        not mismatches,
        {
            "row_count": len(tab_codes_claim["computed"]["rows"]),
            "table_rows_found": len(footnote_by_macro_arg),
            "mismatches": mismatches,
        },
    )


# ---------------------------------------------------------------------------
# Content-based historical anchor checks (line numbers shifted; match by text)
# ---------------------------------------------------------------------------

PAPER_TEX_CORRECTED_ANCHOR_SUBSTRINGS = {
    "old_51": "a systematic connectivity/decomposability audit, and local-Clifford equivalence checks (structured but not exhaustive; Appendix~\\ref{app:lc})",
    "old_52": "the workflow certifies 1{,}070 indecomposable candidate codes: 54 CSS bivariate-bicycle codes and 1{,}016 non-CSS perturbed variants",
    "old_96": "a systematic Tanner-graph connectivity/decomposability audit (Sec.~\\ref{sec:ws0})",
    "old_100": "as a direct sum of two gross codes prior to this revision; that diagnosis was ad hoc",
    "old_239": "The systematic decomposability audit (Sec.~\\ref{sec:ws0}) is new to this revision",
    "old_324": "Of the 99 core CSS equivalence classes (five original campaigns), all 99 carry certified distance evidence",
    "old_434": "and was the only such diagnosis performed pre-v2; no general screen existed at the time",
    "old_731": "BLISS deduplication reducing 659 tuple-distinct PBB codes to 368 BLISS-distinct ones",
    "old_759": "that one-off diagnosis was, however, never generalized into a systematic screen until this revision's connectivity audit",
    # The highest-k claim holds only at check weight 6; the weight-8
    # [[360,18,12]] reaches k = 18.
    "old_436": "is the highest-$k$ indecomposable weight-6 CSS code at $d = 12$; across all check weights, the weight-8 $\\code{360,18,12}$",
    "extension_scope_campaigns_1_3": "Campaigns~1--3 did not persist a per-candidate record of the CSS codes they evaluated",
    # The whole row, so the PDF probe can locate it (the marker cells alone
    # are too short to probe).
    "tab_codes_legacy_144_24_6": "$\\code{144,24,6}$$^{\\otimes}$ & $(12,6)$ & $x^6{+}y{+}y^2$ & $y^3{+}x^2{+}x^4$ & 6$^{*}$ & 6.0$^{*}$",
    "tab_useful_ceiling_block": "This work, ceiling only (not proven to pass the selection):",
    "tab_useful_split_counts": "27 CSS and 32 PBB codes meet the selection with a certified exact distance; 16 CSS and 65 PBB codes reach it only on a ceiling",
}

PAPER_TEX_UNCHANGED_ANCHOR_SUBSTRINGS = {
    "old_102": "identification of four algebraic families",
    "old_1029": "local Clifford, or LC, equivalence)",
}

SUPPLEMENTAL_TEX_CORRECTED_ANCHOR_SUBSTRINGS = {
    "old_50": "undisclosed homogeneous direct sums",
    "trust_filter_rows_show_milp_bound": "both show the certified MILP upper bound, not a BP-OSD value",
    "utility_counts_split_by_evidence": "With a certified exact distance, 27 CSS and 32 non-CSS codes meet this selection",
}

LC_COUNT_ANCHOR_SUBSTRINGS = {
    "old_193": "11 of the 368 PBB codes are CSS-equivalent",
    "old_462_483": "eleven of the 368 core PBB codes are CSS-equivalent",
    "old_488_509": "identifies 11 of the 368 core codes as CSS-equivalent",
    "old_1029_1111": "In total, 11 of the 368 core PBB codes are CSS-equivalent",
    "old_1083_1113": "identify 61 as CSS-equivalent and leave 988 CSS-inequivalent",
}


def check_anchor_substrings_present(name: str, text: str, anchors: dict[str, str]) -> dict:
    missing = {key: substring for key, substring in anchors.items() if substring not in text}
    return _check(
        f"{name}_anchor_substrings_present",
        f"Every named historical anchor's expected text is present verbatim in {name}.",
        not missing,
        {"checked": sorted(anchors), "missing": missing},
    )


# ---------------------------------------------------------------------------
# Rendered and compiled outputs: the files on disk are the ones the sources
# produce, and the compiled PDFs show the rendered text. pdftotext proves the
# text content only, not the pixels of an embedded figure; the figure files
# are bound to their indexes by sha256 instead.
# ---------------------------------------------------------------------------

# None when pdftotext is not on PATH; the PDF checks then fail closed.
PDFTOTEXT = shutil.which("pdftotext")
PAPER_PDF_PATH = PAPER_DIR / "paper.pdf"
SUPPLEMENTAL_PDF_PATH = PAPER_DIR / "supplemental.pdf"
FIGURE_OUTPUTS = {
    "pareto": ("paper/2606.02418/figures/fig_pareto_frontier.pdf", "paper/2606.02418/figures/fig_pareto_frontier.png"),
    "ler": ("paper/2606.02418/figures/fig_ler_curves.pdf", "paper/2606.02418/figures/fig_ler_curves.png"),
}
# Anchors whose probe is shorter than this carry too little text to locate
# in the PDF; they are listed, not matched.
MIN_ANCHOR_PROBE_LENGTH = 12
_PROBE_CHARS = re.compile(r"[^0-9A-Za-z.,()≤]")


def pdf_text(path: Path, raw: bool = False) -> str | None:
    """pdftotext output for a PDF, or None when pdftotext or the PDF is
    missing (the checks then fail closed)."""
    import subprocess

    if PDFTOTEXT is None or not path.exists():
        return None
    # -raw keeps the content-stream order, so a table row's cells and
    # their superscripts stay in typeset order (-layout splits some rows).
    args = [PDFTOTEXT] + (["-raw"] if raw else []) + [str(path), "-"]
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def _probe(text: str) -> str:
    """Letters, digits and .,()≤ only, so TeX markup, line-break hyphens,
    page furniture whitespace and unextractable glyphs (∗, †) never decide
    a match."""
    import unicodedata

    text = unicodedata.normalize("NFKC", text).replace("\\leq", "≤")
    text = re.sub(r"\\[A-Za-z]+", "", text)
    return _PROBE_CHARS.sub("", text)


def _tex_anchor_fragments(anchor: str) -> list[str]:
    """A TeX anchor as plain-text probes; a \\ref or \\label renders as a
    number the TeX does not hold, so it splits the anchor."""
    return [p for p in (_probe(part) for part in re.split(r"\\(?:ref|label)\{[^}]*\}", anchor)) if p]


def anchor_probe_problems(pdf_plain: str, anchors: dict[str, str]) -> tuple[list[str], list[str]]:
    """(anchor keys whose fragments are not found in order, keys too short
    to probe)."""
    missing, short = [], []
    for key, anchor in sorted(anchors.items()):
        fragments = _tex_anchor_fragments(anchor)
        if sum(len(f) for f in fragments) < MIN_ANCHOR_PROBE_LENGTH:
            short.append(key)
            continue
        pos = 0
        for fragment in fragments:
            found = pdf_plain.find(fragment, pos)
            if found < 0:
                missing.append(key)
                break
            pos = found + len(fragment)
    return missing, short


def tex_table_rows(tex: str) -> list[dict]:
    """The label, (ell, m) and every other cell, in column order, of each
    body row of a rendered catalogue table, in order."""
    rows, columns = [], None
    for line in tex.splitlines():
        if " & " not in line or not line.rstrip().endswith("\\\\") or line.startswith("\\multicolumn"):
            continue
        cells = [c.strip() for c in line.rstrip()[:-2].split(" & ")]
        if cells[0] == "Cl.":
            columns = {name: i for i, name in enumerate(cells)}
            continue
        if columns is None:
            raise ValueError("table row before any header row")
        if len(cells) != len(columns):
            raise ValueError(f"row has {len(cells)} cells, header has {len(columns)}: {line!r}")
        ell_m = columns["$(\\ell,m)$"]
        rows.append({
            "label": cells[0], "ell_m": cells[ell_m],
            "cells": [c for i, c in enumerate(cells) if i not in (0, ell_m)],
        })
    return rows


def tex_tables(tex: str) -> list[list[dict]]:
    """tex_table_rows of each longtable in a rendered catalogue file, in
    order."""
    chunks = re.split(r"\\begin\{longtable\*?\}", tex)[1:]
    return [tex_table_rows(chunk.split("\\end{longtable")[0]) for chunk in chunks]


def tex_table_specs(tex: str) -> list[dict]:
    """The header cells and body rows of each rendered longtable.

    The header is retained so the PDF check can prove that the first expected
    row starts immediately after the generated header.  Merely searching for
    that row allows stale rows between a caption/header and the expected row to
    be skipped.
    """
    specs = []
    for chunk in re.split(r"\\begin\{longtable\*?\}", tex)[1:]:
        chunk = chunk.split("\\end{longtable")[0]
        header = None
        for line in chunk.splitlines():
            if " & " not in line or not line.rstrip().endswith("\\\\"):
                continue
            cells = [c.strip() for c in line.rstrip()[:-2].split(" & ")]
            if cells[0] == "Cl.":
                header = cells
                break
        if header is None:
            raise ValueError("longtable has no Cl. header row")
        specs.append({"header": header, "rows": tex_table_rows(chunk)})
    return specs


# TeX markup of a rendered cell -> the glyph pdftotext extracts.
_CELL_MARKERS = (
    ("$^{*}$", "∗"), ("$^\\dagger$", "†"), ("\\oplus", "⊕"), ("\\leq", "≤"),
    ("\\ell", "l"), ("\\FOM", "FOM"), ("{+}", "+"), ("$=$", "="),
    ("--", "–"), ("\\ ", ""),
)


def cell_probe(cell: str) -> str:
    """A rendered TeX table cell as pdftotext -raw shows it, without
    whitespace. The marker glyphs (∗ † ⊕ ≤ – =) stay, so a wrong marker
    fails the match."""
    for tex, glyph in _CELL_MARKERS:
        cell = cell.replace(tex, glyph)
    cell = re.sub(r"\\[A-Za-z]+", "", cell)
    return re.sub(r"[\s${}^]", "", cell)


# A page break inside a longtable: form feed, the page number, and the
# repeated "Table N (continued)" caption and column header.
_PDF_PAGE_BREAK = re.compile(r"\f(?:\d+\n)?(?:Table [IVXL]+ \(continued\)\nCl\.[^\n]*\n)?")
# What follows a table's last row: the next caption or a section heading.
_PDF_AFTER_TABLE = re.compile(r"TABLE[IVXL]+:|[IVXL]+\.[A-Z]")
_PDF_TABLE_CAPTION = re.compile(r"TABLE[IVXL]+:")
_PDF_CSS_ROW_PREFIX = re.compile(r"(?:[A-Za-z]|[A-Z]{2,})['′]?\([0-9]+,[0-9]+\)")
_PDF_PBB_ROW_PREFIX = re.compile(r"[1-9][0-9]*\([0-9]+,[0-9]+\)")


def pdf_cell_text(text: str) -> tuple[str, list[bool]]:
    """pdftotext -raw output in the cell_probe form (NFKC, page breaks
    removed, no whitespace), and per character whether whitespace or the
    start of the text comes before it (one extra entry for the end)."""
    import unicodedata

    text = _PDF_PAGE_BREAK.sub("\n", unicodedata.normalize("NFKC", text))
    chars, boundary, space = [], [], True
    for ch in text:
        if ch.isspace():
            space = True
            continue
        chars.append(ch)
        boundary.append(space)
        space = False
    boundary.append(True)
    return "".join(chars), boundary


def table_row_probe_problems(
    pdf_cells: tuple[str, list[bool]], tables: list[dict], start: int = 0,
) -> tuple[list[dict], int]:
    """Each table's rows must be one contiguous run of the PDF text
    (pdf_cell_text form): every cell, in column order, starts at a word
    boundary exactly where the previous cell ends, and so does the next row.
    After a table's last row comes its next caption or a section heading.
    The first row must immediately follow the generated column header.  The
    caption-to-header span may contain caption prose, but no row-shaped text;
    this prevents an unbounded first-row search from skipping stale catalogue
    rows. Returns the problems and the position after the last table. A table
    stops at its first problem."""
    text, boundary = pdf_cells
    problems, pos = [], start
    for t, table in enumerate(tables):
        rows = table["rows"]
        if not rows:
            problems.append({"table": t, "reason": "table has no rows"})
            continue
        anchor = cell_probe(rows[0]["label"]) + cell_probe(rows[0]["ell_m"])
        found = text.find(anchor, pos)
        while found >= 0 and not boundary[found]:
            found = text.find(anchor, found + 1)
        if found < 0:
            problems.append({"table": t, "row": 0, "label": rows[0]["label"],
                             "reason": "first row label and (ell,m) not found after the previous table"})
            continue
        header = "".join(cell_probe(cell) for cell in table["header"])
        header_start = found - len(header)
        if header_start < pos or not boundary[header_start] or text[header_start:found] != header:
            problems.append({"table": t, "row": 0, "label": rows[0]["label"],
                             "found": text[max(pos, found - len(header)):found + len(anchor)],
                             "reason": "first row does not immediately follow the generated table header"})
            pos = found
            continue
        captions = list(_PDF_TABLE_CAPTION.finditer(text, pos, header_start))
        if not captions:
            problems.append({"table": t, "row": 0, "label": rows[0]["label"],
                             "reason": "table caption not found before the generated table header"})
            pos = found
            continue
        numeric_labels = all(re.fullmatch(r"[1-9][0-9]*", cell_probe(row["label"])) for row in rows)
        row_prefix = _PDF_PBB_ROW_PREFIX if numeric_labels else _PDF_CSS_ROW_PREFIX
        unexpected = next(
            (m for m in row_prefix.finditer(text, captions[-1].end(), header_start)
             if boundary[m.start()] and boundary[m.end()]),
            None,
        )
        if unexpected is not None:
            problems.append({"table": t, "row": 0, "label": rows[0]["label"],
                             "found": unexpected.group(),
                             "reason": "unexpected catalogue row appears between the caption and table header"})
            pos = found
            continue
        cursor = found
        for i, row in enumerate(rows):
            problem = None
            for column, cell in enumerate([row["label"], row["ell_m"]] + row["cells"]):
                probe = cell_probe(cell)
                if not boundary[cursor] or text[cursor:cursor + len(probe)] != probe:
                    problem = {"table": t, "row": i, "label": row["label"], "column": column, "cell": probe,
                               "found": text[cursor:cursor + len(probe) + 10],
                               "reason": "cell does not start at a word boundary where the previous cell ends"}
                    break
                cursor += len(probe)
            if problem is None and not boundary[cursor]:
                problem = {"table": t, "row": i, "label": row["label"], "found": text[cursor:cursor + 10],
                           "reason": "row does not end at a word boundary"}
            if problem is not None:
                problems.append(problem)
                break
        else:
            if not _PDF_AFTER_TABLE.match(text, cursor):
                problems.append({"table": t, "found": text[cursor:cursor + 40],
                                 "reason": "the last row is not followed by a caption or section heading"})
        pos = cursor
    return problems, pos


def ler_label_probe(displayed_label: str) -> str:
    """The text pdftotext extracts for a legend label: matplotlib's mathtext
    ≤ and ⊕ glyphs carry no text, the multiplicity digit and = do."""
    text = displayed_label.replace("$\\leq$", "").replace("$=$", "=")
    text = re.sub(r"\$\^\{\\oplus(\d+)\}\$", r"\1", text)
    return re.sub(r"\s+", "", text)


def check_rendered_catalogue_outputs_byte_identical(fresh_outputs: dict[Path, str]) -> dict:
    stale = sorted(
        str(path.relative_to(REPO_ROOT)) for path, text in fresh_outputs.items()
        if not path.exists() or path.read_bytes() != text.encode()
    )
    return _check(
        "rendered_catalogue_outputs_byte_identical",
        "css_catalog_tables.tex, pbb_catalog_tables.tex, all_codes.md and "
        "catalogue_render_index.json are byte-identical to an in-memory render "
        "from the current manifest, connectivity audit, LC audit and label maps.",
        bool(fresh_outputs) and not stale,
        {"checked": sorted(str(p.relative_to(REPO_ROOT)) for p in fresh_outputs), "stale": stale},
    )


FIGURE_SCRIPTS = {"pareto": "plot_pareto_frontier.py", "ler": "fig_ler_curves.py"}


def fresh_figure_renders() -> dict:
    """Renders both figures into a temp dir with their scripts'
    render_figure(). Returns, per figure, the fresh index (JSON-normalized,
    as it is written to disk) and the bytes of each output file keyed by its
    committed path, or the render error."""
    import importlib.util
    import tempfile

    renders: dict = {}
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        for name, script in FIGURE_SCRIPTS.items():
            try:
                spec = importlib.util.spec_from_file_location(f"_reconcile_{Path(script).stem}", PAPER_DIR / "figures" / script)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                index = json.loads(json.dumps(module.render_figure(out_dir)))
                files = {rel: (out_dir / Path(rel).name).read_bytes() for rel in FIGURE_OUTPUTS[name]}
            except Exception as exc:  # any render failure fails the check closed
                renders[name] = {"error": f"{type(exc).__name__}: {exc}"}
                continue
            renders[name] = {"index": index, "files": files}
    return renders


def figure_output_problems(
    pareto_index: dict, ler_figure_index: dict, ler_pdf_text: str | None, fresh_renders: dict | None,
) -> list[dict]:
    problems = []
    for name, index in (("pareto", pareto_index), ("ler", ler_figure_index)):
        recorded = index.get("output_sha256") or {}
        if sorted(recorded) != sorted(FIGURE_OUTPUTS[name]):
            problems.append({"figure": name, "reason": "output_sha256 does not name the figure's PDF and PNG",
                             "recorded": sorted(recorded)})
        for rel in FIGURE_OUTPUTS[name]:
            path = REPO_ROOT / rel
            if not path.exists() or _sha256_file(path) != recorded.get(rel):
                problems.append({"figure": name, "path": rel, "reason": "file sha256 differs from the figure index"})
        # Hashes alone bind a file to its index, not to its sources: an index
        # and files changed together still agree. So both must also equal a
        # fresh render (curves/points, their order and output_sha256).
        fresh = (fresh_renders or {}).get(name)
        if fresh is None or "error" in fresh:
            problems.append({"figure": name, "reason": "fresh render failed or is missing",
                             "error": (fresh or {}).get("error")})
            continue
        if index != fresh["index"]:
            differing = sorted(k for k in set(index) | set(fresh["index"]) if index.get(k) != fresh["index"].get(k))
            problems.append({"figure": name, "reason": "figure index differs from a fresh render",
                             "differing_keys": differing})
        for rel, data in fresh["files"].items():
            path = REPO_ROOT / rel
            if not path.exists() or path.read_bytes() != data:
                problems.append({"figure": name, "path": rel, "reason": "file differs from a fresh render"})
    if ler_pdf_text is None:
        problems.append({"figure": "ler", "reason": "pdftotext or the LER PDF is missing"})
    else:
        text, pos = re.sub(r"\s+", "", ler_pdf_text), 0
        for curve in ler_figure_index["curves"]:
            probe = ler_label_probe(curve["displayed_label"])
            found = text.find(probe, pos)
            if found < 0:
                problems.append({"figure": "ler", "curve_id": curve["curve_id"], "probe": probe,
                                 "reason": "legend label not found in order in the PDF text"})
                continue
            pos = found + len(probe)
    return problems


def check_figure_outputs_bound_to_indexes(
    pareto_index: dict, ler_figure_index: dict, ler_pdf_text: str | None, fresh_renders: dict | None,
) -> dict:
    problems = figure_output_problems(pareto_index, ler_figure_index, ler_pdf_text, fresh_renders)
    return _check(
        "figure_outputs_bound_to_indexes",
        "Each figure index records the sha256 of its PDF and PNG and the files "
        "on disk match; the committed index and files equal a fresh render of "
        "the figure script into a temp dir; the LER PDF's text shows every "
        "curve's displayed label in legend order (math glyphs such as <= carry "
        "no extractable text).",
        not problems,
        {"problems": problems},
    )


def compiled_pdf_problems(
    paper_pdf_text: str | None, supplemental_pdf_text: str | None,
    supplemental_pdf_raw_text: str | None, tables: dict[str, list[dict]],
) -> dict:
    details: dict = {"missing_pdf_text": [], "table_rows": {}, "anchors": {}}
    texts = {"paper.pdf": paper_pdf_text, "supplemental.pdf": supplemental_pdf_text,
             "supplemental.pdf (raw)": supplemental_pdf_raw_text}
    details["missing_pdf_text"] = sorted(name for name, text in texts.items() if text is None)
    if supplemental_pdf_raw_text is not None:
        cells, pos = pdf_cell_text(supplemental_pdf_raw_text), 0
        for family in ("css", "pbb"):
            problems, pos = table_row_probe_problems(cells, tables[family], pos)
            details["table_rows"][family] = {
                "tables": len(tables[family]), "rows": sum(len(table["rows"]) for table in tables[family]),
                "problems": problems,
            }
    anchor_sets = [
        ("paper.pdf", paper_pdf_text, PAPER_TEX_CORRECTED_ANCHOR_SUBSTRINGS),
        ("paper.pdf", paper_pdf_text, PAPER_TEX_UNCHANGED_ANCHOR_SUBSTRINGS),
        ("paper.pdf", paper_pdf_text, LC_COUNT_ANCHOR_SUBSTRINGS),
        ("supplemental.pdf", supplemental_pdf_text, SUPPLEMENTAL_TEX_CORRECTED_ANCHOR_SUBSTRINGS),
    ]
    for name, text, anchors in anchor_sets:
        if text is None:
            continue
        missing, short = anchor_probe_problems(_probe(text), anchors)
        entry = details["anchors"].setdefault(name, {"missing": [], "too_short_to_probe": []})
        entry["missing"] += missing
        entry["too_short_to_probe"] += short
    return details


def check_compiled_pdfs_contain_rendered_content(details: dict) -> dict:
    failed = (
        details["missing_pdf_text"]
        or len(details["table_rows"]) != 2
        or any(not t["rows"] or t["problems"] for t in details["table_rows"].values())
        or any(a["missing"] or a["too_short_to_probe"] for a in details["anchors"].values())
    )
    return _check(
        "compiled_pdfs_contain_rendered_content",
        "pdftotext -raw of supplemental.pdf shows each rendered CSS then PBB "
        "catalogue table as one contiguous run of its rows: every cell "
        "(polynomials, k, d, FOM, Conn., LC and the other columns, with their "
        "marker glyphs) starts at a word boundary where the previous cell ends, "
        "the first row immediately follows the generated header with no stale "
        "row between caption and header, only page breaks may interrupt a table, "
        "and the next caption or section heading follows its last row. pdftotext "
        "of paper.pdf / supplemental.pdf "
        "shows a plain-text probe of every TeX anchor. Proves text content, not "
        "figure pixels.",
        not failed,
        details,
    )


def fresh_pdf_compiles() -> dict:
    """Compiles paper.tex and supplemental.tex into a temp dir with
    compile_paper_pdfs (tectonic, pinned SOURCE_DATE_EPOCH and timezone).
    Returns the build inputs and each PDF's bytes, or the compile error."""
    import tempfile

    import compile_paper_pdfs

    fresh: dict = {
        "tectonic_version": None,
        "source_date_epoch": compile_paper_pdfs.SOURCE_DATE_EPOCH,
        "build_timezone": compile_paper_pdfs.BUILD_TIMEZONE,
    }
    with tempfile.TemporaryDirectory() as tmp:
        try:
            fresh["tectonic_version"] = compile_paper_pdfs.tectonic_version()
            pdfs = compile_paper_pdfs.compile_pdfs(Path(tmp))
            fresh["pdfs"] = {name: path.read_bytes() for name, path in pdfs.items()}
        except Exception as exc:  # a missing tectonic or a failed compile fails the check closed
            fresh["error"] = f"{type(exc).__name__}: {exc}"
    return fresh


def check_committed_pdfs_equal_fresh_compile(fresh: dict) -> dict:
    """The text checks prove what a PDF shows, not that it is the PDF the
    current sources give; a byte comparison with a fresh compile does."""
    expected = {Path(tex).with_suffix(".pdf").name for tex in ("paper.tex", "supplemental.tex")}
    pdfs = fresh.get("pdfs") or {}
    differing, compared = [], {}
    for name in sorted(expected):
        path = PAPER_DIR / name
        committed = _sha256_file(path) if path.exists() else None
        data = pdfs.get(name)
        compiled = hashlib.sha256(data).hexdigest() if data is not None else None
        compared[name] = {"committed_sha256": committed, "fresh_sha256": compiled}
        if committed is None or compiled is None or committed != compiled:
            differing.append(name)
    return _check(
        "committed_pdfs_equal_fresh_compile",
        "paper.pdf and supplemental.pdf are byte-identical to a fresh tectonic "
        "compile of paper.tex and supplemental.tex into a temp dir with the "
        "pinned SOURCE_DATE_EPOCH and UTC timezone "
        "(scripts/compile_paper_pdfs.py). The compiler retains TeX logs and "
        "fails on unresolved references or citations, a missing tectonic, or "
        "any other compile failure.",
        "error" not in fresh and set(pdfs) == expected and not differing,
        {
            "tectonic_version": fresh.get("tectonic_version"),
            "source_date_epoch": fresh.get("source_date_epoch"),
            "build_timezone": fresh.get("build_timezone"),
            "error": fresh.get("error"),
            "pdfs": compared,
            "differing": differing,
        },
    )


def check_campaign_scope_consistency(paper_tex_text: str, supplemental_tex_text: str) -> dict:
    bad_pattern = re.compile(r"\bsix campaigns\b|\bsixth campaign\b|\bseven campaigns\b|\bseventh campaign\b", re.IGNORECASE)
    issues: dict[str, list[str]] = {}

    for m in bad_pattern.finditer(paper_tex_text):
        issues.setdefault("paper.tex", []).append(paper_tex_text[max(0, m.start() - 40):m.end() + 10])

    for m in bad_pattern.finditer(supplemental_tex_text):
        window = supplemental_tex_text[max(0, m.start() - 25):m.start()]
        if "not counted as a " not in window:
            issues.setdefault("supplemental.tex", []).append(supplemental_tex_text[max(0, m.start() - 40):m.end() + 10])

    has_five_original_paper = "five original" in paper_tex_text
    has_five_original_supp = (
        "five \\emph{original}" in supplemental_tex_text or "five campaigns above" in supplemental_tex_text
    )

    ok = not issues and has_five_original_paper and has_five_original_supp
    return _check(
        "campaign_scope_consistency",
        "paper.tex/supplemental.tex consistently scope the 'five original "
        "campaigns' language; any 'sixth campaign'/'six campaigns' mention "
        "in supplemental.tex's 7d/7e disclosure is explicitly negated, and "
        "none appears unqualified anywhere.",
        ok,
        {
            "unqualified_stray_mentions": issues,
            "has_five_original_paper": has_five_original_paper,
            "has_five_original_supp": has_five_original_supp,
        },
    )


def _extract_app_lc_text(paper_tex_text: str) -> str:
    start = paper_tex_text.index("\\label{app:lc}")
    end = paper_tex_text.index("\\section{Connectivity and decomposability audit}", start)
    return paper_tex_text[start:end]


def check_theorem3_sufficient_only_and_gaps_visible(paper_tex_text: str) -> dict:
    """'Theorem 3' is not a formal LaTeX theorem environment -- it's the
    informal name (CLAUDE.md, theorem3_issues.md) for app:lc's LC-CSS
    equivalence characterization, whose necessity direction was historically
    overclaimed as an 'if and only if'. This is a regression guard: that
    overclaim predates this branch's baseline and must stay fixed."""
    app_lc_text = _extract_app_lc_text(paper_tex_text)
    has_necessity_overclaim = "if and only if" in app_lc_text.lower()
    has_caveat = "cannot rule out reductions via non-uniform" in app_lc_text
    has_inequivalent_within_tested = "CSS-inequivalent within the tested" in app_lc_text
    has_gap_a = "Non-uniform patterns within $\\{SH, HSH\\}$ on block~1" in app_lc_text
    has_gap_b = "not all drawn from a single one of the three covered families" in app_lc_text
    has_not_exhaustive = "have not exhaustively brute-forced them" in app_lc_text

    ok = (
        not has_necessity_overclaim
        and has_caveat
        and has_inequivalent_within_tested
        and has_gap_a
        and has_gap_b
        and has_not_exhaustive
    )
    return _check(
        "theorem3_sufficient_only_and_lc_gaps_visible",
        "app:lc's LC-CSS-equivalence characterization ('Theorem 3') makes no "
        "'if and only if' necessity claim, states the CSS-inequivalent-"
        "within-tested-families caveat, and both coverage gaps (a)/(b) "
        "remain visible.",
        ok,
        {
            "has_necessity_overclaim": has_necessity_overclaim,
            "has_caveat": has_caveat,
            "has_inequivalent_within_tested": has_inequivalent_within_tested,
            "has_gap_a": has_gap_a,
            "has_gap_b": has_gap_b,
            "has_not_exhaustive": has_not_exhaustive,
        },
    )


_OBSOLETE_BLISS_ROWSPACE_PATTERNS = [
    re.compile(r"BLISS[- ]based\s+stabilizer-row-space", re.IGNORECASE),
    re.compile(r"BLISS[- ]based\s+row-space", re.IGNORECASE),
    re.compile(r"BLISS\s+row-space\s+decomposition", re.IGNORECASE),
    re.compile(r"row-space\s+decomposition\s+via\s+BLISS", re.IGNORECASE),
]


def _find_bliss_rowspace_hits(text: str) -> list[str]:
    hits = []
    for pattern in _OBSOLETE_BLISS_ROWSPACE_PATTERNS:
        for m in pattern.finditer(text):
            hits.append(text[max(0, m.start() - 40):m.end() + 40])
    return hits


# This checker's own code and tests deliberately spell out the obsolete
# phrase (in prose describing what it looks for, and in synthetic
# fixtures exercising the regex) -- excluded from the repo-wide scan below,
# same rationale as excluding a checker from its own lint rule.
_BLISS_SCAN_SELF_EXCLUSIONS = {
    (REPO_ROOT / "scripts" / "reconcile_publication_artifacts.py").resolve(),
    (REPO_ROOT / "tests" / "test_publication_reconciliation.py").resolve(),
}


def check_bliss_rowspace_terminology_absent(paper_tex_text: str, supplemental_tex_text: str) -> dict:
    """Decomposition is GF(2) RREF's job; BLISS only certifies
    component isomorphism. Regression guard against the obsolete
    'BLISS-based row-space decomposition' attribution reappearing."""
    hits: dict[str, list[str]] = {}

    for label, text in (("paper.tex", paper_tex_text), ("supplemental.tex", supplemental_tex_text)):
        found = _find_bliss_rowspace_hits(text)
        if found:
            hits[label] = found

    for dirname in PY_SCAN_DIRS:
        for py_path in sorted((REPO_ROOT / dirname).rglob("*.py")):
            if py_path.resolve() in _BLISS_SCAN_SELF_EXCLUSIONS:
                continue
            found = _find_bliss_rowspace_hits(py_path.read_text())
            if found:
                hits[str(py_path.relative_to(REPO_ROOT))] = found

    return _check(
        "bliss_rowspace_terminology_absent",
        "No prose or script uses the obsolete 'BLISS-based row-space "
        "decomposition' attribution: decomposition is GF(2) RREF's job, "
        "BLISS only certifies component isomorphism.",
        not hits,
        {"hits": hits},
    )


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def build_report() -> dict:
    manifest = mir.load_manifest()
    conn_by_digest = mir.load_connectivity()
    lc_rows = load_jsonl(LC_ROWS_PATH)
    lc_summary = load_json(LC_SUMMARY_PATH)
    render_index = load_json(RENDER_INDEX_PATH)
    pareto_index = load_json(PARETO_INDEX_PATH)
    ler_figure_index = load_json(LER_FIGURE_INDEX_PATH)
    extension_map = load_json(EXTENSION_LABEL_MAP_PATH)
    paper_tex_text = PAPER_TEX_PATH.read_text()
    supplemental_tex_text = SUPPLEMENTAL_TEX_PATH.read_text()
    lc_by_digest = {r["canonical_digest"]: r for r in lc_rows}
    labels = load_label_lookup(extension_map)

    import build_ler_code_identity
    import render_catalogue_tables

    ler_identity = load_json(REPO_ROOT / LER_IDENTITY_FILE)
    fresh_ler_identity = build_ler_code_identity.build_identity()[0]
    fresh_render_outputs = render_catalogue_tables.render_outputs()[0]
    tables = {
        "css": tex_table_specs(render_catalogue_tables.CSS_TEX_PATH.read_text()),
        "pbb": tex_table_specs(render_catalogue_tables.PBB_TEX_PATH.read_text()),
    }
    pdf_details = compiled_pdf_problems(
        pdf_text(PAPER_PDF_PATH), pdf_text(SUPPLEMENTAL_PDF_PATH),
        pdf_text(SUPPLEMENTAL_PDF_PATH, raw=True), tables,
    )
    ler_pdf_text = pdf_text(REPO_ROOT / FIGURE_OUTPUTS["ler"][0])

    fresh_impact_report = mir.build_report()
    tab_codes_claim = next(c for c in fresh_impact_report["claims"] if c["claim_id"] == "tab_codes_decomposability")

    checks = [
        check_render_index_source_hashes_fresh(render_index),
        check_manifest_connectivity_digest_sets_match(manifest, conn_by_digest),
        check_lc_audit_covers_all_pbb_digests(manifest, lc_rows),
        check_lc_summary_counts_match_rows(lc_rows, lc_summary),
        check_core_lc_counts_match_paper_11_357(manifest, lc_rows),
        check_full_v2_lc_counts_match_61_988(lc_summary),
        check_pareto_panels_match_filter_rules(manifest, conn_by_digest, pareto_index),
        check_ler_replica_relabeling_matches_connectivity(manifest, conn_by_digest, ler_figure_index),
        check_ler_figure_bound_to_code_identity(ler_figure_index, ler_identity, fresh_ler_identity),
        check_extension_label_map_bijects_manifest(manifest, extension_map),
        check_render_index_covers_manifest_once(manifest, render_index),
        check_render_index_row_values_match_sources(manifest, conn_by_digest, lc_by_digest, labels, render_index),
        check_rendered_catalogue_outputs_byte_identical(fresh_render_outputs),
        check_figure_outputs_bound_to_indexes(pareto_index, ler_figure_index, ler_pdf_text, fresh_figure_renders()),
        check_compiled_pdfs_contain_rendered_content(pdf_details),
        check_committed_pdfs_equal_fresh_compile(fresh_pdf_compiles()),
        check_manuscript_impact_report_fresh(fresh_impact_report),
        check_tab_codes_footnotes_match_decomposability(tab_codes_claim, paper_tex_text),
        check_anchor_substrings_present("paper_tex_corrected", paper_tex_text, PAPER_TEX_CORRECTED_ANCHOR_SUBSTRINGS),
        check_anchor_substrings_present("paper_tex_unchanged", paper_tex_text, PAPER_TEX_UNCHANGED_ANCHOR_SUBSTRINGS),
        check_anchor_substrings_present("supplemental_tex_corrected", supplemental_tex_text, SUPPLEMENTAL_TEX_CORRECTED_ANCHOR_SUBSTRINGS),
        check_anchor_substrings_present("paper_tex_lc_counts", paper_tex_text, LC_COUNT_ANCHOR_SUBSTRINGS),
        check_campaign_scope_consistency(paper_tex_text, supplemental_tex_text),
        check_theorem3_sufficient_only_and_gaps_visible(paper_tex_text),
        check_bliss_rowspace_terminology_absent(paper_tex_text, supplemental_tex_text),
    ]

    failed = [c["check_id"] for c in checks if c["status"] == "fail"]
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "all_passed": not failed,
        "failed_check_ids": failed,
        "checks": checks,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# Publication reconciliation report",
        "",
        f"Overall: **{'PASS' if report['all_passed'] else 'FAIL'}**",
        "",
    ]
    if not report["all_passed"]:
        lines.append(f"Failed checks: {', '.join(report['failed_check_ids'])}")
        lines.append("")
    for check in report["checks"]:
        lines.append(f"## {check['check_id']}")
        lines.append("")
        lines.append(f"- Status: **{check['status']}**")
        lines.append(f"- {check['description']}")
        lines.append("- Details:")
        lines.append("```json")
        lines.append(json.dumps(check["details"], indent=2, sort_keys=True))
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

    print(f"Wrote {len(report['checks'])} checks to {args.json_output} and {args.md_output}")
    for check in report["checks"]:
        print(f"  [{check['status']:4s}] {check['check_id']}")

    if not report["all_passed"]:
        print(f"\nFAIL: {len(report['failed_check_ids'])} checks failed: {report['failed_check_ids']}")
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Connectivity audit over the published catalogue manifest.

Runs evaluation.connectivity's fast translation-subgroup screen and the full
decomposition -- GF(2) RREF stabilizer-row-space decomposition, with BLISS
component-isomorphism certification -- over every digest in
results/catalogue_manifest.json (99 CSS + 368 PBB core classes in
--core-only mode; plus the WS0-verified extension once --final has run).
A decomposable code is a replicated direct sum: its FOM=k*d^2/n is invariant
under replication and its reported n, k overstate the smallest code that
actually achieves that FOM (see evaluation/connectivity.py).

RREF does the decomposition; BLISS only certifies isomorphism between
components. The fast translation-subgroup count/partition is a cheap screen
only -- the full RREF decomposition is authoritative, and the two are
cross-checked below (fail-closed) rather than merely compared by count.

Read-only: writes one audit artifact to results/catalogue_connectivity_audit.jsonl
(or results/catalogue_connectivity_audit_fast_only.jsonl under --fast-only) and
does not modify the manifest.

Usage:
    uv run python scripts/audit_catalogue_connectivity.py
    uv run python scripts/audit_catalogue_connectivity.py --fast-only  # translation screen only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.connectivity import (  # noqa: E402
    bicycle_translation_components,
    component_presentation_digest,
    decompose,
    stabilizer_components,
)
from evaluation.pbb_code import build_pbb_code  # noqa: E402

MANIFEST_PATH = Path("results/catalogue_manifest.json")
OUTPUT_PATH = Path("results/catalogue_connectivity_audit.jsonl")
FAST_ONLY_OUTPUT_PATH = Path("results/catalogue_connectivity_audit_fast_only.jsonl")

COMPONENT_DIGEST_SCHEMA = "component-presentation-v1"

FULL_METHOD_DESCRIPTION = (
    "GF(2) RREF stabilizer-row-space decomposition, with BLISS "
    "component-isomorphism certification"
)


def _terms(raw) -> list[tuple[int, int]] | None:
    return [tuple(t) for t in raw] if raw else None


def _partition_refines(fine: list[list[int]], coarse: list[list[int]]) -> bool:
    """True iff every block of ``fine`` is a subset of some block of ``coarse``."""
    block_of: dict[int, int] = {}
    for i, block in enumerate(coarse):
        for q in block:
            block_of[q] = i
    for block in fine:
        if len({block_of[q] for q in block}) > 1:
            return False
    return True


def _reconcile_fast_vs_full(
    fast_connected: bool | None,
    fast_components: list[list[int]] | None,
    full_components: list[list[int]],
) -> str | None:
    """Fail-closed cross-check between the translation screen and the full RREF partition.

    - fast-connected / full-decomposable -> "hidden_replica" (expected: the
      screen is only a necessary, not sufficient, connectivity test).
    - fast-disconnected / full-connected -> contradiction, since the screen is
      a sound disconnection witness.
    - the full partition must refine the fast partition (every full block is a
      subset of some fast block); the reverse is not required and is
      routinely false whenever the screen collapses to a single block.
    """
    if fast_components is None:
        return None

    n_full = len(full_components)
    if fast_connected and n_full == 1:
        return "connected"
    if fast_connected and n_full > 1:
        return "hidden_replica"
    if not fast_connected and n_full == 1:
        return "FAIL:fast_disconnected_full_connected"
    if not _partition_refines(full_components, fast_components):
        return "FAIL:full_does_not_refine_fast"
    return "consistent_disconnected"


def _select_component_digests(
    code, components: list[list[int]], presentation_agrees: bool
) -> tuple[str, list[str]]:
    """Choose supplied_tanner vs rref_tanner for one parent's component array.

    supplied_tanner is used only when the supplied Tanner partition agrees
    with the full RREF partition *and* every supplied-presentation component
    digest is equal; a connected, heterogeneous, or inconclusive parent
    always falls back to rref_tanner.
    """
    if presentation_agrees:
        supplied = [
            component_presentation_digest(code, c, method="supplied_tanner")
            for c in components
        ]
        if len(set(supplied)) == 1:
            return "supplied_tanner", supplied

    rref = [
        component_presentation_digest(code, c, method="rref_tanner") for c in components
    ]
    return "rref_tanner", rref


def _isomorphism_status(decomposition, digests_used: list[str]) -> bool | None:
    """Tri-state isomorphism verdict, composed from invariants plus digests.

    ``False`` only when component size or k differs (a sound disproof);
    otherwise equal digests under the selected method certify ``True``, and
    unequal digests are ``None`` (inconclusive), never ``False`` -- RREF is
    not permutation-equivariant, so an unequal presentation digest never
    disproves isomorphism.
    """
    if decomposition.n_components <= 1:
        return True
    if not decomposition.homogeneous:
        return False
    if decomposition.component_k is not None and len(set(decomposition.component_k)) > 1:
        return False
    return True if len(set(digests_used)) == 1 else None


def audit_entry(record: dict, run_full: bool) -> dict:
    rep = record["primary_representation"]
    ell, m = rep["ell"], rep["m"]
    A_terms = _terms(rep["A_terms"])
    B_terms = _terms(rep["B_terms"])
    C_terms = _terms(rep["C_terms"])
    D_terms = _terms(rep["D_terms"])

    result = {
        "code_id": record["code_id"],
        "canonical_digest": record["canonical_digest"],
        "family": record["family"],
        "n": record["n"],
        "k": record["k"],
        "distance_value": record["distance_value"],
        "distance_certainty": record["distance_certainty"],
    }

    fast_components: list[list[int]] | None = None
    try:
        fast_components = bicycle_translation_components(ell, m, A_terms, B_terms, C_terms, D_terms)
        result["fast_n_components"] = len(fast_components)
        result["fast_connected"] = len(fast_components) == 1
    except ValueError as exc:
        result["fast_n_components"] = None
        result["fast_connected"] = None
        result["fast_error"] = str(exc)

    if not run_full:
        return result

    try:
        code = build_pbb_code(ell, m, A_terms, B_terms, C_terms, D_terms)
    except Exception as exc:  # noqa: BLE001 -- keep the audit going past one bad row
        result["full_error"] = f"{type(exc).__name__}: {exc}"
        return result

    if code.num_qudits != record["n"] or code.dimension != record["k"]:
        raise AssertionError(
            f"{record['code_id']}: reconstructed code (n={code.num_qudits}, "
            f"k={code.dimension}) does not match manifest (n={record['n']}, "
            f"k={record['k']})"
        )

    d_for_decompose = (
        record["distance_value"]
        if record["distance_certainty"] in ("exact", "upper_bound")
        else None
    )
    decomposition = decompose(code, d=d_for_decompose)
    full_components = stabilizer_components(code)
    if decomposition.n_components != len(full_components):
        raise AssertionError(
            f"{record['code_id']}: decompose() reports {decomposition.n_components} "
            f"components but stabilizer_components() returned {len(full_components)}"
        )

    result["n_components"] = decomposition.n_components
    if decomposition.n_components == 0:
        # A code with qubits always has at least one component; zero means
        # the decomposition itself is broken, never "connected".
        result["full_error"] = "n_components == 0"
        return result
    result["is_connected"] = decomposition.is_connected
    result["is_decomposable"] = decomposition.n_components > 1
    result["homogeneous"] = decomposition.homogeneous
    result["k_additivity_ok"] = decomposition.k_additivity_ok
    result["presentation_agrees"] = decomposition.presentation_agrees
    result["fast_full_reconciliation"] = _reconcile_fast_vs_full(
        result.get("fast_connected"), fast_components, full_components
    )

    if decomposition.n_components == 1:
        # Connected parent: the single component is the whole code. Always
        # rref_tanner (never _select_component_digests, which may choose
        # supplied_tanner) so every connected row carries a
        # presentation-invariant digest.
        # The one component is the whole code, so its k is the code's k and
        # k-additivity holds trivially (decompose() leaves both unset here).
        if decomposition.component_k not in (None, [record["k"]]) or decomposition.k_additivity_ok is False:
            raise AssertionError(
                f"{record['code_id']}: connected code reports component_k="
                f"{decomposition.component_k}, expected [{record['k']}]"
            )
        result["component_sizes"] = decomposition.component_sizes
        result["component_k"] = [record["k"]]
        result["k_additivity_ok"] = True
        result["component_digest_schema"] = COMPONENT_DIGEST_SCHEMA
        result["component_digest_method"] = "rref_tanner"
        result["component_digests"] = [
            component_presentation_digest(code, full_components[0], method="rref_tanner")
        ]
        result["isomorphism_status"] = True
        result["is_homogeneous_replica"] = False
        result["base_component_digest"] = None
        result["base_distance"] = None
        result["base_distance_certainty"] = None
        return result

    method, digests = _select_component_digests(
        code, full_components, decomposition.presentation_agrees
    )
    order = sorted(range(len(full_components)), key=lambda i: (digests[i], full_components[i]))
    sizes_sorted = [decomposition.component_sizes[i] for i in order]
    k_sorted = [decomposition.component_k[i] for i in order] if decomposition.component_k else None
    digests_sorted = [digests[i] for i in order]

    isomorphism_status = _isomorphism_status(decomposition, digests_sorted)
    is_homogeneous_replica = (
        decomposition.homogeneous
        and decomposition.component_k is not None
        and len(set(decomposition.component_k)) == 1
        and decomposition.k_additivity_ok is True
        and isomorphism_status is True
    )

    result["component_sizes"] = sizes_sorted
    result["component_k"] = k_sorted
    result["component_digest_schema"] = COMPONENT_DIGEST_SCHEMA
    result["component_digest_method"] = method
    result["component_digests"] = digests_sorted
    result["isomorphism_status"] = isomorphism_status
    result["is_homogeneous_replica"] = is_homogeneous_replica
    result["base_component_digest"] = digests_sorted[0] if is_homogeneous_replica else None
    if is_homogeneous_replica and d_for_decompose is not None:
        result["base_distance"] = d_for_decompose
        result["base_distance_certainty"] = record["distance_certainty"]
    else:
        result["base_distance"] = None
        result["base_distance_certainty"] = None

    return result


def _summarize(results: list[dict]) -> dict:
    rows = [r for r in results if "is_decomposable" in r]

    def _family_summary(family_rows: list[dict]) -> dict:
        decomposable = [r for r in family_rows if r["is_decomposable"]]
        indecomposable = [r for r in family_rows if not r["is_decomposable"]]
        by_n: dict[int, dict[str, int]] = {}
        for r in family_rows:
            bucket = by_n.setdefault(r["n"], {"decomposable": 0, "indecomposable": 0})
            bucket["decomposable" if r["is_decomposable"] else "indecomposable"] += 1
        connected_k_max: dict[int, int] = {}
        for r in indecomposable:
            connected_k_max[r["n"]] = max(connected_k_max.get(r["n"], 0), r["k"])
        return {
            "total": len(family_rows),
            "decomposable": len(decomposable),
            "indecomposable": len(indecomposable),
            "by_n": {str(n): v for n, v in sorted(by_n.items())},
            "connected_k_max_by_n": {str(n): v for n, v in sorted(connected_k_max.items())},
        }

    summary = {
        "css": _family_summary([r for r in rows if r["family"] == "css"]),
        "pbb": _family_summary([r for r in rows if r["family"] == "pbb"]),
        "overall": {
            "total": len(rows),
            "decomposable": sum(1 for r in rows if r["is_decomposable"]),
            "indecomposable": sum(1 for r in rows if not r["is_decomposable"]),
        },
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(MANIFEST_PATH))
    parser.add_argument(
        "--fast-only", action="store_true",
        help="Skip the GF(2) RREF stabilizer-row-space decomposition and BLISS "
             "component-isomorphism certification; run only the cheap "
             "translation-subgroup screen. Writes a distinct output path.",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    records = manifest["records"]
    run_full = not args.fast_only

    if args.output:
        output_path = Path(args.output)
    else:
        output_path = FAST_ONLY_OUTPUT_PATH if args.fast_only else OUTPUT_PATH

    results = []
    fail_rows = []
    start = time.time()
    for i, record in enumerate(records):
        row = audit_entry(record, run_full)
        results.append(row)
        reconciliation = row.get("fast_full_reconciliation")
        if isinstance(reconciliation, str) and reconciliation.startswith("FAIL"):
            fail_rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  ... {i + 1}/{len(records)} audited ({time.time() - start:.1f}s)")

    css_count = sum(1 for r in records if r["family"] == "css")
    pbb_count = sum(1 for r in records if r["family"] == "pbb")
    fast_disconnected = [r for r in results if r.get("fast_connected") is False]
    full_disconnected = [r for r in results if r.get("is_connected") is False]
    errors = [r for r in results if "fast_error" in r or "full_error" in r]

    print()
    print(f"Audited {len(results)} codes ({css_count} CSS, {pbb_count} PBB) "
          f"from {args.manifest} in {time.time() - start:.1f}s")
    print(f"Fast translation-subgroup screen: {len(fast_disconnected)} flagged disconnected")
    if run_full:
        print(f"Full method: {FULL_METHOD_DESCRIPTION}")
        replicas = sum(1 for r in results if r.get("is_homogeneous_replica"))
        print(f"  {len(full_disconnected)} flagged decomposable ({replicas} certified homogeneous replicas)")
        print(json.dumps(_summarize(results), indent=2))
    # Fail closed and write atomically: the authoritative artifact is only
    # replaced once no row errored and no row failed reconciliation.
    if errors or fail_rows:
        for row in errors:
            print(f"  ERROR {row['code_id']}: {row.get('fast_error') or row.get('full_error')}")
        if fail_rows:
            print(f"\nFAIL: {len(fail_rows)} rows failed fast-vs-full reconciliation:")
            for row in fail_rows:
                print(f"  {row['code_id']}: {row['fast_full_reconciliation']}")
        print(f"\nFAIL: {len(errors)} error rows; {output_path} left untouched")
        sys.exit(1)

    tmp_path = output_path.with_name(output_path.name + ".tmp")
    with tmp_path.open("w") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")
    tmp_path.replace(output_path)
    print(f"\nWrote {output_path}")


if __name__ == "__main__":
    main()

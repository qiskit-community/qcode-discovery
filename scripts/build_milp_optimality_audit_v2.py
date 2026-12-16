"""Build results/milp_optimality_audit_v2.json (WS-C).

``results/milp_optimality_audit.json`` (4 rows, written by
``tests/milp_optimality_audit.py``) carries only a human-readable ``label``
for each audited code -- the actual ``(ell, m, A, B)`` definition lives
separately in that test module's ``CODES_TO_AUDIT`` list. The catalogue
manifest needs a canonical digest to join CSS distance provenance by, not a
label string, so this script performs that label->source join once, adds the
canonical digest, and freezes the result as an explicit, versioned artifact
carrying both input files' SHA-256 for drift detection.

``all_optimal=True`` rows get ``distance_certainty="exact"``,
``distance_method="milp_audit"``. ``all_optimal=False`` rows (a MILP
incumbent, not a proof of optimality) get ``distance_certainty="upper_bound"``,
``distance_method="milp"``.

Usage:
    uv run python scripts/build_milp_optimality_audit_v2.py
    uv run python scripts/build_milp_optimality_audit_v2.py --check-only
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA_VERSION = "milp-optimality-audit-v2"
AUDIT_JSON_PATH = REPO_ROOT / "results/milp_optimality_audit.json"
AUDIT_SOURCE_PATH = REPO_ROOT / "tests/milp_optimality_audit.py"
OUTPUT_PATH = REPO_ROOT / "results/milp_optimality_audit_v2.json"
EXPECTED_ROW_COUNT = 4


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _load_codes_to_audit(path: Path) -> list[dict]:
    """Import ``tests/milp_optimality_audit.py`` as a module to read its
    ``CODES_TO_AUDIT`` list without executing ``main()``."""
    spec = importlib.util.spec_from_file_location("_milp_optimality_audit_src", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CODES_TO_AUDIT


def build_records(audit_rows: list[dict], codes_to_audit: list[dict]) -> list[dict]:
    from evaluation.bb_code import build_bb_code
    from evaluation.tanner_equivalence import canonical_digest

    by_label = {entry["label"]: entry for entry in codes_to_audit}
    if len(by_label) != len(codes_to_audit):
        raise ValueError("CODES_TO_AUDIT has duplicate labels -- join is ambiguous")

    records = []
    seen_labels = set()
    for row in audit_rows:
        label = row["label"]
        if label in seen_labels:
            raise ValueError(f"duplicate label in milp_optimality_audit.json: {label!r}")
        seen_labels.add(label)

        source = by_label.get(label)
        if source is None:
            raise ValueError(
                f"label {label!r} from results/milp_optimality_audit.json has no "
                "matching entry in tests/milp_optimality_audit.py's CODES_TO_AUDIT"
            )

        ell, m = source["ell"], source["m"]
        A_terms = [tuple(t) for t in source["A"]]
        B_terms = [tuple(t) for t in source["B"]]

        code = build_bb_code(ell, m, A_terms, B_terms)
        if code.num_qudits != row["n"] or code.dimension != row["k"]:
            raise ValueError(
                f"label {label!r}: recomputed (n,k)=({code.num_qudits},"
                f"{code.dimension}) does not match audit row (n,k)=({row['n']},{row['k']})"
            )

        digest = canonical_digest(code)
        all_optimal = row["all_optimal"]

        records.append({
            "label": label,
            "canonical_digest": digest,
            "ell": ell, "m": m,
            "A_terms": [list(t) for t in A_terms],
            "B_terms": [list(t) for t in B_terms],
            "n": row["n"], "k": row["k"],
            "d": row["d"], "d_x": row["d_x"], "d_z": row["d_z"],
            "expected_d": row["expected_d"],
            "match": row["match"],
            "all_optimal": all_optimal,
            "logicals_total": row["logicals_total"],
            "logicals_optimal": row["logicals_optimal"],
            "logicals_incumbent": row["logicals_incumbent"],
            "total_time_s": row["total_time_s"],
            "timeout_per_logical": row["timeout_per_logical"],
            "distance_certainty": "exact" if all_optimal else "upper_bound",
            "distance_method": "milp_audit" if all_optimal else "milp",
        })

    digests = [r["canonical_digest"] for r in records]
    if len(set(digests)) != len(records):
        dupes = {d for d in digests if digests.count(d) > 1}
        raise ValueError(f"duplicate canonical_digest across audit rows: {sorted(dupes)}")

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true",
                         help="Validate the join without writing the output file")
    args = parser.parse_args()

    print(f"Audit results: {AUDIT_JSON_PATH}")
    audit_rows = json.loads(AUDIT_JSON_PATH.read_text())
    print(f"  {len(audit_rows)} rows loaded")
    if len(audit_rows) != EXPECTED_ROW_COUNT:
        raise ValueError(
            f"expected {EXPECTED_ROW_COUNT} rows in {AUDIT_JSON_PATH}, "
            f"got {len(audit_rows)}"
        )

    print(f"Audit source: {AUDIT_SOURCE_PATH}")
    codes_to_audit = _load_codes_to_audit(AUDIT_SOURCE_PATH)
    print(f"  {len(codes_to_audit)} CODES_TO_AUDIT entries loaded")

    print("Joining by label and computing canonical digests...")
    records = build_records(audit_rows, codes_to_audit)
    print(f"  {len(records)} records built")
    for r in records:
        print(f"  {r['label']}: digest={r['canonical_digest'][:12]}... "
              f"certainty={r['distance_certainty']} method={r['distance_method']}")

    if args.check_only:
        print("\n--check-only: join validated, no file written.")
        return

    output = {
        "schema_version": SCHEMA_VERSION,
        "description": (
            "CSS MILP-optimality audit, extended with the (ell, m, A, B) "
            "definitions and canonical digest hidden behind each row's "
            "label in the original artifact (WS-C)."
        ),
        "source_files": {
            str(AUDIT_JSON_PATH.relative_to(REPO_ROOT)): _sha256_file(AUDIT_JSON_PATH),
            str(AUDIT_SOURCE_PATH.relative_to(REPO_ROOT)): _sha256_file(AUDIT_SOURCE_PATH),
        },
        "records": records,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
    print(f"\nWrote {OUTPUT_PATH} ({len(records)} records)")


if __name__ == "__main__":
    main()

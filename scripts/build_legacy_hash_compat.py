"""Build results/legacy_hash_compat.json -- the WS-B deprecation bridge.

Two BLISS hash namespaces exist for non-CSS PBB codes (see CLAUDE.md, WS-B):

  - Legacy 16-char ``bliss_hash`` (edges only, no color info in the digest
    input). Persisted in results/campaign7_publication_merged.jsonl and
    other historical artifacts. 191 of the 368 published values were
    computed by an even older, pre-tying-edge version of the hash and will
    never match a fresh recomputation via
    ``evaluation.tanner_equivalence.legacy_bliss_hash_noncss``.
  - Canonical 64-char ``canonical_digest_noncss`` (colors + edges). The only
    namespace new tooling (WS-A, WS-C, WS0) may use for dedup/resume/join
    keys.

This script computes, for each of the 368 published PBB rows, a fresh
``canonical_digest_noncss`` from the row's own (ell, m, A/B/C/D terms) and
pairs it with that row's *persisted* (possibly stale) ``bliss_hash``. The
result is a lossless bidirectional lookup: any tool holding an old
persisted legacy hash can translate it to today's canonical digest.

Usage:
    uv run python scripts/build_legacy_hash_compat.py
    uv run python scripts/build_legacy_hash_compat.py --check-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA_VERSION = "legacy-hash-compat-v1"
SOURCE_PATH = REPO_ROOT / "results/campaign7_publication_merged.jsonl"
OUTPUT_PATH = REPO_ROOT / "results/legacy_hash_compat.json"
EXPECTED_ROW_COUNT = 368


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_source_rows(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_compat_records(rows: list[dict]) -> list[dict]:
    from evaluation.pbb_code import build_pbb_code
    from evaluation.tanner_equivalence import canonical_digest_noncss

    records = []
    for row in rows:
        legacy_hash = row.get("bliss_hash")
        if not legacy_hash:
            raise ValueError(
                f"row for code_id={row.get('code_id')!r} has no bliss_hash "
                "-- every published row must carry a legacy hash"
            )
        code = build_pbb_code(
            row["ell"], row["m"],
            [tuple(t) for t in row["A_terms"]],
            [tuple(t) for t in row["B_terms"]],
            [tuple(t) for t in row.get("C_terms", [])],
            [tuple(t) for t in row.get("D_terms", [])],
        )
        digest = canonical_digest_noncss(code)
        records.append({
            "canonical_digest_noncss": digest,
            "legacy_bliss_hash": legacy_hash,
        })
    return records


def assert_bijective(records: list[dict], expected_count: int) -> None:
    if len(records) != expected_count:
        raise ValueError(
            f"expected {expected_count} records, got {len(records)}"
        )
    digests = [r["canonical_digest_noncss"] for r in records]
    legacy_hashes = [r["legacy_bliss_hash"] for r in records]
    if len(set(digests)) != len(records):
        dupes = {d for d in digests if digests.count(d) > 1}
        raise ValueError(
            f"canonical_digest_noncss is not unique across {len(records)} "
            f"published rows -- duplicate digests: {sorted(dupes)}"
        )
    if len(set(legacy_hashes)) != len(records):
        dupes = {h for h in legacy_hashes if legacy_hashes.count(h) > 1}
        raise ValueError(
            f"legacy_bliss_hash is not unique across {len(records)} "
            f"published rows -- duplicate hashes: {sorted(dupes)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true",
                         help="Validate the mapping without writing the output file")
    args = parser.parse_args()

    print(f"Source: {SOURCE_PATH}")
    rows = load_source_rows(SOURCE_PATH)
    print(f"  {len(rows)} rows loaded")

    print("Computing fresh canonical_digest_noncss for each row...")
    records = build_compat_records(rows)
    assert_bijective(records, EXPECTED_ROW_COUNT)
    print(f"  {len(records)} records, bijective in both directions")

    records.sort(key=lambda r: r["canonical_digest_noncss"])

    if args.check_only:
        print("\n--check-only: mapping validated, no file written.")
        return

    output = {
        "schema_version": SCHEMA_VERSION,
        "description": (
            "Deprecation bridge between the legacy 16-char bliss_hash "
            "namespace and the canonical 64-char canonical_digest_noncss "
            "namespace for the 368 published PBB codes. See CLAUDE.md "
            "'Two BLISS hash namespaces' (WS-B)."
        ),
        "source": {
            "path": str(SOURCE_PATH.relative_to(REPO_ROOT)),
            "sha256": _sha256_file(SOURCE_PATH),
            "row_count": len(rows),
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

"""Record raw-campaign provenance for every verified-extension class.

candidate_pool.jsonl and preverified_css_promotions.jsonl keep one
representative tuple per BLISS class but not the raw campaign files the
class came from. This script re-groups the same raw sources that
scripts/build_candidate_list.py reads (PBB_SOURCES / CSS_SOURCES) by tuple,
recomputes each tuple's canonical digest, and writes, for each extension
digest, the sorted source files and raw-row / tuple counts.

It never rewrites any WS-A or WS0 file. It cross-checks its tuple count per
digest against the pool's ``num_tuples_in_class`` and fails closed on any
mismatch or missing digest.

Output: results/extension_provenance.json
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

from scripts.build_candidate_list import (  # noqa: E402
    CSS_SOURCES, PBB_SOURCES, css_tuple_key, load_jsonl, pbb_tuple_key,
)

SCHEMA_VERSION = "extension-provenance-v1"
POOL_PATH = REPO_ROOT / "results/candidate_pool.jsonl"
PROMOTIONS_PATH = REPO_ROOT / "results/preverified_css_promotions.jsonl"
OUTPUT_PATH = REPO_ROOT / "results/extension_provenance.json"

# Raw source file -> campaign run identifier (the directory/file naming the
# run, not the paper's campaign letters).
CAMPAIGN_OF_SOURCE = {
    "results/evolution/campaign7d/all_codes_noncss.jsonl": "campaign7d",
    "results/evolution/campaign7e/all_codes_noncss.jsonl": "campaign7e",
    "results/evolution_ansatz_campaign4/all_codes.jsonl": "campaign4",
    "results/campaign4_milp_verified.jsonl": "campaign4",
    "results/campaign4_reverified.jsonl": "campaign4",
}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _group_by_tuple(sources: list[Path], key_fn) -> dict[tuple, dict[str, int]]:
    """tuple key -> {relative source path: raw row count}."""
    groups: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for path in sources:
        rel = str(path.relative_to(REPO_ROOT))
        for row in load_jsonl(path):
            groups[key_fn(row)][rel] += 1
    return groups


def _digest_of_key(key: tuple, is_pbb: bool) -> str | None:
    from evaluation.bb_code import build_bb_code
    from evaluation.pbb_code import build_pbb_code
    from evaluation.tanner_equivalence import canonical_digest, canonical_digest_noncss

    a, b, c, d, ell, m = key
    try:
        if is_pbb:
            code = build_pbb_code(ell, m, list(a), list(b), list(c) or None, list(d) or None)
            return canonical_digest_noncss(code)
        return canonical_digest(build_bb_code(ell, m, list(a), list(b)))
    except ValueError:
        return None  # commutativity failure: build_candidate_list drops these too


def build_provenance() -> dict:
    pool = load_jsonl(POOL_PATH)
    promotions = load_jsonl(PROMOTIONS_PATH)
    expected = {r["digest"]: ("pbb" if r["code_kind"] == "pbb" else "css", r["num_tuples_in_class"]) for r in pool}
    for r in promotions:
        expected[r["digest"]] = ("css", r["num_tuples_in_class"])

    found: dict[str, dict] = {}
    for is_pbb, sources, key_fn in ((True, PBB_SOURCES, pbb_tuple_key), (False, CSS_SOURCES, css_tuple_key)):
        for key, per_source in _group_by_tuple(sources, key_fn).items():
            digest = _digest_of_key(key, is_pbb)
            if digest not in expected:
                continue
            entry = found.setdefault(digest, {"num_tuples": 0, "raw_rows_by_source": defaultdict(int)})
            entry["num_tuples"] += 1
            for rel, count in per_source.items():
                entry["raw_rows_by_source"][rel] += count

    missing = sorted(set(expected) - set(found))
    if missing:
        raise ValueError(f"{len(missing)} extension digests not found in raw sources, e.g. {missing[0][:12]}")

    records = []
    for digest in sorted(found):
        code_kind, num_tuples_expected = expected[digest]
        entry = found[digest]
        if entry["num_tuples"] != num_tuples_expected:
            raise ValueError(
                f"digest {digest[:12]}: {entry['num_tuples']} raw tuples here, "
                f"pool num_tuples_in_class={num_tuples_expected}"
            )
        by_source = dict(sorted(entry["raw_rows_by_source"].items()))
        records.append({
            "digest": digest,
            "code_kind": code_kind,
            "campaigns": sorted({CAMPAIGN_OF_SOURCE[rel] for rel in by_source}),
            "source_files": list(by_source),
            "raw_rows_by_source": by_source,
            "num_tuples": entry["num_tuples"],
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "source_files": {
            str(p.relative_to(REPO_ROOT)): _sha256_file(p)
            for p in [*PBB_SOURCES, *CSS_SOURCES, POOL_PATH, PROMOTIONS_PATH]
        },
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Build and validate without writing")
    args = parser.parse_args()

    provenance = build_provenance()
    print(f"{len(provenance['records'])} extension digests with raw-campaign provenance")
    if args.check_only:
        return
    tmp = OUTPUT_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(provenance, indent=2) + "\n")
    tmp.replace(OUTPUT_PATH)
    print(f"Wrote {OUTPUT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

"""Commit a content hash for every WS0 attempt shard (results/verification_attempts_index.json).

The shards under results/verification_attempts/<digest>/<protocol_hash>/ are
the raw WS0 evidence. The ledger only references the selected attempt, so
nothing bound the bytes of every shard. This index records the sha256 of
each shard file under the current protocol hash. scripts/verify_ws0_gates.py
gate 1 recomputes every hash, requires the on-disk shard set to equal the
index key set, and requires the ledger's attempt counts to match.

The protocol hash is read from results/verification_summary.json. Shards
under any other protocol hash are not indexed (they are not WS0 evidence for
the current run).

This script is not a WS0 protocol file: editing it does not change the
protocol hash.

Usage:
    uv run python scripts/build_shard_index.py            # write the index
    uv run python scripts/build_shard_index.py --check    # verify, no write
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

ATTEMPTS_DIR = REPO_ROOT / "results/verification_attempts"
SUMMARY_PATH = REPO_ROOT / "results/verification_summary.json"
INDEX_PATH = REPO_ROOT / "results/verification_attempts_index.json"
SCHEMA_VERSION = "verification-attempts-index-v1"


def shard_paths(protocol_hash: str) -> list[Path]:
    """Every attempt shard under ``protocol_hash``, in sorted path order."""
    return sorted(ATTEMPTS_DIR.glob(f"*/{protocol_hash}/attempt_*.json"))


def build_index(protocol_hash: str) -> dict:
    shards = {
        str(p.relative_to(REPO_ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in shard_paths(protocol_hash)
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_hash": protocol_hash,
        "shard_count": len(shards),
        "shards": shards,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare against the committed index; write nothing")
    args = parser.parse_args()

    protocol_hash = json.loads(SUMMARY_PATH.read_text())["protocol_hash"]
    index = build_index(protocol_hash)

    if args.check:
        committed = json.loads(INDEX_PATH.read_text())
        if committed != index:
            print("FAIL: results/verification_attempts_index.json does not match the shards on disk")
            sys.exit(1)
        print(f"OK: {index['shard_count']} shards match the committed index")
        return

    tmp = INDEX_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    tmp.replace(INDEX_PATH)
    print(f"Wrote {INDEX_PATH.relative_to(REPO_ROOT)} ({index['shard_count']} shards)")


if __name__ == "__main__":
    main()

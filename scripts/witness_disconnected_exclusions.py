"""Witness every disconnected exclusion with a validated qubit partition.

``build_candidate_list.py`` excludes a FOM-ceiling survivor when its
stabilizer row space splits over a qubit partition (``decompose`` reports
more than one component). The exclusion row recorded only ``n_components``
and ``component_sizes``, so the claim could not be checked without
re-running the whole scope funnel. This step records, per row:

  * the exact (A, B, C, D) representation the qubit indices refer to;
  * the qubit partition (``stabilizer_components``, sorted blocks);
  * the per-block dimension ``component_k`` and whether it sums to k;
  * the result of an independent validator (``validate_qubit_partition``).

The validator does not reuse the union-find that produced the partition. It
checks that the blocks partition ``range(n)``, that there are at least two
non-empty blocks, and that the stabilizer row space S splits over them:
``rank(S) == sum_b rank(S|_b)``, where ``S|_b`` is S projected onto block b's
X and Z columns. ``S`` is always contained in the direct sum of its
projections, so equal dimensions prove ``S`` *is* that direct sum, which is
exactly "the code is a direct sum of codes on the blocks".

Usage:
  uv run python scripts/witness_disconnected_exclusions.py --apply   # rewrite atomically
  uv run python scripts/witness_disconnected_exclusions.py --check   # revalidate, no write

``--apply`` rebuilds the scope funnel (``build_candidate_list.build_pool``)
to recover each excluded class's representative tuple, re-derives the digest
and (n, k, U), and refuses to write on any mismatch or validator failure. It
touches only the disconnected rows of ``results/candidate_exclusions.jsonl``;
``candidate_pool.jsonl`` and every WS0 protocol file stay byte-identical.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np  # noqa: E402

SCHEMA_VERSION = "exclusion-partition-v1"
VALIDATOR_VERSION = "projection-rank-v1"

EXCLUSIONS_PATH = REPO_ROOT / "results/candidate_exclusions.jsonl"

# Fields --apply adds to each disconnected row (the artifact-wide test pins them).
PARTITION_FIELDS = (
    "code_kind", "ell", "m", "A_terms", "B_terms", "C_terms", "D_terms",
    "partition_schema_version", "qubit_partition", "component_k", "k_additivity_ok",
    "partition_validator_reason", "partition_validator_version",
)


def _symplectic_matrix(code) -> np.ndarray:
    from evaluation.tanner_equivalence import _extract_check_matrices, _extract_symplectic_matrix

    if hasattr(code, "matrix_x") and hasattr(code, "matrix_z"):
        H_X, H_Z = _extract_check_matrices(code)
        return np.vstack([
            np.hstack([H_X, np.zeros_like(H_X)]),
            np.hstack([np.zeros_like(H_Z), H_Z]),
        ]) % 2
    return np.asarray(_extract_symplectic_matrix(code)) % 2


def _rank(mat: np.ndarray) -> int:
    from evaluation.pbb_code import _gf2_rref

    if mat.size == 0:
        return 0
    return len(_gf2_rref(mat.astype(int))[1])


def validate_qubit_partition(code, partition: list[list[int]]) -> tuple[bool, str]:
    """True iff ``partition`` is a qubit partition the stabilizer group splits over."""
    n = int(code.num_qudits)
    flat = [q for block in partition for q in block]
    if len(partition) < 2 or any(not block for block in partition):
        return False, "fewer_than_two_nonempty_blocks"
    if sorted(flat) != list(range(n)):
        return False, "blocks_do_not_partition_qubits"
    S = _symplectic_matrix(code)
    total = _rank(S)
    projected = 0
    for block in partition:
        idx = np.asarray(block)
        projected += _rank(np.hstack([S[:, idx], S[:, n + idx]]))
    if projected != total:
        return False, f"row_space_does_not_split:rank={total},sum_projected={projected}"
    return True, "ok"


def block_dimensions(code, partition: list[list[int]]) -> list[int]:
    """k of each block's sub-code: |b| - rank(S|_b) (valid once the split is proved)."""
    n = int(code.num_qudits)
    S = _symplectic_matrix(code)
    out = []
    for block in partition:
        idx = np.asarray(block)
        out.append(len(block) - _rank(np.hstack([S[:, idx], S[:, n + idx]])))
    return out


def partition_fields(code, representation: dict, k: int) -> dict:
    """The PARTITION_FIELDS for one disconnected class; raises on a failed validation."""
    from evaluation.connectivity import stabilizer_components

    partition = stabilizer_components(code)
    ok, reason = validate_qubit_partition(code, partition)
    if not ok:
        raise ValueError(f"qubit partition rejected: {reason}")
    component_k = block_dimensions(code, partition)
    return {
        **representation,
        "partition_schema_version": SCHEMA_VERSION,
        "qubit_partition": partition,
        "component_k": component_k,
        "k_additivity_ok": sum(component_k) == k,
        "partition_validator_reason": reason,
        "partition_validator_version": VALIDATOR_VERSION,
    }


def build_code(rep: dict):
    t = lambda key: [tuple(v) for v in rep[key]]  # noqa: E731
    if rep["code_kind"] == "pbb":
        from evaluation.pbb_code import build_pbb_code

        return build_pbb_code(rep["ell"], rep["m"], t("A_terms"), t("B_terms"),
                              t("C_terms") or None, t("D_terms") or None)
    from evaluation.bb_code import build_bb_code

    return build_bb_code(rep["ell"], rep["m"], t("A_terms"), t("B_terms"))


def check_row(row: dict) -> None:
    """Revalidate one recorded disconnected row from its own representation."""
    from witness_exclusions import code_digest_n_k

    code = build_code(row)
    digest, n, k = code_digest_n_k(code, row["code_kind"])
    if (digest, n, k) != (row["digest"], row["n"], row["k"]):
        raise ValueError(f"{row['digest'][:12]}: representation rebuilds to ({digest[:12]}, {n}, {k})")
    ok, reason = validate_qubit_partition(code, row["qubit_partition"])
    if not ok:
        raise ValueError(f"{row['digest'][:12]}: recorded partition rejected: {reason}")
    if [len(b) for b in row["qubit_partition"]] != row["component_sizes"]:
        raise ValueError(f"{row['digest'][:12]}: partition block sizes != component_sizes")
    if len(row["qubit_partition"]) != row["n_components"]:
        raise ValueError(f"{row['digest'][:12]}: partition block count != n_components")
    if block_dimensions(code, row["qubit_partition"]) != row["component_k"]:
        raise ValueError(f"{row['digest'][:12]}: recorded component_k does not recompute")


def _load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _disconnected_classes() -> dict[str, tuple[dict, bool]]:
    """digest -> (class, is_pbb) for every class the funnel excludes as disconnected."""
    import build_candidate_list as bcl

    out = {}
    for is_pbb, sources, key_fn, core_path in (
        (True, bcl.PBB_SOURCES, bcl.pbb_tuple_key, bcl.CORE_PBB_PATH),
        (False, bcl.CSS_SOURCES, bcl.css_tuple_key, bcl.CORE_CSS_PATH),
    ):
        classes = bcl.build_pool(sources, key_fn, is_pbb=is_pbb, funnel={})
        core = bcl.load_core_digests(core_path)
        absent = {d: c for d, c in classes.items() if d not in core}
        _, _, exclusions = bcl.screen_ceiling_and_connectivity(absent)
        for ex in exclusions:
            if ex["reason"] == "disconnected":
                out[ex["digest"]] = (absent[ex["digest"]], is_pbb)
    return out


def cmd_apply() -> None:
    import build_candidate_list as bcl

    exclusions = _load_jsonl(EXCLUSIONS_PATH)
    disconnected = [r for r in exclusions if r["reason"] == "disconnected"]
    classes = _disconnected_classes()
    recorded = {r["digest"] for r in disconnected}
    if set(classes) != recorded or len(recorded) != len(disconnected):
        raise SystemExit(
            f"funnel disconnected set ({len(classes)}) != exclusions file set ({len(recorded)}) "
            f"or duplicates present -- a cohort change; stop and report"
        )

    rows = []
    for ex in exclusions:
        if ex["reason"] == "disconnected":
            c, is_pbb = classes[ex["digest"]]
            if (c["n"], c["k"], c["u"]) != (ex["n"], ex["k"], ex["u"]):
                raise SystemExit(f"(n,k,u) mismatch for {ex['digest']}")
            fields = partition_fields(c["representative_code"],
                                      bcl._representation(c["representative_key"], is_pbb), c["k"])
            ex = {**ex, **fields}
            check_row(ex)
        rows.append(ex)

    tmp = EXCLUSIONS_PATH.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, EXCLUSIONS_PATH)
    print(f"Wrote {len(rows)} rows to {EXCLUSIONS_PATH} ({len(disconnected)} with a validated partition)")


def cmd_check() -> None:
    disconnected = [r for r in _load_jsonl(EXCLUSIONS_PATH) if r["reason"] == "disconnected"]
    missing = [r["digest"][:12] for r in disconnected if any(f not in r for f in PARTITION_FIELDS)]
    if missing:
        raise SystemExit(f"{len(missing)} disconnected rows lack partition fields, e.g. {missing[0]}")
    for row in disconnected:
        check_row(row)
    print(f"OK: {len(disconnected)} disconnected exclusions have a validated qubit partition")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cmd_apply() if args.apply else cmd_check()


if __name__ == "__main__":
    main()

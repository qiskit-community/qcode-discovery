"""Per-logical MILP optimality audit for the CSS classes with only a reported distance.

``results/catalogue_manifest.json`` labels 32 core CSS classes (all from
Campaigns 1-3) ``distance_certainty="reported"``, ``distance_method=
"legacy_table"``: their distance comes from ``results/css_catalog_universe.json``
with no retained per-logical optimality record. This script re-runs the same
protocol as ``tests/milp_optimality_audit.py`` on each class's primary
representation -- one ``ilp_min_weight`` solve per X- and Z-logical generator
(2k solves), fixed per-logical timeout -- and records whether every solve
proved optimal.

Output is one JSON line per class in ``results/milp_reported_css_audit.jsonl``,
appended as each class finishes, so an interrupted run resumes by skipping
digests already present. ``all_optimal=True`` rows get
``distance_certainty="exact"``, ``distance_method="milp_audit"``; otherwise
``"upper_bound"``/``"milp"`` (a MILP incumbent, not a proof).

``--close-gaps`` then revisits every ``upper_bound`` record: each logical
whose solve did not prove optimality is re-solved as a feasibility MILP with
the extra constraint ``sum(x) <= d - 1``. If every such solve is proven
infeasible, no logical representative of weight below ``d`` exists for those
logicals either, so ``d`` is exact; the record is rewritten in place with
``distance_certainty="exact"``, ``distance_method="milp_audit"`` and a
``gap_closure`` field listing each capped solve.

Parallelism is by independent shard processes (``--shard i --num-shards N``),
not a process pool, so the script also runs where POSIX semaphores are
unavailable. Each record is appended with a single O_APPEND write.

Usage:
    uv run python scripts/milp_audit_reported_css.py
    uv run python scripts/milp_audit_reported_css.py --close-gaps --timeout 3600
    for i in $(seq 0 11); do
        uv run python scripts/milp_audit_reported_css.py --shard $i --num-shards 12 &
    done
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA_VERSION = "milp-reported-css-audit-v1"
MANIFEST_PATH = REPO_ROOT / "results/catalogue_manifest.json"
OUTPUT_PATH = REPO_ROOT / "results/milp_reported_css_audit.jsonl"
EXPECTED_CLASS_COUNT = 32


def load_targets() -> list[dict]:
    records = json.loads(MANIFEST_PATH.read_text())["records"]
    # Once the manifest ingests this script's output, the same classes carry
    # distance_evidence_source="milp_reported_css_audit" instead.
    targets = [
        r for r in records
        if r["family"] == "css" and (
            r["distance_method"] == "legacy_table"
            or r["distance_evidence_source"] == "milp_reported_css_audit"
        )
    ]
    if len(targets) != EXPECTED_CLASS_COUNT:
        raise ValueError(
            f"expected {EXPECTED_CLASS_COUNT} audit-target CSS classes, got {len(targets)}"
        )
    return targets


def ilp_weight_cap_infeasible(check_matrix, logical_op, cap, timeout):
    """Return True iff the solver proves that no operator orthogonal to
    ``check_matrix``, anticommuting with ``logical_op``, has weight <= ``cap``.

    Same formulation as ``evaluation.distance_milp.ilp_min_weight`` plus one
    weight-cap row. ``False`` means feasible or undecided within ``timeout``.
    """
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    m, n = check_matrix.shape
    num_vars = n + m + 1
    A = np.zeros((m + 2, num_vars))
    A[:m, :n] = check_matrix
    A[np.arange(m), n + np.arange(m)] = -2
    A[m, :n] = logical_op
    A[m, n + m] = -2
    A[m + 1, :n] = 1
    b_lb = np.zeros(m + 2)
    b_ub = np.zeros(m + 2)
    b_lb[m] = b_ub[m] = 1
    b_ub[m + 1] = cap

    ub = np.ones(num_vars)
    ub[n:n + m] = np.ceil(check_matrix.sum(axis=1) / 2)
    ub[n + m] = np.ceil(logical_op.sum() / 2)

    result = milp(
        c=np.zeros(num_vars),
        constraints=LinearConstraint(A, b_lb, b_ub),
        integrality=np.ones(num_vars),
        bounds=Bounds(np.zeros(num_vars), ub),
        options={"presolve": True, "time_limit": timeout},
    )
    return result.status == 2  # 2 = proven infeasible


def close_gap(rec: dict, timeout: int) -> dict:
    from evaluation.bb_code import build_bb_code
    from evaluation.distance_milp import get_code_matrices

    code = build_bb_code(rec["ell"], rec["m"],
                         [tuple(t) for t in rec["A_terms"]],
                         [tuple(t) for t in rec["B_terms"]])
    hx, hz, lx, lz = get_code_matrices(code)
    cap = rec["d"] - 1
    solves = []
    for side, check, logicals in (("z", hx, lx), ("x", hz, lz)):
        for r in rec[f"{side}_logicals"]:
            if r["weight"] is not None and r["optimal"]:
                continue
            t0 = time.monotonic()
            infeasible = ilp_weight_cap_infeasible(check, logicals[r["idx"]], cap, timeout)
            solves.append({
                "side": side, "idx": r["idx"], "weight_cap": cap,
                "proven_infeasible": bool(infeasible),
                "time_s": round(time.monotonic() - t0, 1),
            })
            print(f"  {rec['code_id']} {side}[{r['idx']}] weight<={cap}: "
                  f"{'infeasible' if infeasible else 'NOT proven'} ({solves[-1]['time_s']}s)", flush=True)
    rec = dict(rec)
    rec["gap_closure"] = {"timeout": timeout, "solves": solves}
    if solves and all(s["proven_infeasible"] for s in solves):
        rec["distance_certainty"] = "exact"
        rec["distance_method"] = "milp_audit"
    return rec


def _solve_side(check, logicals, timeout):
    from evaluation.distance_milp import ilp_min_weight

    results = []
    for i in range(logicals.shape[0]):
        t0 = time.monotonic()
        w, optimal = ilp_min_weight(check, logicals[i], timeout=timeout)
        results.append({
            "idx": i,
            "weight": w,
            "optimal": bool(optimal) if w is not None else False,
            "time_s": round(time.monotonic() - t0, 1),
        })
    return results


def audit_class(target: dict, timeout: int) -> dict:
    from evaluation.bb_code import build_bb_code
    from evaluation.distance_milp import get_code_matrices
    from evaluation.tanner_equivalence import canonical_digest

    rep = target["primary_representation"]
    A_terms = [tuple(t) for t in rep["A_terms"]]
    B_terms = [tuple(t) for t in rep["B_terms"]]
    code = build_bb_code(rep["ell"], rep["m"], A_terms, B_terms)
    n, k = code.num_qudits, code.dimension
    if (n, k) != (target["n"], target["k"]):
        raise ValueError(f"{target['code_id']}: recomputed (n,k)=({n},{k}) != manifest")
    digest = canonical_digest(code)
    if digest != target["canonical_digest"]:
        raise ValueError(f"{target['code_id']}: recomputed digest does not match manifest")

    hx, hz, lx, lz = get_code_matrices(code)
    t_start = time.monotonic()
    z_results = _solve_side(hx, lx, timeout)
    x_results = _solve_side(hz, lz, timeout)
    total_time = time.monotonic() - t_start

    all_results = z_results + x_results
    d_z = min((r["weight"] for r in z_results if r["weight"] is not None), default=None)
    d_x = min((r["weight"] for r in x_results if r["weight"] is not None), default=None)
    found = [d for d in (d_x, d_z) if d is not None]
    d = min(found) if found else None
    all_optimal = all(r["weight"] is not None and r["optimal"] for r in all_results)

    return {
        "schema_version": SCHEMA_VERSION,
        "code_id": target["code_id"],
        "canonical_digest": digest,
        "ell": rep["ell"], "m": rep["m"],
        "A_terms": [list(t) for t in A_terms],
        "B_terms": [list(t) for t in B_terms],
        "n": n, "k": k,
        "d": d, "d_x": d_x, "d_z": d_z,
        "reported_d": target["reported_d"],
        "match_reported": d == target["reported_d"],
        "all_optimal": all_optimal,
        "logicals_total": len(all_results),
        "logicals_optimal": sum(1 for r in all_results if r["optimal"]),
        "logicals_incumbent": sum(
            1 for r in all_results if r["weight"] is not None and not r["optimal"]
        ),
        "logicals_missing": sum(1 for r in all_results if r["weight"] is None),
        "z_logicals": z_results,
        "x_logicals": x_results,
        "total_time_s": round(total_time, 1),
        "timeout_per_logical": timeout,
        "distance_certainty": "exact" if all_optimal else "upper_bound",
        "distance_method": "milp_audit" if all_optimal else "milp",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=300,
                        help="Per-logical MILP time limit in seconds (default 300)")
    parser.add_argument("--close-gaps", action="store_true",
                        help="Prove upper_bound records exact via weight-capped feasibility MILPs")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    if args.close_gaps:
        records = [json.loads(l) for l in OUTPUT_PATH.read_text().splitlines() if l.strip()]
        records = [close_gap(r, args.timeout) if r["distance_certainty"] == "upper_bound" else r
                   for r in records]
        tmp = OUTPUT_PATH.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in records))
        tmp.replace(OUTPUT_PATH)
        return

    targets = load_targets()
    # Largest, highest-distance codes first so the long solves start early;
    # round-robin sharding over this order spreads them across shards.
    targets.sort(key=lambda t: (t["reported_d"], t["n"], t["code_id"]), reverse=True)
    mine = targets[args.shard::args.num_shards]
    done = set()
    if OUTPUT_PATH.exists():
        for line in OUTPUT_PATH.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["canonical_digest"])
    pending = [t for t in mine if t["canonical_digest"] not in done]
    print(f"shard {args.shard}/{args.num_shards}: {len(mine)} targets, "
          f"{len(mine) - len(pending)} already audited, {len(pending)} to run", flush=True)

    for t in pending:
        try:
            rec = audit_class(t, args.timeout)
        except Exception as exc:  # report and keep the other classes running
            print(f"FAILED {t['code_id']} [[{t['n']},{t['k']},{t['reported_d']}]]: {exc!r}", flush=True)
            continue
        fd = os.open(OUTPUT_PATH, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, (json.dumps(rec) + "\n").encode())
        finally:
            os.close(fd)
        print(
            f"DONE {rec['code_id']} [[{rec['n']},{rec['k']}]] d={rec['d']} "
            f"(reported {rec['reported_d']}) {rec['distance_certainty']} "
            f"{rec['logicals_optimal']}/{rec['logicals_total']} optimal "
            f"{rec['total_time_s']}s",
            flush=True,
        )

if __name__ == "__main__":
    main()

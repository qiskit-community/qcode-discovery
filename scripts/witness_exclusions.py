"""WS-A step 5: witness every FOM-ceiling exclusion.

``build_candidate_list.py`` excludes a class when ``k*U^2/n < 4`` using the
class-minimum *historical* upper bound U. That U came from campaign logs
(BP-OSD / MILP screens), not from a validated operator, so each exclusion
needs an auditable witness. Per row, in order:

  1. Gaussian pass: one cheap logical (``symplectic_weight_bound`` /
     ``symplectic_weight_witness_pbb``). Weight <= U -> ``witnessed_le_u``.
  2. Bounded MILP recovery at U (``recover_bounded_witness_*``). A validated
     witness of weight <= U -> ``witnessed_le_u``.
  3. Otherwise U is not re-established. The recovery's inner run decides:
       * every logical solved to optimality (exact d > U):
         ``corrected_exact`` if k*d^2/n < 4, else ``reinclusion_candidate``;
       * best validated witness w (MILP incumbent or Gaussian) with
         k*w^2/n < 4: ``corrected_upper_bound`` (the exclusion still holds,
         on a validated bound, not on U);
       * nothing better: ``unresolved`` (stays excluded, flagged).

``reinclusion_candidate`` is a cohort change: ``--apply`` refuses to write
while any such row exists. Witnesses are stored as support indices in the
coordinate frame of the recorded (A, B, C, D) representation.

Usage:
  uv run python scripts/witness_exclusions.py --run [--workers N]
  uv run python scripts/witness_exclusions.py --summary
  uv run python scripts/witness_exclusions.py --apply

``--run`` is resumable: results append to the progress JSONL and completed
digests are skipped. The work list's representations come from the
non-authoritative diagnosis report; each worker re-derives the canonical
digest and (n, k) from the representation and rejects any mismatch with the
authoritative exclusions file, so the report is an index, not a trusted input.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from evaluation.bb_code import build_bb_code, get_code_params_fast  # noqa: E402
from evaluation.distance_evidence import (  # noqa: E402
    WITNESS_VALIDATOR_VERSION,
    recover_bounded_witness_css,
    recover_bounded_witness_pbb,
    symplectic_weight_witness_pbb,
    validate_witness,
)
from evaluation.distance_milp import symplectic_weight_bound  # noqa: E402
from evaluation.pbb_code import build_pbb_code, get_pbb_params_fast  # noqa: E402
from evaluation.tanner_equivalence import canonical_digest, canonical_digest_noncss  # noqa: E402

SCHEMA_VERSION = "exclusion-witness-v1"
FOM_CEILING_MIN = 4  # == build_candidate_list.FOM_CEILING_MIN (pinned by test)

EXCLUSIONS_PATH = REPO_ROOT / "results/candidate_exclusions.jsonl"
DIAGNOSIS_PATH = REPO_ROOT / "results/diagnostics/exclusion_witness_diagnosis.json"
PROGRESS_PATH = REPO_ROOT / "results/diagnostics/exclusion_witness_progress.jsonl"

TIMEOUT_PER_LOGICAL = 60
TOTAL_TIMEOUT = 600

WITNESSED_LE_U = "witnessed_le_u"
CORRECTED_EXACT = "corrected_exact"
CORRECTED_UPPER_BOUND = "corrected_upper_bound"
UNRESOLVED = "unresolved"
REINCLUSION_CANDIDATE = "reinclusion_candidate"
ERROR = "error"
STATUSES = (WITNESSED_LE_U, CORRECTED_EXACT, CORRECTED_UPPER_BOUND, UNRESOLVED,
            REINCLUSION_CANDIDATE, ERROR)

# Fields --apply adds to each fom_ceiling row (the artifact-wide test pins them).
WITNESS_FIELDS = (
    "code_kind", "ell", "m", "A_terms", "B_terms", "C_terms", "D_terms",
    "witness_schema_version", "witness_status", "witness_weight", "witness_certainty",
    "witness_method", "witness_protocol", "witness_support", "witness_validator_reason",
    "witness_validator_version", "recorded_bound_fom",
)


def ceiling_fom(n: int, k: int, w: int) -> float:
    return k * w * w / n


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_code(rep: dict):
    """Rebuild a code exactly as build_candidate_list.filter_commuting_tuples does."""
    t = lambda key: [tuple(v) for v in rep[key]]  # noqa: E731
    if rep["code_kind"] == "pbb":
        return build_pbb_code(rep["ell"], rep["m"], t("A_terms"), t("B_terms"),
                              t("C_terms") or None, t("D_terms") or None)
    return build_bb_code(rep["ell"], rep["m"], t("A_terms"), t("B_terms"))


def code_digest_n_k(code, code_kind: str) -> tuple[str, int, int]:
    if code_kind == "pbb":
        n, k = get_pbb_params_fast(code)
        return canonical_digest_noncss(code), n, k
    n, k = get_code_params_fast(code)
    return canonical_digest(code), n, k


def support(wx, wz) -> dict[str, list[int]]:
    return {"x": np.flatnonzero(np.asarray(wx) % 2).tolist(),
            "z": np.flatnonzero(np.asarray(wz) % 2).tolist()}


def dense(sup: dict[str, list[int]], n: int) -> tuple[np.ndarray, np.ndarray]:
    wx, wz = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    wx[sup["x"]] = 1
    wz[sup["z"]] = 1
    return wx, wz


def _cheap_witness(code, code_kind: str):
    if code_kind == "pbb":
        w, wx, wz = symplectic_weight_witness_pbb(code)
    else:
        w, _, _, wx, wz = symplectic_weight_bound(code, return_witness=True)
    return int(w), wx, wz


def witness_row(task: dict) -> dict:
    """Witness one exclusion. ``task`` = authoritative row + representation."""
    t0 = time.monotonic()
    rep_keys = ("code_kind", "ell", "m", "A_terms", "B_terms", "C_terms", "D_terms")
    out = {"digest": task["digest"], "n": task["n"], "k": task["k"], "u": task["u"],
           **{key: task[key] for key in rep_keys}, "witness_schema_version": SCHEMA_VERSION,
           "witness_validator_version": WITNESS_VALIDATOR_VERSION}
    n, k, u, kind = task["n"], task["k"], task["u"], task["code_kind"]
    try:
        code = build_code(task)
        digest, n2, k2 = code_digest_n_k(code, kind)
        if (digest, n2, k2) != (task["digest"], n, k):
            return {**out, "witness_status": ERROR,
                    "error": f"representation_mismatch:{digest[:16]},n={n2},k={k2}"}

        w0, wx0, wz0 = _cheap_witness(code, kind)
        ok0, reason0 = (False, "no_logicals") if wx0 is None else validate_witness(code, wx0, wz0, w0)
        if not ok0:
            return {**out, "witness_status": ERROR, "error": f"cheap_witness_rejected:{reason0}"}

        def record(status, weight, certainty, method, protocol, wx, wz, reason, extra=None):
            return {**out, "witness_status": status, "witness_weight": weight,
                    "witness_certainty": certainty, "witness_method": method,
                    "witness_protocol": protocol, "witness_support": support(wx, wz),
                    "witness_validator_reason": reason,
                    "recorded_bound_fom": ceiling_fom(n, k, weight),
                    "time_s": time.monotonic() - t0, **(extra or {})}

        gaussian_method = "symplectic_weight_witness_pbb" if kind == "pbb" else "symplectic_weight_bound"
        if w0 <= u:
            return record(WITNESSED_LE_U, w0, "upper_bound", gaussian_method, {}, wx0, wz0, reason0)

        recover = recover_bounded_witness_pbb if kind == "pbb" else recover_bounded_witness_css
        ev = recover(code, u, timeout_per_logical=TIMEOUT_PER_LOGICAL, total_timeout=TOTAL_TIMEOUT)
        if ev.weight is not None and ev.weight <= u:
            wx, wz = np.asarray(ev.witness["x"]), np.asarray(ev.witness["z"])
            ok, reason = validate_witness(code, wx, wz, ev.weight)
            if not ok:
                return {**out, "witness_status": ERROR, "error": f"recovery_witness_rejected:{reason}"}
            # Only weight <= U is claimed, whatever the solver status says.
            return record(WITNESSED_LE_U, ev.weight, "upper_bound", ev.method, ev.protocol,
                          wx, wz, reason, {"solver_status": ev.solver_status})

        inner_status = ev.details.get("recovery_inner_status")
        inner_weight = ev.details.get("recovery_inner_weight")
        milp_witness = ev.details.get("witness")
        best = (w0, wx0, wz0, gaussian_method, {}, reason0)
        if inner_weight is not None and milp_witness is not None:
            wx, wz = np.asarray(milp_witness["x"]), np.asarray(milp_witness["z"])
            ok, reason = validate_witness(code, wx, wz, inner_weight)
            if not ok:
                return {**out, "witness_status": ERROR, "error": f"inner_witness_rejected:{reason}"}
            if inner_status == "optimal":
                status = (CORRECTED_EXACT if ceiling_fom(n, k, inner_weight) < FOM_CEILING_MIN
                          else REINCLUSION_CANDIDATE)
                return record(status, inner_weight, "exact", ev.method, ev.protocol, wx, wz,
                              reason, {"solver_status": inner_status})
            if inner_weight < w0:
                best = (inner_weight, wx, wz, ev.method, ev.protocol, reason)

        w, wx, wz, method, protocol, reason = best
        status = CORRECTED_UPPER_BOUND if ceiling_fom(n, k, w) < FOM_CEILING_MIN else UNRESOLVED
        return record(status, w, "upper_bound", method, protocol, wx, wz, reason,
                      {"solver_status": inner_status or ev.solver_status})
    except Exception as e:  # recorded per row; --apply refuses any error row
        return {**out, "witness_status": ERROR, "error": f"{type(e).__name__}: {e}",
                "time_s": time.monotonic() - t0}


def build_tasks() -> list[dict]:
    """Authoritative fom_ceiling rows joined with their representation."""
    exclusions = [r for r in load_jsonl(EXCLUSIONS_PATH) if r["reason"] == "fom_ceiling"]
    reps = {r["digest"]: r for r in json.loads(DIAGNOSIS_PATH.read_text())["rows"]}
    tasks = []
    for ex in exclusions:
        rep = reps.get(ex["digest"])
        if rep is None:
            raise ValueError(f"no representation for exclusion {ex['digest']}")
        if (rep["n"], rep["k"], rep["u"]) != (ex["n"], ex["k"], ex["u"]):
            raise ValueError(f"diagnosis (n,k,u) disagrees with exclusions for {ex['digest']}")
        tasks.append({**ex, **{key: rep[key] for key in (
            "code_kind", "ell", "m", "A_terms", "B_terms", "C_terms", "D_terms")}})
    # Cheap-first ordering so progress is visible early; heavy CSS last.
    tasks.sort(key=lambda t: (t["n"], t["digest"]))
    return tasks


def cmd_run(workers: int, limit: int | None, digests: list[str] | None) -> None:
    tasks = build_tasks()
    if digests:
        tasks = [t for t in tasks if any(t["digest"].startswith(p) for p in digests)]
    done = {r["digest"] for r in load_jsonl(PROGRESS_PATH) if r["witness_status"] != ERROR}
    todo = [t for t in tasks if t["digest"] not in done]
    if limit is not None:
        todo = todo[:limit]
    print(f"{len(tasks)} fom_ceiling exclusions, {len(done)} done, {len(todo)} to run "
          f"on {workers} workers", flush=True)
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    t0 = time.monotonic()
    with mp.get_context("spawn").Pool(workers) as pool, open(PROGRESS_PATH, "a") as f:
        for i, row in enumerate(pool.imap_unordered(witness_row, todo, chunksize=1), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            counts[row["witness_status"]] += 1
            if row["witness_status"] not in (WITNESSED_LE_U,) or i % 100 == 0:
                print(f"[{i}/{len(todo)} {time.monotonic() - t0:.0f}s] {row['digest'][:16]} "
                      f"{row['code_kind']} n={row['n']} U={row['u']} -> {row['witness_status']} "
                      f"w={row.get('witness_weight')} {row.get('error', '')} | {dict(counts)}",
                      flush=True)
    print(f"done in {time.monotonic() - t0:.0f}s: {dict(counts)}", flush=True)


def latest_results() -> dict[str, dict]:
    """Last progress row per digest (a re-run of an error row supersedes it)."""
    out: dict[str, dict] = {}
    for r in load_jsonl(PROGRESS_PATH):
        out[r["digest"]] = r
    return out


def cmd_summary() -> dict:
    results = latest_results()
    by_status = Counter(r["witness_status"] for r in results.values())
    by_kind = {kind: dict(Counter(r["witness_status"] for r in results.values()
                                  if r["code_kind"] == kind)) for kind in ("pbb", "css")}
    summary = {"rows": len(results), "statuses": dict(by_status), "by_kind": by_kind,
               "attention": [{key: r.get(key) for key in (
                   "digest", "code_kind", "n", "k", "u", "witness_status", "witness_weight",
                   "witness_certainty", "recorded_bound_fom", "error")}
                   for r in sorted(results.values(), key=lambda r: r["digest"])
                   if r["witness_status"] != WITNESSED_LE_U]}
    print(json.dumps(summary, indent=2))
    return summary


def cmd_apply() -> None:
    """Atomically rewrite the exclusions file with the witness fields."""
    exclusions = load_jsonl(EXCLUSIONS_PATH)
    results = latest_results()
    fom_digests = [r["digest"] for r in exclusions if r["reason"] == "fom_ceiling"]
    if len(set(fom_digests)) != len(fom_digests):
        raise SystemExit("duplicate fom_ceiling digests in the exclusions file")
    missing, extra = set(fom_digests) - set(results), set(results) - set(fom_digests)
    if missing or extra:
        raise SystemExit(f"witness domain != exclusions domain: missing={len(missing)} extra={len(extra)}")
    blocked = Counter(r["witness_status"] for r in results.values()
                      if r["witness_status"] in (ERROR, REINCLUSION_CANDIDATE))
    if blocked:
        raise SystemExit(f"refusing to apply: {dict(blocked)} (a re-inclusion is a cohort change)")

    rows = []
    for ex in exclusions:
        if ex["reason"] == "fom_ceiling":
            r = results[ex["digest"]]
            if (r["n"], r["k"], r["u"]) != (ex["n"], ex["k"], ex["u"]):
                raise SystemExit(f"(n,k,u) mismatch for {ex['digest']}")
            ex = {**ex, **{key: r[key] for key in WITNESS_FIELDS}}
        rows.append(ex)
    tmp = EXCLUSIONS_PATH.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, EXCLUSIONS_PATH)
    print(f"Wrote {len(rows)} rows to {EXCLUSIONS_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--digest", action="append", help="Only run digests with this prefix")
    args = parser.parse_args()
    if args.run:
        cmd_run(args.workers, args.limit, args.digest)
    elif args.summary:
        cmd_summary()
    else:
        cmd_apply()


if __name__ == "__main__":
    main()

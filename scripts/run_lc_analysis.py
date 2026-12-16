"""LC-equivalence-to-CSS audit over the published catalogue manifest (v2).

For each PBB class in results/catalogue_manifest.json, runs three named
checks against ``evaluation/clifford_equivalence.py``:

  - ``lc_hadamard_css``: the non-uniform {I,H} generator-family check --
    ``is_equivalently_css(code)["is_css"]``.
  - ``lc_uniform_36_css``: ``verify_lc_bruteforce(...)`` over all 6x6 = 36
    uniform per-block Clifford assignments (group-level CSS), not the
    four-case ``is_lc_equivalent_css_group`` helper.
  - ``lc_nonuniform_is_hs_css``: ``verify_uniform_reduction_exact(...)
    ["consistent"]`` -- exact GF(2) solve over every (uniform and
    non-uniform) {I,S}/{H,HS} per-qubit pattern. Never
    ``reduction_holds``, which answers a different question (whether any
    consistent solution is necessarily uniform).

``lc_any`` is the Kleene OR of the three named checks: True if any is
True; False only if all three completed and were False; None
(inconclusive) if at least one could not be completed. ``lc_conclusion``
is ``proved_css`` / ``not_found_in_tested_families`` / ``unknown``,
derived from ``lc_any`` so a False result is never mislabeled as a proof
of general LC inequivalence.

Coverage caveat (see clifford_equivalence.py's module docstring):
non-uniform {SH,HSH} patterns and patterns mixing macro-classes across
qubits are not exhaustively tested by any of the three checks.

Each row records, per check, the evidence the check returned (the
coloring, the group-CSS assignments, the GF(2) system rank and uniform
solutions) and its attempt history, plus the LC protocol hash it ran
under.

Resumable and immutable by digest/protocol: rows already in the output
(or in the run journal ``results/pbb_lc_audit_v2.partial.jsonl``) under
the current protocol hash with a terminal ``lc_state`` are kept verbatim,
and only the missing digests run. Each finished row is appended to the
journal at once, so an interrupted run resumes where it stopped. The
outputs are written atomically at the end and the journal is removed. An
output row under a different protocol hash is never overwritten unless
``--replace-protocol`` is given.

Read-only: writes results/pbb_lc_audit_v2.jsonl (one row per PBB
canonical digest in the manifest) and results/pbb_lc_audit_v2_summary.json.
Never modifies results/campaign7_publication_merged.jsonl or any other
historical artifact.

Example:
    uv run python scripts/run_lc_analysis.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MANIFEST_PATH = Path("results/catalogue_manifest.json")
OUTPUT_PATH = Path("results/pbb_lc_audit_v2.jsonl")
SUMMARY_OUTPUT_PATH = Path("results/pbb_lc_audit_v2_summary.json")
JOURNAL_PATH = Path("results/pbb_lc_audit_v2.partial.jsonl")

RESULT_SCHEMA_VERSION = "pbb-lc-audit-v2"
UNIFORM_GATES = ("I", "S", "H", "HS", "SH", "HSH")
COVERAGE_CAVEAT = (
    "non-uniform {SH,HSH} patterns and mixed-macro-class per-qubit patterns "
    "are not exhaustively tested by any of the three checks"
)
SOURCE_HASH_PATHS = (
    "evaluation/clifford_equivalence.py",
    "evaluation/pbb_code.py",
    "scripts/run_lc_analysis.py",
    "uv.lock",
)
CHECKS = ("lc_hadamard_css", "lc_uniform_36_css", "lc_nonuniform_is_hs_css")
TERMINAL_STATES = ("complete", "partial_unknown", "permanent_error")
# Bounded retry policy: each check, and each worker process, gets at most
# this many attempts before its result is recorded as an error.
RETRY_LIMIT = 3
PROTOCOL_SETTINGS = {
    "retry_limit": RETRY_LIMIT,
    "lc_hadamard_css": "is_equivalently_css on the supplied build_pbb_code generators",
    "lc_uniform_36_css": "verify_lc_bruteforce group_css_assignments over the 36 uniform per-block assignments",
    "lc_nonuniform_is_hs_css": "verify_uniform_reduction_exact consistent (exact GF(2) solve)",
    "lc_any": "Kleene OR of the three checks",
}


def _terms(raw) -> list[tuple[int, int]] | None:
    return [tuple(t) for t in raw] if raw else None


def _run_with_retries(fn, retries: int = RETRY_LIMIT) -> tuple[bool | None, dict | None, list[dict]]:
    """Run ``fn() -> (value, evidence)`` up to ``retries`` times; return the
    value, its evidence and the attempt history (outcome, error, wall time)."""
    attempts: list[dict] = []
    for i in range(1, retries + 1):
        t0 = time.time()
        try:
            value, evidence = fn()
        except Exception as exc:  # noqa: BLE001 -- keep the audit going past one bad row
            attempts.append({
                "attempt": i, "outcome": "error", "error": f"{type(exc).__name__}: {exc}",
                "wall_time_s": round(time.time() - t0, 3),
            })
            continue
        attempts.append({"attempt": i, "outcome": "ok", "error": None, "wall_time_s": round(time.time() - t0, 3)})
        return value, evidence, attempts
    return None, None, attempts


def _kleene_or(values: list[bool | None]) -> bool | None:
    """True if any value is True; False only if every value is False;
    otherwise None (at least one inconclusive value and no True)."""
    if any(v is True for v in values):
        return True
    if all(v is False for v in values):
        return False
    return None


def lc_worker(record_json: str) -> dict:
    """One-class LC audit. Worker-safe: imports inside function."""
    from evaluation.pbb_code import build_pbb_code
    from evaluation.clifford_equivalence import (
        is_equivalently_css,
        verify_lc_bruteforce,
        verify_uniform_reduction_exact,
    )

    r = json.loads(record_json)
    rep = r["primary_representation"]
    ell, m = rep["ell"], rep["m"]
    A = _terms(rep["A_terms"])
    B = _terms(rep["B_terms"])
    C = _terms(rep["C_terms"])
    D = _terms(rep["D_terms"])

    out = {
        "code_id": r["code_id"],
        "canonical_digest": r["canonical_digest"],
        "family": "pbb",
        "n": r["n"],
        "k": r["k"],
    }

    def _hadamard() -> tuple[bool, dict]:
        code = build_pbb_code(ell, m, A, B, C, D)
        res = is_equivalently_css(code)
        coloring = res["coloring"]
        return bool(res["is_css"]), {
            "reason": res["reason"],
            "num_y_qubits": int(res["num_y_qubits"]),
            "coloring": None if coloring is None else [int(c) for c in coloring],
        }

    def _uniform36() -> tuple[bool, dict]:
        bf = verify_lc_bruteforce(ell, m, A, B, C, D)
        return len(bf["group_css_assignments"]) > 0, {
            "group_css_assignments": list(bf["group_css_assignments"]),
            "generator_css_assignments": list(bf["css_assignments"]),
            "mixed_macro_group_css": list(bf["mixed_macro_group_css"]),
        }

    def _nonuniform() -> tuple[bool, dict]:
        exact = verify_uniform_reduction_exact(ell, m, A, B, C, D)
        return bool(exact["consistent"]), {
            "consistent": bool(exact["consistent"]),
            "constraint_rank": int(exact["constraint_rank"]),
            "num_vars": int(exact["num_vars"]),
            "uniform_solutions": [[int(a), int(b)] for a, b in exact["uniform_solutions"]],
        }

    checks = {
        "lc_hadamard_css": _hadamard,
        "lc_uniform_36_css": _uniform36,
        "lc_nonuniform_is_hs_css": _nonuniform,
    }
    errors = {}
    evidence = {}
    attempts = {}
    for key, fn in checks.items():
        value, ev, history = _run_with_retries(fn)
        out[key] = value
        evidence[key] = ev
        attempts[key] = history
        if value is None:
            errors[key] = history[-1]["error"]
    if errors:
        out["lc_errors"] = errors

    _set_conclusion(out, [out[k] for k in checks])
    out["lc_evidence"] = evidence
    out["lc_attempts"] = attempts
    out["lc_coverage_caveat"] = COVERAGE_CAVEAT
    return out


def _set_conclusion(out: dict, values: list[bool | None]) -> None:
    lc_any = _kleene_or(values)
    out["lc_any"] = lc_any
    out["lc_conclusion"] = (
        "proved_css" if lc_any is True
        else "not_found_in_tested_families" if lc_any is False
        else "unknown"
    )
    n_complete = sum(1 for v in values if v is not None)
    if n_complete == len(values):
        out["lc_state"] = "complete"
    elif n_complete == 0:
        out["lc_state"] = "permanent_error"
    else:
        out["lc_state"] = "partial_unknown"


def _worker_error_row(r: dict) -> dict:
    """The row for a class whose worker process failed on every attempt."""
    out = {
        "code_id": r["code_id"],
        "canonical_digest": r["canonical_digest"],
        "family": "pbb",
        "n": r["n"],
        "k": r["k"],
    }
    for key in CHECKS:
        out[key] = None
    _set_conclusion(out, [None] * len(CHECKS))
    out["lc_errors"] = {"worker": "worker process failed on every attempt"}
    out["lc_evidence"] = {key: None for key in CHECKS}
    out["lc_attempts"] = {key: [] for key in CHECKS}
    out["lc_coverage_caveat"] = COVERAGE_CAVEAT
    return out


def _digest_set_sha256(digests: list[str]) -> str:
    return hashlib.sha256("".join(digests).encode("utf-8")).hexdigest()


def _protocol_hash(expected_digests: list[str]) -> str:
    payload = {
        "schema": RESULT_SCHEMA_VERSION,
        "expected_digest_set_sha256": _digest_set_sha256(expected_digests),
        "uniform_assignments": [f"{g1},{g2}" for g1 in UNIFORM_GATES for g2 in UNIFORM_GATES],
        "protocol_settings": PROTOCOL_SETTINGS,
        "source_hashes": {
            path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
            for path in SOURCE_HASH_PATHS
        },
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _build_summary(pbb_records: list[dict], results: list[dict], protocol_hash: str | None = None) -> dict:
    expected_digests = sorted(r["canonical_digest"] for r in pbb_records)
    actual_digests = sorted(r["canonical_digest"] for r in results)
    if protocol_hash is None:
        protocol_hash = _protocol_hash(expected_digests)
    state_counts: dict[str, int] = {}
    conclusion_counts: dict[str, int] = {}
    for r in results:
        state_counts[r["lc_state"]] = state_counts.get(r["lc_state"], 0) + 1
        conclusion_counts[r["lc_conclusion"]] = conclusion_counts.get(r["lc_conclusion"], 0) + 1
    expected_set, actual_set = set(expected_digests), set(actual_digests)
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "protocol_hash": protocol_hash,
        "protocol_settings": PROTOCOL_SETTINGS,
        "expected_digest_count": len(expected_digests),
        "actual_digest_count": len(actual_digests),
        "expected_digest_set_sha256": _digest_set_sha256(expected_digests),
        "actual_digest_set_sha256": _digest_set_sha256(actual_digests),
        "missing_digests": sorted(expected_set - actual_set),
        "extra_digests": sorted(actual_set - expected_set),
        "digest_sets_match": expected_digests == actual_digests,
        "rows_under_other_protocol": sum(
            1 for r in results if r.get("lc_protocol_hash", protocol_hash) != protocol_hash
        ),
        "lc_state_counts": state_counts,
        "lc_conclusion_counts": conclusion_counts,
        "coverage_caveat": COVERAGE_CAVEAT,
    }


def _load_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file; a torn line (an interrupted append) is skipped."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _append_journal(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# What each check's value must be, given the evidence it returned.
_VALUE_FROM_EVIDENCE = {
    "lc_hadamard_css": lambda ev: ev.get("coloring") is not None,
    "lc_uniform_36_css": lambda ev: len(ev.get("group_css_assignments") or []) > 0,
    "lc_nonuniform_is_hs_css": lambda ev: ev.get("consistent") is True,
}
HADAMARD_CSS_REASON = "2-colorable -- equivalently CSS via Hadamard conjugation"
UNIFORM_ASSIGNMENTS = tuple(f"{g1},{g2}" for g1 in UNIFORM_GATES for g2 in UNIFORM_GATES)
# clifford_equivalence._macro_class: {I,S} keep Z, {H,HS} map Z to X, else Y.
_MACRO_CLASS = {"I": "Z", "S": "Z", "H": "X", "HS": "X", "SH": "Y", "HSH": "Y"}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _assignment_list_problems(name: str, value) -> list[str]:
    """A list of distinct uniform assignment names in the 36-pair order."""
    if not isinstance(value, list) or not all(isinstance(a, str) for a in value):
        return [f"{name} is not a list of assignment names"]
    if any(a not in UNIFORM_ASSIGNMENTS for a in value):
        return [f"{name} holds a name that is not one of the 36 uniform assignments"]
    if value != [a for a in UNIFORM_ASSIGNMENTS if a in value]:
        return [f"{name} has duplicates or is not in the 36-assignment order"]
    return []


def evidence_shape_problems(key: str, ev: dict, n: int) -> list[str]:
    """Every way one check's evidence has a shape the check cannot return
    for a PBB code on ``n`` qubits (and so n stabilizer generators)."""
    problems = []
    if key == "lc_hadamard_css":
        if set(ev) != {"reason", "num_y_qubits", "coloring"}:
            return [f"{key} evidence fields differ"]
        # num_y_qubits counts the (generator, qubit) pairs with Y support, so
        # it lies in [0, n*n]. When it is nonzero, the reason names the s of
        # the n generators that have Y support, and s <= num_y_qubits <= s*n.
        # When it is 0, the reason is a constraint conflict at a qubit (no
        # coloring) or the 2-colorable result (a coloring).
        num_y, reason = ev["num_y_qubits"], ev["reason"]
        well_formed = isinstance(reason, str) and _is_int(num_y) and _is_int(n) and 0 <= num_y <= n * n
        if well_formed and num_y > 0:
            match = re.fullmatch(r"(\d+)/(\d+) stabilizers have Y support", reason)
            s = int(match[1]) if match else -1
            well_formed = match is not None and int(match[2]) == n and 1 <= s <= n and s <= num_y <= s * n
        elif well_formed:
            conflict = re.fullmatch(r"Constraint conflict at qubit (\d+) \((?:X-X|Z-Z|X-Z cross)\)", reason)
            if conflict is not None:
                well_formed = int(conflict[1]) < n and ev["coloring"] is None
            else:
                well_formed = reason == HADAMARD_CSS_REASON and ev["coloring"] is not None
        if not well_formed:
            problems.append(f"{key} reason or num_y_qubits is malformed")
        coloring = ev["coloring"]
        if coloring is not None:
            if not isinstance(coloring, list) or len(coloring) != n or any(c not in (0, 1) or not _is_int(c) for c in coloring):
                problems.append(f"{key} coloring is not one 0/1 entry per stabilizer")
            if ev["num_y_qubits"] != 0:
                problems.append(f"{key} has a coloring although generators have Y support")
    elif key == "lc_uniform_36_css":
        if set(ev) != {"group_css_assignments", "generator_css_assignments", "mixed_macro_group_css"}:
            return [f"{key} evidence fields differ"]
        for name in sorted(ev):
            problems += _assignment_list_problems(f"{key} {name}", ev[name])
        if problems:
            return problems
        group = ev["group_css_assignments"]
        if not set(ev["generator_css_assignments"]) <= set(group):
            problems.append(f"{key} has a generator-CSS assignment that is not group-CSS")
        mixed = [a for a in group if len({_MACRO_CLASS[g] for g in a.split(",")}) > 1]
        if ev["mixed_macro_group_css"] != mixed:
            problems.append(f"{key} mixed_macro_group_css is not the mixed-macro part of group_css_assignments")
    elif key == "lc_nonuniform_is_hs_css":
        if set(ev) != {"consistent", "constraint_rank", "num_vars", "uniform_solutions"}:
            return [f"{key} evidence fields differ"]
        if not isinstance(ev["consistent"], bool):
            problems.append(f"{key} consistent is not a bool")
        if ev["num_vars"] != n or not _is_int(ev["constraint_rank"]) or not 0 <= ev["constraint_rank"] <= n:
            problems.append(f"{key} num_vars is not n or constraint_rank is out of range")
        solutions = ev["uniform_solutions"]
        pairs = [[0, 0], [0, 1], [1, 0], [1, 1]]
        if not isinstance(solutions, list) or any(s not in pairs or not all(_is_int(v) for v in s) for s in solutions) \
                or solutions != [p for p in pairs if p in solutions]:
            problems.append(f"{key} uniform_solutions is not a list of distinct (s1, s2) bit pairs")
        elif solutions and ev["consistent"] is not True:
            problems.append(f"{key} has a uniform solution but is not consistent")
    return problems


def history_problems(name: str, history) -> list[str]:
    """Every way an attempt history differs from the retry protocol: attempts
    numbered 1, 2, ...; at most RETRY_LIMIT of them; every attempt before the
    last failed; and a history that ends in a failure used every retry."""
    if not isinstance(history, list):
        return [f"{name} is not a list"]
    problems = []
    for i, a in enumerate(history):
        if not isinstance(a, dict) or set(a) != {"attempt", "outcome", "error", "wall_time_s"}:
            return [f"{name} attempt {i + 1} fields differ"]
        if a["attempt"] != i + 1 or not _is_int(a["attempt"]):
            problems.append(f"{name} attempts are not numbered 1, 2, ...")
        ok = a["outcome"] == "ok"
        if not (ok and a["error"] is None or a["outcome"] == "error" and isinstance(a["error"], str)):
            problems.append(f"{name} attempt {i + 1} outcome and error disagree")
        if (
            isinstance(a["wall_time_s"], bool)
            or not isinstance(a["wall_time_s"], (int, float))
            or not math.isfinite(a["wall_time_s"])
            or a["wall_time_s"] < 0
        ):
            problems.append(f"{name} attempt {i + 1} wall_time_s is not a non-negative number")
        if ok and i != len(history) - 1:
            problems.append(f"{name} has an attempt after a success")
    if len(history) > RETRY_LIMIT:
        problems.append(f"{name} has more than {RETRY_LIMIT} attempts")
    elif history and history[-1].get("outcome") != "ok" and len(history) != RETRY_LIMIT:
        problems.append(f"{name} ends in a failure before {RETRY_LIMIT} attempts")
    return problems


def row_problems(row: dict, protocol_hash: str) -> list[str]:
    """Every way ``row`` disagrees with its own recorded evidence.

    Checks each evidence has a shape its check can return
    (``evidence_shape_problems``), re-derives each check value from its
    evidence, then ``lc_any``,
    ``lc_conclusion`` and ``lc_state`` from the check values, and checks
    the attempt histories agree. An empty list means the row is
    well-formed; it says nothing about whether the checks were run on
    the right code.
    """
    problems = []
    if row.get("lc_protocol_hash") != protocol_hash:
        problems.append("lc_protocol_hash differs")
    if row.get("lc_coverage_caveat") != COVERAGE_CAVEAT:
        problems.append("lc_coverage_caveat differs")
    evidence = row.get("lc_evidence")
    attempts = row.get("lc_attempts")
    if not isinstance(evidence, dict) or set(evidence) != set(CHECKS):
        return problems + ["lc_evidence does not hold exactly the three checks"]
    if not isinstance(attempts, dict) or set(attempts) != set(CHECKS):
        return problems + ["lc_attempts does not hold exactly the three checks"]
    worker_attempts = row.get("lc_worker_attempts") or []
    worker_shape = history_problems("lc_worker_attempts", worker_attempts)
    if worker_shape:
        return problems + worker_shape
    worker_ok = bool(worker_attempts) and worker_attempts[-1]["outcome"] == "ok"
    if not worker_attempts:
        problems.append("lc_worker_attempts is empty")
    for key in CHECKS:
        value, ev, history = row.get(key), evidence[key], attempts[key]
        shape = history_problems(f"lc_attempts {key}", history)
        if shape:
            problems += shape
            continue
        if not worker_ok and history:
            problems.append(f"lc_attempts {key} is not empty although every worker attempt failed")
        if value not in (True, False, None):
            problems.append(f"{key} is not a bool or None")
            continue
        if value is None:
            if ev is not None:
                problems.append(f"{key} is None but has evidence")
            if any(a.get("outcome") == "ok" for a in history):
                problems.append(f"{key} is None but an attempt succeeded")
            if worker_ok and not history:
                problems.append(f"{key} is None with no attempt history")
            continue
        if not isinstance(ev, dict):
            problems.append(f"{key} has a value but no evidence")
            continue
        if not history or history[-1].get("outcome") != "ok":
            problems.append(f"{key} has a value but its last attempt did not succeed")
        shape = evidence_shape_problems(key, ev, row.get("n"))
        if shape:
            problems += shape
            continue
        if _VALUE_FROM_EVIDENCE[key](ev) is not value:
            problems.append(f"{key}={value} contradicts its evidence")
    if not worker_ok and any(row.get(key) is not None for key in CHECKS):
        problems.append("check values present although every worker attempt failed")
    derived: dict = {}
    _set_conclusion(derived, [row.get(key) for key in CHECKS])
    for field in ("lc_any", "lc_conclusion", "lc_state"):
        if row.get(field) != derived[field]:
            problems.append(f"{field}={row.get(field)!r} but the check values give {derived[field]!r}")
    return problems


def _same_identity(row: dict, record: dict) -> bool:
    """The row describes the manifest record it is keyed by."""
    return all(row.get(f) == record.get(f) for f in ("canonical_digest", "code_id", "n", "k")) and row.get(
        "family"
    ) == "pbb"


def _reusable(row: dict, protocol_hash: str, expected: set[str]) -> bool:
    return (
        row.get("lc_protocol_hash") == protocol_hash
        and row.get("lc_state") in TERMINAL_STATES
        and row.get("canonical_digest") in expected
        and not row_problems(row, protocol_hash)
    )


def run_audit(
    pbb_records: list[dict],
    output: Path,
    summary_output: Path,
    journal: Path,
    workers: int = 4,
    replace_protocol: bool = False,
    worker=lc_worker,
    executor_cls=ProcessPoolExecutor,
) -> dict:
    """Audit every record not already done under the current protocol and
    return the summary. Exits if ``output`` holds rows under another
    protocol hash and ``replace_protocol`` is False."""
    expected_digests = sorted(r["canonical_digest"] for r in pbb_records)
    expected = set(expected_digests)
    protocol_hash = _protocol_hash(expected_digests)
    print(f"LC protocol hash: {protocol_hash}")

    existing = _load_jsonl(output)
    stale = [r for r in existing if r.get("lc_protocol_hash") != protocol_hash]
    if stale and not replace_protocol:
        raise SystemExit(
            f"{output} holds {len(stale)} rows under another LC protocol hash; "
            "rerun with --replace-protocol to replace them"
        )
    by_digest = {r["canonical_digest"]: r for r in pbb_records}
    done: dict[str, dict] = {}
    n_malformed = 0
    for row in existing + _load_jsonl(journal):
        if row.get("lc_protocol_hash") != protocol_hash:
            continue
        if not _reusable(row, protocol_hash, expected) or not _same_identity(row, by_digest[row["canonical_digest"]]):
            n_malformed += 1
            continue
        done.setdefault(row["canonical_digest"], row)
    todo = [r for r in pbb_records if r["canonical_digest"] not in done]
    print(f"  {len(done)} rows reused under this protocol, {len(todo)} to audit"
          + (f" ({n_malformed} malformed or mismatched rows rejected)" if n_malformed else ""))

    t0 = time.time()
    pending = [(r, []) for r in todo]
    in_flight: dict = {}
    n_new = 0
    pool = executor_cls(max_workers=workers)
    try:
        while pending or in_flight:
            while pending and len(in_flight) < 2 * workers:
                rec, history = pending.pop(0)
                try:
                    fut = pool.submit(worker, json.dumps(rec))
                except BrokenProcessPool:
                    pool.shutdown(wait=False, cancel_futures=True)
                    pool = executor_cls(max_workers=workers)
                    fut = pool.submit(worker, json.dumps(rec))
                in_flight[fut] = (rec, history, time.time())
            finished, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in finished:
                rec, history, started = in_flight.pop(fut)
                try:
                    row = fut.result()
                except Exception as exc:  # noqa: BLE001 -- keep the audit going past one bad row
                    history.append({
                        "attempt": len(history) + 1, "outcome": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "wall_time_s": round(time.time() - started, 3),
                    })
                    if len(history) < RETRY_LIMIT:
                        pending.append((rec, history))
                        continue
                    row = _worker_error_row(rec)
                else:
                    history.append({
                        "attempt": len(history) + 1, "outcome": "ok", "error": None,
                        "wall_time_s": round(time.time() - started, 3),
                    })
                row["lc_protocol_hash"] = protocol_hash
                row["lc_worker_attempts"] = history
                _append_journal(journal, row)
                done[row["canonical_digest"]] = row
                n_new += 1
                if n_new % 50 == 0 or n_new == len(todo):
                    print(f"  ... {n_new}/{len(todo)} audited ({time.time() - t0:.0f}s)")
    finally:
        pool.shutdown(wait=True)

    results = [done[d] for d in expected_digests if d in done]
    summary = _build_summary(pbb_records, results, protocol_hash)
    _atomic_write_text(output, "".join(json.dumps(row, allow_nan=False) + "\n" for row in results))
    _atomic_write_text(summary_output, json.dumps(summary, indent=2, allow_nan=False) + "\n")
    journal.unlink(missing_ok=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(MANIFEST_PATH))
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    parser.add_argument("--summary-output", default=str(SUMMARY_OUTPUT_PATH))
    parser.add_argument("--journal", default=str(JOURNAL_PATH))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--replace-protocol", action="store_true",
        help="replace output rows that ran under another LC protocol hash",
    )
    args = parser.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    pbb_records = [r for r in manifest["records"] if r["family"] == "pbb"]
    print(f"running LC audit v2 on {len(pbb_records)} PBB classes (core + extension) from {args.manifest}")

    t0 = time.time()
    summary = run_audit(
        pbb_records, Path(args.output), Path(args.summary_output), Path(args.journal),
        workers=args.workers, replace_protocol=args.replace_protocol,
    )
    results = _load_jsonl(Path(args.output))

    print(f"\nLC audit v2 on {len(results)} PBB classes ({time.time() - t0:.0f}s):")
    for key in (*CHECKS, "lc_any"):
        print(f"  {key}: {sum(1 for r in results if r.get(key))}")
    print(f"  lc_state counts: {summary['lc_state_counts']}")
    print(f"  lc_conclusion counts: {summary['lc_conclusion_counts']}")
    print(f"\nWrote {args.output}")
    print(f"Wrote {args.summary_output}")

    if not summary["digest_sets_match"]:
        print("\nFAIL: expected and actual PBB digest sets do not match")
        sys.exit(1)


if __name__ == "__main__":
    main()

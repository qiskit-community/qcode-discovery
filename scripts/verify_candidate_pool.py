"""WS0: resumable post-hoc distance verification over the 684-candidate pool.

Implements workstream 0 (WS0). Consumes
``results/candidate_pool.jsonl`` (684 rows: 681 PBB + 3 CSS) and, for each
candidate, runs the primary MILP evidence function
(``compute_distance_milp_symplectic_evidence`` for PBB,
``compute_distance_milp_evidence`` for CSS) followed -- only when the primary
result is not already ``exact`` -- by the matching BP-OSD fallback
(``estimate_distance_noncss_evidence`` / ``run_css_bposd_150k_evidence``),
both from ``evaluation/distance_evidence.py``. Every attempt is an immutable,
independently witness-validated shard under
``results/verification_attempts/<digest>/<protocol_hash>/attempt_NNN.json``,
written atomically (temp file + ``os.replace``) so a killed/crashed run never
corrupts state and any command below can always be safely re-run to resume.

Modes (mutually exclusive):
  --pilot   Run the fixed, deterministic 12-code stratified sample
            sequentially (concurrency=1 regardless of --workers) and freeze
            results/verification_resource_plan.json from the measured wall
            time / peak RSS. Required before --full.
  --full    Dispatch attempts for the entire pool. Refuses to run unless
            results/verification_resource_plan.json already exists under the
            current protocol_hash: no full launch occurs without this
            resource plan, enforced here, not just documented.
  --compact Rebuild verification_ledger.jsonl / verified_extension.jsonl /
            verification_summary.json from whatever attempt shards already
            exist, dispatching nothing. Also run automatically at the end of
            --pilot and --full.

Distance state machine (``verification_state``, separate from distance
``certainty``): pending / retryable_error are non-terminal; complete
(certainty exact|upper_bound), unresolved, and permanent_error are terminal.
Default retry limit is 3, applied only to ``retryable_error`` (crash/
infrastructure) attempts -- exhausting the limit converts to
``permanent_error``. "unresolved" (both solvers ran to completion and
returned certainty="none", no exception) is terminal on the *first* attempt,
never retried: the protocol (including every seed) is fixed, so a retry
would be deterministic and could not change the outcome. This is also the
only reading consistent with the stated worst-case trial budget --
681 PBB x 25,000 fallback trials = 17,025,000 and 3 CSS x 150,000 = 450,000,
both stated as *the* worst case, not 3x that -- so each candidate's fallback
runs at most once per protocol, not once per retry attempt.

Promotion (into ``verified_extension.jsonl``, done in ``--compact``): a
candidate's selected ledger row must be ``verification_state=="complete"``
with a non-null witnessed weight, ``k>0``, full-RREF connectedness via
``evaluation.connectivity.decompose(code).is_connected`` (NOT the fast
``bicycle_translation_is_connected`` heuristic -- see the "full-RREF" note in
``scripts/build_candidate_list.py``, which documents that heuristic as known
to miss disconnected codes), and ``extension_novelty_audit.jsonl`` recording
``outcome=="new_to_v1_core"`` for its digest.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing
import os

# Must be set before numpy/scipy are imported anywhere in this process (the
# spawn context re-execs this module fresh in every worker), so that HiGHS/
# BLAS never contend for cores across concurrent workers -- one solver
# thread per worker is a requirement, not just a performance tweak.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from evaluation.bb_code import build_bb_code, get_code_params_fast
from evaluation.connectivity import decompose
from evaluation.distance_evidence import (
    CSS_FALLBACK_SEEDS,
    DECODER_CONFIGS,
    PBB_FALLBACK_SEEDS,
    WITNESS_VALIDATOR_VERSION,
    compute_distance_milp_evidence,
    compute_distance_milp_symplectic_evidence,
    estimate_distance_noncss_evidence,
    run_css_bposd_150k_evidence,
)
from evaluation.pbb_code import build_pbb_code, get_pbb_params_fast

SCHEMA_VERSION = "verification-pool-v1"

CANDIDATE_POOL_PATH = REPO_ROOT / "results/candidate_pool.jsonl"
NOVELTY_AUDIT_PATH = REPO_ROOT / "results/extension_novelty_audit.jsonl"
ATTEMPTS_DIR = REPO_ROOT / "results/verification_attempts"
OUT_LEDGER = REPO_ROOT / "results/verification_ledger.jsonl"
OUT_EXTENSION = REPO_ROOT / "results/verified_extension.jsonl"
OUT_SUMMARY = REPO_ROOT / "results/verification_summary.json"
OUT_RESOURCE_PLAN = REPO_ROOT / "results/verification_resource_plan.json"

EXPECTED_POOL_SIZE = 684

DEFAULT_TIMEOUT_PER_LOGICAL = 300
DEFAULT_TOTAL_TIMEOUT = 3600
DEFAULT_RETRY_LIMIT = 3
SOLVER_THREADS_PER_WORKER = 1
# Absolute safety net during --pilot only (before a measured watchdog exists)
# so a single runaway candidate cannot hang an unattended pilot forever.
PILOT_SAFETY_WATCHDOG_S = 6 * 3600

# protocol_hash inputs: every source file whose behavior change should
# invalidate previously-recorded attempts under the old hash.
PROTOCOL_SOURCE_FILES = [
    "evaluation/distance_evidence.py",
    "evaluation/distance_milp.py",
    "evaluation/distance_bposd_noncss.py",
    "evaluation/pbb_code.py",
    "evaluation/bb_code.py",
    "evaluation/connectivity.py",
    "scripts/verify_candidate_pool.py",
]


# ---------------------------------------------------------------------------
# Small IO helpers (house style: see scripts/build_candidate_list.py)
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    blob = json.dumps(obj, indent=2, sort_keys=True, default=_json_default) + "\n"
    _atomic_write_bytes(path, blob.encode())


def _atomic_write_jsonl(path: Path, rows: list[dict]) -> None:
    lines = [json.dumps(r, sort_keys=True, default=_json_default) for r in rows]
    blob = "\n".join(lines) + ("\n" if lines else "")
    _atomic_write_bytes(path, blob.encode())


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def _git_info() -> dict[str, Any]:
    dirty = _git("status", "--porcelain")
    return {"commit": _git("rev-parse", "HEAD"), "dirty": bool(dirty) if dirty is not None else None}


def _peak_rss_bytes() -> int:
    """Peak RSS of the calling process so far, in bytes.

    ``ru_maxrss`` is already bytes on Darwin/BSD but kilobytes on Linux.
    """
    maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maxrss * 1024 if platform.system() == "Linux" else maxrss


def _total_system_ram_bytes() -> int | None:
    try:
        if platform.system() == "Darwin":
            out = subprocess.run(
                ["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True,
            )
            return int(out.stdout.strip())
        if platform.system() == "Linux":
            return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Candidate pool + code construction
# ---------------------------------------------------------------------------


def load_candidate_pool(path: Path = CANDIDATE_POOL_PATH) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rows.sort(key=lambda r: r["digest"])
    return rows


def load_novelty_outcomes(path: Path = NOVELTY_AUDIT_PATH) -> dict[str, str]:
    outcomes: dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            outcomes[row["digest"]] = row["outcome"]
    return outcomes


def build_candidate_code(row: dict):
    """Build the (n, k)-checked code object for one candidate_pool.jsonl row."""
    ell, m, A, B = row["ell"], row["m"], row["A_terms"], row["B_terms"]
    if row["code_kind"] == "pbb":
        C, D = (row.get("C_terms") or None), (row.get("D_terms") or None)
        code = build_pbb_code(ell, m, A, B, C, D)
        n, k = get_pbb_params_fast(code)
    else:
        code = build_bb_code(ell, m, A, B)
        n, k = get_code_params_fast(code)
    return code, n, k


# ---------------------------------------------------------------------------
# Protocol identity
# ---------------------------------------------------------------------------


def solver_protocol_config(
    *, timeout_per_logical: int = DEFAULT_TIMEOUT_PER_LOGICAL,
    total_timeout: int = DEFAULT_TOTAL_TIMEOUT,
) -> dict[str, Any]:
    return {
        "milp": {
            "timeout_per_logical": timeout_per_logical,
            "total_timeout": total_timeout,
            "early_stop": None,
        },
        "pbb_fallback": {"seeds": list(PBB_FALLBACK_SEEDS), "num_trials": 5000},
        "css_fallback": {
            "decoder_configs": [c["name"] for c in DECODER_CONFIGS],
            "seeds": list(CSS_FALLBACK_SEEDS),
            "trials_per_batch": 5000,
        },
        "solver_threads_per_worker": SOLVER_THREADS_PER_WORKER,
        "witness_validator_version": WITNESS_VALIDATOR_VERSION,
    }


def compute_protocol_hash(config: dict[str, Any]) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "candidate_pool_sha256": _sha256_file(CANDIDATE_POOL_PATH),
        "solver_config": config,
        "source_file_sha256": {p: _sha256_file(REPO_ROOT / p) for p in PROTOCOL_SOURCE_FILES},
        "uv_lock_sha256": _sha256_file(REPO_ROOT / "uv.lock"),
        "python_version": platform.python_version(),
    }
    blob = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------------------
# Per-candidate verification (runs inside a worker process)
# ---------------------------------------------------------------------------

_CERTAINTY_RANK = {"exact": 2, "upper_bound": 1, "none": 0}


def _tighter_evidence(a: dict | None, b: dict | None) -> dict | None:
    """Prefer higher certainty; among equal non-``none`` certainty, prefer lower weight."""
    if a is None:
        return b
    if b is None:
        return a
    ra, rb = _CERTAINTY_RANK[a["certainty"]], _CERTAINTY_RANK[b["certainty"]]
    if ra != rb:
        return a if ra > rb else b
    if a["certainty"] == "none":
        return a
    return a if a["weight"] <= b["weight"] else b


def verify_one_candidate(row: dict, config: dict[str, Any]) -> dict[str, Any]:
    """Run MILP then (conditionally) the matching BP-OSD fallback.

    Returns a dict with ``verification_state`` in {"complete", "unresolved"}.
    Raises on any exception -- the caller classifies and records that.
    """
    code, n, k = build_candidate_code(row)
    is_pbb = row["code_kind"] == "pbb"
    milp_cfg = config["milp"]

    if is_pbb:
        milp_evidence = compute_distance_milp_symplectic_evidence(
            code,
            timeout_per_logical=milp_cfg["timeout_per_logical"],
            total_timeout=milp_cfg["total_timeout"],
        )
    else:
        milp_evidence = compute_distance_milp_evidence(
            code,
            timeout_per_logical=milp_cfg["timeout_per_logical"],
            total_timeout=milp_cfg["total_timeout"],
        )
    milp_dict = milp_evidence.to_dict()

    fallback_dict = None
    if milp_evidence.certainty != "exact":
        if is_pbb:
            fb_cfg = config["pbb_fallback"]
            fallback_evidence = estimate_distance_noncss_evidence(
                code, seeds=tuple(fb_cfg["seeds"]), num_trials=fb_cfg["num_trials"],
            )
        else:
            fb_cfg = config["css_fallback"]
            fallback_evidence = run_css_bposd_150k_evidence(
                code, seeds=tuple(fb_cfg["seeds"]), trials_per_batch=fb_cfg["trials_per_batch"],
            )
        fallback_dict = fallback_evidence.to_dict()

    selected = _tighter_evidence(milp_dict, fallback_dict)
    state = "unresolved" if selected is None or selected["certainty"] == "none" else "complete"

    return {
        "verification_state": state,
        "n": n, "k": k,
        "milp_evidence": milp_dict,
        "fallback_evidence": fallback_dict,
        "selected_evidence": selected,
    }


# ---------------------------------------------------------------------------
# Attempt shard storage
# ---------------------------------------------------------------------------


def _attempt_dir(digest: str, protocol_hash: str) -> Path:
    return ATTEMPTS_DIR / digest / protocol_hash


def _attempt_path(digest: str, protocol_hash: str, attempt_number: int) -> Path:
    return _attempt_dir(digest, protocol_hash) / f"attempt_{attempt_number:03d}.json"


def list_attempts(digest: str, protocol_hash: str) -> list[dict]:
    d = _attempt_dir(digest, protocol_hash)
    if not d.exists():
        return []
    attempts = []
    for p in sorted(d.glob("attempt_*.json")):
        with open(p) as f:
            attempts.append(json.load(f))
    return attempts


def write_attempt_shard(digest: str, protocol_hash: str, attempt_number: int, shard: dict) -> None:
    _atomic_write_json(_attempt_path(digest, protocol_hash, attempt_number), shard)


_TERMINAL_STATES = ("complete", "unresolved", "permanent_error")


def find_terminal_attempt(attempts: list[dict]) -> dict | None:
    for a in attempts:
        if a["verification_state"] in _TERMINAL_STATES:
            return a
    return None


# ---------------------------------------------------------------------------
# Worker process entry point
# ---------------------------------------------------------------------------


def _worker_entry(row: dict, config: dict, digest: str, protocol_hash: str, attempt_number: int) -> None:
    """``multiprocessing.Process`` target. Writes its own terminal/error shard.

    Only a hard kill (watchdog, SIGKILL, segfault, OOM-kill) can leave this
    function without a shard written -- the parent covers that case.
    """
    t_start = time.monotonic()
    base = {
        "digest": digest, "protocol_hash": protocol_hash, "attempt_number": attempt_number,
        "code_kind": row["code_kind"], "n_pool": row["n"], "k_pool": row["k"], "u_pool": row["u"],
        "started_at": datetime.now(timezone.utc).isoformat(),
        "git": _git_info(),
        "platform": platform.platform(),
    }
    try:
        result = verify_one_candidate(row, config)
    except ValueError as e:
        shard = {
            **base, "verification_state": "permanent_error",
            "error": {"type": "ValueError", "message": str(e), "retryable": False},
            "wall_time_s": time.monotonic() - t_start,
            "peak_rss_bytes": _peak_rss_bytes(),
        }
        write_attempt_shard(digest, protocol_hash, attempt_number, shard)
        return
    except Exception as e:
        shard = {
            **base, "verification_state": "retryable_error",
            "error": {"type": type(e).__name__, "message": str(e), "retryable": True},
            "wall_time_s": time.monotonic() - t_start,
            "peak_rss_bytes": _peak_rss_bytes(),
        }
        write_attempt_shard(digest, protocol_hash, attempt_number, shard)
        return

    shard = {
        **base, **result,
        "wall_time_s": time.monotonic() - t_start,
        "peak_rss_bytes": _peak_rss_bytes(),
    }
    write_attempt_shard(digest, protocol_hash, attempt_number, shard)


def _write_shard_if_missing(digest: str, protocol_hash: str, attempt_number: int, error_type: str, message: str) -> None:
    """Cover crashes/kills the child could not record itself."""
    if _attempt_path(digest, protocol_hash, attempt_number).exists():
        return
    shard = {
        "digest": digest, "protocol_hash": protocol_hash, "attempt_number": attempt_number,
        "verification_state": "retryable_error",
        "error": {"type": error_type, "message": message, "retryable": True},
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    write_attempt_shard(digest, protocol_hash, attempt_number, shard)


# ---------------------------------------------------------------------------
# Dispatch / retry bookkeeping
# ---------------------------------------------------------------------------


def needs_dispatch(digest: str, protocol_hash: str, retry_limit: int) -> tuple[bool, int | None]:
    """Whether ``digest`` needs a new attempt, and if so, its attempt number.

    A digest with a retry-exhausted run of ``retryable_error`` attempts is
    converted to a synthetic ``permanent_error`` shard right here (no process
    needed) so every later scan sees a single, uniform terminal record.
    """
    attempts = list_attempts(digest, protocol_hash)
    if find_terminal_attempt(attempts) is not None:
        return False, None
    retryable_count = sum(1 for a in attempts if a["verification_state"] == "retryable_error")
    if retryable_count >= retry_limit:
        attempt_number = len(attempts) + 1
        shard = {
            "digest": digest, "protocol_hash": protocol_hash, "attempt_number": attempt_number,
            "verification_state": "permanent_error",
            "error": {
                "type": "RetryLimitExceeded",
                "message": f"{retryable_count} retryable_error attempts >= retry_limit {retry_limit}",
                "retryable": False,
            },
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        write_attempt_shard(digest, protocol_hash, attempt_number, shard)
        return False, None
    return True, len(attempts) + 1


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_pool(
    rows: list[dict], config: dict[str, Any], protocol_hash: str, *,
    workers: int, retry_limit: int, watchdog_timeout_s: float,
) -> None:
    ctx = multiprocessing.get_context("spawn")
    active: dict[str, tuple[Any, float, int]] = {}
    pending = list(rows)
    done = 0
    total = len(rows)

    def dispatch_next() -> None:
        while pending and len(active) < workers:
            row = pending[0]
            digest = row["digest"]
            ok, attempt_number = needs_dispatch(digest, protocol_hash, retry_limit)
            pending.pop(0)
            if not ok:
                nonlocal done
                done += 1
                continue
            p = ctx.Process(target=_worker_entry, args=(row, config, digest, protocol_hash, attempt_number))
            p.start()
            active[digest] = (p, time.monotonic(), attempt_number)

    dispatch_next()
    while active:
        time.sleep(1.0)
        for digest, (p, start_t, attempt_number) in list(active.items()):
            if p.is_alive():
                if time.monotonic() - start_t > watchdog_timeout_s:
                    p.terminate()
                    p.join(timeout=30)
                    if p.is_alive():
                        p.kill()
                        p.join()
                    _write_shard_if_missing(
                        digest, protocol_hash, attempt_number, "WatchdogTimeout",
                        f"killed after {watchdog_timeout_s}s",
                    )
                    del active[digest]
                    done += 1
                    print(f"  [{done}/{total}] {digest[:16]}... WATCHDOG KILL")
                    dispatch_next()
                continue
            p.join()
            exitcode = p.exitcode
            del active[digest]
            done += 1
            if exitcode != 0:
                _write_shard_if_missing(
                    digest, protocol_hash, attempt_number, "WorkerCrash", f"exitcode={exitcode}",
                )
            print(f"  [{done}/{total}] {digest[:16]}... exitcode={exitcode}")
            dispatch_next()


# ---------------------------------------------------------------------------
# Pilot selection (deterministic, no randomness -- reproducible protocol_hash)
# ---------------------------------------------------------------------------


def select_pilot_candidates(rows: list[dict], target_total: int = 12) -> list[dict]:
    """All CSS rows, one median PBB row per lattice, then PBB k/u extremes.

    Fully deterministic: every sort includes ``digest`` as a tiebreak. Ground
    truth (verified against the current candidate_pool.jsonl, not assumed):
    exactly 3 CSS rows and 3 distinct PBB lattices ((6,3), (3,6), (6,6)) --
    (3,6) and (6,3) both give n=36, (6,6) gives n=72.
    """
    css_rows = [r for r in rows if r["code_kind"] == "css"]
    pbb_rows = [r for r in rows if r["code_kind"] == "pbb"]

    selected: dict[str, dict] = {r["digest"]: r for r in css_rows}

    lattices = sorted({(r["ell"], r["m"]) for r in pbb_rows})
    for lattice in lattices:
        cell = sorted(
            (r for r in pbb_rows if (r["ell"], r["m"]) == lattice),
            key=lambda r: (r["k"], r["u"], r["digest"]),
        )
        median = cell[len(cell) // 2]
        selected.setdefault(median["digest"], median)

    extreme_orders = [
        lambda r: (r["k"], r["digest"]),
        lambda r: (-r["k"], r["digest"]),
        lambda r: (r["u"], r["digest"]),
        lambda r: (-r["u"], r["digest"]),
    ]
    sorted_by_order = [sorted(pbb_rows, key=key) for key in extreme_orders]
    idx = [0, 0, 0, 0]
    order_i = 0
    stalled_rounds = 0
    while len(selected) < target_total and stalled_rounds < len(extreme_orders):
        ordered = sorted_by_order[order_i]
        while idx[order_i] < len(ordered) and ordered[idx[order_i]]["digest"] in selected:
            idx[order_i] += 1
        if idx[order_i] < len(ordered):
            r = ordered[idx[order_i]]
            selected[r["digest"]] = r
            idx[order_i] += 1
            stalled_rounds = 0
        else:
            stalled_rounds += 1
        order_i = (order_i + 1) % len(extreme_orders)

    return sorted(selected.values(), key=lambda r: r["digest"])


# ---------------------------------------------------------------------------
# Resource plan
# ---------------------------------------------------------------------------


def freeze_resource_plan(
    pilot_rows: list[dict], protocol_hash: str, full_pool: list[dict],
    solver_config: dict[str, Any] | None = None,
) -> dict:
    observations = []
    for row in pilot_rows:
        attempts = list_attempts(row["digest"], protocol_hash)
        terminal = find_terminal_attempt(attempts)
        if terminal is None:
            raise RuntimeError(f"pilot candidate {row['digest']} did not reach a terminal state")
        observations.append({
            "digest": row["digest"], "code_kind": row["code_kind"],
            "n": row["n"], "k": row["k"], "u": row["u"],
            "verification_state": terminal["verification_state"],
            "wall_time_s": sum(a.get("wall_time_s") or 0.0 for a in attempts),
            "peak_rss_bytes": max((a.get("peak_rss_bytes") or 0) for a in attempts),
        })

    wall_times = [o["wall_time_s"] for o in observations]
    peak_rsses = [o["peak_rss_bytes"] for o in observations if o["peak_rss_bytes"]]
    max_wall_time = max(wall_times)
    max_rss = max(peak_rsses) if peak_rsses else None

    pbb_pool_size = sum(1 for r in full_pool if r["code_kind"] == "pbb")
    pbb_pilot_digests = {o["digest"] for o in observations if o["code_kind"] == "pbb"}
    pbb_remaining = pbb_pool_size - len(pbb_pilot_digests)
    pbb_wall_times = [o["wall_time_s"] for o in observations if o["code_kind"] == "pbb"]
    avg_pbb_wall_time = sum(pbb_wall_times) / len(pbb_wall_times) if pbb_wall_times else 0.0

    total_system_ram = _total_system_ram_bytes()
    ram_cap_per_worker = int(max_rss * 1.5) if max_rss else None
    if total_system_ram and ram_cap_per_worker:
        ram_bound_workers = max(1, int((total_system_ram * 0.7) // ram_cap_per_worker))
    else:
        ram_bound_workers = 1
    cpu_bound_workers = os.cpu_count() or 1
    worker_count = max(1, min(ram_bound_workers, cpu_bound_workers))

    watchdog_timeout_s = int(max_wall_time * 3 + 600)
    projected_full_run_wall_time_s = (pbb_remaining * avg_pbb_wall_time) / worker_count

    plan = {
        "schema_version": SCHEMA_VERSION,
        "protocol_hash": protocol_hash,
        # Persisted so verify_ws0_gates.py can recompute protocol_hash from the
        # current protocol-file bytes instead of trusting the declared value.
        "solver_config": solver_config,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pilot_size": len(observations),
        "observations": observations,
        "observed": {
            "max_wall_time_s": max_wall_time,
            "max_peak_rss_bytes": max_rss,
            "avg_pbb_wall_time_s": avg_pbb_wall_time,
        },
        "total_system_ram_bytes": total_system_ram,
        "frozen_plan": {
            "worker_count": worker_count,
            "solver_threads_per_worker": SOLVER_THREADS_PER_WORKER,
            "ram_cap_bytes_per_worker": ram_cap_per_worker,
            "watchdog_timeout_s": watchdog_timeout_s,
            "projected_full_run_wall_time_s": projected_full_run_wall_time_s,
            "pbb_remaining_after_pilot": pbb_remaining,
        },
    }
    _atomic_write_json(OUT_RESOURCE_PLAN, plan)
    return plan


# ---------------------------------------------------------------------------
# Compaction: ledger / verified extension / summary
# ---------------------------------------------------------------------------


def compact(
    rows: list[dict], protocol_hash: str, novelty_outcomes: dict[str, str],
    solver_config: dict[str, Any] | None = None,
) -> dict:
    ledger_rows: list[dict] = []
    extension_rows: list[dict] = []
    state_counts: collections.Counter = collections.Counter()
    certainty_counts: collections.Counter = collections.Counter()
    total_wall_time_s = 0.0
    attempt_start_times: list[str] = []
    m_promoted_css = 0
    n_promoted_pbb = 0

    for row in rows:
        digest = row["digest"]
        attempts = list_attempts(digest, protocol_hash)
        total_wall_time_s += sum(a.get("wall_time_s") or 0.0 for a in attempts)
        attempt_start_times.extend(a["started_at"] for a in attempts if a.get("started_at"))
        terminal = find_terminal_attempt(attempts)

        if terminal is None:
            state = "retryable_error" if attempts else "pending"
            state_counts[state] += 1
            ledger_rows.append({
                "digest": digest, "code_kind": row["code_kind"],
                "verification_state": state, "num_attempts": len(attempts),
                "selected_evidence": None,
            })
            continue

        state = terminal["verification_state"]
        state_counts[state] += 1
        evidence = terminal.get("selected_evidence")
        if evidence is not None:
            certainty_counts[evidence["certainty"]] += 1

        ledger_row = {
            "digest": digest, "code_kind": row["code_kind"],
            "ell": row["ell"], "m": row["m"],
            "A_terms": row["A_terms"], "B_terms": row["B_terms"],
            "C_terms": row["C_terms"], "D_terms": row["D_terms"],
            "n": terminal.get("n", row["n"]), "k": terminal.get("k", row["k"]),
            "verification_state": state,
            "num_attempts": len(attempts),
            "selected_evidence": evidence,
            "protocol_hash": protocol_hash,
            "attempt_number": terminal["attempt_number"],
        }
        ledger_rows.append(ledger_row)

        if state != "complete" or evidence is None or evidence.get("weight") is None:
            continue
        if ledger_row["k"] <= 0:
            continue
        if novelty_outcomes.get(digest) != "new_to_v1_core":
            continue
        code, _n, _k = build_candidate_code(row)
        if not decompose(code).is_connected:
            continue

        extension_rows.append({**ledger_row, "promoted": True})
        if row["code_kind"] == "css":
            m_promoted_css += 1
        else:
            n_promoted_pbb += 1

    ledger_rows.sort(key=lambda r: r["digest"])
    extension_rows.sort(key=lambda r: r["digest"])

    summary = {
        "schema_version": SCHEMA_VERSION,
        "protocol_hash": protocol_hash,
        "solver_config": solver_config,
        # Taken from the attempt shards, not the wall clock, so recompacting
        # the same shards writes byte-identical outputs.
        "last_attempt_started_at": max(attempt_start_times, default=None),
        "total_candidates": len(rows),
        "state_counts": dict(state_counts),
        "certainty_counts": dict(certainty_counts),
        "total_solver_wall_time_s": total_wall_time_s,
        "M_promoted_css": m_promoted_css,
        "N_promoted_pbb": n_promoted_pbb,
    }

    _atomic_write_jsonl(OUT_LEDGER, ledger_rows)
    _atomic_write_jsonl(OUT_EXTENSION, extension_rows)
    _atomic_write_json(OUT_SUMMARY, summary)
    return summary


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def run_pilot(config: dict[str, Any], protocol_hash: str, retry_limit: int, full_pool: list[dict]) -> dict:
    pilot_rows = select_pilot_candidates(full_pool)
    print(f"Pilot: {len(pilot_rows)} candidates, sequential (workers=1)")
    for r in pilot_rows:
        print(f"  {r['digest'][:16]}...  {r['code_kind']}  n={r['n']} k={r['k']} u={r['u']}")
    run_pool(
        pilot_rows, config, protocol_hash,
        workers=1, retry_limit=retry_limit, watchdog_timeout_s=PILOT_SAFETY_WATCHDOG_S,
    )
    return freeze_resource_plan(pilot_rows, protocol_hash, full_pool, solver_config=config)


def run_full(
    config: dict[str, Any], protocol_hash: str, retry_limit: int,
    workers_override: int | None, full_pool: list[dict],
    watchdog_override_s: int | None = None,
) -> None:
    if not OUT_RESOURCE_PLAN.exists():
        raise SystemExit(
            "results/verification_resource_plan.json does not exist -- run --pilot first. "
            "No full launch occurs without a frozen resource plan."
        )
    with open(OUT_RESOURCE_PLAN) as f:
        plan = json.load(f)
    if plan.get("protocol_hash") != protocol_hash:
        raise SystemExit(
            f"verification_resource_plan.json was frozen under protocol_hash "
            f"{plan.get('protocol_hash')} but the current protocol_hash is {protocol_hash} -- "
            f"re-run --pilot under the current protocol before launching --full."
        )
    frozen = plan["frozen_plan"]
    workers = workers_override or frozen["worker_count"]
    watchdog_timeout_s = frozen["watchdog_timeout_s"]
    if watchdog_override_s is not None:
        print(
            f"Watchdog override: frozen plan says {watchdog_timeout_s}s "
            f"(derived from the pilot sample only) -- using {watchdog_override_s}s instead. "
            f"results/verification_resource_plan.json is left unmodified."
        )
        watchdog_timeout_s = watchdog_override_s
    print(f"Full launch: {len(full_pool)} candidates, workers={workers}, watchdog={watchdog_timeout_s}s")
    run_pool(
        full_pool, config, protocol_hash,
        workers=workers, retry_limit=retry_limit, watchdog_timeout_s=watchdog_timeout_s,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="WS0: resumable post-hoc distance verification over the candidate pool",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true", help="Run the 12-code pilot and freeze the resource plan")
    mode.add_argument("--full", action="store_true", help="Dispatch attempts for the entire pool")
    mode.add_argument("--compact", action="store_true", help="Rebuild ledger/extension/summary only, dispatch nothing")
    parser.add_argument("--workers", type=int, default=None, help="Override the frozen worker count (--full only)")
    parser.add_argument(
        "--watchdog-override-s", type=int, default=None,
        help=(
            "Override the frozen watchdog timeout (--full only). The pilot-derived value in "
            "verification_resource_plan.json reflects only the pilot sample's observed wall "
            "times, which can sit below the solver's own configured ceilings (MILP "
            "total_timeout=3600s; the BP-OSD fallback has no timeout at all) if no pilot "
            "candidate happened to exercise those slow paths. Passing this makes the override "
            "explicit and auditable instead of hand-editing the frozen pilot record."
        ),
    )
    parser.add_argument("--retry-limit", type=int, default=DEFAULT_RETRY_LIMIT)
    parser.add_argument("--timeout-per-logical", type=int, default=DEFAULT_TIMEOUT_PER_LOGICAL)
    parser.add_argument("--total-timeout", type=int, default=DEFAULT_TOTAL_TIMEOUT)
    args = parser.parse_args()

    pool = load_candidate_pool()
    if len(pool) != EXPECTED_POOL_SIZE:
        raise ValueError(f"candidate pool size {len(pool)} != expected {EXPECTED_POOL_SIZE}")

    config = solver_protocol_config(
        timeout_per_logical=args.timeout_per_logical, total_timeout=args.total_timeout,
    )
    protocol_hash = compute_protocol_hash(config)
    print(f"protocol_hash: {protocol_hash}")

    if args.pilot:
        plan = run_pilot(config, protocol_hash, args.retry_limit, pool)
        print(json.dumps(plan["frozen_plan"], indent=2, default=_json_default))
    elif args.full:
        run_full(
            config, protocol_hash, args.retry_limit, args.workers, pool,
            watchdog_override_s=args.watchdog_override_s,
        )

    novelty_outcomes = load_novelty_outcomes()
    summary = compact(pool, protocol_hash, novelty_outcomes, solver_config=config)
    print(json.dumps(summary, indent=2, default=_json_default))


if __name__ == "__main__":
    main()

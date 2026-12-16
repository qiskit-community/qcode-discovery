"""Common production boundary for distance evidence.

Normalizes MILP and BP-OSD distance results (CSS and non-CSS) into a single
``DistanceEvidence`` schema whose ``weight`` field is populated only after an
independent witness validator accepts the returned operator. This closes two
gaps left in the lower-level solver/decoder modules:

1. A MILP timeout with no incumbent must never leak a fictitious lower bound
   into ``weight`` -- ``compute_distance_milp``/``compute_distance_milp_symplectic``
   already report ``bound_kind="none"`` in that case (never ``early_stop + 1``),
   and this module maps that straight to ``certainty="none"``.
2. Every accepted weight must be traceable to an explicit ``(x, z)`` witness
   operator that is independently confirmed to have the claimed weight,
   commute with every stabilizer, and act nontrivially on some logical (i.e.
   lie outside the stabilizer row space).

The four named production functions below are the only sanctioned way to
turn a raw solver/decoder call into a `DistanceEvidence` record for the
connectivity-audit-v2 candidate pool. The underlying weight-only functions
(``compute_distance_milp``, ``estimate_distance_noncss``, etc.) remain
unchanged compatibility wrappers -- unrelated callers are unaffected.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from qldpc.codes import QuditCode

from evaluation.distance_bposd_noncss import _decode_channel, estimate_distance_noncss
from evaluation.distance_milp import (
    compute_distance_milp,
    compute_distance_milp_symplectic,
)
from evaluation.pbb_code import get_symplectic_logicals

# Bumped whenever the acceptance logic in ``validate_witness`` changes in a
# way that could flip accept/reject on a previously-seen witness. Part of
# the WS0 ``protocol_hash`` inputs.
WITNESS_VALIDATOR_VERSION = 1

Certainty = Literal["exact", "upper_bound", "none"]

# Canonical CSS BP-OSD decoder configurations (moved here from
# ``tests/soak_test.py``: this module is the production
# source, soak_test.py imports it for legacy CLI/regression use).
DECODER_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "OSD_0/product_sum",
        "kwargs": {"bp_method": "product_sum"},
    },
    {
        "name": "OSD_CS10/product_sum",
        "kwargs": {
            "bp_method": "product_sum",
            "osd_method": "osd_cs",
            "osd_order": 10,
        },
    },
    {
        "name": "OSD_CS10/minimum_sum",
        "kwargs": {
            "bp_method": "minimum_sum",
            "osd_method": "osd_cs",
            "osd_order": 10,
        },
    },
]

# Canonical seed lists for the WS0 solvers and witnesses.
PBB_FALLBACK_SEEDS: tuple[int, ...] = (42, 137, 2024, 7777, 31415)
CSS_FALLBACK_SEEDS: tuple[int, ...] = (
    42, 137, 2024, 7777, 31415, 99991, 54321, 11111, 77777, 33333,
)


@dataclass
class DistanceEvidence:
    """Normalized distance-evidence record.

    Invariant: ``weight is not None`` iff a witness is present and passed
    ``validate_witness``; ``certainty == "exact"`` additionally requires an
    accepted optimality/exhaustive certificate from the underlying solver.
    """

    weight: int | None
    certainty: Certainty
    method: str
    solver_status: str
    witness: dict[str, list[int]] | None
    protocol: dict[str, Any] = field(default_factory=dict)
    timing: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_witness(
    code: QuditCode,
    witness_x: np.ndarray,
    witness_z: np.ndarray,
    claimed_weight: int,
) -> tuple[bool, str]:
    """Independently validate a witness operator against ``code``.

    Three checks (WS-A specification): the recomputed symplectic weight
    matches ``claimed_weight``, the operator commutes with every stabilizer
    (zero symplectic inner product with each stabilizer row), and it acts
    nontrivially on at least one logical (nonzero symplectic inner product
    with some logical row). The last two together are necessary and
    sufficient for "outside the stabilizer row space" -- no separate GF(2)
    rank computation is needed.

    Returns:
        (accepted, reason) -- reason is "ok" on acceptance, else a short
        machine-readable failure tag.
    """
    n = code.num_qudits
    wx = np.asarray(witness_x, dtype=int).reshape(-1) % 2
    wz = np.asarray(witness_z, dtype=int).reshape(-1) % 2
    if wx.shape != (n,) or wz.shape != (n,):
        return False, "shape_mismatch"

    actual_weight = int(np.count_nonzero(wx | wz))
    if actual_weight != claimed_weight:
        return False, f"weight_mismatch:{actual_weight}!={claimed_weight}"

    stab = np.array(code.matrix, dtype=int) % 2
    S_x, S_z = stab[:, :n], stab[:, n:]
    if np.any((S_x @ wz + S_z @ wx) % 2):
        return False, "anticommutes_with_stabilizer"

    logicals = get_symplectic_logicals(code)
    if logicals.shape[0] == 0:
        return False, "no_logicals"
    L_x, L_z = logicals[:, :n], logicals[:, n:]
    if not np.any((L_x @ wz + L_z @ wx) % 2):
        return False, "trivial_logical_action"

    return True, "ok"


def symplectic_weight_witness_pbb(
    code: QuditCode,
) -> tuple[int, np.ndarray | None, np.ndarray | None]:
    """Witness-returning twin of ``pbb_code.symplectic_weight_bound_pbb``.

    Returns ``(d_upper, witness_x, witness_z)``: the minimum symplectic weight
    over ``get_symplectic_logicals`` rows and the achieving row split into
    its (n,) X and Z parts (None/None when there are no logicals). Kept here
    rather than in ``pbb_code.py`` because that file is hashed into the
    LC-audit protocol, which this helper must not invalidate.
    """
    n = code.num_qudits
    logicals = get_symplectic_logicals(code)
    if logicals.size == 0:
        return n, None, None
    weights = [int(np.count_nonzero(row[:n] | row[n:])) for row in logicals]
    i = int(np.argmin(weights))
    return weights[i], logicals[i, :n].copy(), logicals[i, n:].copy()


def _trivial_k0_evidence(code: QuditCode, method: str) -> DistanceEvidence:
    """k=0 stabilizer codes have no logical operators -- distance undefined.

    There is no logical to witness against, so the class invariant
    (``weight`` only with a validated witness) forces ``weight=None`` and
    ``certainty="none"``; ``solver_status`` records why.
    """
    return DistanceEvidence(
        weight=None,
        certainty="none",
        method=method,
        solver_status="no_logicals_k0",
        witness=None,
        details={"k": 0, "n": code.num_qudits},
    )


def _witness_from_milp_details(details: dict) -> tuple[np.ndarray, np.ndarray] | None:
    w = details.get("witness")
    if w is None:
        return None
    return np.asarray(w["x"], dtype=int), np.asarray(w["z"], dtype=int)


def _finalize_milp_evidence(
    d: int | None, details: dict, *, method: str, protocol: dict, t_start: float, code: QuditCode,
) -> DistanceEvidence:
    timing = {"time_s": time.monotonic() - t_start, "solver_time_s": details.get("time_s")}

    if details.get("bound_kind") == "none":
        return DistanceEvidence(
            weight=None, certainty="none", method=method,
            solver_status="no_incumbent_timeout", witness=None,
            protocol=protocol, timing=timing, details=details,
        )

    witness_pair = _witness_from_milp_details(details)
    if witness_pair is None:
        return DistanceEvidence(
            weight=None, certainty="none", method=method,
            solver_status="no_witness", witness=None,
            protocol=protocol, timing=timing, details=details,
        )

    wx, wz = witness_pair
    accepted, reason = validate_witness(code, wx, wz, d)
    if not accepted:
        details = {**details, "witness_rejected_reason": reason}
        return DistanceEvidence(
            weight=None, certainty="none", method=method,
            solver_status=f"witness_rejected:{reason}", witness=None,
            protocol=protocol, timing=timing, details=details,
        )

    certainty: Certainty = "exact" if details.get("exact") else "upper_bound"
    solver_status = "optimal" if details.get("exact") else "incumbent"
    return DistanceEvidence(
        weight=d, certainty=certainty, method=method, solver_status=solver_status,
        witness={"x": wx.tolist(), "z": wz.tolist()},
        protocol=protocol, timing=timing, details=details,
    )


def compute_distance_milp_evidence(
    code: QuditCode,
    *,
    timeout_per_logical: int = 300,
    total_timeout: int = 3600,
    verbose: bool = False,
) -> DistanceEvidence:
    """CSS exact/upper-bound MILP distance evidence.

    Always calls ``compute_distance_milp`` with ``early_stop=None`` --
    ``evaluate_candidate_milp``'s early-stop shortcut is for evolutionary
    search screening, not evidence production, and cannot be reused here.
    """
    if code.dimension == 0:
        return _trivial_k0_evidence(code, "compute_distance_milp_evidence")

    protocol = {
        "timeout_per_logical": timeout_per_logical,
        "total_timeout": total_timeout,
        "early_stop": None,
        "validator_version": WITNESS_VALIDATOR_VERSION,
    }
    t_start = time.monotonic()
    d, details = compute_distance_milp(
        code,
        timeout_per_logical=timeout_per_logical,
        total_timeout=total_timeout,
        early_stop=None,
        capture_witness=True,
        verbose=verbose,
    )
    return _finalize_milp_evidence(
        d, details, method="compute_distance_milp_evidence",
        protocol=protocol, t_start=t_start, code=code,
    )


def compute_distance_milp_symplectic_evidence(
    code: QuditCode,
    *,
    timeout_per_logical: int = 300,
    total_timeout: int = 3600,
    verbose: bool = False,
) -> DistanceEvidence:
    """Non-CSS (PBB) exact/upper-bound symplectic MILP distance evidence."""
    if code.dimension == 0:
        return _trivial_k0_evidence(code, "compute_distance_milp_symplectic_evidence")

    protocol = {
        "timeout_per_logical": timeout_per_logical,
        "total_timeout": total_timeout,
        "early_stop": None,
        "validator_version": WITNESS_VALIDATOR_VERSION,
    }
    t_start = time.monotonic()
    d, details = compute_distance_milp_symplectic(
        code,
        timeout_per_logical=timeout_per_logical,
        total_timeout=total_timeout,
        early_stop=None,
        capture_witness=True,
        verbose=verbose,
    )
    return _finalize_milp_evidence(
        d, details, method="compute_distance_milp_symplectic_evidence",
        protocol=protocol, t_start=t_start, code=code,
    )


def _bounded_recovery(
    code: QuditCode, upper_bound: int, *, solver, method: str,
    timeout_per_logical: int, total_timeout: int, verbose: bool,
) -> DistanceEvidence:
    """Shared body of the bounded-recovery APIs below.

    Unlike the exact-evidence wrappers above, this deliberately passes
    ``early_stop=upper_bound``: the goal is only to exhibit *some* validated
    logical of weight ``<= upper_bound`` (re-establishing a historical
    upper bound ``U``), not to certify the distance. The result is accepted
    only if the witness validates and its weight is ``<= upper_bound``;
    anything else is ``solver_status="unresolved"`` with ``weight=None`` --
    a caller must never treat that as grounds to auto-reinclude a code.
    """
    if code.dimension == 0:
        return _trivial_k0_evidence(code, method)

    protocol = {
        "timeout_per_logical": timeout_per_logical,
        "total_timeout": total_timeout,
        "early_stop": upper_bound,
        "target_upper_bound": upper_bound,
        "validator_version": WITNESS_VALIDATOR_VERSION,
    }
    t_start = time.monotonic()
    d, details = solver(
        code,
        timeout_per_logical=timeout_per_logical,
        total_timeout=total_timeout,
        early_stop=upper_bound,
        capture_witness=True,
        verbose=verbose,
    )
    ev = _finalize_milp_evidence(
        d, details, method=method, protocol=protocol, t_start=t_start, code=code,
    )
    if ev.weight is None or ev.weight > upper_bound:
        return DistanceEvidence(
            weight=None, certainty="none", method=method,
            solver_status="unresolved", witness=None,
            protocol=protocol, timing=ev.timing,
            details={**ev.details, "recovery_inner_status": ev.solver_status,
                     "recovery_inner_weight": ev.weight},
        )
    return ev


def recover_bounded_witness_css(
    code: QuditCode,
    upper_bound: int,
    *,
    timeout_per_logical: int = 300,
    total_timeout: int = 3600,
    verbose: bool = False,
) -> DistanceEvidence:
    """CSS bounded recovery: find a validated logical of weight ``<= upper_bound``."""
    return _bounded_recovery(
        code, upper_bound, solver=compute_distance_milp,
        method="recover_bounded_witness_css",
        timeout_per_logical=timeout_per_logical, total_timeout=total_timeout,
        verbose=verbose,
    )


def recover_bounded_witness_pbb(
    code: QuditCode,
    upper_bound: int,
    *,
    timeout_per_logical: int = 300,
    total_timeout: int = 3600,
    verbose: bool = False,
) -> DistanceEvidence:
    """Non-CSS (PBB) bounded recovery via the symplectic MILP."""
    return _bounded_recovery(
        code, upper_bound, solver=compute_distance_milp_symplectic,
        method="recover_bounded_witness_pbb",
        timeout_per_logical=timeout_per_logical, total_timeout=total_timeout,
        verbose=verbose,
    )


def estimate_distance_noncss_evidence(
    code: QuditCode,
    *,
    seeds: tuple[int, ...] = PBB_FALLBACK_SEEDS,
    num_trials: int = 5000,
    osd_method: str = "osd_0",
    osd_order: int = 0,
    max_bp_iter: int = 100,
    error_rate: float = 0.05,
) -> DistanceEvidence:
    """PBB BP-OSD fallback distance evidence.

    Runs ``estimate_distance_noncss`` once per seed (5,000 trials each,
    25k/code total with the default 5-seed protocol), keeping the global
    best ``(weight, witness)`` across seeds -- updated only on strict
    improvement, so the tracked witness's weight always equals the reported
    minimum. Always ``certainty="upper_bound"`` on acceptance: a validated
    BP-OSD result is already a rigorous upper bound and never waits for
    MILP "confirmation".
    """
    n = code.num_qudits
    k = code.dimension
    if k == 0:
        return _trivial_k0_evidence(code, "estimate_distance_noncss_evidence")

    protocol = {
        "seeds": list(seeds),
        "num_trials_per_seed": num_trials,
        "osd_method": osd_method,
        "osd_order": osd_order,
        "max_bp_iter": max_bp_iter,
        "error_rate": error_rate,
        "validator_version": WITNESS_VALIDATOR_VERSION,
    }
    t_start = time.monotonic()

    d_best = n
    best_witness: np.ndarray | None = None
    for seed in seeds:
        d, witness = estimate_distance_noncss(
            code, num_trials=num_trials, osd_method=osd_method,
            osd_order=osd_order, max_bp_iter=max_bp_iter,
            error_rate=error_rate, seed=seed, return_witness=True,
        )
        if witness is not None and d < d_best:
            d_best = d
            best_witness = witness

    timing = {"time_s": time.monotonic() - t_start}
    details = {"n": n, "k": k, "total_trials": num_trials * len(seeds)}

    if best_witness is None:
        return DistanceEvidence(
            weight=None, certainty="none", method="estimate_distance_noncss_evidence",
            solver_status="no_witness_found", witness=None,
            protocol=protocol, timing=timing, details=details,
        )

    wx, wz = best_witness[:n], best_witness[n:]
    accepted, reason = validate_witness(code, wx, wz, d_best)
    if not accepted:
        details = {**details, "witness_rejected_reason": reason}
        return DistanceEvidence(
            weight=None, certainty="none", method="estimate_distance_noncss_evidence",
            solver_status=f"witness_rejected:{reason}", witness=None,
            protocol=protocol, timing=timing, details=details,
        )

    return DistanceEvidence(
        weight=d_best, certainty="upper_bound", method="estimate_distance_noncss_evidence",
        solver_status="bp_osd_upper_bound", witness={"x": wx.tolist(), "z": wz.tolist()},
        protocol=protocol, timing=timing, details=details,
    )


def run_css_bposd_150k_evidence(
    code: QuditCode,
    *,
    decoder_configs: list[dict[str, Any]] | None = None,
    seeds: tuple[int, ...] = CSS_FALLBACK_SEEDS,
    trials_per_batch: int = 5000,
) -> DistanceEvidence:
    """CSS multi-decoder BP-OSD fallback distance evidence (150k trials).

    Three decoder configurations x 10 deterministic-seed batches x 5,000
    trials/batch = 150,000 total trials. Bypasses qldpc's opaque
    ``get_distance_bound_with_decoder`` (no witness support) and instead
    calls the witness-capable ``_decode_channel`` directly on the CSS
    X-channel ``(S_z, L_z)`` (yields d_X) and Z-channel ``(S_x, L_x)``
    (yields d_Z) -- the same channel definitions
    ``tests/soak_test.py.estimate_distance_with_config`` uses via
    ``Pauli.X``/``Pauli.Z``, since CSS logicals split cleanly by channel.
    """
    if decoder_configs is None:
        decoder_configs = DECODER_CONFIGS

    n = code.num_qudits
    k = code.dimension
    if k == 0:
        return _trivial_k0_evidence(code, "run_css_bposd_150k_evidence")

    stab = np.array(code.matrix, dtype=int) % 2
    logicals = get_symplectic_logicals(code)
    S_x, S_z = stab[:, :n], stab[:, n:]
    L_x, L_z = logicals[:, :n], logicals[:, n:]

    protocol = {
        "decoder_configs": [c["name"] for c in decoder_configs],
        "seeds": list(seeds),
        "trials_per_batch": trials_per_batch,
        "total_trials": len(decoder_configs) * len(seeds) * trials_per_batch,
        "validator_version": WITNESS_VALIDATOR_VERSION,
    }
    t_start = time.monotonic()

    trials_x = trials_per_batch // 2
    trials_z = (trials_per_batch + 1) // 2

    d_best = n
    best_witness: np.ndarray | None = None

    for cfg in decoder_configs:
        cfg_kwargs = cfg["kwargs"]
        for seed in seeds:
            rng = np.random.default_rng(seed)

            d_x, wit_x = _decode_channel(
                S_z, L_z, trials_x, rng=rng, return_witness=True, **cfg_kwargs,
            )
            if wit_x is not None and d_x < d_best:
                d_best = d_x
                best_witness = np.concatenate([wit_x, np.zeros(n, dtype=int)])

            d_z, wit_z = _decode_channel(
                S_x, L_x, trials_z, rng=rng, return_witness=True, **cfg_kwargs,
            )
            if wit_z is not None and d_z < d_best:
                d_best = d_z
                best_witness = np.concatenate([np.zeros(n, dtype=int), wit_z])

    timing = {"time_s": time.monotonic() - t_start}
    details = {"n": n, "k": k}

    if best_witness is None:
        return DistanceEvidence(
            weight=None, certainty="none", method="run_css_bposd_150k_evidence",
            solver_status="no_witness_found", witness=None,
            protocol=protocol, timing=timing, details=details,
        )

    wx, wz = best_witness[:n], best_witness[n:]
    accepted, reason = validate_witness(code, wx, wz, d_best)
    if not accepted:
        details = {**details, "witness_rejected_reason": reason}
        return DistanceEvidence(
            weight=None, certainty="none", method="run_css_bposd_150k_evidence",
            solver_status=f"witness_rejected:{reason}", witness=None,
            protocol=protocol, timing=timing, details=details,
        )

    return DistanceEvidence(
        weight=d_best, certainty="upper_bound", method="run_css_bposd_150k_evidence",
        solver_status="bp_osd_upper_bound", witness={"x": wx.tolist(), "z": wz.tolist()},
        protocol=protocol, timing=timing, details=details,
    )

"""WS-D pre-flight gates 1-4 (final manifest / audit / report).

build_catalogue_manifest.py --final, audit_catalogue_connectivity.py,
build_ler_code_identity.py, and manuscript_impact_report.py may run only
after these gates hold. This script re-derives each gate's check directly
from the frozen WS0/WS-A artifacts (never trusting the summary/ledger's own
self-report), so it fails closed on any drift between them.

Order of operations (no circular dependency):
    1. build_catalogue_manifest.py --lc-input runs gates 1, 2, 4, builds the
       final records and writes results/catalogue_manifest.lc_input.json
       (mode final_pending_lc). It does not run gate 3.
    2. run_lc_analysis.py --manifest results/catalogue_manifest.lc_input.json
       audits that manifest's PBB classes.
    3. build_catalogue_manifest.py --final runs all four gates on the
       manifest it builds, and refuses to write if any fails.
    4. verify_ws0_gates.py --final runs all four gates again; gate 3 is
       mandatory and fails (never skips) if the LC artifacts are missing.
Gate 3's expected digest set comes from results/pbb_label_map_v1.json (the
368 core PBB digests) plus verified_extension.jsonl, not from the manifest,
so it does not need the manifest to vouch for itself. When a final manifest
exists, gate 3 also requires its PBB digest set to equal that set.

Without --final, gate 3 runs only when the LC artifacts exist, and the
output says so when it is skipped.

Usage:
    uv run python scripts/verify_ws0_gates.py
    uv run python scripts/verify_ws0_gates.py --final
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

CANDIDATE_POOL_PATH = REPO_ROOT / "results/candidate_pool.jsonl"
LEDGER_PATH = REPO_ROOT / "results/verification_ledger.jsonl"
SUMMARY_PATH = REPO_ROOT / "results/verification_summary.json"
RESOURCE_PLAN_PATH = REPO_ROOT / "results/verification_resource_plan.json"
EXTENSION_PATH = REPO_ROOT / "results/verified_extension.jsonl"
ATTEMPTS_DIR = REPO_ROOT / "results/verification_attempts"
NOVELTY_AUDIT_PATH = REPO_ROOT / "results/extension_novelty_audit.jsonl"
PROMOTIONS_PATH = REPO_ROOT / "results/preverified_css_promotions.jsonl"
SCOPE_PATH = REPO_ROOT / "results/candidate_scope.json"
MANIFEST_PATH = REPO_ROOT / "results/catalogue_manifest.json"
LC_AUDIT_PATH = REPO_ROOT / "results/pbb_lc_audit_v2.jsonl"
LC_SUMMARY_PATH = REPO_ROOT / "results/pbb_lc_audit_v2_summary.json"
SHARD_INDEX_PATH = REPO_ROOT / "results/verification_attempts_index.json"
PBB_LABEL_MAP_PATH = REPO_ROOT / "results/pbb_label_map_v1.json"

EXPECTED_POOL_SIZE = 684
EXPECTED_CORE_PBB_CLASSES = 368
_TERMINAL_STATES = ("complete", "unresolved", "permanent_error")
_LC_TERMINAL_STATES = ("complete", "permanent_error", "partial_unknown")


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


_MILP_EVIDENCE_METHODS = ("compute_distance_milp_evidence", "compute_distance_milp_symplectic_evidence")
_BPOSD_EVIDENCE_METHODS = ("run_css_bposd_150k_evidence", "estimate_distance_noncss_evidence")


def milp_details_exact_problems(details: dict) -> list[str]:
    """A MILP details block marked ``exact`` must prove every logical optimal."""
    if not details.get("exact"):
        return []
    problems = []
    if details.get("logicals_incumbent", 0) != 0:
        problems.append(f"exact MILP details has logicals_incumbent={details.get('logicals_incumbent')}")
    if details.get("total_logicals") is None or details.get("logicals_optimal") != details["total_logicals"]:
        problems.append(
            f"exact MILP details has logicals_optimal={details.get('logicals_optimal')} "
            f"of total_logicals={details.get('total_logicals')}"
        )
    return problems


def _support_size(witness: dict) -> int | None:
    if len(witness["x"]) != len(witness["z"]):
        return None
    return sum(1 for a, b in zip(witness["x"], witness["z"]) if a or b)


def evidence_problems(ev: dict | None) -> list[str]:
    """Re-derive a promoted row's certainty from its own evidence instead of
    trusting the stored label: ``exact`` needs an optimal MILP proof of every
    logical, and every label needs a witness of exactly the stated weight."""
    if ev is None:
        return ["no selected_evidence"]
    problems = []
    weight = ev.get("weight")
    if not isinstance(weight, int) or isinstance(weight, bool) or weight < 1:
        problems.append(f"weight {weight!r} is not a positive integer")
    witness = ev.get("witness")
    if not witness or witness.get("x") is None or witness.get("z") is None:
        problems.append("no witness")
    elif _support_size(witness) != weight:
        problems.append(f"witness support {_support_size(witness)} != weight {weight}")

    method, certainty, details = ev.get("method"), ev.get("certainty"), ev.get("details") or {}
    if method in _MILP_EVIDENCE_METHODS:
        derived = "exact" if details.get("exact") else "upper_bound"
        if certainty != derived:
            problems.append(f"certainty {certainty!r} but the MILP details give {derived!r}")
        status = "optimal" if derived == "exact" else "incumbent"
        if ev.get("solver_status") != status:
            problems.append(f"solver_status {ev.get('solver_status')!r} != {status!r} for {derived} MILP evidence")
        problems += milp_details_exact_problems(details)
        if details.get("witness") is not None and details["witness"] != witness:
            problems.append("MILP details witness != evidence witness")
    elif method in _BPOSD_EVIDENCE_METHODS:
        if certainty != "upper_bound":
            problems.append(f"BP-OSD evidence has certainty {certainty!r}, expected 'upper_bound'")
    else:
        problems.append(f"unrecognized evidence method {method!r}")
    return problems


def campaign4_milp_rows_by_digest() -> dict[str, list[dict]]:
    """Every CSS source row of every tuple that has MILP evidence, grouped by
    canonical digest in the order build_candidate_list.py aggregates them
    (tuple first-appearance order across CSS_SOURCES, then file order), so
    ``pick_milp_evidence`` picks the same row the promotion was built from."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import build_candidate_list as bcl
    from evaluation.bb_code import build_bb_code
    from evaluation.tanner_equivalence import canonical_digest

    by_digest: dict[str, list[dict]] = defaultdict(list)
    for key, rows in bcl.group_raw_rows_by_tuple(bcl.CSS_SOURCES, bcl.css_tuple_key).items():
        if not any(r.get("milp_details") is not None for r in rows):
            continue
        a, b, _, _, ell, m = key
        try:
            code = build_bb_code(ell, m, list(a), list(b))
        except ValueError:
            continue
        by_digest[canonical_digest(code)].extend(rows)
    return by_digest


def promotion_evidence_problems(row: dict, source_rows: list[dict]) -> list[str]:
    """A preverified CSS promotion's recorded evidence must be the Campaign 4
    MILP evidence ``pick_milp_evidence`` selects for its digest, its
    ``recorded_exact`` must follow from that evidence, no two exact source
    results may disagree, and its witness must have weight ``d``."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import build_candidate_list as bcl

    source = bcl.pick_milp_evidence(source_rows)
    if source is None:
        return ["no Campaign 4 source row carries MILP evidence for this digest"]
    problems = []
    exact_ds = sorted({r["d"] for r in source_rows if r.get("milp_details") and r["milp_details"].get("exact")})
    if len(exact_ds) > 1:
        problems.append(f"Campaign 4 exact MILP results disagree: d in {exact_ds}")
    if row["milp_evidence_source"] != source["milp_details"]:
        problems.append("milp_evidence_source != the selected Campaign 4 milp_details")
    if row["recorded_d"] != source["d"]:
        problems.append(f"recorded_d={row['recorded_d']} != Campaign 4 source d={source['d']}")
    derived_exact = bool(source["milp_details"].get("exact"))
    if row["recorded_exact"] is not derived_exact:
        problems.append(f"recorded_exact={row['recorded_exact']!r} but the source MILP details give {derived_exact}")
    problems += milp_details_exact_problems(source["milp_details"])
    if derived_exact and row["d"] != row["recorded_d"]:
        problems.append(f"exact promotion has d={row['d']} != recorded_d={row['recorded_d']}")
    if row["d"] > row["recorded_d"]:
        problems.append(f"d={row['d']} exceeds recorded_d={row['recorded_d']}")
    witness = row.get("witness")
    if not witness or witness.get("x") is None or witness.get("z") is None:
        problems.append("no witness")
    elif _support_size(witness) != row["d"]:
        problems.append(f"witness support {_support_size(witness)} != d {row['d']}")
    return problems


def _attempt_shard(digest: str, protocol_hash: str, attempt_number: int) -> dict:
    p = ATTEMPTS_DIR / digest / protocol_hash / f"attempt_{attempt_number:03d}.json"
    if not p.exists():
        raise FileNotFoundError(f"gate 1: ledger references a missing attempt shard: {p}")
    with open(p) as f:
        return json.load(f)


def _recomputed_protocol_hash(summary: dict) -> str:
    """Recompute protocol_hash from the current protocol-file bytes and the
    persisted solver_config; require recomputed == resource plan == summary.

    The declared hash is never trusted on its own: a protocol-file edit after
    the run makes the recomputation differ and the gate fails closed.
    """
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import verify_candidate_pool as vcp

    plan =json.loads(RESOURCE_PLAN_PATH.read_text())
    config = summary.get("solver_config")
    if config is None:
        raise ValueError("gate 1: verification_summary.json has no persisted solver_config")
    if plan.get("solver_config") != config:
        raise ValueError("gate 1: resource-plan solver_config != summary solver_config")
    recomputed = vcp.compute_protocol_hash(config)
    if not (recomputed == plan.get("protocol_hash") == summary["protocol_hash"]):
        raise ValueError(
            f"gate 1: protocol_hash mismatch: recomputed {recomputed!r}, "
            f"resource plan {plan.get('protocol_hash')!r}, summary {summary['protocol_hash']!r}"
        )
    return recomputed


def _check_shard_index(protocol_hash: str, ledger: list[dict]) -> int:
    """Every shard under ``protocol_hash`` is content-hashed in the committed
    index, no shard is missing or extra, and each ledger row accounts for
    every attempt of its digest (contiguous attempt_001..N, the selected
    attempt is the first terminal one, every earlier one is non-terminal)."""
    index = json.loads(SHARD_INDEX_PATH.read_text())
    if index.get("protocol_hash") != protocol_hash:
        raise ValueError(
            f"gate 1: shard index protocol_hash {index.get('protocol_hash')!r} != {protocol_hash!r}"
        )
    on_disk = sorted(ATTEMPTS_DIR.glob(f"*/{protocol_hash}/attempt_*.json"))
    disk_keys = {str(p.relative_to(REPO_ROOT)) for p in on_disk}
    if disk_keys != set(index["shards"]) or index.get("shard_count") != len(disk_keys):
        raise ValueError(
            "gate 1: on-disk shard set != shard index "
            f"(unindexed: {len(disk_keys - set(index['shards']))}, "
            f"missing on disk: {len(set(index['shards']) - disk_keys)})"
        )
    for p in on_disk:
        rel = str(p.relative_to(REPO_ROOT))
        if hashlib.sha256(p.read_bytes()).hexdigest() != index["shards"][rel]:
            raise ValueError(f"gate 1: shard content hash mismatch: {rel}")

    ledger_digests = {row["digest"] for row in ledger}
    orphan_digests = {p.parent.parent.name for p in on_disk} - ledger_digests
    if orphan_digests:
        raise ValueError(f"gate 1: {len(orphan_digests)} shard directories belong to no ledger digest")

    for row in ledger:
        shard_dir = ATTEMPTS_DIR / row["digest"] / protocol_hash
        names = sorted(p.name for p in shard_dir.glob("attempt_*.json"))
        expected_names = [f"attempt_{i:03d}.json" for i in range(1, len(names) + 1)]
        if names != expected_names:
            raise ValueError(f"gate 1: {row['digest'][:12]} attempts are not contiguous: {names}")
        if row["num_attempts"] != len(names):
            raise ValueError(
                f"gate 1: {row['digest'][:12]} ledger num_attempts={row['num_attempts']} "
                f"but {len(names)} shards exist"
            )
        for i, name in enumerate(names, start=1):
            shard = json.loads((shard_dir / name).read_text())
            if shard.get("attempt_number") != i:
                raise ValueError(f"gate 1: {row['digest'][:12]}/{name} records attempt_number={shard.get('attempt_number')}")
            terminal = shard["verification_state"] in _TERMINAL_STATES
            if i < row["attempt_number"] and terminal:
                raise ValueError(
                    f"gate 1: {row['digest'][:12]} attempt {i} is terminal but the ledger selects "
                    f"attempt {row['attempt_number']}"
                )
    return len(on_disk)


def check_gate1_pool_ledger_summary() -> None:
    """1. candidate-pool digest set == ledger digest set, one selected
    terminal row per each of the 684 inputs and no extras; each selected
    attempt uses the protocol hash verification_summary.json declares; every
    referenced attempt shard exists and its content matches the ledger row;
    the summary is the exact ledger projection (state/certainty counts sum
    to 684, M/N equal the promoted CSS/PBB set sizes)."""
    pool = _load_jsonl(CANDIDATE_POOL_PATH)
    ledger = _load_jsonl(LEDGER_PATH)
    summary = json.loads(SUMMARY_PATH.read_text())
    extension = _load_jsonl(EXTENSION_PATH)

    if len(pool) != EXPECTED_POOL_SIZE:
        raise ValueError(f"gate 1: candidate_pool.jsonl has {len(pool)} rows, expected {EXPECTED_POOL_SIZE}")
    if len(ledger) != EXPECTED_POOL_SIZE:
        raise ValueError(f"gate 1: verification_ledger.jsonl has {len(ledger)} rows, expected {EXPECTED_POOL_SIZE}")

    pool_digests = [r["digest"] for r in pool]
    ledger_digests = [r["digest"] for r in ledger]
    if len(set(pool_digests)) != len(pool_digests):
        raise ValueError("gate 1: candidate_pool.jsonl has duplicate digests")
    if len(set(ledger_digests)) != len(ledger_digests):
        raise ValueError("gate 1: verification_ledger.jsonl has duplicate digests")
    if set(pool_digests) != set(ledger_digests):
        raise ValueError(
            "gate 1: candidate-pool digest set != ledger digest set "
            f"(pool-only: {len(set(pool_digests) - set(ledger_digests))}, "
            f"ledger-only: {len(set(ledger_digests) - set(pool_digests))})"
        )

    protocol_hash = _recomputed_protocol_hash(summary)
    for row in ledger:
        if row["verification_state"] not in _TERMINAL_STATES:
            raise ValueError(f"gate 1: ledger row {row['digest'][:12]} is not terminal ({row['verification_state']!r})")
        if row["protocol_hash"] != protocol_hash:
            raise ValueError(
                f"gate 1: ledger row {row['digest'][:12]} protocol_hash {row['protocol_hash']!r} "
                f"!= verification_summary.json's declared {protocol_hash!r}"
            )
        shard = _attempt_shard(row["digest"], protocol_hash, row["attempt_number"])
        if shard["verification_state"] != row["verification_state"]:
            raise ValueError(f"gate 1: ledger/shard verification_state mismatch for {row['digest'][:12]}")
        if shard.get("selected_evidence") != row["selected_evidence"]:
            raise ValueError(f"gate 1: ledger/shard selected_evidence mismatch for {row['digest'][:12]}")
        if shard.get("n") != row["n"] or shard.get("k") != row["k"]:
            raise ValueError(f"gate 1: ledger/shard (n,k) mismatch for {row['digest'][:12]}")
    shard_count = _check_shard_index(protocol_hash, ledger)

    state_counts: dict[str, int] = {}
    for row in ledger:
        state_counts[row["verification_state"]] = state_counts.get(row["verification_state"], 0) + 1
    if state_counts != summary["state_counts"]:
        raise ValueError(f"gate 1: recomputed state_counts {state_counts} != summary {summary['state_counts']}")
    if sum(state_counts.values()) != EXPECTED_POOL_SIZE:
        raise ValueError(f"gate 1: state_counts sum {sum(state_counts.values())} != {EXPECTED_POOL_SIZE}")

    certainty_counts: dict[str, int] = {}
    for row in ledger:
        ev = row["selected_evidence"]
        if ev is not None:
            certainty_counts[ev["certainty"]] = certainty_counts.get(ev["certainty"], 0) + 1
    if certainty_counts != summary["certainty_counts"]:
        raise ValueError(
            f"gate 1: recomputed certainty_counts {certainty_counts} != summary {summary['certainty_counts']}"
        )

    m_css = sum(1 for r in extension if r["code_kind"] == "css")
    n_pbb = sum(1 for r in extension if r["code_kind"] == "pbb")
    if m_css != summary["M_promoted_css"] or n_pbb != summary["N_promoted_pbb"]:
        raise ValueError(
            f"gate 1: verified_extension.jsonl split ({m_css} css, {n_pbb} pbb) "
            f"!= summary M/N ({summary['M_promoted_css']}, {summary['N_promoted_pbb']})"
        )
    print(
        f"gate 1 PASS: {len(pool)} pool == {len(ledger)} ledger, all {shard_count} shards "
        f"match the content-hash index, "
        f"state_counts={state_counts}, certainty_counts={certainty_counts}"
    )


def check_gate2_promotion_predicate() -> None:
    """2. verified_extension.jsonl equals exactly the ledger rows satisfying
    the promotion predicate (complete, non-null witnessed weight, k>0,
    new_to_v1_core, full-RREF connected) -- no omissions, additions, or
    terminal-failure rows. Each extension row must also equal its ledger row
    field for field (gate 1 ties the ledger row to its shard), and its
    certainty and witness must follow from its own evidence."""
    from evaluation.bb_code import build_bb_code
    from evaluation.connectivity import decompose
    from evaluation.distance_evidence import validate_witness
    from evaluation.pbb_code import build_pbb_code

    ledger = _load_jsonl(LEDGER_PATH)
    extension = _load_jsonl(EXTENSION_PATH)
    novelty = {r["digest"]: r["outcome"] for r in _load_jsonl(NOVELTY_AUDIT_PATH)}

    expected_digests: set[str] = set()
    codes = {}
    for row in ledger:
        if row["verification_state"] != "complete":
            continue
        ev = row["selected_evidence"]
        if ev is None or ev.get("weight") is None:
            continue
        if row["k"] <= 0:
            continue
        if novelty.get(row["digest"]) != "new_to_v1_core":
            continue
        A = [tuple(t) for t in row["A_terms"]]
        B = [tuple(t) for t in row["B_terms"]]
        C = [tuple(t) for t in row["C_terms"]] if row.get("C_terms") else None
        D = [tuple(t) for t in row["D_terms"]] if row.get("D_terms") else None
        code = (
            build_pbb_code(row["ell"], row["m"], A, B, C, D)
            if row["code_kind"] == "pbb"
            else build_bb_code(row["ell"], row["m"], A, B)
        )
        if not decompose(code).is_connected:
            continue
        expected_digests.add(row["digest"])
        codes[row["digest"]] = code

    actual_digests = {r["digest"] for r in extension}
    if expected_digests != actual_digests:
        raise ValueError(
            "gate 2: verified_extension.jsonl != promotion-predicate-satisfying ledger rows "
            f"(missing: {len(expected_digests - actual_digests)}, extra: {len(actual_digests - expected_digests)})"
        )
    ledger_by_digest = {r["digest"]: r for r in ledger}
    if len(actual_digests) != len(extension):
        raise ValueError("gate 2: verified_extension.jsonl has duplicate digests")
    for row in extension:
        tag = row["digest"][:12]
        if row.get("promoted") is not True:
            raise ValueError(f"gate 2: verified_extension.jsonl row {tag} lacks promoted=True")
        if row["verification_state"] != "complete":
            raise ValueError(f"gate 2: promoted row {tag} is not verification_state=='complete'")
        unbound = {k: v for k, v in row.items() if k != "promoted"}
        ledger_row = ledger_by_digest[row["digest"]]
        if unbound != ledger_row:
            fields = sorted(k for k in set(unbound) | set(ledger_row) if unbound.get(k) != ledger_row.get(k))
            raise ValueError(f"gate 2: promoted row {tag} differs from its ledger row in {fields}")
        problems = evidence_problems(row["selected_evidence"])
        if problems:
            raise ValueError(f"gate 2: promoted row {tag} evidence is inconsistent: {problems}")
        ev = row["selected_evidence"]
        accepted, reason = validate_witness(codes[row["digest"]], ev["witness"]["x"], ev["witness"]["z"], ev["weight"])
        if not accepted:
            raise ValueError(f"gate 2: promoted row {tag} witness rejected by validator: {reason}")
    print(
        f"gate 2 PASS: verified_extension.jsonl's {len(extension)} rows == promotion predicate exactly, "
        f"each equal to its ledger row with a validated witness and self-consistent certainty"
    )


def check_gate4_preverified_css() -> None:
    """4. the 20 preverified CSS rows reconcile with candidate_scope.json's
    css_routing counts and extension_novelty_audit.jsonl -- not inferred
    from the WS0 verification summary. (The direct-promotion predicate
    itself -- pick_milp_evidence(...) is not None among ceiling+connected
    CSS survivors -- is applied and self-checked inside
    build_candidate_list.py's own funnel-count assertions; re-deriving it
    here would duplicate that whole aggregation pipeline over raw campaign
    sources for no additional assurance.)"""
    scope = json.loads(SCOPE_PATH.read_text())
    promotions = _load_jsonl(PROMOTIONS_PATH)
    pool = _load_jsonl(CANDIDATE_POOL_PATH)
    novelty = {r["digest"]: r["outcome"] for r in _load_jsonl(NOVELTY_AUDIT_PATH)}

    if len(promotions) != scope["css_routing"]["promotions"]:
        raise ValueError(
            f"gate 4: {len(promotions)} promotion rows != "
            f"candidate_scope.json's css_routing.promotions={scope['css_routing']['promotions']}"
        )
    pool_css = [r for r in pool if r["code_kind"] == "css"]
    if len(pool_css) != scope["css_routing"]["ws0_candidates"]:
        raise ValueError(
            f"gate 4: {len(pool_css)} CSS pool rows != "
            f"candidate_scope.json's css_routing.ws0_candidates={scope['css_routing']['ws0_candidates']}"
        )

    promo_digests = {r["digest"] for r in promotions}
    pool_css_digests = {r["digest"] for r in pool_css}
    if promo_digests & pool_css_digests:
        raise ValueError("gate 4: a digest is in both preverified_css_promotions.jsonl and the WS0 CSS pool")

    total_css_survivors = len(promo_digests | pool_css_digests)
    if total_css_survivors != scope["ceiling_connected"]["css"]["total"]:
        raise ValueError(
            f"gate 4: promotions+pool CSS union has {total_css_survivors} digests != "
            f"candidate_scope.json's ceiling_connected.css.total={scope['ceiling_connected']['css']['total']}"
        )

    for d in promo_digests:
        if novelty.get(d) != "new_to_v1_core":
            raise ValueError(f"gate 4: promotion digest {d[:12]} is not new_to_v1_core in the novelty audit")

    if len(promo_digests) != len(promotions):
        raise ValueError("gate 4: preverified_css_promotions.jsonl has duplicate digests")
    sources = campaign4_milp_rows_by_digest()
    for row in promotions:
        problems = promotion_evidence_problems(row, sources.get(row["digest"], []))
        if problems:
            raise ValueError(f"gate 4: promotion {row['digest'][:12]} evidence is not bound to its source: {problems}")

    print(
        f"gate 4 PASS: {len(promotions)} promotions + {len(pool_css)} WS0 CSS candidates "
        f"reconcile with candidate_scope.json and the novelty audit; each promotion's "
        f"evidence equals its Campaign 4 MILP source row"
    )


def lc_artifacts_present() -> bool:
    return LC_AUDIT_PATH.exists() and LC_SUMMARY_PATH.exists()


def expected_lc_digests() -> tuple[set[str], set[str]]:
    """(core PBB digests, promoted PBB digests), each derived from its frozen
    source -- the v1 PBB label map and WS0's verified_extension.jsonl -- and
    never from the catalogue manifest."""
    core_pbb_digests = {r["digest"] for r in json.loads(PBB_LABEL_MAP_PATH.read_text())}
    if len(core_pbb_digests) != EXPECTED_CORE_PBB_CLASSES:
        raise ValueError(
            f"gate 3: pbb_label_map_v1.json has {len(core_pbb_digests)} digests, "
            f"expected {EXPECTED_CORE_PBB_CLASSES}"
        )

    extension = _load_jsonl(EXTENSION_PATH)
    promoted_pbb_digests = {r["digest"] for r in extension if r["code_kind"] == "pbb"}
    summary = json.loads(SUMMARY_PATH.read_text())
    if len(promoted_pbb_digests) != summary["N_promoted_pbb"]:
        raise ValueError(
            f"gate 3: {len(promoted_pbb_digests)} promoted PBB digests in verified_extension.jsonl "
            f"!= verification_summary.json's N_promoted_pbb={summary['N_promoted_pbb']}"
        )

    overlap = core_pbb_digests & promoted_pbb_digests
    if overlap:
        raise ValueError(f"gate 3: digest shared between core PBB and promoted PBB: {overlap}")
    return core_pbb_digests, promoted_pbb_digests


def check_manifest_pbb_digest_set(manifest: dict) -> None:
    """A final (or LC-input) manifest's PBB digest set must equal the
    independently derived gate-3 set (core label map + promoted extension)."""
    if manifest["mode"] not in ("final", "final_pending_lc"):
        raise ValueError(
            f"gate 3: manifest mode is {manifest['mode']!r}, expected 'final' or 'final_pending_lc'"
        )
    core, promoted = expected_lc_digests()
    manifest_core = {
        r["canonical_digest"] for r in manifest["records"]
        if r["family"] == "pbb" and r["origin"] == "published_core"
    }
    manifest_pbb = {r["canonical_digest"] for r in manifest["records"] if r["family"] == "pbb"}
    if manifest_core != core or manifest_pbb != core | promoted:
        raise ValueError(
            "gate 3: manifest PBB digest set != pbb_label_map_v1.json + promoted PBB "
            f"(missing: {len((core | promoted) - manifest_pbb)}, extra: {len(manifest_pbb - (core | promoted))})"
        )


LC_RERUN_FIELDS = ("lc_hadamard_css", "lc_uniform_36_css", "lc_nonuniform_is_hs_css",
                   "lc_any", "lc_conclusion", "lc_state", "lc_evidence")


def proved_css_rerun_problems(lc_audit: list[dict], manifest_pbb_records: dict[str, dict]) -> list[str]:
    """A proved_css row is a positive claim, so its three checks run again
    on the code rebuilt from the manifest record; the check values,
    conclusion and evidence must equal the recorded ones exactly."""
    import run_lc_analysis

    problems = []
    for row in lc_audit:
        if row["lc_conclusion"] != "proved_css":
            continue
        fresh = run_lc_analysis.lc_worker(json.dumps(manifest_pbb_records[row["canonical_digest"]]))
        problems += [f"{row['canonical_digest'][:12]} {field}" for field in LC_RERUN_FIELDS
                     if fresh.get(field) != row.get(field)]
    return problems


def check_gate3_lc_digest_set(manifest: dict | None = None) -> None:
    """3. the LC digest set equals exactly the 368 core PBB digests plus the
    promoted PBB digests, with one well-formed terminal row per digest
    under the LC protocol declared in results/pbb_lc_audit_v2_summary.json
    and no extras. The manifest (``manifest`` if given, else the one on
    disk, if any) must have the same PBB digest set, each LC row must
    carry its manifest record's code_id, n and k, and each proved_css row
    must equal a re-run of its checks on the manifest code."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import run_lc_analysis

    if not lc_artifacts_present():
        raise FileNotFoundError(
            "gate 3: results/pbb_lc_audit_v2.jsonl / pbb_lc_audit_v2_summary.json missing; "
            "run scripts/run_lc_analysis.py on the final manifest first"
        )
    core_pbb_digests, promoted_pbb_digests = expected_lc_digests()
    expected_digests = core_pbb_digests | promoted_pbb_digests
    manifest_pbb_records = None
    if manifest is None and MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text())
    if manifest is not None:
        check_manifest_pbb_digest_set(manifest)
        manifest_pbb_records = {r["canonical_digest"]: r for r in manifest["records"] if r["family"] == "pbb"}

    lc_audit = _load_jsonl(LC_AUDIT_PATH)
    lc_summary = json.loads(LC_SUMMARY_PATH.read_text())

    lc_digests = [r["canonical_digest"] for r in lc_audit]
    if len(set(lc_digests)) != len(lc_digests):
        raise ValueError("gate 3: pbb_lc_audit_v2.jsonl has duplicate canonical_digest rows")
    actual_digests = set(lc_digests)

    if actual_digests != expected_digests:
        raise ValueError(
            "gate 3: LC digest set != (core PBB) union (promoted PBB) "
            f"(missing: {len(expected_digests - actual_digests)}, extra: {len(actual_digests - expected_digests)})"
        )

    for row in lc_audit:
        if row["lc_state"] not in _LC_TERMINAL_STATES:
            raise ValueError(
                f"gate 3: LC audit row {row['canonical_digest'][:12]} has non-terminal lc_state {row['lc_state']!r}"
            )

    if not lc_summary["digest_sets_match"]:
        raise ValueError("gate 3: pbb_lc_audit_v2_summary.json itself reports digest_sets_match=False")
    if lc_summary["expected_digest_count"] != len(expected_digests) or lc_summary["actual_digest_count"] != len(
        expected_digests
    ):
        raise ValueError(
            f"gate 3: summary digest counts (expected={lc_summary['expected_digest_count']}, "
            f"actual={lc_summary['actual_digest_count']}) != recomputed {len(expected_digests)}"
        )

    recomputed_protocol_hash = run_lc_analysis._protocol_hash(sorted(expected_digests))
    if recomputed_protocol_hash != lc_summary["protocol_hash"]:
        raise ValueError(
            "gate 3: recomputed LC protocol_hash != pbb_lc_audit_v2_summary.json's declared protocol_hash "
            "(source files or expected digest set drifted since the audit ran)"
        )
    for row in lc_audit:
        if row.get("lc_protocol_hash") != recomputed_protocol_hash:
            raise ValueError(
                f"gate 3: LC audit row {row['canonical_digest'][:12]} ran under another LC protocol hash"
            )
        # Re-derive each check value from its evidence, then lc_any,
        # lc_conclusion and lc_state from the check values.
        problems = run_lc_analysis.row_problems(row, recomputed_protocol_hash)
        if problems:
            raise ValueError(f"gate 3: LC audit row {row['canonical_digest'][:12]} is malformed: {problems}")

    if manifest_pbb_records is not None:
        for row in lc_audit:
            if not run_lc_analysis._same_identity(row, manifest_pbb_records[row["canonical_digest"]]):
                raise ValueError(
                    f"gate 3: LC audit row {row['canonical_digest'][:12]} code_id/n/k differ from the manifest"
                )
        rerun = proved_css_rerun_problems(lc_audit, manifest_pbb_records)
        if rerun:
            raise ValueError(f"gate 3: proved_css rows differ from a re-run on the manifest code: {rerun}")

    # The summary must be exactly what its rows give: a hand-edited count
    # or digest list fails here.
    recomputed_summary = run_lc_analysis._build_summary(
        [{"canonical_digest": d} for d in expected_digests], lc_audit, recomputed_protocol_hash,
    )
    if recomputed_summary != lc_summary:
        differing = sorted(k for k in recomputed_summary.keys() | lc_summary.keys()
                           if recomputed_summary.get(k) != lc_summary.get(k))
        raise ValueError(f"gate 3: pbb_lc_audit_v2_summary.json != the summary its rows give (fields: {differing})")

    print(
        f"gate 3 PASS: {len(expected_digests)} LC digests == {len(core_pbb_digests)} core PBB "
        f"+ {len(promoted_pbb_digests)} promoted PBB, protocol_hash matches"
    )


def run_pre_manifest_gates() -> None:
    """Gates 1, 2, 4: everything build_catalogue_manifest.py --final needs
    before it may build."""
    check_gate1_pool_ledger_summary()
    check_gate2_promotion_predicate()
    check_gate4_preverified_css()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final", action="store_true",
        help="Gate 3 is mandatory: fail (never skip) if the LC artifacts are missing",
    )
    args = parser.parse_args()

    run_pre_manifest_gates()
    if args.final or lc_artifacts_present():
        check_gate3_lc_digest_set()
        print("\nALL GATES PASS (1, 2, 3, 4).")
    else:
        print(
            "\nGATES 1, 2, 4 PASS. Gate 3 (LC digest-set equality) skipped: the LC artifacts "
            "do not exist yet. Run scripts/run_lc_analysis.py, then verify_ws0_gates.py --final."
        )


if __name__ == "__main__":
    main()

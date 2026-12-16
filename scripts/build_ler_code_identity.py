"""Join every raw LER threshold-simulation source row to the published
catalogue manifest.

Reads all 8 ``results/threshold_simulation*.json`` files (24 rows total) and,
for each row, recovers the generating polynomial from the corresponding
``tests/threshold_simulation*.py`` script (imported directly, not
hand-transcribed, to avoid a copy/paste transcription bug), rebuilds the code,
computes its canonical digest, and joins it against
``results/catalogue_manifest.json`` and ``results/catalogue_connectivity_audit.jsonl``.

Writes ``results/ler_code_identity.json`` with two sections:

- ``raw_curves``: one entry per top-level source row, keyed by
  ``(source_path, source_row_index, source_sha256)``, mapping to
  ``{curve_id, manifest_digest, noise_model, connectivity_digest_reference}``.
  The raw physical-error-rate samples are never copied here -- they stay in
  the immutable source file, addressed as ``(curve_id, sample_index)``.
- ``derived_curves``: for every raw curve whose connectivity row is a
  homogeneous replica (``is_homogeneous_replica: true``), a base-code LER
  curve derived via ``LER_base = 1 - (1 - LER_replica)^(1/r)``, marked
  ``derived_from_replica`` with its parent curve id and multiplicity ``r``.
  Never presented as a simulation.

One source file (``results/threshold_simulation.json``) stores labels that no
longer match any current generator script's label text -- its distance bounds
were tightened after the file was generated (see git history at commit
2a13c1d and the module docstring in ``tests/threshold_simulation.py``). Its 4
rows are matched to ``CODES_ORIGINAL`` by position, which was independently
verified (this script's registry comment) via polynomial identity against
``tests/extended_verification.py``'s ``HEADLINE_CODES``, not by label text.

Read-only: never modifies any ``results/threshold_simulation*.json`` file.

Example:
    uv run python scripts/build_ler_code_identity.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULT_SCHEMA_VERSION = "ler-code-identity-v1"
MANIFEST_PATH = Path("results/catalogue_manifest.json")
CONNECTIVITY_PATH = Path("results/catalogue_connectivity_audit.jsonl")
OUTPUT_PATH = Path("results/ler_code_identity.json")
REPLICA_FORMULA_VERSION = "ler_replica_v1"

# Every top-level raw source file, with the generator script/module attribute
# that produced it. Rows are matched to code specs by ``label`` text, except
# where noted -- see the module docstring for why ``threshold_simulation.json``
# needs a positional fallback instead.
SOURCE_REGISTRY = [
    {
        "source_path": "results/threshold_simulation_milp.json",
        "generator_path": "tests/threshold_simulation.py",
        "generator_attr": "CODES_MILP",
        "noise_model": "code_capacity_bit_flip",
    },
    {
        # main() builds `codes = CODES_CSS_BASELINE + CODES_PBB`.
        "source_path": "results/threshold_simulation_noncss.json",
        "generator_path": "tests/threshold_simulation_noncss.py",
        "generator_attr": ("CODES_CSS_BASELINE", "CODES_PBB"),
        "noise_model": "code_capacity_bit_flip",
    },
    {
        # main() runs CODES_CSS rows, then CODES_PBB rows, in that order.
        "source_path": "results/threshold_simulation_missing.json",
        "generator_path": "tests/threshold_simulation_missing.py",
        "generator_attr": ("CODES_CSS", "CODES_PBB"),
        "noise_model": "code_capacity_bit_flip",
    },
    {
        "source_path": "results/threshold_simulation_360_12_24.json",
        "generator_path": "tests/threshold_simulation_360_12_24.py",
        "generator_attr": "CODE",
        "noise_model": "code_capacity_bit_flip",
    },
    {
        # main() builds `codes = CODES_CSS_BASELINE + CODES_PBB`.
        "source_path": "results/threshold_simulation_depolarizing.json",
        "generator_path": "tests/threshold_simulation_independent_xz.py",
        "generator_attr": ("CODES_CSS_BASELINE", "CODES_PBB"),
        "noise_model": "depolarizing",
    },
    {
        "source_path": "results/threshold_simulation_360_12_20_depol.json",
        "generator_path": "tests/threshold_simulation_360_12_20_depol.py",
        "generator_attr": "CODE",
        "noise_model": "depolarizing",
    },
    {
        "source_path": "results/threshold_simulation_360_12_24_depol.json",
        "generator_path": "tests/threshold_simulation_360_12_24_depol.py",
        "generator_attr": "CODE",
        "noise_model": "depolarizing",
    },
    {
        # Pre-dates the --codes CLI flag added to tests/threshold_simulation.py;
        # its stored labels reflect since-superseded BP-OSD distance estimates
        # (e.g. "self-dual" / "<=22" / "<=24") rather than the current,
        # MILP-tightened label text. Matched by position, not label.
        "source_path": "results/threshold_simulation.json",
        "generator_path": "tests/threshold_simulation.py",
        "generator_attr": "CODES_ORIGINAL",
        "noise_model": "code_capacity_bit_flip",
        "match_by_position": True,
    },
]


def _load_generator_specs(generator_path: str, generator_attr: str | tuple[str, ...]) -> list[dict]:
    path = ROOT / generator_path
    module_name = f"_ler_identity_gen_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    attrs = (generator_attr,) if isinstance(generator_attr, str) else generator_attr
    specs: list[dict] = []
    for attr in attrs:
        value = getattr(module, attr)
        specs.extend([value] if isinstance(value, dict) else list(value))
    return specs


def _load_source_rows(source_path: str) -> list[dict]:
    data = json.loads((ROOT / source_path).read_bytes())
    return [data] if isinstance(data, dict) else list(data)


def _match_specs_to_rows(rows: list[dict], specs: list[dict], match_by_position: bool) -> list[dict]:
    if match_by_position:
        if len(rows) != len(specs):
            raise ValueError(
                f"positional match requires equal lengths: {len(rows)} rows vs {len(specs)} specs"
            )
        return specs
    by_label = {s["label"]: s for s in specs}
    matched = []
    for row in rows:
        label = row["label"]
        if label not in by_label:
            raise KeyError(f"no generator spec with label {label!r}")
        matched.append(by_label[label])
    return matched


def _family_and_digest(spec: dict) -> tuple[str, str]:
    from evaluation.pbb_code import build_pbb_code
    from evaluation.tanner_equivalence import canonical_digest, canonical_digest_noncss

    c_terms = spec.get("C_terms")
    d_terms = spec.get("D_terms")
    code = build_pbb_code(spec["ell"], spec["m"], spec["A_terms"], spec["B_terms"], c_terms, d_terms)
    if not c_terms and not d_terms:
        return "css", canonical_digest(code)
    return "pbb", canonical_digest_noncss(code)


def _curve_id(source_path: str, row_index: int) -> str:
    stem = Path(source_path).stem
    return f"{stem}:{row_index}"


def build_raw_curves(registry: list[dict]) -> tuple[dict, list[str]]:
    """Returns (raw_curves keyed by curve_id, ordered list of curve_ids)."""
    manifest = json.loads((ROOT / MANIFEST_PATH).read_bytes())
    digest_to_record = {r["canonical_digest"]: r for r in manifest["records"]}

    connectivity_digests: set[str] = set()
    with (ROOT / CONNECTIVITY_PATH).open() as f:
        for line in f:
            connectivity_digests.add(json.loads(line)["canonical_digest"])

    raw_curves: dict[str, dict] = {}
    curve_order: list[str] = []
    errors: list[str] = []

    for entry in registry:
        source_path = entry["source_path"]
        try:
            rows = _load_source_rows(source_path)
            specs = _load_generator_specs(entry["generator_path"], entry["generator_attr"])
            matched = _match_specs_to_rows(rows, specs, entry.get("match_by_position", False))
        except Exception as exc:  # noqa: BLE001 -- collect all failures, fail closed at the end
            errors.append(f"{source_path}: {type(exc).__name__}: {exc}")
            continue

        source_sha256 = hashlib.sha256((ROOT / source_path).read_bytes()).hexdigest()

        for row_index, (row, spec) in enumerate(zip(rows, matched)):
            curve_id = _curve_id(source_path, row_index)
            try:
                family, digest = _family_and_digest(spec)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{source_path}[{row_index}] ({row.get('label')}): {type(exc).__name__}: {exc}")
                continue

            if digest not in digest_to_record:
                errors.append(
                    f"{source_path}[{row_index}] ({row.get('label')}): digest {digest} "
                    f"not found in {MANIFEST_PATH}"
                )
                continue

            record = digest_to_record[digest]
            if record["family"] != family:
                errors.append(
                    f"{source_path}[{row_index}] ({row.get('label')}): family mismatch, "
                    f"computed {family} but manifest has {record['family']}"
                )
                continue

            connectivity_ref = digest if digest in connectivity_digests else None
            if connectivity_ref is None:
                errors.append(
                    f"{source_path}[{row_index}] ({row.get('label')}): digest {digest} "
                    f"not found in {CONNECTIVITY_PATH}"
                )
                continue

            raw_curves[curve_id] = {
                "source_path": source_path,
                "source_row_index": row_index,
                "source_sha256": source_sha256,
                "source_label": row.get("label"),
                "curve_id": curve_id,
                "manifest_digest": digest,
                "family": family,
                "noise_model": entry["noise_model"],
                "connectivity_digest_reference": connectivity_ref,
                "n_samples": len(row.get("error_rates", [])),
            }
            curve_order.append(curve_id)

    return raw_curves, curve_order, errors


def build_derived_curves(raw_curves: dict) -> dict:
    connectivity_by_digest = {}
    with (ROOT / CONNECTIVITY_PATH).open() as f:
        for line in f:
            row = json.loads(line)
            connectivity_by_digest[row["canonical_digest"]] = row

    derived: dict[str, dict] = {}
    for curve_id, raw in raw_curves.items():
        conn = connectivity_by_digest.get(raw["connectivity_digest_reference"])
        if conn is None or not conn.get("is_homogeneous_replica"):
            continue

        component_sizes = conn["component_sizes"]
        r = conn["n"] // component_sizes[0]
        derived_id = f"{curve_id}:base"
        derived[derived_id] = {
            "derived_curve_id": derived_id,
            "parent_curve_id": curve_id,
            "replica_multiplicity": r,
            "base_component_digest": conn["base_component_digest"],
            "formula_version": REPLICA_FORMULA_VERSION,
            "derived_from_replica": True,
            "note": (
                f"LER_base = 1 - (1 - LER_replica)^(1/{r}); derived for comparison "
                "only, never simulated directly."
            ),
        }
    return derived


def build_identity() -> tuple[dict | None, list[str], list[str]]:
    """The identity document, the raw curve order and the join errors. The
    document is None when any row could not be joined. Writes nothing, so
    the reconciliation gate can rebuild it and compare."""
    raw_curves, curve_order, errors = build_raw_curves(SOURCE_REGISTRY)
    if errors:
        return None, curve_order, errors
    derived_curves = build_derived_curves(raw_curves)
    output = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "raw_curve_count": len(raw_curves),
        "derived_curve_count": len(derived_curves),
        "raw_curves": raw_curves,
        "derived_curves": derived_curves,
    }
    return output, curve_order, errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / OUTPUT_PATH))
    args = parser.parse_args()

    output, curve_order, errors = build_identity()

    if errors:
        print(f"FAIL: {len(errors)} row(s) could not be joined:")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)

    raw_curves = output["raw_curves"]
    Path(args.output).write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")

    print(f"Joined {len(raw_curves)} raw curves across {len(SOURCE_REGISTRY)} source files")
    print(f"Derived {output['derived_curve_count']} base-code curves from homogeneous replicas")
    for curve_id in curve_order:
        raw = raw_curves[curve_id]
        print(f"  {curve_id:45s} -> {raw['family']} {raw['manifest_digest'][:16]}  ({raw['noise_model']})")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()

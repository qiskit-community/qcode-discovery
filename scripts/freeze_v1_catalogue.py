"""One-time migration entry point: freeze the v1 catalogue state.

Bootstrap migration of the generated catalogues. This is the *sole* place that (a) invokes the CSS TeX parser
and (b) reads the published PBB TeX for its printed class labels, before
any FOM- or table-order-driven recomputation happens downstream. It must
run before any catalogue TeX changes.

Writes three artifacts:

- ``results/css_catalog_universe.json`` (via the existing CSS parser,
  errata applied) -- thereafter an **immutable bootstrap seed**.
- ``results/css_label_map_v1.json`` -- one ``{n, digest, label}`` record per
  distinct BLISS class (99), reconciling all 225 CSS representations: every
  representation's printed ``Cl.`` label must agree with every other
  representation sharing its canonical digest, or the freeze fails closed.
- ``results/pbb_label_map_v1.json`` -- one ``{n, digest, label}`` record per
  PBB row parsed directly from the published PBB TeX (368), fails closed on
  any duplicate digest (the published catalogue is one row per class).

Labels here always come from what is *already printed* in the published TeX.
This script never calls ``assign_class_labels`` (see
``tests/generate_pbb_catalog_rows.py``) or otherwise reconstructs a label
from a fresh sort -- doing so would silently redefine which class each
letter/number refers to.

Usage:
    uv run python scripts/freeze_v1_catalogue.py --freeze  # one-time; refuses if outputs exist
    uv run python scripts/freeze_v1_catalogue.py --check   # verify against the pinned v1 blobs
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from evaluation.bb_code import build_bb_code
from evaluation.pbb_code import build_pbb_code
from evaluation.tanner_equivalence import canonical_digest, canonical_digest_noncss
from tests.parse_css_catalog_tables import (
    KNOWN_ERRATA,
    LABEL_ERRATA,
    OUTPUT_PATH as CSS_UNIVERSE_PATH,
    TEX_PATH as CSS_TEX_PATH,
    load_css_catalog_tex,
    parse_poly,
)

PBB_TEX_PATH = Path("paper/2606.02418/pbb_catalog_tables.tex")
BOOTSTRAP_OUTPUT = Path("results/catalogue_bootstrap_v1.json")
CSS_LABEL_MAP_OUTPUT = Path("results/css_label_map_v1.json")
PBB_LABEL_MAP_OUTPUT = Path("results/pbb_label_map_v1.json")

EXPECTED_CSS_REPRESENTATIONS = 225
EXPECTED_CSS_CLASSES = 99
EXPECTED_PBB_CLASSES = 368

PBB_ROW_RE = re.compile(r"^\d+$")
POLY_CELL_RE = re.compile(r"\$(.+?)\$")
LM_RE = re.compile(r"\((\d+),(\d+)\)")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def _pbb_poly_cell(cell: str) -> list[tuple[int, int]]:
    match = POLY_CELL_RE.search(cell)
    if not match:
        raise ValueError(f"could not parse polynomial from {cell!r}")
    latex = match.group(1)
    if latex == "0":
        return []
    return parse_poly(latex)


def parse_pbb_tex(tex_path: Path = PBB_TEX_PATH) -> list[dict]:
    """Parse the published non-CSS PBB catalog TeX into per-row dicts.

    Each row is a distinct verified PBB class (the published table is
    already deduplicated to one row per BLISS-distinct code); labels are
    the printed ``Cl.`` integers, scoped per block length ``n`` exactly as
    ``tests/generate_pbb_catalog_rows.py`` assigned them when the table was
    generated -- this function only reads them back, never recomputes them.
    """
    rows = []
    for line in tex_path.read_text().splitlines():
        line = line.strip()
        if not line.endswith("\\\\"):
            continue
        line = line[:-2].strip()
        parts = [p.strip() for p in line.split("&")]
        if len(parts) != 9:
            continue
        cl_raw = parts[0]
        if not PBB_ROW_RE.fullmatch(cl_raw):
            continue  # header row ("Cl.\ & ...") or anything non-numeric

        lm_match = LM_RE.search(parts[1])
        if not lm_match:
            raise ValueError(f"could not parse (ell,m) from {parts[1]!r} in {line!r}")
        ell, m = int(lm_match.group(1)), int(lm_match.group(2))

        A = _pbb_poly_cell(parts[2])
        B = _pbb_poly_cell(parts[3])
        C = _pbb_poly_cell(parts[4])
        D = _pbb_poly_cell(parts[5])
        k = int(parts[6])
        d_cell = parts[7]
        is_upper_bound = "\\leq" in d_cell
        d = int(re.sub(r"\$|\\leq", "", d_cell).strip())
        fom = float(re.sub(r"\$|\\leq", "", parts[8]).strip())

        rows.append(
            {
                "cl": cl_raw,
                "ell": ell,
                "m": m,
                "A": A,
                "B": B,
                "C": C,
                "D": D,
                "n": 2 * ell * m,
                "k": k,
                "d": d,
                "d_is_upper_bound": is_upper_bound,
                "fom": fom,
            }
        )
    return rows


def build_css_label_map(css_rows: list[dict]) -> list[dict]:
    """Reconcile all CSS representations to their BLISS class digests.

    Fails closed if two representations sharing a digest carry different
    printed ``Cl.`` labels (a real data inconsistency, not expected here).
    """
    by_digest: dict[str, dict] = {}
    for row in css_rows:
        code = build_bb_code(row["ell"], row["m"], row["A"], row["B"])
        digest = canonical_digest(code)
        entry = by_digest.setdefault(
            digest, {"n": row["n"], "digest": digest, "label": row["cl"], "table": row["table"]}
        )
        if entry["label"] != row["cl"] or entry["n"] != row["n"] or entry["table"] != row["table"]:
            raise ValueError(
                f"CSS digest {digest[:12]} reconciles inconsistently: "
                f"{entry} vs row cl={row['cl']!r} n={row['n']} table={row['table']!r}"
            )
    return sorted(by_digest.values(), key=lambda r: r["digest"])


def build_pbb_label_map(pbb_rows: list[dict]) -> list[dict]:
    """One record per PBB row; fails closed on any duplicate digest."""
    by_digest: dict[str, dict] = {}
    for row in pbb_rows:
        code = build_pbb_code(row["ell"], row["m"], row["A"], row["B"], row["C"], row["D"])
        digest = canonical_digest_noncss(code)
        if digest in by_digest:
            raise ValueError(
                f"PBB digest {digest[:12]} appears twice: "
                f"{by_digest[digest]} vs cl={row['cl']!r} n={row['n']}"
            )
        by_digest[digest] = {"n": row["n"], "digest": digest, "label": row["cl"]}
    return sorted(by_digest.values(), key=lambda r: r["digest"])


def build_bootstrap_record(
    css_rows: list[dict], css_label_map: list[dict], pbb_rows: list[dict], pbb_label_map: list[dict]
) -> dict:
    freeze_script_path = Path(__file__)
    parser_path = REPO_ROOT / "tests" / "parse_css_catalog_tables.py"
    css_universe_bytes = json.dumps(css_rows, indent=2).encode()

    return {
        "schema_version": "catalogue-bootstrap-v1",
        "generated_by": "scripts/freeze_v1_catalogue.py",
        "pinned_git_commit_id": _git("rev-parse", "HEAD"),
        "sources": {
            "css_tex": {
                "path": str(CSS_TEX_PATH),
                "sha256": _sha256_file(REPO_ROOT / CSS_TEX_PATH),
                "git_blob_id": _git("hash-object", str(CSS_TEX_PATH)),
            },
            "pbb_tex": {
                "path": str(PBB_TEX_PATH),
                "sha256": _sha256_file(REPO_ROOT / PBB_TEX_PATH),
                "git_blob_id": _git("hash-object", str(PBB_TEX_PATH)),
            },
        },
        "scripts": {
            "css_parser": {"path": "tests/parse_css_catalog_tables.py", "sha256": _sha256_file(parser_path)},
            "freeze_script": {"path": "scripts/freeze_v1_catalogue.py", "sha256": _sha256_bytes(freeze_script_path.read_bytes())},
        },
        "css_universe": {
            "path": str(CSS_UNIVERSE_PATH),
            "sha256": _sha256_bytes(css_universe_bytes),
            "representation_count": len(css_rows),
            "class_count": len(css_label_map),
        },
        "pbb_universe": {
            "representation_count": len(pbb_rows),
            "class_count": len(pbb_label_map),
        },
        "corrections": {
            "css_known_errata": {f"{k[0]}|{k[1]}": v for k, v in KNOWN_ERRATA.items()},
            "css_label_errata": {
                f"{k[0]}|{k[1]}|A={k[2]}|B={k[3]}": v for k, v in LABEL_ERRATA.items()
            },
        },
        "assertions": {
            "css_representations": EXPECTED_CSS_REPRESENTATIONS,
            "css_classes": EXPECTED_CSS_CLASSES,
            "pbb_classes": EXPECTED_PBB_CLASSES,
        },
    }


def _git_blob_bytes(object_name: str) -> bytes:
    """Raw blob bytes (``_git`` decodes and strips, so cannot round-trip a blob)."""
    return subprocess.run(
        ["git", "cat-file", "blob", object_name], cwd=REPO_ROOT, capture_output=True, check=True
    ).stdout


def _parse_and_reconcile(css_tex: Path, pbb_tex: Path):
    """Parse both TeX sources and build both label maps, with the count gates."""
    css_rows = load_css_catalog_tex(css_tex, apply_errata=True)
    if len(css_rows) != EXPECTED_CSS_REPRESENTATIONS:
        raise ValueError(
            f"expected {EXPECTED_CSS_REPRESENTATIONS} CSS representations, got {len(css_rows)}"
        )

    css_label_map = build_css_label_map(css_rows)
    if len(css_label_map) != EXPECTED_CSS_CLASSES:
        raise ValueError(
            f"expected {EXPECTED_CSS_CLASSES} distinct CSS BLISS classes, got {len(css_label_map)}"
        )

    pbb_rows = parse_pbb_tex(pbb_tex)
    if len(pbb_rows) != EXPECTED_PBB_CLASSES:
        raise ValueError(
            f"expected {EXPECTED_PBB_CLASSES} PBB rows, got {len(pbb_rows)}"
        )

    pbb_label_map = build_pbb_label_map(pbb_rows)
    if len(pbb_label_map) != EXPECTED_PBB_CLASSES:
        raise ValueError(
            f"expected {EXPECTED_PBB_CLASSES} distinct PBB BLISS classes, got {len(pbb_label_map)} "
            "(duplicate digest among published PBB rows)"
        )

    print(f"CSS: {len(css_rows)} representations -> {len(css_label_map)} classes [OK]")
    print(f"PBB: {len(pbb_rows)} rows -> {len(pbb_label_map)} classes [OK]")
    n_relabeled = sum(1 for c in css_rows if c.get("label_corrected"))
    n_corrected = sum(1 for c in css_rows if c.get("erratum_corrected"))
    print(f"  guarded corrections applied: {n_corrected} polynomial erratum, {n_relabeled} label erratum")
    return css_rows, css_label_map, pbb_rows, pbb_label_map


def check(root: Path = REPO_ROOT) -> list[str]:
    """Verify the committed freeze against the *pinned* v1 TeX blobs.

    Never reads the working-tree TeX (it is the regenerated WS5 render, not
    the 12-column v1 source). Regenerates the CSS universe and both label
    maps in memory and compares them byte-for-byte with the committed files.
    Gates on the parser hash (an input to the regeneration) but not on the
    freeze script's own recorded hash, which is provenance only. Returns the
    list of failures.
    """
    import tempfile

    failures: list[str] = []
    bootstrap = json.loads((root / BOOTSTRAP_OUTPUT).read_text())
    commit = bootstrap["pinned_git_commit_id"]

    with tempfile.TemporaryDirectory() as tmp:
        tex_paths = {}
        for key, src in bootstrap["sources"].items():
            raw = _git_blob_bytes(src["git_blob_id"])
            if _sha256_bytes(raw) != src["sha256"]:
                failures.append(f"{key}: blob {src['git_blob_id']} sha256 != recorded sha256")
            pinned_blob = _git("rev-parse", f"{commit}:{src['path']}")
            if pinned_blob != src["git_blob_id"]:
                failures.append(f"{key}: {commit[:12]}:{src['path']} is blob {pinned_blob}, "
                                f"recorded {src['git_blob_id']}")
            tex_paths[key] = Path(tmp) / Path(src["path"]).name
            tex_paths[key].write_bytes(raw)

        parser_rec = bootstrap["scripts"]["css_parser"]
        if _sha256_file(root / parser_rec["path"]) != parser_rec["sha256"]:
            failures.append(f"css parser {parser_rec['path']} changed since the freeze")

        css_rows, css_label_map, _, pbb_label_map = _parse_and_reconcile(
            tex_paths["css_tex"], tex_paths["pbb_tex"])

    expected = {
        bootstrap["css_universe"]["path"]: json.dumps(css_rows, indent=2).encode(),
        str(CSS_LABEL_MAP_OUTPUT): json.dumps(css_label_map, indent=2).encode(),
        str(PBB_LABEL_MAP_OUTPUT): json.dumps(pbb_label_map, indent=2).encode(),
    }
    if _sha256_bytes(expected[bootstrap["css_universe"]["path"]]) != bootstrap["css_universe"]["sha256"]:
        failures.append("regenerated CSS universe sha256 != bootstrap css_universe.sha256")
    for rel, data in expected.items():
        path = root / rel
        if not path.exists():
            failures.append(f"{rel}: missing (partial snapshot)")
        elif path.read_bytes() != data:
            failures.append(f"{rel}: committed bytes != regeneration from the pinned blobs")
    for rel, count in ((str(CSS_LABEL_MAP_OUTPUT), EXPECTED_CSS_CLASSES),
                       (str(PBB_LABEL_MAP_OUTPUT), EXPECTED_PBB_CLASSES)):
        if (root / rel).exists() and len(json.loads((root / rel).read_text())) != count:
            failures.append(f"{rel}: expected {count} records")
    return failures


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true",
                      help="One-time migration: write the snapshot; refuses if any output exists.")
    mode.add_argument("--check", action="store_true",
                      help="Verify the committed snapshot against the pinned v1 Git blobs; writes nothing.")
    args = parser.parse_args()

    if args.check:
        failures = check()
        for f in failures:
            print(f"FAIL: {f}")
        if failures:
            sys.exit(1)
        print("freeze check: committed v1 snapshot matches the pinned blobs [OK]")
        return

    outputs = [CSS_UNIVERSE_PATH, CSS_LABEL_MAP_OUTPUT, PBB_LABEL_MAP_OUTPUT, BOOTSTRAP_OUTPUT]
    existing = [str(p) for p in outputs if (REPO_ROOT / p).exists()]
    if existing:
        sys.exit(f"refusing to --freeze: snapshot already exists ({', '.join(existing)}); "
                 f"the v1 freeze is one-time and immutable -- use --check")

    css_rows, css_label_map, pbb_rows, pbb_label_map = _parse_and_reconcile(CSS_TEX_PATH, PBB_TEX_PATH)

    CSS_UNIVERSE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CSS_UNIVERSE_PATH, "w") as f:
        json.dump(css_rows, f, indent=2)

    with open(CSS_LABEL_MAP_OUTPUT, "w") as f:
        json.dump(css_label_map, f, indent=2)

    with open(PBB_LABEL_MAP_OUTPUT, "w") as f:
        json.dump(pbb_label_map, f, indent=2)

    bootstrap = build_bootstrap_record(css_rows, css_label_map, pbb_rows, pbb_label_map)
    with open(BOOTSTRAP_OUTPUT, "w") as f:
        json.dump(bootstrap, f, indent=2)

    print(f"\nWrote {CSS_UNIVERSE_PATH}, {CSS_LABEL_MAP_OUTPUT}, {PBB_LABEL_MAP_OUTPUT}, {BOOTSTRAP_OUTPUT}")


if __name__ == "__main__":
    main()

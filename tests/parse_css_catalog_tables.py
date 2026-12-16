"""Parse the CURRENT CSS catalog tables directly out of the paper LaTeX.

Migration-only utility as of ``scripts/freeze_v1_catalogue.py`` (bootstrap
migration of the generated catalogues): the freeze script is now the sole caller of
``load_css_catalog_tex``. ``results/css_catalog_universe.json`` is an
immutable bootstrap seed from here on -- do not add a new live caller of
this parser; downstream code reads the frozen JSON/label-map artifacts
instead.

Supersedes ``results/ilp_catalog.json`` and ``tests/ilp_catalog.py``'s
parser, both of which target an obsolete column layout (``(ell,m)`` in
column 0) that predates the ``Cl.`` (BLISS class label) column added later.
Running the old ``parse_table_row`` against the current
``paper/2606.02418/css_catalog_tables.tex`` silently returns zero rows.

Also supersedes ``tests/paper_equivalence_check.py``'s hardcoded
``PAPER_CODES_144/288/360`` lists, which were committed in the very first
public-release commit and have never been regenerated since: they total
154 representations / 52 BLISS classes, versus the current tex's 225
representations / 99 distinct codes (confirmed via ``git log --follow`` --
the tex already had 225 rows as of commit d528575, months before
``paper_equivalence_check.py`` was written with the smaller, stale set).

Current column layout (12 columns, `&`-separated, `\\\\`-terminated)::

    Cl. & $(\\ell,m)$ & $A(x,y)$ & $B(x,y)$ & $k$ & $d$ & $\\FOM$
        & $d_{OSD_0}$ & $d_{CS/sp}$ & $d_{CS/ms}$ & Pat. & Camp.

- ``Cl.`` may carry a trailing marker: ``$^\\dagger$`` (untrusted,
  d/sqrt(n) > 1.2, n=360 table only) or ``$'$`` (Campaign-4 rediscovery
  label, n=360 table only). Both are stripped into separate boolean/str
  fields; the bare label is kept as ``cl`` for cross-table BLISS-class
  bookkeeping (note: labels are only unique *within* a table -- "A" in
  the n=144 table is unrelated to "A" in the n=288 table).
- ``Camp.`` may be a comma-separated list (e.g. ``E,A``) when a
  representation belongs to more than one campaign's rediscovery lineage.
- ``d`` and ``FOM`` are already the paper's authoritative MILP-exact (or,
  for classes U/V in the n=360 table, tighter-BP-OSD-than-MILP-incumbent)
  values -- no re-computation via ILP is needed, unlike the old
  ``ilp_catalog.py`` pipeline which derived d from the BP-OSD column.
- Decoder columns (``d_OSD0``, ``d_CS/sp``, ``d_CS/ms``) may be wrapped in
  ``\\textbf{...}`` when they match the MILP distance; the bold markup is
  stripped and recorded separately as ``*_matched_milp`` booleans.

Usage:
    uv run python tests/parse_css_catalog_tables.py
    uv run python tests/parse_css_catalog_tables.py --check-only  # no file write
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

TEX_PATH = Path("paper/2606.02418/css_catalog_tables.tex")
OUTPUT_PATH = Path("results/css_catalog_universe.json")

TABLE_LABELS = {"n=144": "tab:cat144", "n=288": "tab:cat288", "n=360": "tab:cat360"}


def parse_poly(latex_str: str) -> list[tuple[int, int]]:
    """Parse a LaTeX polynomial like '1{+}y^{2}{+}x^{4}{+}x^{3}y^{2}'."""
    terms = latex_str.strip().split("{+}")
    result = []
    for term in terms:
        term = term.strip()
        if term == "1":
            result.append((0, 0))
            continue

        x_exp = 0
        xm = re.search(r"x\^\{(\d+)\}", term)
        if xm:
            x_exp = int(xm.group(1))
        elif "x" in term:
            x_exp = 1

        y_exp = 0
        ym = re.search(r"y\^\{(\d+)\}", term)
        if ym:
            y_exp = int(ym.group(1))
        elif "y" in term:
            y_exp = 1

        result.append((x_exp, y_exp))
    return result


def _strip_bold(cell: str) -> tuple[int, bool]:
    """Return (value, matched_milp) for a decoder-bound column cell."""
    cell = cell.strip()
    m = re.match(r"\\textbf\{(\d+)\}$", cell)
    if m:
        return int(m.group(1)), True
    return int(cell), False


def parse_table_row(line: str, table: str) -> dict | None:
    line = line.replace("\\\\", "").strip()
    if not line or line.startswith("%"):
        return None
    if any(kw in line for kw in ("midrule", "toprule", "bottomrule")):
        return None

    parts = [p.strip() for p in line.split("&")]
    if len(parts) != 12:
        raise ValueError(f"expected 12 columns, got {len(parts)}: {line!r}")

    cl_raw = parts[0]
    untrusted = "\\dagger" in cl_raw
    campaign4_primed = "$'$" in cl_raw or cl_raw.endswith("'")
    cl = re.sub(r"\$\^?\\dagger\$|\$'\$", "", cl_raw).strip()

    lm_match = re.search(r"\((\d+),(\d+)\)", parts[1])
    if not lm_match:
        raise ValueError(f"could not parse (ell,m) from {parts[1]!r} in line {line!r}")
    ell, m = int(lm_match.group(1)), int(lm_match.group(2))

    a_match = re.search(r"\$(.+?)\$", parts[2])
    b_match = re.search(r"\$(.+?)\$", parts[3])
    if not a_match or not b_match:
        raise ValueError(f"could not parse A/B polynomials from line {line!r}")
    A = parse_poly(a_match.group(1))
    B = parse_poly(b_match.group(1))

    k = int(parts[4])
    d = int(parts[5])
    fom = float(parts[6])

    d_osd0, osd0_matched = _strip_bold(parts[7])
    d_cs_sp, cs_sp_matched = _strip_bold(parts[8])
    d_cs_ms, cs_ms_matched = _strip_bold(parts[9])

    pattern = parts[10].strip()
    campaigns = [c.strip() for c in parts[11].split(",")]

    n_expected = 2 * ell * m
    return {
        "table": table,
        "cl": cl,
        "untrusted": untrusted,
        "campaign4_primed": campaign4_primed,
        "ell": ell,
        "m": m,
        "A": A,
        "B": B,
        "n": n_expected,
        "k": k,
        "d": d,
        "fom": fom,
        "d_osd0": d_osd0,
        "d_osd0_matched_milp": osd0_matched,
        "d_cs_sp": d_cs_sp,
        "d_cs_sp_matched_milp": cs_sp_matched,
        "d_cs_ms": d_cs_ms,
        "d_cs_ms_matched_milp": cs_ms_matched,
        "pattern": pattern,
        "campaigns": campaigns,
    }


def extract_table(tex_lines: list[str], table: str, label: str) -> list[dict]:
    codes = []
    in_table = False
    found_label = False
    for line in tex_lines:
        if f"\\label{{{label}}}" in line:
            found_label = True
        if found_label and "\\midrule" in line:
            in_table = True
            continue
        if in_table and "\\bottomrule" in line:
            break
        if in_table:
            parsed = parse_table_row(line, table)
            if parsed:
                codes.append(parsed)
    return codes


# Known, verified data-entry errata in the published tex tables (found via the
# BLISS-hash-vs-Cl.-label reconciliation checkpoint of the bootstrap
# migration). Each entry replaces one row's
# printed A/B polynomial with the correct one, sourced from an independent,
# already-published record (here: the MILP-exact-verified Campaign-4 pool),
# and is only applied when the row's own printed (table, cl, k, d) still
# match what was true when this was diagnosed -- if the tex changes, the
# correction stops applying and load_css_catalog_tex() raises instead of
# silently drifting.
#
# n=288 Cl.='e': printed with A/B byte-identical to Cl.='f' (k=40 claimed,
# but build_bb_code(16,9,A,B) with the printed 'e' polynomial gives k=36,
# matching 'f' -- i.e. 'e' was overwritten by 'f' during table assembly).
# The true polynomial was recovered from results/campaign4_milp_verified.jsonl:
# A=1+x^2+y^4+x^2y^4, B=1+x^4+y^8+x^4y^2 gives (ell,m)=(16,9), k=40, d=8
# (MILP-exact), FOM=8.89 -- matching the tex's claimed k/d/FOM for 'e' exactly,
# and its BLISS hash matches neither 'e' nor 'f' nor any other row in the
# universe (a genuinely missing 99th class, not a fresh duplicate).
KNOWN_ERRATA = {
    ("n=288", "e"): {
        "expect": {"k": 40, "d": 8},
        "A": [(0, 0), (2, 0), (0, 4), (2, 4)],
        "B": [(0, 0), (4, 0), (0, 8), (4, 2)],
        "source": "results/campaign4_milp_verified.jsonl (MILP-exact, "
                   "d_x=d_z=8, 80/80 logicals proven optimal)",
    },
}

# n=360 Cl.='P' row printed with A=1+y^5+y^7, B=1+x^5+x^10 (ell,m)=(15,12):
# its BLISS canonical_digest (evaluation.tanner_equivalence, over
# build_bb_code(15,12,A,B)) is byte-identical to the four genuine Cl.='O'
# rows in the same table (A in {1+y^2+y^7, 1+y+y^2, 1+y+y^11, 1+y^5+y^10},
# same fixed B=1+x^5+x^10) and distinct from the other five Cl.='P' rows'
# digest. So this one representation is a printed mislabel -- it belongs to
# class O, not P -- not a broader O/P reconciliation (every other O and P
# row clusters under its printed label). Verified by direct BLISS digest
# computation over all ten O/P rows in the n=360 UV/(15,12)/k=40/d=2 family.
LABEL_ERRATA = {
    ("n=360", "P", ((0, 0), (0, 5), (0, 7)), ((0, 0), (5, 0), (10, 0))): {
        "expect": {"k": 40, "d": 2},
        "correct_cl": "O",
        "source": "BLISS canonical_digest match against the table's other "
                   "Cl.='O' rows (evaluation.tanner_equivalence).",
    },
}


def apply_known_errata(codes: list[dict]) -> list[dict]:
    for c in codes:
        key = (c["table"], c["cl"])
        fix = KNOWN_ERRATA.get(key)
        if fix is not None:
            if c["k"] != fix["expect"]["k"] or c["d"] != fix["expect"]["d"]:
                raise ValueError(
                    f"KNOWN_ERRATA for {key} no longer matches the tex "
                    f"(expected k={fix['expect']['k']}, d={fix['expect']['d']}; "
                    f"got k={c['k']}, d={c['d']}) -- re-diagnose before applying."
                )
            c["A"], c["B"] = fix["A"], fix["B"]
            c["erratum_corrected"] = fix["source"]

        label_key = (c["table"], c["cl"], tuple(map(tuple, c["A"])), tuple(map(tuple, c["B"])))
        label_fix = LABEL_ERRATA.get(label_key)
        if label_fix is not None:
            if c["k"] != label_fix["expect"]["k"] or c["d"] != label_fix["expect"]["d"]:
                raise ValueError(
                    f"LABEL_ERRATA for {label_key} no longer matches the tex "
                    f"(expected k={label_fix['expect']['k']}, d={label_fix['expect']['d']}; "
                    f"got k={c['k']}, d={c['d']}) -- re-diagnose before applying."
                )
            c["cl_printed"] = c["cl"]
            c["cl"] = label_fix["correct_cl"]
            c["label_corrected"] = label_fix["source"]
    return codes


def load_css_catalog_tex(tex_path: Path = TEX_PATH, *, apply_errata: bool = True) -> list[dict]:
    tex_lines = tex_path.read_text().splitlines(keepends=True)
    all_codes = []
    for table, label in TABLE_LABELS.items():
        rows = extract_table(tex_lines, table, label)
        all_codes.extend(rows)
    if apply_errata:
        all_codes = apply_known_errata(all_codes)
    return all_codes


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Parse and report; don't write output.")
    parser.add_argument("--tex", default=str(TEX_PATH))
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    parser.add_argument(
        "--no-errata", action="store_true",
        help="Skip KNOWN_ERRATA corrections; emit the tex's printed polynomials "
             "verbatim, including the known n=288 Cl.='e' duplicate-polynomial bug.",
    )
    args = parser.parse_args()

    codes = load_css_catalog_tex(Path(args.tex), apply_errata=not args.no_errata)
    n_corrected = sum(1 for c in codes if c.get("erratum_corrected"))
    n_relabeled = sum(1 for c in codes if c.get("label_corrected"))

    by_table: dict[str, list[dict]] = {}
    for c in codes:
        by_table.setdefault(c["table"], []).append(c)

    print(f"Parsed {len(codes)} total CSS catalog representations from {args.tex}")
    if n_corrected:
        print(f"  ({n_corrected} row(s) corrected via KNOWN_ERRATA -- see module docstring/dict)")
    if n_relabeled:
        print(f"  ({n_relabeled} row(s) relabeled via LABEL_ERRATA -- see module docstring/dict)")
    for table, rows in by_table.items():
        distinct_labels = len(set(r["cl"] for r in rows))
        n_check = {r["n"] for r in rows}
        print(f"  {table}: {len(rows)} representations, {distinct_labels} distinct Cl. labels, n={n_check}")

    expected_total = {"n=144": 50, "n=288": 98, "n=360": 77}
    for table, expected in expected_total.items():
        got = len(by_table.get(table, []))
        status = "OK" if got == expected else "MISMATCH"
        print(f"  sanity check {table}: expected {expected} rows, parsed {got} [{status}]")

    if args.check_only:
        return

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(codes, f, indent=2)
    print(f"\nWrote {len(codes)} rows to {args.output}")


if __name__ == "__main__":
    main()

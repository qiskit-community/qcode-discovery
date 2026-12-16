#!/usr/bin/env python3
"""Compile paper.pdf and supplemental.pdf with tectonic at a pinned date.

tectonic output is byte-deterministic when SOURCE_DATE_EPOCH and the build
timezone are pinned, so the committed PDFs are a pure function of the TeX
sources, the rendered tables and the figures. The pinned epoch fixes the PDF
timestamps and the date that \\today prints in the committed PDFs; the .tex
files keep \\date{\\today}, so arXiv still prints its own date.

reconcile_publication_artifacts.py compiles both files again with
``compile_pdfs`` and requires the committed PDFs to be byte-identical.

Usage:
    uv run python scripts/compile_paper_pdfs.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = REPO_ROOT / "paper" / "2606.02418"
TEX_FILES = ("paper.tex", "supplemental.tex")

# 2026-10-09 00:00:00 UTC.
SOURCE_DATE_EPOCH = "1791504000"
BUILD_TIMEZONE = "UTC"


class CompileError(RuntimeError):
    pass


def _undefined_reference_warnings(log_text: str) -> list[str]:
    """Undefined-reference/citation warning paragraphs from a TeX log.

    Tectonic exits successfully when LaTeX leaves ``\\ref`` or ``\\cite``
    unresolved. Warning paragraphs may wrap across physical log lines, so
    collapse each blank-line-delimited paragraph before matching. Other
    warnings (overfull boxes, rerun notices, and so on) remain non-fatal.
    """
    problems = []
    for paragraph in re.split(r"\n\s*\n", log_text):
        warning = " ".join(paragraph.split())
        lower = warning.lower()
        if "warning:" not in lower:
            continue
        if re.search(
            r"(?:\b(?:references?|citations?)\b.*\bundefined\b|"
            r"\bundefined\b.*\b(?:references?|citations?)\b)",
            lower,
        ):
            problems.append(warning)
    return problems


def tectonic_version() -> str | None:
    tectonic = shutil.which("tectonic")
    if tectonic is None:
        return None
    return subprocess.run([tectonic, "--version"], check=True, capture_output=True, text=True).stdout.strip()


def compile_pdfs(out_dir: Path) -> dict[str, Path]:
    """Compile each TEX_FILES entry into out_dir. Returns {pdf name: path}.
    Raises CompileError if tectonic is missing, a compile fails, its retained
    log is missing, or references/citations remain undefined."""
    tectonic = shutil.which("tectonic")
    if tectonic is None:
        raise CompileError("tectonic is not on PATH")
    # TeX converts SOURCE_DATE_EPOCH to the date used by \today in the local
    # timezone. Pin UTC as well, otherwise the same epoch renders October 8 in
    # negative UTC offsets and October 9 in UTC/positive offsets.
    env = dict(os.environ, SOURCE_DATE_EPOCH=SOURCE_DATE_EPOCH, TZ=BUILD_TIMEZONE)
    pdfs = {}
    for tex in TEX_FILES:
        result = subprocess.run(
            [tectonic, "-X", "compile", "--keep-logs", tex, "-o", str(out_dir)],
            cwd=PAPER_DIR, env=env, capture_output=True, text=True,
        )
        stem = Path(tex).stem
        pdf = out_dir / f"{stem}.pdf"
        log = out_dir / f"{stem}.log"
        if result.returncode != 0 or not pdf.exists():
            diagnostics = (result.stderr or result.stdout)[-2000:]
            raise CompileError(f"tectonic failed on {tex} (exit {result.returncode}): {diagnostics}")
        if not log.exists():
            raise CompileError(f"tectonic did not retain a log for {tex}")
        undefined = _undefined_reference_warnings(log.read_text(errors="replace"))
        if undefined:
            details = "\n".join(undefined[:5])
            raise CompileError(f"tectonic left undefined references/citations in {tex}:\n{details}")
        pdfs[pdf.name] = pdf
    return pdfs


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for name, pdf in compile_pdfs(Path(tmp)).items():
            shutil.copyfile(pdf, PAPER_DIR / name)
            print(f"Wrote {PAPER_DIR / name}")
    print(f"{tectonic_version()}, SOURCE_DATE_EPOCH={SOURCE_DATE_EPOCH}, TZ={BUILD_TIMEZONE}")


if __name__ == "__main__":
    main()

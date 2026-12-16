"""Shared pytest configuration.

Tests marked ``paper_v2`` check the revised arXiv:2606.02418 manuscript
(paper.tex, supplemental.tex, the committed PDFs and the figure scripts under
paper/2606.02418/figures/) against the catalogue artifacts in results/. Until
that revision is published in this repository, paper/2606.02418 holds the
published v1 sources, and these tests are skipped. They run again with no
code change once the revised sources land.
"""

from __future__ import annotations

from pathlib import Path

import pytest

PAPER_DIR = Path(__file__).resolve().parent.parent / "paper" / "2606.02418"


def paper_v2_present() -> bool:
    """True when paper/2606.02418 holds the revised manuscript: the
    connectivity appendix exists and both figure scripts read the v2
    catalogue artifacts."""
    try:
        tex = (PAPER_DIR / "paper.tex").read_text()
        ler = (PAPER_DIR / "figures" / "fig_ler_curves.py").read_text()
        pareto = (PAPER_DIR / "figures" / "plot_pareto_frontier.py").read_text()
    except OSError:
        return False
    return (
        r"\label{app:connectivity}" in tex
        and "ler_code_identity" in ler
        and "catalogue_manifest" in pareto
    )


def pytest_configure(config):
    # Registered here, not in pyproject.toml: the weight-5 publication
    # manifest pins pyproject.toml's exact bytes.
    config.addinivalue_line(
        "markers",
        "paper_v2: checks the revised arXiv:2606.02418 sources; skipped while "
        "paper/2606.02418 holds v1 (see tests/conftest.py)",
    )


def pytest_collection_modifyitems(config, items):
    if paper_v2_present():
        return
    skip = pytest.mark.skip(
        reason="needs the revised arXiv:2606.02418 sources; paper/2606.02418 still holds v1"
    )
    for item in items:
        if "paper_v2" in item.keywords:
            item.add_marker(skip)

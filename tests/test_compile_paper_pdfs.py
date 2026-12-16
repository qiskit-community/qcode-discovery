"""Focused tests for the deterministic paper-PDF compiler."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "compile_paper_pdfs", REPO_ROOT / "scripts" / "compile_paper_pdfs.py"
)
cpp = importlib.util.module_from_spec(_spec)
sys.modules["compile_paper_pdfs"] = cpp
_spec.loader.exec_module(cpp)


@pytest.mark.parametrize(
    "warning",
    [
        """LaTeX Warning: Reference `sec:missing' on page 1
        undefined on input line 7.""",
        """Package natbib Warning: Citation `missing-paper' on page 1
        undefined on input line 8.""",
        "LaTeX Warning: There were undefined references.",
        "LaTeX Warning: There were undefined citations.",
    ],
)
def test_undefined_reference_warning_is_fatal(warning):
    assert cpp._undefined_reference_warnings(warning)


@pytest.mark.parametrize(
    "warning",
    [
        "Overfull \\hbox (1.0pt too wide) in paragraph at lines 1--2",
        "Underfull \\hbox (badness 10000) in paragraph at lines 1--2",
        "LaTeX Warning: Label(s) may have changed. Rerun to get cross-references right.",
    ],
)
def test_unrelated_tex_warning_is_permitted(warning):
    assert cpp._undefined_reference_warnings(warning) == []


def _successful_fake_run(command, **kwargs):
    tex = Path(command[command.index("compile") + 2])
    out_dir = Path(command[command.index("-o") + 1])
    (out_dir / f"{tex.stem}.pdf").write_bytes(b"%PDF-fake")
    (out_dir / f"{tex.stem}.log").write_text(
        "LaTeX Warning: Label(s) may have changed. Rerun to get cross-references right."
    )
    return subprocess.CompletedProcess(command, 0, stdout="", stderr="")


def test_compile_pins_epoch_and_timezone_and_retains_logs(tmp_path, monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return _successful_fake_run(command, **kwargs)

    monkeypatch.setenv("TZ", "Pacific/Honolulu")
    monkeypatch.setattr(cpp.shutil, "which", lambda name: "/fake/tectonic")
    monkeypatch.setattr(cpp.subprocess, "run", fake_run)

    pdfs = cpp.compile_pdfs(tmp_path)

    assert set(pdfs) == {"paper.pdf", "supplemental.pdf"}
    assert len(calls) == 2
    for command, kwargs in calls:
        assert "--keep-logs" in command
        assert kwargs["env"]["SOURCE_DATE_EPOCH"] == cpp.SOURCE_DATE_EPOCH
        assert kwargs["env"]["TZ"] == "UTC"


def test_compile_fails_if_tectonic_does_not_retain_log(tmp_path, monkeypatch):
    def fake_run(command, **kwargs):
        tex = Path(command[command.index("compile") + 2])
        out_dir = Path(command[command.index("-o") + 1])
        (out_dir / f"{tex.stem}.pdf").write_bytes(b"%PDF-fake")
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(cpp, "TEX_FILES", ("paper.tex",))
    monkeypatch.setattr(cpp.shutil, "which", lambda name: "/fake/tectonic")
    monkeypatch.setattr(cpp.subprocess, "run", fake_run)

    with pytest.raises(cpp.CompileError, match="did not retain a log"):
        cpp.compile_pdfs(tmp_path)


def test_compile_fails_on_undefined_reference_in_retained_log(tmp_path, monkeypatch):
    def fake_run(command, **kwargs):
        tex = Path(command[command.index("compile") + 2])
        out_dir = Path(command[command.index("-o") + 1])
        (out_dir / f"{tex.stem}.pdf").write_bytes(b"%PDF-fake")
        (out_dir / f"{tex.stem}.log").write_text(
            "LaTeX Warning: Reference `missing' on page 1 undefined on input line 4."
        )
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(cpp, "TEX_FILES", ("paper.tex",))
    monkeypatch.setattr(cpp.shutil, "which", lambda name: "/fake/tectonic")
    monkeypatch.setattr(cpp.subprocess, "run", fake_run)

    with pytest.raises(cpp.CompileError, match="undefined references/citations"):
        cpp.compile_pdfs(tmp_path)


@pytest.mark.skipif(shutil.which("tectonic") is None, reason="tectonic not installed")
def test_real_tectonic_undefined_reference_fails_closed(tmp_path, monkeypatch):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "broken.tex").write_text(
        r"""\documentclass{article}
\begin{document}
Missing \ref{not-defined} and \cite{also-not-defined}.
\end{document}
"""
    )
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    monkeypatch.setattr(cpp, "PAPER_DIR", source_dir)
    monkeypatch.setattr(cpp, "TEX_FILES", ("broken.tex",))

    with pytest.raises(cpp.CompileError, match="undefined references/citations"):
        cpp.compile_pdfs(out_dir)


@pytest.mark.skipif(shutil.which("tectonic") is None, reason="tectonic not installed")
def test_real_tectonic_bytes_ignore_caller_timezone(tmp_path, monkeypatch):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "dated.tex").write_text(
        r"""\documentclass{article}
\title{Dated build}
\date{\today}
\begin{document}
\maketitle
\end{document}
"""
    )
    monkeypatch.setattr(cpp, "PAPER_DIR", source_dir)
    monkeypatch.setattr(cpp, "TEX_FILES", ("dated.tex",))

    outputs = []
    for caller_timezone in ("Pacific/Honolulu", "Asia/Tokyo"):
        monkeypatch.setenv("TZ", caller_timezone)
        out_dir = tmp_path / caller_timezone.replace("/", "-")
        out_dir.mkdir()
        outputs.append(cpp.compile_pdfs(out_dir)["dated.pdf"].read_bytes())

    assert outputs[0] == outputs[1]

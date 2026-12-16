"""Bootstrap verifier: ``scripts/freeze_v1_catalogue.py --freeze/--check``.

``--check`` regenerates the CSS universe and both v1 label maps from the
pinned v1 Git blobs (never the working-tree TeX) and compares them with the
committed snapshot. The negative tests run it against a copied snapshot root
with one file tampered with or removed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import freeze_v1_catalogue as fvc  # noqa: E402

SNAPSHOT_FILES = [
    "results/catalogue_bootstrap_v1.json",
    "results/css_catalog_universe.json",
    "results/css_label_map_v1.json",
    "results/pbb_label_map_v1.json",
    "tests/parse_css_catalog_tables.py",
]


@pytest.fixture
def snapshot_root(tmp_path):
    for rel in SNAPSHOT_FILES:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / rel, tmp_path / rel)
    return tmp_path


def test_check_passes_on_the_committed_snapshot():
    assert fvc.check() == []


@pytest.mark.slow
def test_check_ignores_a_stale_freeze_script_hash(snapshot_root):
    path = snapshot_root / "results/catalogue_bootstrap_v1.json"
    bootstrap = json.loads(path.read_text())
    bootstrap["scripts"]["freeze_script"]["sha256"] = "0" * 64
    path.write_text(json.dumps(bootstrap, indent=2))
    assert fvc.check(snapshot_root) == []


@pytest.mark.slow
def test_check_rejects_a_tampered_label_map(snapshot_root):
    path = snapshot_root / "results/pbb_label_map_v1.json"
    records = json.loads(path.read_text())
    records[0]["label"] = str(int(records[0]["label"]) + 1000)
    path.write_text(json.dumps(records, indent=2))
    failures = fvc.check(snapshot_root)
    assert any("pbb_label_map_v1.json" in f for f in failures), failures


@pytest.mark.slow
def test_check_rejects_a_partial_snapshot(snapshot_root):
    (snapshot_root / "results/css_label_map_v1.json").unlink()
    failures = fvc.check(snapshot_root)
    assert any("css_label_map_v1.json: missing" in f for f in failures), failures


@pytest.mark.slow
def test_check_rejects_a_wrong_recorded_source_hash(snapshot_root):
    path = snapshot_root / "results/catalogue_bootstrap_v1.json"
    bootstrap = json.loads(path.read_text())
    bootstrap["sources"]["css_tex"]["sha256"] = "0" * 64
    path.write_text(json.dumps(bootstrap, indent=2))
    failures = fvc.check(snapshot_root)
    assert any("css_tex" in f and "sha256" in f for f in failures), failures


def test_freeze_refuses_to_overwrite_an_existing_snapshot():
    before = {rel: (REPO_ROOT / rel).read_bytes() for rel in SNAPSHOT_FILES[:4]}
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/freeze_v1_catalogue.py"), "--freeze"],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "refusing to --freeze" in result.stderr
    assert {rel: (REPO_ROOT / rel).read_bytes() for rel in before} == before

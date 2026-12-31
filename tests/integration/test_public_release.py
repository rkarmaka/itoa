"""Structural, privacy, portability, and license checks for the ITOA codebase."""
from __future__ import annotations

import csv
import os
import py_compile
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

RAW_SAMPLE_ID_RE = re.compile(
    r"\b(C3B|C3F|C3G|C3H|C3IR|C122R|C132R|C135R|C136R|"
    r"D122R|D124L|D132R|D135R|D136R|D3B|D3F|D3G|D3H|D3IR)\b"
)


def test_required_release_files_exist() -> None:
    required = [
        "README.md",
        "LICENSE",
        "CITATION.cff",
        "pyproject.toml",
        ".gitignore",
        "run_all.sh",
        "data/README.md",
        "data/manifest.csv",
        "framework/mathematical_definitions/METRICS.md",
    ]
    missing = [rel for rel in required if not (ROOT / rel).is_file()]
    assert not missing, f"Missing required files: {missing}"
    assert "MIT License" in (ROOT / "LICENSE").read_text(encoding="utf-8")


def test_all_eight_analysis_readmes_exist() -> None:
    analyses = [
        "01_mesa_discovery",
        "02_cross_population_replication",
        "03_directional_patterns",
        "04_functional_architecture",
        "05_development",
        "06_molecular_organization",
        "07_reprogramming",
        "08_clinical_benchmarking",
    ]
    missing = [a for a in analyses if not (ROOT / "analyses" / a / "README.md").is_file()]
    assert not missing, f"Missing analysis READMEs: {missing}"


def test_data_manifest_schema_and_private_marking() -> None:
    manifest = ROOT / "data" / "manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 70
    osk = [r for r in rows if r["accession"] == "UNPUBLISHED_MOUSE_OSK_RRBS"]
    assert len(osk) == 1
    assert "private" in osk[0]["access_status"].lower()


def test_no_private_osk_raw_data_present() -> None:
    forbidden = (
        list(ROOT.rglob("*rrbs_counts_min10*"))
        + list(ROOT.rglob("*.cov.gz"))
        + list(ROOT.rglob("*RRBS_Bismark*"))
    )
    assert not (ROOT / "data" / "sun").exists(), "Private sequencing directory must not exist"
    assert not (ROOT / "data" / "processed" / "osk_metadata").exists(), "Private metadata must not exist"
    assert not forbidden, f"Private sequencing files found: {forbidden}"


def test_no_raw_sample_ids_present() -> None:
    hits = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        if any(part in (".git", ".venv", "__pycache__", "validation_outputs") for part in p.parts):
            continue
        rel = str(p.relative_to(ROOT))
        # Published Horvath clock CSV contains HGNC gene synonym C3G for RAPGEF1
        if rel.startswith("data/annotations/clocks_clinical/") or p.name == "test_public_release.py":
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if RAW_SAMPLE_ID_RE.search(txt):
            hits.append(rel)
    assert not hits, f"Un-anonymized sample IDs remain in: {hits}"


def test_no_hardcoded_local_home_paths() -> None:
    home_prefix = os.sep + "Users" + os.sep
    hits = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue
        if any(part in (".git", ".venv", "__pycache__", "validation_outputs") for part in p.parts):
            continue
        if p.name in ("test_public_release.py", "test_phase4_claims_and_figures.py", "test_environment_spec.py"):
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if home_prefix in txt:
            hits.append(str(p.relative_to(ROOT)))
    assert not hits, f"Hardcoded local paths remain in: {hits}"


def test_all_python_files_compile() -> None:
    errors = []
    for py in sorted(ROOT.rglob("*.py")):
        if any(part in (".git", ".venv", "__pycache__", "validation_outputs") for part in py.parts):
            continue
        try:
            py_compile.compile(str(py), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(str(exc))
    assert not errors, f"Python syntax errors: {errors[:5]}"

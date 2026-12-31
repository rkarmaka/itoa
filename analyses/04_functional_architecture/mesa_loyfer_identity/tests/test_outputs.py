"""Invariant checks on the executed outputs (run after the pipeline):
    .venv/bin/python -m pytest -q analyses/aging/mesa_loyfer_identity/tests
The mathematical unit tests and Scenarios A-G live in tests/test_identity_information.py (repository root).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
RES = ROOT / "results"


@pytest.fixture(scope="module")
def C():
    import common
    return common


def test_lock_verifies(C):
    lock = C.verify_lock()
    assert lock["primary_panel"]["n"] == len(pd.read_csv(RES / "locked_mesa_identity_cpgs.csv"))


def test_mi_bounds_and_retention_at_reference():
    mi = pd.read_csv(RES / "identity_mi_by_age.csv")
    assert ((mi.identity_mi_bits_per_cpg >= 0) & (mi.identity_mi_bits_per_cpg <= 1)).all()
    assert mi.loc[mi.age == 50, "retention"].iloc[0] == pytest.approx(1.0)
    assert mi.loc[mi.age == 50, "delta_from_ref"].iloc[0] == pytest.approx(0.0)
    assert (mi.ci_low <= mi.identity_mi_bits_per_cpg).all() and (mi.identity_mi_bits_per_cpg <= mi.ci_high).all()


def test_per_cpg_mean_matches_curve():
    per = pd.read_csv(RES / "identity_mi_per_cpg.csv"); mi = pd.read_csv(RES / "identity_mi_by_age.csv")
    assert per.mi_50.mean() == pytest.approx(mi.loc[mi.age == 50, "identity_mi_bits_per_cpg"].iloc[0], abs=1e-12)
    assert per.mi_75.mean() == pytest.approx(mi.loc[mi.age == 75, "identity_mi_bits_per_cpg"].iloc[0], abs=1e-12)


def test_mismatch_decomposition_exact():
    d = pd.read_csv(RES / "mismatch_decomposition.csv")
    assert (d.identity_max_abs_error < 1e-12).all()
    assert np.allclose(d.total, d.systematic + d.dispersion, atol=1e-12)


def test_cross_entropy_identity():
    cex = pd.read_csv(RES / "cross_entropy_by_age.csv")
    info = cex[cex.kind == "reference entropy and clipping"]
    assert (info.ce_identity_max_err < 1e-10).all()
    assert (info.clipped_beta_forward == 0).all()      # array betas never hit 0/1: forward CE needs no clipping


def test_cohort_counts_consistent():
    feas = json.loads((ROOT / "metadata/feasibility_summary.json").read_text())
    md = pd.read_csv(RES / "matched_donors.csv")
    assert int(md.matched.sum()) == feas["n_pairs_matched"]
    bands = pd.read_csv(RES / "identity_mi_by_age_group.csv")
    assert bands.n_donors.sum() == feas["n_pairs_matched"]
    assert feas["chips_shared"] == 0


def test_synthetic_validation_all_pass():
    sv = pd.read_csv(RES / "synthetic_validation.csv")
    assert sv.passed.astype(str).str.lower().eq("true").all()


def test_donor_codes_only_in_results():
    # the review packet uses donor codes; GEO participant ids stay in metadata/*_with_ids.csv
    for f in ["donor_metrics.csv", "matched_donors.csv", "sample_metadata_harmonized.csv", "decoder_profiles.csv"]:
        cols = pd.read_csv(RES / f, nrows=2).columns
        assert "participant" not in cols

"""Output invariants for the functional methylation-aging analysis (run after the pipeline)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fcommon as F  # noqa: E402

RES, REF = ROOT / "results", ROOT / "reference"
PRIMARY = RES / "paired_normalized_primary"


def test_lock_holds():
    F.verify_lock()


def test_category_counts():
    d = pd.read_csv(REF / "category_definitions.csv").set_index("category")
    assert d.loc["ID_published", "n_monocyte"] == 42 and d.loc["ID_locked", "n_cd4"] == 8577
    v = pd.read_csv(REF / "clock_verification.csv").set_index("clock")
    for name in ("Horvath2013", "Hannum2013", "PhenoAge2018"):
        assert d.loc[f"CLK_{name}", "n_monocyte"] == v.loc[name, "n_in_universe"]
    assert (d.tier == "primary").sum() == 16


def test_matched_controls_respect_design():
    mc = pd.read_csv(REF / "matched_controls.csv.gz")
    cats = json.loads((REF / "categories.json").read_text())
    u = pd.read_csv(REF / "cpg_features.csv.gz", usecols=["probe_id", "probe_class", "cgi_class", "log2_density"]).set_index("probe_id")
    bf = pd.read_csv(REF / "baseline_features.csv.gz").set_index("probe_id")
    m = mc[mc.spec == "primary"]
    for (cell, cat), g in m.groupby(["cell_type", "category"]):
        assert not set(g.control) & set(cats[cat][cell]), f"control inside category {cat}"
        assert not g.control.duplicated().any(), "controls drawn with replacement"
    s = m.sample(min(len(m), 20000), random_state=0)
    for cell, g in s.groupby("cell_type"):
        t, c = g.treated.to_numpy(), g.control.to_numpy()
        assert np.all(np.abs(bf.loc[t, f"{cell}_young_mean"].to_numpy() - bf.loc[c, f"{cell}_young_mean"].to_numpy()) <= 0.03 + 1e-9)
        assert np.all(np.abs(bf.loc[t, f"{cell}_young_log_sd"].to_numpy() - bf.loc[c, f"{cell}_young_log_sd"].to_numpy()) <= 0.25 + 1e-9)
        assert np.all(np.abs(u.loc[t, "log2_density"].to_numpy() - u.loc[c, "log2_density"].to_numpy()) <= 0.5 + 1e-9)
        assert (u.loc[t, "probe_class"].to_numpy() == u.loc[c, "probe_class"].to_numpy()).all()
        assert (u.loc[t, "cgi_class"].to_numpy() == u.loc[c, "cgi_class"].to_numpy()).all()


def test_reference_donors_not_in_outcomes():
    co = pd.read_csv(REF / "cohorts.csv")
    for cohort, g in co.groupby("cohort"):
        assert set(g[g.role == "reference"].donor_code).isdisjoint(g[g.role == "outcome"].donor_code)
        assert g[g.role == "reference"].age.between(45, 54).all()
    info = json.loads((PRIMARY / "info.json").read_text())
    assert info["n_outcome"] == (co[(co.cohort == "paired") & (co.role == "outcome")]).shape[0]


@pytest.mark.skipif(not (PRIMARY / "cpg_effects.csv.gz").exists(), reason="primary run missing")
def test_category_point_recomputes_from_cpg_table():
    cpg = pd.read_csv(PRIMARY / "cpg_effects.csv.gz")
    pt = pd.read_csv(PRIMARY / "category_point.csv").set_index(["cell_type", "column"])
    cats = json.loads((REF / "categories.json").read_text())
    for cell in ("Monocyte", "CD4"):
        c = cpg[cpg.cell_type == cell].set_index("probe_id")
        for cat in ("ID_published", "CLK_Hannum2013", "BIV_own"):
            sub = c.loc[cats[cat][cell]]
            s2 = np.mean(sub.slope_per_decade ** 2 - sub.se_hc3 ** 2)
            assert pt.loc[(cell, f"cat::{cat}"), "S2"] == pytest.approx(s2, rel=1e-4, abs=1e-10)
            assert pt.loc[(cell, f"cat::{cat}"), "mean_slope"] == pytest.approx(sub.slope_per_decade.mean(), rel=1e-4, abs=1e-9)


@pytest.mark.skipif(not (RES / "statistical_tests.csv").exists(), reason="tests not run")
def test_families_and_adjustment():
    t = pd.read_csv(RES / "statistical_tests.csv")
    assert (t.p_holm.dropna() >= t.p.dropna().loc[t.p_holm.dropna().index] - 1e-12).all()
    f1 = t[t.family == "F1_S2|paired_normalized_primary"]
    assert len(f1) == 32
    assert (t[t.resolved].p_holm < 0.05).all()


def test_synthetic_validation_passes():
    s = pd.read_csv(RES / "synthetic_validation.csv")
    assert s.passed.all()


def test_no_participant_ids_in_results():
    for p in list(RES.rglob("*.csv")) + list(RES.rglob("*.json")):
        head = p.read_text()[:2000] if p.suffix == ".json" else ",".join(pd.read_csv(p, nrows=0).columns)
        assert "participant" not in head.lower(), p

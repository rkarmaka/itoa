"""Output invariants for the Loyfer published-biomarker extension (run after p00-p05)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pmcommon as P  # noqa: E402


def test_locks_hold():
    lock = P.verify_lock()
    assert lock["panel_sizes"]["locked_8577"] == 8577


def test_s12_extraction_and_provenance():
    prov = json.loads((P.REF / "s12_provenance.json").read_text())
    assert prov["sha256"] == P.S12_SHA256 and prov["n_rows"] == 936
    s12 = pd.read_csv(P.REF / "loyfer_table_s12_all.csv")
    assert (s12.Type == "Blood-Mono+Macro").sum() == 25 and (s12.Type == "Blood-T").sum() == 25
    assert not any("CD4" in t for t in s12.Type.unique())          # no CD4-specific group published


def test_marker_verification():
    v = pd.read_csv(P.REF / "published_markers_verified.csv")
    an = v[v.analysed]
    assert len(an) == 50 and an.id_format_ok.all() and an.in_illumina_manifest.all()
    assert an.hg19_position_match_0or1based.all() and an.hg19_in_published_block.all()
    # every Blood-T marker is unmethylated in both CD4 and CD8 (broad T), none CD4-specific
    assert (an[an.group == "Blood-T"].t_marker_class == "broad T (CD4 and CD8 unmethylated)").all()
    # primary panel = analysed markers passing the base technical harmonization, no age-based filter
    pan = P.panels()
    assert set(pan["published_all"]) == set(an.probe_id[an.in_base_universe])
    assert set(pan["published_all"]) == set(pan["published_mono"]) | set(pan["published_T"])


def test_matched_controls_are_non_identity_and_exact_strata():
    mc = pd.read_csv(P.REF / "matched_controls.csv")
    ref = pd.read_csv(P.BC.REF / "loyfer_reference_all_eligible.csv.gz", index_col=0)
    c = ref.loc[mc.control_cpg]
    assert (np.abs(c.q_Monocyte - c.q_CD4_total) <= P.NONID_MAX_DIFF + 1e-12).all()
    assert not c.lineage_identity.any()
    i = ref.loc[mc.identity_cpg]
    assert (c.type.to_numpy() == i.type.to_numpy()).all()
    cls = lambda s: s.map(P.CGI_CLASS).to_numpy()  # noqa: E731
    assert (cls(c.cgi_relation) == cls(i.cgi_relation)).all()
    for f, cal in zip(P.MATCH_FEATURES, P.MATCH_CALIPERS):
        assert (np.abs(mc[f"control_{f}"] - mc[f"identity_{f}"]) <= cal + 1e-9).all()
    for (t, cell), g in mc.groupby(["target_panel", "cell_type"]):
        assert g.control_cpg.is_unique                              # without replacement


@pytest.mark.parametrize("src", ["normalized", "raw"])
def test_primary_and_contrasts(src):
    pr = pd.read_csv(P.RES / src / "primary_test.csv")
    p = pr[pr.is_primary]
    assert len(p) == 1
    r = p.iloc[0]
    assert r.donor_boot_ci_low <= r.estimate <= r.donor_boot_ci_high
    con = pd.read_csv(P.RES / src / "panel_contrasts.csv")
    assert {"per-CpG |age effect|", "donor-level metric slope", "identity MI change 50->75"} <= set(con.family)


def test_locked_panel_reproduces_base_mi():
    ch = pd.read_csv(P.RES / "normalized/identity_mi_change.csv").set_index("panel")
    base = pd.read_csv(P.BC.RES / "bootstrap_summary.csv").set_index("quantity")
    assert abs(ch.loc["locked_8577", "I50"] - base.loc["I(50)", "estimate"]) < 1e-10
    assert abs(ch.loc["locked_8577", "delta"] - base.loc["Delta I(75)-I(50)", "estimate"]) < 1e-10
    # same bootstrap draws -> same percentile interval
    assert abs(ch.loc["locked_8577", "delta_ci_low"] - base.loc["Delta I(75)-I(50)", "ci_low"]) < 1e-9
    assert abs(ch.loc["locked_8577", "delta_ci_high"] - base.loc["Delta I(75)-I(50)", "ci_high"]) < 1e-9


def test_figures_exist():
    for n in ["Fig1_published_markers_loyfer_heatmap", "Fig2_mesa_young_vs_old_patterns", "Fig3_bce_vs_age", "Fig4_mi_vs_age",
              "Fig5_identity_vs_matched_background", "Fig6_cpg_age_effect_distributions"]:
        for ext in ("pdf", "svg", "png"):
            assert (P.FIG / f"{n}.{ext}").exists()

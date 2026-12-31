"""Identity-fidelity follow-up (stage 10): target cross-entropy (BCE) and single-CpG cell-type MI
at the locked Loyfer monocyte identity CpGs.

Outside the original analysis lock. The lock (04_lock/lock.json) is verified read-only before any
computation and nothing under 01-08 is written. Constants for this follow-up live here, not in
common.py (hashed by the lock). Writes results/identity_fidelity/10_bce_mi_followup/.

Part 1. BCE versus recorded age in MESA CD14+ monocytes (GSE56046).
  Idealized binary target per locked identity CpG: y = 0 for an atlas-hypomethylated monocyte
  marker, y = 1 for an atlas-hypermethylated marker. Per donor i and CpG j, with beta clipped to
  [eps, 1 - eps]:  BCE_ij = -y_j log2(beta_ij) - (1 - y_j) log2(1 - beta_ij); donor BCE = mean_j.
  This is mismatch from idealized targets (bits per CpG); it is not an entropy of the cells.
  Donors: the 1,106 held-out evaluation donors; the 94 reference donors are not scored. Model and
  inference as the locked primary model (stage 05 design 'full': racegendersite, bcell, tcell,
  nkcell, neutro, chip fixed effects; 2,000 donor-bootstrap replicates, seed 7, percentile CI).
  Baseline: mean BCE of evaluation donors with GEO-recorded age 45-49.

Part 2. Single-CpG mutual information between a binary methylation state and cell type.
  For CpG j and donor group g: p[c,j,g] = donor-weighted mean beta of sorted cell type c;
  MI[j,g] = H(mean_c p[c,j,g]) - mean_c H(p[c,j,g]) (bits; equal cell-type weights), via
  itoa.statistics.marker_fidelity.label_information. Before any age contrast, the Roy GSE184269
  age x batch x sex overlap is tabulated against a fixed rule (AGE_RULE below). MESA has one sorted
  lineage per array series, the GSE56581 CD4+ matrix is not on disk (and shares no chips with the
  monocyte arrays), and the Loyfer atlas has one age group, so Roy is the only multi-lineage source.
  If the rule fails, MI is estimated descriptively in the full Roy cohort without age strata.

Usage: .venv/bin/python -I analyses/identity_fidelity/10_bce_mi_followup.py [--overwrite]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from itoa.core.metrics import entropy  # noqa: E402
from itoa.io.mesa import load_beta_cache  # noqa: E402
from itoa.plotting.figure_components import AXIS, GRID, HIGHLIGHT, INK, MM, SECONDARY, style  # noqa: E402
from itoa.statistics import marker_fidelity as mf  # noqa: E402

OUT = C.OUT / "10_bce_mi_followup"
SCRIPT = "analyses/identity_fidelity/10_bce_mi_followup.py"

# ----- Part 1 constants
EPS_PRIMARY = 1e-6
EPS_SENSITIVITY = (1e-4, 1e-3)
BASELINE_AGES = (45, 49)            # GEO-recorded age, inclusive, evaluation donors only

# ----- Part 2 constants
MI_TYPES = ["Monocyte", "Naive_B", "Naive_CD4_T", "NK"]     # Roy sorted types (C.ROY_LINEAGE keys)
MI_WEIGHTS = np.full(len(MI_TYPES), 1 / len(MI_TYPES))       # equal cell-type weights
MI_N_BOOT = 2000
MI_SEED = 20261208
BALANCED_N = [2, 3, 4, 6, 8, 12]    # donors per cell type (same donors in every type), without replacement
BALANCED_DRAWS = 1000
AGE_GROUPS = {"young": (18, 45), "old": (60, 200)}           # identity-feasibility audit groups (mid 46-59 unused)
AGE_RULE = dict(min_complete_donors_per_group=6, within="one Roy experiment (processing batch)",
                note="donors with all four cell types; 6 is the identity-feasibility screening count")
PERFECT_ONE_VS_REST = float(entropy(np.array([1 / len(MI_TYPES)]))[0])   # MI if one type is 0 and the rest are 1

COL_MI = "#257de0"        # categorical slot 1 of the project palette (single series)
FIG1_YMIN, FIG1_YMAX = 0.45, 1.0   # display only; donors above are drawn at the edge and counted


def load_stage05():
    spec = importlib.util.spec_from_file_location("stage05", Path(__file__).with_name("05_monocyte_age.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def mesa_beta(probes: pd.Index, donor_ids: pd.Series) -> np.ndarray:
    cache = load_beta_cache(C.MESA_CACHE)
    row = pd.Series(np.arange(len(cache["probe_ids"])), index=cache["probe_ids"].astype(str))
    col = {s: i for i, s in enumerate(cache["samples"].astype(str))}
    rr = row.reindex(probes).to_numpy()
    if np.isnan(rr.astype(float)).any():
        raise ValueError("Locked probes missing from the MESA cache")
    order = np.argsort(rr); cc = np.array([col[d] for d in donor_ids])
    B = np.empty((len(probes), len(donor_ids)))
    B[order] = np.asarray(cache["beta"][rr[order]], dtype=np.float64)[:, cc]
    if not np.isfinite(B).all():
        raise ValueError("Missing MESA values at locked sites")
    return B.T                                                    # donors x sites


def roy_beta(probes: pd.Index):
    ids = np.load(C.ROY_CACHE / "probe_ids.npy").astype(str); cand = np.load(C.ROY_CACHE / "cand.npy").astype(str)
    beta = np.load(C.ROY_CACHE / "beta.npy", mmap_mode="r"); valid = np.load(C.ROY_CACHE / "valid.npy", mmap_mode="r")
    use = pd.read_csv(C.AUDIT / "roy_reuse.csv")
    col = {g: i for i, g in enumerate(cand)}; cols = np.array([col[g] for g in use.gsm])
    row = pd.Series(np.arange(len(ids)), index=ids)
    if not probes.isin(row.index).all():
        raise ValueError("Locked probes missing from the Roy EPIC cache")
    rr = row.reindex(probes).to_numpy()
    b = np.asarray(beta[rr][:, cols], dtype=np.float64); v = np.asarray(valid[rr][:, cols])
    b[~v] = np.nan
    return pd.DataFrame(b.T, index=use.gsm, columns=probes), use


def pct(a, q, axis=0):
    return np.percentile(np.asarray(a, dtype=np.float64), q, axis=axis)


# =============================================================================== Part 1
def part1(S5, out: Path) -> dict:
    ident = pd.read_csv(C.PANEL / "identity_panel.csv", index_col=0)
    y = (ident.direction == "hyper").astype(int).to_numpy()
    if not set(ident.direction) <= {"hypo", "hyper"}:
        raise ValueError("Unexpected marker direction")
    donors = pd.read_csv(C.AUDIT / "mesa_donors.csv", dtype={"DonorID": str, "chip": str, "racegendersite": str})
    E = donors[donors.Role == "evaluation"].reset_index(drop=True)
    B = mesa_beta(ident.index, E.DonorID)
    age = E.ExactAge.to_numpy(float)
    base = (age >= BASELINE_AGES[0]) & (age <= BASELINE_AGES[1])

    # ---- donor BCE at each clip level; clip counts
    eps_all = (EPS_PRIMARY,) + EPS_SENSITIVITY
    donor = pd.DataFrame({"DonorID": E.DonorID, "ExactAge": age, "baseline_45_49": base})
    clip = []
    for eps in eps_all:
        v, n = mf.target_cross_entropy(B, y, eps)
        donor[f"BCE_eps{eps:g}"] = v
        _, nb = mf.target_cross_entropy(B[base], y, eps)
        clip.append(dict(epsilon=eps, n_values=B.size, n_clipped=n, n_clipped_baseline=nb,
                         n_below_eps=int((B < eps).sum()), n_above_1_minus_eps=int((B > 1 - eps).sum())))
    hypo = y == 0
    donor["BCE_hypo_only"] = mf.target_cross_entropy(B[:, hypo], y[hypo], EPS_PRIMARY)[0]
    donor["mean_beta_identity"] = B.mean(axis=1)
    outl = pd.read_csv(C.AGE / "posthoc_outlier_donors.csv", dtype={"DonorID": str})
    donor["posthoc_outlier_profile"] = donor.DonorID.isin(outl.DonorID)
    donor.to_csv(out / "bce_donor_values.csv", index=False)
    clip = pd.DataFrame(clip); clip.to_csv(out / "bce_clipping.csv", index=False)

    # ---- per-CpG targets, atlas betas, baseline values
    atlas_cols = [f"atlas_{x}" for x in C.LINEAGES]
    per = ident[["direction", "type", "cgi", "e029"] + atlas_cols + ["atlas_comparator_mean", "atlas_contrast", "q_ref"]].copy()
    per.insert(1, "target_y", y)
    per["mesa_baseline_mean_beta"] = B[base].mean(axis=0)
    per["mesa_evaluation_mean_beta"] = B.mean(axis=0)
    bc = np.clip(B[base], EPS_PRIMARY, 1 - EPS_PRIMARY)
    per["mesa_baseline_mean_bce"] = np.where(y == 1, -np.log2(bc), -np.log2(1 - bc)).mean(axis=0)
    am = np.clip(per.atlas_Monocyte.to_numpy(float), EPS_PRIMARY, 1 - EPS_PRIMARY)
    per["atlas_monocyte_bce"] = np.where(y == 1, -np.log2(am), -np.log2(1 - am))
    per.rename(columns={"q_ref": "mesa_reference_donor_mean_beta"}).to_csv(out / "bce_target_panel.csv")
    atlas_clipped = int(((per.atlas_Monocyte < EPS_PRIMARY) | (per.atlas_Monocyte > 1 - EPS_PRIMARY)).sum())
    cls = []
    for d, g in per.groupby("direction"):
        a = g.atlas_Monocyte
        cls.append(dict(direction=d, target_y=int(g.target_y.iloc[0]), n_cpgs=len(g),
                        atlas_monocyte_beta_mean=a.mean(), atlas_monocyte_beta_median=a.median(),
                        atlas_monocyte_beta_min=a.min(), atlas_monocyte_beta_max=a.max(),
                        atlas_comparator_mean_beta_mean=g.atlas_comparator_mean.mean(),
                        mesa_baseline_beta_mean=g.mesa_baseline_mean_beta.mean(),
                        mesa_baseline_bce_mean=g.mesa_baseline_mean_bce.mean(),
                        atlas_monocyte_bce_mean=g.atlas_monocyte_bce.mean()))
    cls = pd.DataFrame(cls); cls.to_csv(out / "bce_target_classes.csv", index=False)

    # ---- baseline (45-49 evaluation donors), donor bootstrap of the mean
    ycols = [f"BCE_eps{e:g}" for e in eps_all] + ["BCE_hypo_only"]
    Y = donor[ycols].to_numpy(float)
    rng = np.random.default_rng(C.BOOT_SEED)
    yb = Y[base]
    bb = np.array([yb[rng.integers(0, len(yb), len(yb))].mean(axis=0) for _ in range(C.N_BOOT)])

    # ---- adjusted slope per decade (stage 05 design and bootstrap), plus an unadjusted row
    rows, line_boot = [], None
    for model, kind in [("primary_full", "full"), ("unadjusted", "unadj")]:
        X = S5.design(E, kind)
        est = mf.ols(X, Y)[1]
        rng = np.random.default_rng(C.BOOT_SEED)
        n = len(X); slope = np.empty((C.N_BOOT, Y.shape[1])); ybar = np.empty(C.N_BOOT); abar = np.empty(C.N_BOOT)
        for b in range(C.N_BOOT):                         # same draws as mf.bootstrap_term(X, Y, 1, N_BOOT, rng)
            i = rng.integers(0, n, n)
            slope[b] = np.linalg.pinv(X[i])[1] @ Y[i]
            ybar[b] = Y[i, 0].mean(); abar[b] = age[i].mean()
        chk = mf.bootstrap_term(X, Y, 1, 5, np.random.default_rng(C.BOOT_SEED))
        if not np.allclose(chk, slope[:5], rtol=1e-10, atol=1e-14):
            raise AssertionError("Bootstrap loop does not reproduce mf.bootstrap_term")
        lo, hi = pct(slope, 2.5), pct(slope, 97.5)
        for j, c in enumerate(ycols):
            r = dict(model=model, outcome=c, n_donors=n, n_params=X.shape[1], rank=int(np.linalg.matrix_rank(X)),
                     baseline_45_49_mean=yb[:, j].mean(), baseline_ci_low=pct(bb[:, j], 2.5),
                     baseline_ci_high=pct(bb[:, j], 97.5), n_baseline=int(base.sum()),
                     slope_bits_per_cpg_per_decade=est[j], slope_ci_low=lo[j], slope_ci_high=hi[j],
                     slope_boot_se=slope[:, j].std(ddof=1),
                     slope_pct_of_baseline=100 * est[j] / yb[:, j].mean())
            if model == "primary_full":
                r["hc3_se"] = S5.hc3_safe(X, Y[:, j])[1]
            rows.append(r)
        if model == "primary_full":
            line_boot = (slope[:, 0], ybar, abar, est[0])
    res = pd.DataFrame(rows); res.to_csv(out / "bce_results.csv", index=False)

    # ---- Figure 1
    fig1(donor, res, line_boot, base, out)
    p = res[(res.model == "primary_full") & (res.outcome == ycols[0])].iloc[0]
    return dict(n_evaluation=len(E), n_baseline=int(base.sum()), n_cpgs=len(y), n_y0=int((y == 0).sum()),
                n_y1=int((y == 1).sum()), atlas_monocyte_values_clipped=atlas_clipped,
                clipping=clip.to_dict("records"), classes=cls.to_dict("records"), primary=p.to_dict(),
                results=res.to_dict("records"), age_min=float(age.min()), age_max=float(age.max()),
                beta_min=float(B.min()), beta_max=float(B.max()),
                n_outlier_profiles=int(donor.posthoc_outlier_profile.sum()))


def fig1(donor, res, line_boot, base, out):
    slope_b, ybar_b, abar_b, est = line_boot
    p = res[(res.model == "primary_full") & (res.outcome == f"BCE_eps{EPS_PRIMARY:g}")].iloc[0]
    age = donor.ExactAge.to_numpy(float); v = donor[f"BCE_eps{EPS_PRIMARY:g}"].to_numpy(float)
    grid = np.arange(age.min(), age.max() + 0.01, 0.5)
    # adjusted trend at covariate means: OLS with an intercept passes through (mean age, mean BCE)
    fit = v.mean() + est * (grid - age.mean()) / C.DECADE
    band = ybar_b[:, None] + slope_b[:, None] * (grid[None] - abar_b[:, None]) / C.DECADE
    lo, hi = pct(band, 2.5), pct(band, 97.5)
    jit = np.random.default_rng(11).uniform(-0.3, 0.3, len(age))
    ytop = FIG1_YMAX
    above = v > ytop
    with style():
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        fig, ax = plt.subplots(figsize=(120 * MM, 85 * MM))
        fig.subplots_adjust(left=0.12, right=0.97, top=0.91, bottom=0.13)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        ax.scatter((age + jit)[~above], v[~above], s=3.0, color=SECONDARY, alpha=0.4, lw=0, zorder=1)
        ax.scatter((age + jit)[above], np.full(above.sum(), ytop - 0.006), s=9, marker="^", facecolor="white",
                   edgecolor=SECONDARY, lw=0.6, zorder=1, clip_on=False)
        ax.fill_between(grid, lo, hi, color=COL_MI, alpha=0.25, lw=0, zorder=2)
        ax.plot(grid, fit, color=COL_MI, lw=1.6, zorder=3)
        b0, bl, bh = p.baseline_45_49_mean, p.baseline_ci_low, p.baseline_ci_high
        ax.add_patch(plt.Rectangle((BASELINE_AGES[0] - 0.5, bl), BASELINE_AGES[1] - BASELINE_AGES[0] + 1, bh - bl,
                                   color=INK, alpha=0.25, lw=0, zorder=4))
        ax.hlines(b0, BASELINE_AGES[0] - 0.5, BASELINE_AGES[1] + 0.5, color=INK, lw=1.8, zorder=5)
        handles = [Line2D([], [], color=SECONDARY, marker="o", ls="", ms=2.5, alpha=0.6),
                   (Line2D([], [], color=INK, lw=1.8), Patch(color=INK, alpha=0.25)),
                   (Line2D([], [], color=COL_MI, lw=1.6), Patch(color=COL_MI, alpha=0.25))]
        labels = ["Donor BCE (raw)",
                  f"45–49 baseline: {b0:.3f} bits/CpG (95% CI {bl:.3f}–{bh:.3f}; n = {int(base.sum())})",
                  f"Adjusted trend: {p.slope_bits_per_cpg_per_decade:+.4f} bits/CpG per decade "
                  f"(95% CI {p.slope_ci_low:+.4f} to {p.slope_ci_high:+.4f})"]
        if above.any():
            handles.append(Line2D([], [], marker="^", ls="", ms=3.5, mfc="white", mec=SECONDARY, mew=0.6))
            labels.append(f"Donor above {ytop:.1f}, drawn at the edge ({int(above.sum())}; max {v.max():.2f})")
        leg = ax.legend(handles=handles, labels=labels, loc="upper left", bbox_to_anchor=(0.0, 0.965), frameon=True,
                        fontsize=6, handlelength=2.0, borderpad=0.3)
        leg.get_frame().set(facecolor="white", edgecolor="none", alpha=0.85)
        ax.set_ylim(min(FIG1_YMIN, v.min() - 0.01), ytop)
        ax.set_xlim(44, 84)
        ax.set_xlabel("Recorded age (years; GEO, Exam 1)")
        ax.set_ylabel("Donor BCE vs ideal targets (bits per CpG)")
        ax.set_title(f"Mismatch from ideal monocyte-marker targets, MESA CD14+ (n = {len(v):,})", loc="left", pad=4)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"Fig1_bce_vs_age.{ext}", dpi=300)
        plt.close(fig)
    pts = donor[["DonorID", "ExactAge", f"BCE_eps{EPS_PRIMARY:g}", "baseline_45_49"]].assign(
        element="donor_point", x_plotted=age + jit, drawn_at_top_edge=above).rename(columns={f"BCE_eps{EPS_PRIMARY:g}": "y"})
    ln = pd.DataFrame(dict(element="adjusted_trend", x_plotted=grid, y=fit, ci_low=lo, ci_high=hi))
    bl = pd.DataFrame([dict(element="baseline_45_49", x_plotted=f"{BASELINE_AGES[0]}-{BASELINE_AGES[1]}",
                            y=p.baseline_45_49_mean, ci_low=p.baseline_ci_low, ci_high=p.baseline_ci_high),
                       dict(element="slope_annotation", y=p.slope_bits_per_cpg_per_decade,
                            ci_low=p.slope_ci_low, ci_high=p.slope_ci_high)])
    pd.concat([pts, ln, bl], ignore_index=True).to_csv(out / "Fig1_bce_vs_age_plotted_values.csv", index=False)


# =============================================================================== Part 2
def age_feasibility(use: pd.DataFrame, out: Path) -> tuple[pd.DataFrame, bool, str]:
    def grp(a):
        for g, (lo, hi) in AGE_GROUPS.items():
            if lo <= a <= hi:
                return g
        return "mid"
    def donor_table(u):
        t = u.groupby("donor").agg(age=("age_years", "first"), sex=("sex", "first"),
                                   types=("true_cell_type", lambda s: frozenset(s)),
                                   experiments=("experiment", lambda s: ";".join(sorted(set(s))))).reset_index()
        t["age_group"] = t.age.map(grp)
        t["all_four_types"] = t.types.map(lambda x: set(MI_TYPES) <= x)
        return t
    d = donor_table(use)
    rows = []
    for exp in sorted(use.experiment.unique()) + ["pooled (all experiments)"]:
        # within an experiment, completeness counts only that experiment's profiles
        sub = d if exp.startswith("pooled") else donor_table(use[use.experiment == exp])
        for sex in ["all", "M", "F"]:
            s2 = sub if sex == "all" else sub[sub.sex == sex]
            r = dict(experiment=exp, sex=sex)
            for g in ["young", "mid", "old"]:
                gg = s2[s2.age_group == g]
                r[f"{g}_donors_any_type"] = len(gg); r[f"{g}_donors_all_four"] = int(gg.all_four_types.sum())
                r[f"{g}_complete_ids"] = ";".join(f"{x.donor} ({x.age:.0f}{x.sex})" for x in gg[gg.all_four_types].itertuples())
            rows.append(r)
    t = pd.DataFrame(rows)
    k = AGE_RULE["min_complete_donors_per_group"]
    within = t[(~t.experiment.str.startswith("pooled")) & (t.sex == "all")]
    ok = within[(within.young_donors_all_four >= k) & (within.old_donors_all_four >= k)]
    feasible = len(ok) > 0
    best = within.assign(m=within[["young_donors_all_four", "old_donors_all_four"]].min(axis=1)).sort_values("m").iloc[-1]
    pooled = t[(t.experiment.str.startswith("pooled")) & (t.sex == "all")].iloc[0]
    py = d[(d.age_group == "young") & d.all_four_types]; po = d[(d.age_group == "old") & d.all_four_types]
    why = (f"No Roy experiment has >= {k} donors with all four cell types in both age groups "
           f"(young {AGE_GROUPS['young'][0]}-{AGE_GROUPS['young'][1]}, old >= {AGE_GROUPS['old'][0]}); the best is "
           f"{best.experiment} with {best.young_donors_all_four} young and {best.old_donors_all_four} old "
           f"({best.young_complete_ids} vs {best.old_complete_ids}). Pooling experiments gives "
           f"{pooled.young_donors_all_four} young vs {pooled.old_donors_all_four} old complete donors, but then age is "
           f"confounded with experiment (young: {py.experiments.value_counts().to_dict()}; old: "
           f"{po.experiments.value_counts().to_dict()}) and sex (young {py.sex.value_counts().to_dict()}; old "
           f"{po.sex.value_counts().to_dict()}).")
    t.to_csv(out / "mi_age_feasibility.csv", index=False)
    d.assign(types=d.types.map(lambda s: ";".join(sorted(s)))).to_csv(out / "mi_roy_donors.csv", index=False)
    short = (f"best: {best.experiment}, {best.young_donors_all_four} young vs {best.old_donors_all_four} old")
    return d, feasible, why, short


def part2(out: Path) -> dict:
    ident = pd.read_csv(C.PANEL / "identity_panel.csv", index_col=0)
    X, use = roy_beta(ident.index)
    man = pd.read_csv(C.FEAS_MANIFEST, usecols=["sample_id", "age_years", "sex", "batch_experiment"])
    use = use.merge(man, left_on="gsm", right_on="sample_id", how="left")
    if use.age_years.isna().any() or use.duplicated(["donor", "true_cell_type"]).any():
        raise ValueError("Roy metadata incomplete or more than one profile per donor and type")
    if not set(use.true_cell_type) <= set(MI_TYPES):
        raise ValueError("Unexpected Roy cell type")
    donors, feasible, why, why_short = age_feasibility(use, out)
    if feasible:
        raise SystemExit("The age rule passed; the age-stratified MI branch is not implemented in this pass. "
                         "Stop and prespecify the contrast before fitting it.")

    # ---- shared panel: CpGs valid in every profile (complete cases)
    complete_sites = np.isfinite(X.to_numpy()).all(axis=0)
    Xs = X.loc[:, complete_sites]
    sites = Xs.columns
    lab = use.true_cell_type.map({t: i for i, t in enumerate(MI_TYPES)}).to_numpy()
    dcode, dnames = pd.factorize(use.donor)
    Bp = Xs.to_numpy(float)

    def mi_of(w=None, rows=None):
        b, l, ww = (Bp, lab, w) if rows is None else (Bp[rows], lab[rows], None if w is None else w[rows])
        mu = mf.weighted_lineage_means(b, l, len(MI_TYPES), ww)
        return mf.label_information(mu, MI_WEIGHTS), mu

    mi, mu = mi_of()
    # available-case check over all locked CpGs (per type, mean over valid profiles)
    mu_av = np.vstack([np.nanmean(X.to_numpy()[lab == k], axis=0) for k in range(len(MI_TYPES))])
    mi_av = mf.label_information(mu_av, MI_WEIGHTS)

    # ---- donor bootstrap: resample donors, carry all of a donor's profiles
    rng = np.random.default_rng(MI_SEED); nd = len(dnames)
    boot = np.empty((MI_N_BOOT, len(sites)))
    for b in range(MI_N_BOOT):
        cnt = np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(float)
        boot[b] = mi_of(cnt[dcode])[0]
    bm = boot.mean(axis=1)

    # ---- leave-one-donor-out (cheap influence check)
    lodo = pd.DataFrame([dict(left_out=dnames[k], mean_mi=mi_of(rows=np.flatnonzero(dcode != k))[0].mean())
                         for k in range(nd)])

    # ---- balanced resampling over donors with all four types
    comp = donors[donors.all_four_types].donor.to_numpy()
    bal = []
    rng = np.random.default_rng(MI_SEED + 1)
    for n in BALANCED_N + [len(comp)]:
        draws = 1 if n == len(comp) else BALANCED_DRAWS
        vals = []
        for _ in range(draws):
            pick = rng.choice(comp, n, replace=False)
            vals.append(mi_of(rows=np.flatnonzero(use.donor.isin(pick).to_numpy()))[0].mean())
        vals = np.array(vals)
        bal.append(dict(donors_per_cell_type=n, n_draws=draws, mean_mi=vals.mean(), median_mi=np.median(vals),
                        q025=pct(vals, 2.5), q975=pct(vals, 97.5), sd=vals.std(ddof=1) if draws > 1 else 0.0,
                        pool_of_complete_donors=len(comp)))
    bal = pd.DataFrame(bal); bal.to_csv(out / "mi_balanced_resampling.csv", index=False)

    # ---- per-CpG and summary tables
    per = pd.DataFrame(index=sites)
    per["direction"] = ident.loc[sites, "direction"]
    per["atlas_contrast"] = ident.loc[sites, "atlas_contrast"]
    for k, t in enumerate(MI_TYPES):
        per[f"p_{t}"] = mu[k]
    per["p_mean_equal_weights"] = MI_WEIGHTS @ mu
    per["H_of_mean_bits"] = entropy(per.p_mean_equal_weights.to_numpy())
    per["mean_H_bits"] = MI_WEIGHTS @ entropy(mu)
    per["MI_bits"] = mi
    per["MI_boot_ci_low"] = pct(boot, 2.5); per["MI_boot_ci_high"] = pct(boot, 97.5)
    per.index.name = "probe_id"; per.to_csv(out / "mi_per_cpg.csv")
    n_type = use.groupby("true_cell_type").donor.nunique().reindex(MI_TYPES)
    summ = dict(cohort="Roy GSE184269 phase 1 (EPIC; 86 profiles reused from the decoding cache)",
                age_stratified=False, cell_types=MI_TYPES, weights=MI_WEIGHTS.tolist(),
                donors_per_type=n_type.to_dict(), n_donors=nd, n_profiles=len(use),
                n_locked_cpgs=len(ident), n_shared_cpgs=int(complete_sites.sum()),
                n_cpgs_dropped_invalid=int((~complete_sites).sum()), n_invalid_values=int((~np.isfinite(X.to_numpy())).sum()),
                mean_mi_bits=float(mi.mean()), mean_mi_ci=[float(pct(bm, 2.5)), float(pct(bm, 97.5))],
                median_mi_bits=float(np.median(mi)), min_mi_bits=float(mi.min()), max_mi_bits=float(mi.max()),
                mean_mi_available_case_all_locked=float(mi_av.mean()),
                lodo_mean_mi_range=[float(lodo.mean_mi.min()), float(lodo.mean_mi.max())],
                lodo_most_influential=lodo.assign(d=(lodo.mean_mi - mi.mean()).abs()).sort_values("d").iloc[-1].to_dict(),
                perfect_one_vs_rest_bits=PERFECT_ONE_VS_REST,
                mean_mi_hypo=float(mi[per.direction.eq("hypo").to_numpy()].mean()),
                mean_p_by_type={t: float(per[f"p_{t}"].mean()) for t in MI_TYPES},
                mean_H_of_mean_bits=float(per.H_of_mean_bits.mean()), mean_within_type_H_bits=float(per.mean_H_bits.mean()),
                n_hyper_in_shared=int(per.direction.eq("hyper").sum()),
                feasibility_reason=why, feasibility_short=why_short, age_rule=AGE_RULE)
    pd.DataFrame([{k: (json.dumps(v, default=str) if isinstance(v, (list, dict)) else v) for k, v in summ.items()}]).T.rename(
        columns={0: "value"}).to_csv(out / "mi_summary.csv")
    lodo.to_csv(out / "mi_leave_one_donor_out.csv", index=False)
    fig2(per, bal, summ, out)
    return summ | dict(balanced=bal.to_dict("records"))


def fig2(per, bal, summ, out):
    s = per.sort_values("MI_bits").reset_index()
    r = np.arange(1, len(s) + 1)
    lo_m, hi_m = summ["mean_mi_ci"]
    with style():
        fig = plt.figure(figsize=(180 * MM, 90 * MM))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.28, left=0.07, right=0.98, top=0.9, bottom=0.3)
        axA, axB = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])

        axA.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        axA.axhspan(lo_m, hi_m, color=HIGHLIGHT, lw=0, zorder=0)
        axA.axhline(summ["mean_mi_bits"], color=INK, lw=0.9, zorder=3)
        axA.axhline(PERFECT_ONE_VS_REST, color=AXIS, lw=0.7, ls=(0, (2, 2)), zorder=1)
        axA.vlines(r, s.MI_boot_ci_low, s.MI_boot_ci_high, color=COL_MI, alpha=0.35, lw=0.6, zorder=2)
        axA.scatter(r, s.MI_bits, s=4, color=COL_MI, lw=0, zorder=4)
        axA.text(3, PERFECT_ONE_VS_REST + 0.012, f"one type at 0, three at 1: {PERFECT_ONE_VS_REST:.3f} bits",
                 fontsize=5.8, color=SECONDARY, va="bottom")
        axA.text(len(s) * 0.02, hi_m + 0.012,
                 f"panel mean {summ['mean_mi_bits']:.3f} bits/CpG (95% CI {lo_m:.3f}–{hi_m:.3f})",
                 fontsize=6, color=INK, va="bottom")
        axA.set_xlim(0, len(s) + 1); axA.set_ylim(0, max(PERFECT_ONE_VS_REST, s.MI_boot_ci_high.max()) + 0.06)
        axA.set_xlabel(f"Locked identity CpGs, ranked by MI (n = {len(s)})")
        axA.set_ylabel("Single-CpG MI estimate (bits per CpG)")
        axA.set_title("A  Single-CpG MI about cell type, full Roy cohort (not age-stratified)", loc="left", pad=4)

        full = bal.iloc[-1]; sub = bal.iloc[:-1]
        axB.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        axB.axhline(summ["mean_mi_bits"], color=INK, lw=0.9, zorder=1)
        axB.vlines(sub.donors_per_cell_type, sub.q025, sub.q975, color=COL_MI, lw=1.4, zorder=2)
        axB.scatter(sub.donors_per_cell_type, sub.mean_mi, s=14, color=COL_MI, edgecolor="white", lw=0.6, zorder=3)
        axB.scatter([full.donors_per_cell_type], [full.mean_mi], s=16, marker="D", color=INK, edgecolor="white", lw=0.6, zorder=3)
        axB.text(full.donors_per_cell_type, full.mean_mi - 0.004, f"all {int(full.donors_per_cell_type)}\ncomplete donors",
                 fontsize=5.6, color=INK, ha="center", va="top")
        axB.set_xlim(0.5, full.donors_per_cell_type + 2.5)
        axB.text(full.donors_per_cell_type + 2.4, summ["mean_mi_bits"] + 0.003,
                 f"full cohort,\n{summ['n_donors']} donors", fontsize=5.6, color=SECONDARY, ha="right", va="bottom")
        axB.set_xticks(list(bal.donors_per_cell_type))
        axB.set_xlabel("Donors per cell type (same donors in all four types)")
        axB.set_ylabel("Mean single-CpG MI (bits per CpG)")
        axB.set_title("B  Balanced donor subsampling", loc="left", pad=4)

        fig.text(0.07, 0.03,
                 "Roy GSE184269 sorted cells: monocyte, naive B, naive CD4 T, NK; equal cell-type weights. A: per-CpG lines are "
                 f"95% donor-bootstrap intervals ({MI_N_BOOT:,} replicates; a donor keeps all its profiles).\n"
                 f"B: mean and 2.5–97.5% range over {BALANCED_DRAWS:,} draws without replacement from donors with all four types; "
                 f"black line, full cohort ({summ['n_donors']} donors, unbalanced).\n"
                 f"Not age-stratified: no Roy experiment has ≥ {AGE_RULE['min_complete_donors_per_group']} donors with all four "
                 f"types in both young and old groups ({summ['feasibility_short']}); pooling experiments confounds age with batch and sex.",
                 fontsize=5.6, color=SECONDARY, va="bottom", linespacing=1.4)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"Fig2_mi_descriptive_roy.{ext}", dpi=300)
        plt.close(fig)
    a = s[["probe_id", "direction", "MI_bits", "MI_boot_ci_low", "MI_boot_ci_high"]].assign(panel="A", rank=r)
    b = bal.assign(panel="B")
    m = pd.DataFrame([dict(panel="A", element="panel_mean", MI_bits=summ["mean_mi_bits"], MI_boot_ci_low=lo_m,
                           MI_boot_ci_high=hi_m),
                      dict(panel="A", element="reference_one_vs_rest", MI_bits=PERFECT_ONE_VS_REST)])
    pd.concat([a, m, b], ignore_index=True).to_csv(out / "Fig2_mi_descriptive_roy_plotted_values.csv", index=False)


# =============================================================================== report
def write_report(p1: dict, p2: dict, lock: dict, out: Path):
    P = p1["primary"]
    res = pd.DataFrame(p1["results"])
    get = lambda m, o: res[(res.model == m) & (res.outcome == o)].iloc[0]
    sens = [get("primary_full", f"BCE_eps{e:g}") for e in (EPS_PRIMARY,) + EPS_SENSITIVITY]
    clip = pd.DataFrame(p1["clipping"]); cls = pd.DataFrame(p1["classes"]).set_index("direction")
    un = get("unadjusted", f"BCE_eps{EPS_PRIMARY:g}"); hy = get("primary_full", "BCE_hypo_only")
    bal = pd.DataFrame(p2["balanced"])
    lodo = p2["lodo_most_influential"]
    f = lambda x, d=4: f"{x:+.{d}f}"
    counts = pd.DataFrame([
        dict(part="BCE", item="locked identity CpGs", n=p1["n_cpgs"]),
        dict(part="BCE", item="target y = 0 (atlas hypomethylated in monocytes)", n=p1["n_y0"]),
        dict(part="BCE", item="target y = 1 (atlas hypermethylated in monocytes)", n=p1["n_y1"]),
        dict(part="BCE", item="MESA evaluation donors scored", n=p1["n_evaluation"]),
        dict(part="BCE", item="evaluation donors aged 45-49 (baseline)", n=p1["n_baseline"]),
        dict(part="BCE", item="donor x CpG values", n=p1["n_evaluation"] * p1["n_cpgs"]),
        *[dict(part="BCE", item=f"values clipped at eps = {r.epsilon:g}", n=int(r.n_clipped)) for r in clip.itertuples()],
        dict(part="MI", item="Roy donors", n=p2["n_donors"]),
        dict(part="MI", item="Roy profiles", n=p2["n_profiles"]),
        *[dict(part="MI", item=f"donors with {t}", n=int(v)) for t, v in p2["donors_per_type"].items()],
        dict(part="MI", item="donors with all four types (balanced-resampling pool)", n=int(bal.pool_of_complete_donors.iloc[0])),
        dict(part="MI", item="locked CpGs on EPIC", n=p2["n_locked_cpgs"]),
        dict(part="MI", item="shared CpGs (valid in all profiles)", n=p2["n_shared_cpgs"]),
        dict(part="MI", item="CpGs dropped (>= 1 invalid value)", n=p2["n_cpgs_dropped_invalid"]),
    ])
    counts.to_csv(out / "counts.csv", index=False)
    rerun = f".venv/bin/python -I {SCRIPT} --overwrite"
    txt = f"""# Follow-up: target cross-entropy and single-CpG MI at the locked monocyte identity CpGs

Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} by `{SCRIPT}`. **Outside the original analysis lock.** The lock (`04_lock/lock.json`, written {lock['written_utc']}) was verified read-only before any computation (decision `proceed`; constants and hashed files unchanged). Nothing under stages 01–08 was written.

Rerun: `{rerun}`

## 1. BCE versus recorded age in MESA CD14+ monocytes

**Definition (mathematical).** Idealized binary target per CpG from the atlas marker direction: y = 0 for a monocyte-hypomethylated marker, y = 1 for a monocyte-hypermethylated marker. Per donor and CpG, BCE = −y log₂β − (1−y) log₂(1−β), β clipped to [ε, 1−ε]; donor BCE = mean over the {p1['n_cpgs']} CpGs (bits per CpG). It measures **mismatch from idealized targets**, not entropy of the cells, information loss or damage.

**Targets and atlas values** (`bce_target_panel.csv`, `bce_target_classes.csv`):

| Target | CpGs | Atlas monocyte β, mean (min–max) | Atlas comparator mean β | MESA 45–49 mean β | Atlas-monocyte BCE (bits) | MESA 45–49 BCE (bits) |
|---|---|---|---|---|---|---|
""" + "\n".join(
        f"| y = {int(r.target_y)} ({d}) | {int(r.n_cpgs)} | {r.atlas_monocyte_beta_mean:.3f} ({r.atlas_monocyte_beta_min:.3f}–{r.atlas_monocyte_beta_max:.3f}) | "
        f"{r.atlas_comparator_mean_beta_mean:.3f} | {r.mesa_baseline_beta_mean:.3f} | {r.atlas_monocyte_bce_mean:.3f} | {r.mesa_baseline_bce_mean:.3f} |"
        for d, r in cls.iterrows()) + f"""

The targets are idealized: the atlas monocyte values themselves are not 0 or 1, so the atlas monocyte profile already scores {(cls.atlas_monocyte_bce_mean * cls.n_cpgs).sum() / cls.n_cpgs.sum():.3f} bits per CpG. The MESA 45–49 baseline is about twice that, in line with the higher array β at these CpGs (stage 03: MESA reference +0.145 above the atlas monocyte value). That gap mixes platform, preprocessing and population differences; it is not an age effect. With one y = 1 CpG, the score is essentially the hypomethylated-marker score.

**Donors.** {p1['n_evaluation']:,} held-out evaluation donors (recorded age {p1['age_min']:.0f}–{p1['age_max']:.0f}); the 94 reference donors are not scored. Model: OLS of donor BCE on recorded age per decade with racegendersite, bcell, tcell, nkcell, neutro and chip fixed effects (stage 05 design); 95% percentile intervals from {C.N_BOOT:,} donor-bootstrap replicates (seed {C.BOOT_SEED}); HC3 SE alongside.

**Results.**

| Quantity | Estimate | 95% CI |
|---|---|---|
| Baseline BCE, evaluation donors aged 45–49 (n = {p1['n_baseline']}) | {P['baseline_45_49_mean']:.4f} bits/CpG | {P['baseline_ci_low']:.4f} to {P['baseline_ci_high']:.4f} |
| **Adjusted change per decade** | **{f(P['slope_bits_per_cpg_per_decade'])} bits/CpG** | **{f(P['slope_ci_low'])} to {f(P['slope_ci_high'])}** |
| as % of the 45–49 baseline per decade | {P['slope_pct_of_baseline']:+.2f}% | – |
| HC3 SE of the adjusted change | {P['hc3_se']:.4f} | – |
| Unadjusted change per decade | {f(un.slope_bits_per_cpg_per_decade)} | {f(un.slope_ci_low)} to {f(un.slope_ci_high)} |
| Hypomethylated markers only ({p1['n_y0']} CpGs), adjusted | {f(hy.slope_bits_per_cpg_per_decade)} | {f(hy.slope_ci_low)} to {f(hy.slope_ci_high)} |

Covariate adjustment raises the slope (unadjusted +{un.slope_bits_per_cpg_per_decade:.4f}), as it did for the locked signed shift in stage 05.

**Clipping sensitivity** (`bce_clipping.csv`). Observed MESA β at these CpGs range from {p1['beta_min']:.3f} to {p1['beta_max']:.3f}, so no value was clipped at any ε and the estimates are identical:

| ε | Values clipped (of {p1['n_evaluation'] * p1['n_cpgs']:,}) | Baseline | Adjusted change per decade (95% CI) |
|---|---|---|---|
""" + "\n".join(
        f"| {e:g} | {int(c.n_clipped)} | {s.baseline_45_49_mean:.4f} | {f(s.slope_bits_per_cpg_per_decade)} ({f(s.slope_ci_low)} to {f(s.slope_ci_high)}) |"
        for e, c, s in zip((EPS_PRIMARY,) + EPS_SENSITIVITY, clip.itertuples(), sens)) + f"""

Atlas monocyte values: {p1['atlas_monocyte_values_clipped']} of {p1['n_cpgs']} are exactly 0 or 1 and are clipped at ε = {EPS_PRIMARY:g} in the descriptive atlas BCE column only.

**Interpretation.** Older donors sit slightly further from the idealized monocyte-marker targets: about {abs(P['slope_pct_of_baseline']):.1f}% of the baseline mismatch per decade. At y = 0 sites BCE is −log₂(1−β), an increasing function of β, so this re-expresses the locked signed shift (methylation at hypomethylated markers rising ≈ 0.3 pp per decade; stage 05) on a log-loss scale. It is a monotone per-CpG transform of the same β values, not independent evidence (guardrail 11), and it inherits the same open origin: cell-intrinsic change, CD14+ subset composition or residual contamination are not separated (the composition score failed validation, stage 08). The {p1['n_outlier_profiles']} donors with grossly shifted identity profiles (stage 05b) are included and flagged in `bce_donor_values.csv`. Cross-sectional slope; not a transition rate.

Figure 1: `Fig1_bce_vs_age.pdf/.png`; plotted values `Fig1_bce_vs_age_plotted_values.csv`. The adjusted trend is drawn at covariate means (it passes through the mean age and mean BCE); its band is the pointwise 95% range of the bootstrap lines.

## 2. Single-CpG MI about cell type

**Definition (mathematical).** For CpG j and donor group g, p[c,j,g] = donor-weighted mean β of sorted cell type c; MI[j,g] = H(mean_c p[c,j,g]) − mean_c H(p[c,j,g]) in bits, H the binary entropy with H(0) = H(1) = 0, equal cell-type weights (`itoa.statistics.marker_fidelity.label_information`). This is a plug-in estimate for one binary methylation state at a time; it says nothing about joint organization across CpGs (guardrail 5), and the probability is a population mean β, not a per-cell state.

**Which MI figure was feasible, and why: the descriptive, non-age-stratified figure.**

- MESA GSE56046 is CD14+ monocytes only, so it cannot supply cell-type MI at any age. A fixed Loyfer comparator measured once (3 donors aged 50–56) does not substitute for a second lineage measured in both age groups.
- MESA GSE56581 CD4+ arrays: the matrix is not on disk, and its 214 arrays share no chips with the monocyte arrays (lineage confounded with processing batch); only 29 paired participants are aged ≥ 70. Not downloaded.
- Roy GSE184269 (the only multi-lineage source on disk). Prespecified rule here: at least {AGE_RULE['min_complete_donors_per_group']} donors with all four cell types in each age group within one experiment. **It fails.** {p2['feasibility_reason']} Full table: `mi_age_feasibility.csv`; donor list: `mi_roy_donors.csv`.

No age contrast was fitted and no age-stratified MI was computed.

**Descriptive estimate, full Roy cohort.** {p2['n_profiles']} profiles from {p2['n_donors']} donors (monocyte {p2['donors_per_type']['Monocyte']}, naive B {p2['donors_per_type']['Naive_B']}, naive CD4 T {p2['donors_per_type']['Naive_CD4_T']}, NK {p2['donors_per_type']['NK']}). Shared panel: {p2['n_shared_cpgs']} of {p2['n_locked_cpgs']} locked CpGs with valid values in every profile ({p2['n_cpgs_dropped_invalid']} dropped for ≥ 1 failed-detection value; {p2['n_hyper_in_shared']} hypermethylated marker retained). Intervals: {MI_N_BOOT:,} donor-bootstrap replicates, each donor carrying all of its profiles (GT015's profiles from two experiments stay together).

| Quantity | Value |
|---|---|
| **Mean single-CpG MI across the shared panel** | **{p2['mean_mi_bits']:.3f} bits/CpG (95% CI {p2['mean_mi_ci'][0]:.3f}–{p2['mean_mi_ci'][1]:.3f})** |
| Median (range) per CpG | {p2['median_mi_bits']:.3f} ({p2['min_mi_bits']:.3f}–{p2['max_mi_bits']:.3f}) |
| Reference: one type at 0, three at 1 | {PERFECT_ONE_VS_REST:.3f} bits |
| Available-case mean over all {p2['n_locked_cpgs']} CpGs (check) | {p2['mean_mi_available_case_all_locked']:.3f} |
| Leave-one-donor-out range of the mean | {p2['lodo_mean_mi_range'][0]:.3f}–{p2['lodo_mean_mi_range'][1]:.3f} (largest change: leaving out {lodo['left_out']}) |

Per-CpG MI, cell-type means and intervals: `mi_per_cpg.csv`.

**Donor-count sensitivity (balanced resampling)** (`mi_balanced_resampling.csv`): n donors drawn without replacement from the {int(bal.pool_of_complete_donors.iloc[0])} donors with all four types; the same donors supply every type.

| Donors per type | Mean MI (bits/CpG) | 2.5–97.5% over draws |
|---|---|---|
""" + "\n".join(f"| {int(r.donors_per_cell_type)} | {r.mean_mi:.3f} | {r.q025:.3f}–{r.q975:.3f} |" for r in bal.itertuples()) + f"""

The average of the plug-in estimate barely moves with donor count ({bal.mean_mi.iloc[0]:.3f} bits at 2 donors per type vs {bal.mean_mi.iloc[-1]:.3f} at {int(bal.donors_per_cell_type.iloc[-1])}), so at these CpGs small groups do not bias the panel mean much. Its spread from donor choice widens as donors fall: {bal.q025.iloc[0]:.3f}–{bal.q975.iloc[0]:.3f} bits at 2 donors per type, against {bal.q025.iloc[3]:.3f}–{bal.q975.iloc[3]:.3f} at {int(bal.donors_per_cell_type.iloc[3])}. The 2-young-versus-2-old overlap in Roy experiment 2 would therefore compare two estimates that each vary by roughly that 2-donor range from donor choice alone. Any future age contrast should use equal donor counts per type in both groups.

Figure 2: `Fig2_mi_descriptive_roy.pdf/.png` (A: per-CpG MI, ranked, with bootstrap intervals and the panel mean; B: balanced subsampling); plotted values `Fig2_mi_descriptive_roy_plotted_values.csv`. Labelled as single-CpG MI estimates in bits per CpG.

**Interpretation.** Each locked CpG carries some information about which of these four sorted types a population came from: {p2['mean_mi_bits']:.3f} bits on average, about {100 * p2['mean_mi_bits'] / PERFECT_ONE_VS_REST:.0f}% of the {PERFECT_ONE_VS_REST:.3f} bits of a perfect one-versus-three pattern. The shortfall comes from intermediate array β: across the shared panel, mean β is {p2['mean_p_by_type']['Monocyte']:.3f} in monocytes and {p2['mean_p_by_type']['Naive_B']:.3f}, {p2['mean_p_by_type']['Naive_CD4_T']:.3f} and {p2['mean_p_by_type']['NK']:.3f} in naive B, naive CD4 T and NK, so within-type binary entropy stays high ({p2['mean_within_type_H_bits']:.3f} bits on average, against {p2['mean_H_of_mean_bits']:.3f} for the pooled mean). Because β is a population mean, intermediate values can come from cell-to-cell heterogeneity, allele-specific methylation, impure sorting or array compression (Roy arrays are not background-corrected); this analysis cannot tell these apart. Roy's naive B and naive CD4 T gates are subsets of the atlas gates. These estimates describe sorted populations in one cohort at one time; they make no claim about age.

## Files

`bce_target_panel.csv`, `bce_target_classes.csv`, `bce_donor_values.csv`, `bce_clipping.csv`, `bce_results.csv`, `Fig1_bce_vs_age.{{pdf,png}}`, `Fig1_bce_vs_age_plotted_values.csv`; `mi_age_feasibility.csv`, `mi_roy_donors.csv`, `mi_per_cpg.csv`, `mi_summary.csv`, `mi_balanced_resampling.csv`, `mi_leave_one_donor_out.csv`, `Fig2_mi_descriptive_roy.{{pdf,png}}`, `Fig2_mi_descriptive_roy_plotted_values.csv`; `counts.csv`, `run_manifest.json`. Math: `target_cross_entropy`, `weighted_lineage_means`, `label_information` in `src/itoa/statistics/marker_fidelity.py` (tests in `tests/test_marker_fidelity.py`).
"""
    (out / "report.md").write_text(txt)


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--overwrite", action="store_true"); a = ap.parse_args()
    S5 = load_stage05()
    lock = S5.verify_lock()                                # read-only; raises if anything locked changed
    out = C.prepare(OUT, a.overwrite)
    p1 = part1(S5, out)
    p2 = part2(out)
    write_report(p1, p2, lock, out)
    inputs = [C.PANEL / "identity_panel.csv", C.AUDIT / "mesa_donors.csv", C.AUDIT / "roy_reuse.csv", C.FEAS_MANIFEST,
              C.AGE / "posthoc_outlier_donors.csv", C.MESA_CACHE / "beta.npy", C.ROY_CACHE / "beta.npy", C.ROY_CACHE / "valid.npy"]
    man = dict(written_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), script=SCRIPT,
               rerun=f".venv/bin/python -I {SCRIPT} --overwrite", original_lock_written=lock["written_utc"],
               original_lock_verified=True, outside_lock=True,
               constants=dict(EPS_PRIMARY=EPS_PRIMARY, EPS_SENSITIVITY=EPS_SENSITIVITY, BASELINE_AGES=BASELINE_AGES,
                              N_BOOT=C.N_BOOT, BOOT_SEED=C.BOOT_SEED, MI_TYPES=MI_TYPES, MI_N_BOOT=MI_N_BOOT,
                              MI_SEED=MI_SEED, BALANCED_N=BALANCED_N, BALANCED_DRAWS=BALANCED_DRAWS,
                              AGE_GROUPS=AGE_GROUPS, AGE_RULE=AGE_RULE),
               inputs={str(p.relative_to(C.REPO)) if p.is_relative_to(C.REPO) else str(p): C.sha256(p) for p in inputs})
    (out / "run_manifest.json").write_text(json.dumps(man, indent=2))
    print((out / "report.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())

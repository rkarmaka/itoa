"""Stage 09: main and supplementary figures (PDF, SVG, 600-dpi PNG) with plotted-value tables.

Palette (validated with the dataviz validator, light mode): Monocyte #257de0, CD4 #f47230, third series
#00b894; controls neutral gray. Orange/aqua sit below 3:1 contrast on white, so every series is
direct-labelled or legended and every plotted value is exported as CSV next to the figure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import data_access as A  # noqa: E402

from itoa.statistics import identity_information as ii  # noqa: E402

MONO, CD4, THIRD, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
COL = {"Monocyte": MONO, "CD4": CD4}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "lines.linewidth": 1.5, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.titleweight": "bold",
                     "axes.titlelocation": "left"})
W = 180 / 25.4


def save(fig, name, folder, data: dict[str, pd.DataFrame]):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(folder / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(folder / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    pdir = folder / "plot_data"; pdir.mkdir(exist_ok=True)
    for k, v in data.items():
        v.to_csv(pdir / f"{name}__{k}.csv", index=False)


def tag(ax, letter):
    ax.text(-0.18, 1.06, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", color=INK)


def ols_band(x, y, z=None, grid=None):
    """Fitted mean and 95% HC3 band at the grid (sex centred at its mean)."""
    X = ii.age_design(x, C.REF_AGE, 1, z)
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; r = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    S = XtXi @ (X.T * ((r / (1 - h)) ** 2)) @ X @ XtXi
    G = np.column_stack([np.ones(len(grid)), (grid - C.REF_AGE) / 10] + ([np.zeros(len(grid))] * (X.shape[1] - 2)))
    fit = G @ b; se = np.sqrt(np.einsum("ij,jk,ik->i", G, S, G))
    return fit, fit - 1.96 * se, fit + 1.96 * se


def scatter_fit(ax, df, metric, cell, label, grid=np.arange(45, 84), alpha=0.35, s=4):
    d = df.dropna(subset=[metric])
    ax.scatter(d.age, d[metric], s=s, color=COL[cell], alpha=alpha, linewidths=0, rasterized=True)
    g = grid[(grid >= d.age.min()) & (grid <= d.age.max())]
    f, lo, hi = ols_band(d.age.to_numpy(float), d[metric].to_numpy(float), d.female.to_numpy(float), g)
    ax.fill_between(g, lo, hi, color=COL[cell], alpha=0.18, linewidth=0)
    ax.plot(g, f, color=COL[cell], label=label)
    return pd.DataFrame(dict(age=g, fit=f, ci_low=lo, ci_high=hi, metric=metric, cell_type=cell, series=label))


# =============================================================================================== Fig 1
def fig1():
    ref = pd.read_csv(C.REF / "loyfer_reference_all_eligible.csv.gz", index_col=0)
    lock = pd.read_csv(C.RES / "locked_mesa_identity_cpgs.csv", index_col=0)
    val = pd.read_csv(C.RES / "reference_validation.csv")
    harm = pd.read_csv(C.RES / "cpg_harmonization_report.csv")
    meta = A.metadata(); pairs = A.matched()
    fig = plt.figure(figsize=(W, 6.6))
    gs = fig.add_gridspec(2, 12, hspace=0.62, wspace=3.2, height_ratios=[1.05, 1])
    # a: Loyfer reference construction
    ax = fig.add_subplot(gs[0, 0:4]); tag(ax, "a")
    ax.hexbin(ref.q_CD4_total, ref.q_Monocyte, gridsize=60, cmap="Greys", bins="log", mincnt=1, linewidths=0)
    for dname, c in (("mono_hyper", MONO), ("mono_hypo", CD4)):
        s_ = lock[lock.direction == dname]
        ax.scatter(s_.q_CD4_total, s_.q_Monocyte, s=1.2, color=c, alpha=0.5, linewidths=0, rasterized=True)
    bb = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85)
    ax.text(0.03, 0.55, f"monocyte-hyper\n{(lock.direction == 'mono_hyper').sum():,} CpGs", color=INK, transform=ax.transAxes, fontsize=5.8, bbox=bb)
    ax.text(0.97, 0.62, f"monocyte-hypo\n{(lock.direction == 'mono_hypo').sum():,} CpGs", color=INK, transform=ax.transAxes, ha="right", fontsize=5.8, bbox=bb)
    ax.set_xlabel("Loyfer CD4+ T (total) methylation"); ax.set_ylabel("Loyfer monocyte methylation")
    ax.set_title(f"Loyfer reference\n{len(ref):,} eligible CpGs (gray)", loc="left")
    # b: heatmap
    ax = fig.add_subplot(gs[0, 6:12]); tag(ax, "b")
    rng = np.random.default_rng(1)
    pick = np.sort(np.concatenate([rng.choice(np.flatnonzero(lock.direction == d_), 150, replace=False) for d_ in ("mono_hyper", "mono_hypo")]))
    sel = lock.iloc[pick].sort_values(["direction", "q_Monocyte"])
    refm = (pairs.age >= C.REF_BAND[0]) & (pairs.age <= C.REF_BAND[1])
    mm = A.betas("mono", pairs.participant[refm], sel.index).mean(0); mc = A.betas("cd4", pairs.participant[refm], sel.index).mean(0)
    allref = ref.loc[sel.index]
    cols = {"Mono 49": sel.mono_d49, "Mono 51": sel.mono_d51, "Mono 54": sel.mono_d54,
            "CD4 49": sel.cd4_d49, "CD4 51": sel.cd4_d51, "CD4 54": sel.cd4_d54,
            "CD4 naive": allref.q_CD4_naive, "CD4 CM": allref.q_CD4_central_memory,
            "CD4 EM": allref.q_CD4_effector_memory, "MESA mono": mm, "MESA CD4": mc}
    H = np.column_stack([np.asarray(v, float) for v in cols.values()]).T
    im = ax.imshow(H, aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(list(cols), fontsize=5.6)
    ax.set_xticks([])
    nh = (sel.direction == "mono_hyper").sum()
    ax.set_xlabel(f"300 panel CpGs (random 150 per direction): monocyte-hyper | monocyte-hypo")
    ax.axhline(5.5, color="white", lw=1.5); ax.axhline(8.5, color="white", lw=1.5); ax.axvline(nh - 0.5, color="white", lw=1.5)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.13, aspect=40)
    cb.set_label("methylation (array β or WGBS fraction)", fontsize=6); cb.ax.tick_params(labelsize=5.5)
    ax.set_title("Identity panel: Loyfer donors/subtypes and MESA (45–54 mean)", loc="left")
    # c: validation
    ax = fig.add_subplot(gs[1, 0:3]); tag(ax, "c")
    v = val[val.validation == "leave-one-atlas-donor-out"].copy()
    order = ["100", "500", "1000", "5000", "all"]
    for i, s_ in enumerate(order):
        vv = v[v.panel_size.astype(str) == s_]
        ax.scatter(np.full(len(vv), i) - 0.12, vv.heldout_mi_bits, s=10, color=INK, zorder=3)
        ax.scatter(np.full(len(vv), i) + 0.12, vv.train_mi_bits, s=10, facecolor="white", edgecolor=INK, zorder=3)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(["100", "500", "1k", "5k", "all"])
    ax.set_xlabel("panel size (top-K by margin)"); ax.set_ylabel("Loyfer identity MI (bits/CpG)")
    ax.scatter([], [], s=10, color=INK, label="held-out donor"); ax.scatter([], [], s=10, facecolor="white", edgecolor=INK, label="training donors")
    ax.legend(frameon=False, loc="lower left", handletextpad=0.2, fontsize=5.6)
    ax.set_title(f"Held-out donor\nretention ≥ {v.retention.min():.3f}", loc="left")
    # d: harmonization
    ax = fig.add_subplot(gs[1, 3:6]); tag(ax, "d")
    hh = harm.copy(); hh["short"] = ["450K rows", "cg probes", "unique hg38 autosomal", "hg38 CpG", "no Zhou mask", "finite in all arrays",
                                     "detection ≤1% fail", "Loyfer ≥10 reads"][: len(hh)]
    ax.barh(range(len(hh))[::-1], hh.probes_remaining / 1000, color="#d9d9d9", height=0.7)
    for i, (n, s_) in enumerate(zip(hh.probes_remaining, hh.short)):
        ax.text(6, len(hh) - 1 - i, f"{s_}: {n:,}", va="center", fontsize=4.9, color=INK)
    ax.set_yticks([]); ax.set_xlabel("probes remaining (thousands)"); ax.spines["left"].set_visible(False); ax.set_xlim(0, 640)
    ax.set_title(f"Probe harmonization\n→ panel {len(lock):,} CpGs", loc="left")
    # e: transfer
    ax = fig.add_subplot(gs[1, 6:9]); tag(ax, "e")
    pt = pd.read_csv(C.RES / "platform_transfer.csv").iloc[0]
    dl = (lock.q_Monocyte - lock.q_CD4_total).to_numpy()
    mmf = A.betas("mono", pairs.participant[refm], lock.index).mean(0); mcf = A.betas("cd4", pairs.participant[refm], lock.index).mean(0)
    ax.scatter(dl, mmf - mcf, s=1, color=INK, alpha=0.25, linewidths=0, rasterized=True)
    ax.plot([-1, 1], [-1, 1], color=GRAY, lw=0.8, ls="--")
    ax.set_xlabel("Loyfer monocyte − CD4"); ax.set_ylabel("MESA mono − CD4 (β)")
    ax.text(0.03, 0.97, f"r = {pt.pearson_r:.3f}\nslope {pt.slope_mesa_on_loyfer:.2f}\nsign agreement {pt.sign_agreement:.0%}",
            transform=ax.transAxes, va="top", fontsize=5.6)
    ax.set_title("Cross-platform\ntransfer", loc="left")
    # f: age distributions
    ax = fig.add_subplot(gs[1, 9:12]); tag(ax, "f")
    bins = np.arange(44.5, 85.5, 5)
    me = meta[(meta.cell_type == "Monocyte") & meta.eligible]
    ax.hist(me.age_recorded, bins=bins, color=MONO, alpha=0.3, density=True, label=f"monocytes, all (n={len(me):,})")
    ax.hist(pairs.age, bins=bins, histtype="step", color=CD4, lw=1.4, density=True, label=f"matched pairs (n={len(pairs)})")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.legend(frameon=False, loc="upper right", fontsize=5.3)
    for x in (54.5, 64.5):
        ax.axvline(x, color=GRAY, lw=0.6, ls=":")
    cnt = pairs.age_band.value_counts()
    ax.set_xlabel("recorded age (y; MESA Exam 1)"); ax.set_ylabel("share of arrays per year")
    ax.set_title("MESA cohorts\n" + ", ".join(f"{b}: {cnt.get(b, 0)}" for b in ("45-54", "55-64", "65+")), loc="left")
    save(fig, "Figure1_identity_reference", C.FIG, dict(
        validation=v, harmonization=hh, heatmap=pd.DataFrame(H.T, columns=list(cols), index=sel.index).reset_index(),
        transfer=pd.DataFrame(dict(cpg=lock.index, loyfer_diff=dl, mesa_diff=mmf - mcf)),
        ages=pd.DataFrame(dict(cohort=["monocyte_all"] * len(me) + ["matched"] * len(pairs),
                               age=np.r_[me.age_recorded, pairs.age]))))


# =============================================================================================== Fig 2
def fig2():
    dm = pd.read_csv(C.RES / "donor_metrics.csv")
    dec = pd.read_csv(C.RES / "mismatch_decomposition.csv")
    sl = pd.read_csv(C.RES / "_cache/metric_slopes.csv")
    fig, axes = plt.subplots(2, 3, figsize=(W, 5.0)); fig.subplots_adjust(hspace=0.62, wspace=0.62)
    out = {}
    def sltxt(panel, cohort, cell, metric, fmt, unit):
        r = sl[(sl.panel == panel) & (sl.cohort == cohort) & (sl.cell_type == cell) & (sl.metric == metric)].iloc[0]
        return f"{r.estimate_per_decade:{fmt}} {unit}/decade\n(95% CI {r.boot_ci_low:{fmt}} to {r.boot_ci_high:{fmt}})"
    bg = dm[dm.panel == "background"]
    # a monocyte noise
    ax = axes[0, 0]; tag(ax, "a")
    d = bg[(bg.cohort == "all_monocytes")]
    out["a"] = scatter_fit(ax, d, "L_N_dB", "Monocyte", "monocytes (n=1,200)", s=3, alpha=0.25)
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_ylabel("L_N (dB re 45–54 mean)"); ax.set_xlabel("recorded age (years)")
    ax.set_title("Monocytes (n=1,200)\nresidual dispersion, background")
    ax.text(0.03, 0.97, sltxt("background", "all_monocytes", "Monocyte", "L_N_dB", "+.2f", "dB"), transform=ax.transAxes, va="top", fontsize=5.8)
    # b CD4 noise
    ax = axes[0, 1]; tag(ax, "b")
    d = bg[(bg.cohort == "matched") & (bg.cell_type == "CD4")]
    out["b"] = scatter_fit(ax, d, "L_N_dB", "CD4", "CD4 (n=211)", s=5, alpha=0.4)
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_ylabel("L_N (dB re 45–54 mean)"); ax.set_xlabel("recorded age (years)")
    ax.set_title("CD4+ T cells (n=211)\nresidual dispersion, background")
    ax.text(0.03, 0.97, sltxt("background", "matched", "CD4", "L_N_dB", "+.2f", "dB"), transform=ax.transAxes, va="top", fontsize=5.8)
    # c reference mismatch (same-platform young reference), both cell types, matched
    ax = axes[0, 2]; tag(ax, "c")
    res = []
    for cell in ("Monocyte", "CD4"):
        d = bg[(bg.cohort == "matched") & (bg.cell_type == cell)].copy(); d["D_young_e3"] = d.D_young * 1e3
        res.append(scatter_fit(ax, d, "D_young_e3", cell, f"{cell} (matched)", s=4, alpha=0.3))
    out["c"] = pd.concat(res)
    ax.set_ylabel("D to 45–54 mean (×10⁻³ β²)"); ax.set_xlabel("recorded age (years)")
    ax.legend(frameon=False, loc="upper left", fontsize=5.6); ax.set_title("Same-platform reference\nmismatch, background (matched)")
    # d decomposition
    ax = axes[1, 0]; tag(ax, "d")
    dd = dec[(dec.reference == "MESA 45-54 mean") & (dec.cohort == "matched")].copy()
    xs, labels = [], []
    k = 0
    for panel, pl in (("background", "background"), ("identity_primary", "identity")):
        for cell in ("Monocyte", "CD4"):
            for b in ("45-54", "55-64", "65+"):
                r = dd[(dd.panel == panel) & (dd.cell_type == cell) & (dd.age_band == b)].iloc[0]
                ax.bar(k, r.dispersion * 1e3, color=COL[cell], alpha=0.45, width=0.8, edgecolor="white", linewidth=0.5)
                ax.bar(k, r.systematic * 1e3, bottom=r.dispersion * 1e3, color=COL[cell], width=0.8, edgecolor="white", linewidth=0.5)
                xs.append(k); labels.append(b); k += 1
            k += 0.6
        k += 0.6
    ax.set_xticks(xs); ax.set_xticklabels(labels, rotation=90, fontsize=5.2)
    ax.set_ylabel("mismatch (×10⁻³ β²)")
    ax.text(0.02, 0.98, "light: between-donor dispersion\ndark: systematic divergence\nblue monocyte, orange CD4", transform=ax.transAxes, va="top", fontsize=5.4)
    ax.text(0.25, -0.30, "background", transform=ax.transAxes, ha="center", fontsize=6); ax.text(0.75, -0.30, "identity panel", transform=ax.transAxes, ha="center", fontsize=6)
    ax.set_title("Decomposition vs 45–54\nMESA mean (matched)")
    out["d"] = dd
    # e entropy
    ax = axes[1, 1]; tag(ax, "e")
    d = bg[bg.cohort == "all_monocytes"]
    out["e"] = scatter_fit(ax, d, "entropy_bits", "Monocyte", "monocytes (n=1,200)", s=3, alpha=0.25)
    ax.set_ylabel("marginal entropy (bits/CpG)"); ax.set_xlabel("recorded age (years)")
    ax.set_title("Monocytes (n=1,200)\nmarginal entropy, background")
    ax.text(0.03, 0.97, sltxt("background", "all_monocytes", "Monocyte", "entropy_bits", "+.4f", "bits"), transform=ax.transAxes, va="top", fontsize=5.8)
    ax = axes[1, 2]; tag(ax, "f")
    d = bg[(bg.cohort == "matched") & (bg.cell_type == "CD4")]
    out["f"] = scatter_fit(ax, d, "entropy_bits", "CD4", "CD4 (n=211)", s=5, alpha=0.4)
    ax.set_ylabel("marginal entropy (bits/CpG)"); ax.set_xlabel("recorded age (years)")
    ax.set_title("CD4+ T cells (n=211)\nmarginal entropy, background")
    ax.text(0.03, 0.97, sltxt("background", "matched", "CD4", "entropy_bits", "+.4f", "bits"), transform=ax.transAxes, va="top", fontsize=5.8)
    save(fig, "Figure2_disorder", C.FIG, {**out, "donors": bg})


# =============================================================================================== Fig 3
def fig3():
    mi = pd.read_csv(C.RES / "identity_mi_by_age.csv"); grp = pd.read_csv(C.RES / "identity_mi_by_age_group.csv")
    per = pd.read_csv(C.RES / "identity_mi_per_cpg.csv"); perm = np.load(C.RES / "_cache/perm_age_delta.npy")
    pairs = A.matched()
    fig = plt.figure(figsize=(W, 5.8)); gs = fig.add_gridspec(2, 6, hspace=0.75, wspace=1.4)
    ax = fig.add_subplot(gs[0, 0:2]); tag(ax, "a")
    ax.fill_between(mi.age, mi.ci_low, mi.ci_high, color=THIRD, alpha=0.2, linewidth=0)
    ax.plot(mi.age, mi.identity_mi_bits_per_cpg, color=INK, label="continuous model (95% CI)")
    ax.errorbar(grp.mean_age, grp.identity_mi_bits_per_cpg, yerr=[grp.identity_mi_bits_per_cpg - grp.ci_low, grp.ci_high - grp.identity_mi_bits_per_cpg],
                fmt="o", ms=4, color=THIRD, mec="white", mew=0.6, elinewidth=1, capsize=0, label="age bands (plug-in)")
    ax.set_xlabel("recorded age (years)"); ax.set_ylabel("identity MI  I(C;M) (bits/CpG)")
    ax.set_ylim(0.150, 0.19); ax.legend(frameon=False, loc="lower left", fontsize=5.6); ax.set_title("Monocyte–CD4 identity MI\n(matched, n = 211)")
    ax = fig.add_subplot(gs[0, 2:4]); tag(ax, "b")
    ax.fill_between(mi.age, mi.delta_ci_low, mi.delta_ci_high, color=THIRD, alpha=0.2, linewidth=0)
    ax.plot(mi.age, mi.delta_from_ref, color=INK)
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.add_patch(plt.Rectangle((74.3, np.percentile(perm, 2.5)), 1.4, np.percentile(perm, 97.5) - np.percentile(perm, 2.5), color=GRAY, alpha=0.35, lw=0))
    ax.text(73.6, np.percentile(perm, 2.5), "age-permutation\n95% null range", ha="right", va="bottom", fontsize=5.2, color=INK2)
    r = mi[mi.age == C.OLD_AGE].iloc[0]
    ax.text(0.03, 0.96, f"ΔI(50→75) = {r.delta_from_ref:+.4f} bits/CpG\n95% CI {r.delta_ci_low:+.4f} to {r.delta_ci_high:+.4f}", va="top",
            transform=ax.transAxes, fontsize=5.8)
    ax.set_xlabel("recorded age (years)"); ax.set_ylabel("ΔI from age 50 (bits/CpG)"); ax.set_title("Absolute change\nfrom age 50")
    ax = fig.add_subplot(gs[0, 4:6]); tag(ax, "c")
    ax.fill_between(mi.age, 100 * mi.retention_ci_low, 100 * mi.retention_ci_high, color=THIRD, alpha=0.2, linewidth=0)
    ax.plot(mi.age, 100 * mi.retention, color=INK); ax.axhline(100, color=GRAY, lw=0.6)
    ax.text(0.03, 0.96, f"R(75) = {100 * r.retention:.1f}%\n(95% CI {100 * r.retention_ci_low:.1f}–{100 * r.retention_ci_high:.1f}%)", va="top",
            transform=ax.transAxes, fontsize=5.8)
    ax.set_xlabel("recorded age (years)"); ax.set_ylabel("I(a) / I(50) (%)"); ax.set_title("Relative retention\n(not capped)")
    ax = fig.add_subplot(gs[1, 0:2]); tag(ax, "d")
    bins = np.linspace(-0.06, 0.06, 61)
    for dname, c, lab in (("mono_hyper", MONO, "monocyte-hyper"), ("mono_hypo", CD4, "monocyte-hypo")):
        x = per[per.direction == dname].delta_mi
        ax.hist(x.clip(-0.06, 0.06), bins=bins, histtype="step", color=c, lw=1.4, label=f"{lab}: n={len(x):,}, mean {x.mean():+.4f}")
    ax.axvline(0, color=GRAY, lw=0.6)
    ax.set_xlabel("per-CpG ΔI_j, 50→75 (bits; ±0.06 clip)"); ax.set_ylabel("CpGs"); ax.set_ylim(0, ax.get_ylim()[1] * 1.35); ax.legend(frameon=False, loc="upper left", fontsize=5.0)
    ax.set_title("CpG-level ΔI\n(CpGs not independent)")
    # representative CpGs
    q = per.delta_mi.quantile([0.05, 0.5, 0.95]).to_numpy()
    reps = [per.iloc[(per.delta_mi - v).abs().argmin()] for v in q]
    rep_rows = []
    sub = gs[1, 2:6].subgridspec(1, 3, wspace=0.3)
    for k, (rp, lab) in enumerate(zip(reps, ["decreasing (5th pct)", "stable (median)", "increasing (95th pct)"])):
        ax = fig.add_subplot(sub[0, k])
        if k == 0:
            ax.text(-0.45, 1.32, "e", transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK)
        bm = A.betas("mono", pairs.participant, [rp.cpg_id])[:, 0]; bc = A.betas("cd4", pairs.participant, [rp.cpg_id])[:, 0]
        for b_, cell in ((bm, "Monocyte"), (bc, "CD4")):
            ax.scatter(pairs.age, b_, s=3, color=COL[cell], alpha=0.4, linewidths=0, rasterized=True)
            g = np.arange(45, 76)
            f, lo, hi = ols_band(pairs.age.to_numpy(float), b_, pairs.female.to_numpy(float), g.astype(float))
            ax.plot(g, f, color=COL[cell], lw=1.2)
            rep_rows.append(pd.DataFrame(dict(cpg=rp.cpg_id, cell_type=cell, age=g, fit=f)))
        ax.set_ylim(-0.02, 1.02); ax.set_xlabel("age", fontsize=6)
        if k == 0:
            ax.set_ylabel("β")
        ax.set_title(f"{rp.cpg_id} ({rp.direction.replace('mono_', 'mono-')})\n{lab}\nΔI {rp.delta_mi:+.3f} bits", fontsize=5.3, loc="left", fontweight="normal")
    ax.scatter([], [], s=8, color=MONO, label="monocyte"); ax.scatter([], [], s=8, color=CD4, label="CD4")
    ax.legend(frameon=False, loc="center right", fontsize=5.5)
    counts = grp[["age_band", "n_donors"]]
    fig.text(0.13, 0.005, "Matched donors per band: " + ", ".join(f"{r.age_band}: {r.n_donors}" for r in counts.itertuples()) +
             f"  (paired bootstrap B = {C.N_BOOT}; 8,577 CpGs; model β ~ age + sex per cell type)", fontsize=6, color=INK2)
    save(fig, "Figure3_identity_information", C.FIG, dict(curve=mi, bands=grp, per_cpg=per, perm_null=pd.DataFrame(dict(delta=perm)),
                                                          representative=pd.concat(rep_rows)))


# =============================================================================================== Fig 4
def fig4():
    sl = pd.read_csv(C.RES / "_cache/metric_slopes.csv"); bs = pd.read_csv(C.RES / "bootstrap_summary.csv")
    das = pd.read_csv(C.RES / "decoder_age_slopes.csv"); prof = pd.read_csv(C.RES / "decoder_profiles.csv")
    dm = pd.read_csv(C.RES / "donor_metrics.csv"); mi = pd.read_csv(C.RES / "identity_mi_by_age.csv")
    rows = []
    def rel(panel, cohort, cell, metric, label):
        r = sl[(sl.panel == panel) & (sl.cohort == cohort) & (sl.cell_type == cell) & (sl.metric == metric)].iloc[0]
        rows.append(dict(label=label, est=100 * r.estimate_per_decade / r.value_at_50, lo=100 * r.boot_ci_low / r.value_at_50,
                         hi=100 * r.boot_ci_high / r.value_at_50, group=cell))
    for cell, coh in (("Monocyte", "matched"), ("CD4", "matched")):
        rel("background", coh, cell, "residual_power", f"{cell}: residual dispersion N (background)")
        rel("background", coh, cell, "D_young", f"{cell}: mismatch to 45–54 mean (background)")
        rel("background", coh, cell, "entropy_bits", f"{cell}: marginal entropy (background)")
        rel("identity_primary", coh, cell, "residual_power", f"{cell}: residual dispersion N (identity panel)")
        rel("identity_primary", coh, cell, "entropy_bits", f"{cell}: marginal entropy (identity panel)")
    pr = bs.set_index("quantity")
    i50 = pr.loc["I(50)", "estimate"]
    rows.append(dict(label="Identity MI I(C;M) (identity panel)", est=100 * pr.loc["Delta I per decade", "estimate"] / i50,
                     lo=100 * pr.loc["Delta I per decade", "ci_low"] / i50, hi=100 * pr.loc["Delta I per decade", "ci_high"] / i50, group="joint"))
    s = das[das.metric == "atlas_axis_separation"].iloc[0]
    rows.append(dict(label="Atlas-axis separation t_mono − t_CD4 (decoder)", est=100 * s.estimate_per_decade / s.mean_value,
                     lo=100 * s.hc3_ci_low / s.mean_value, hi=100 * s.hc3_ci_high / s.mean_value, group="joint"))
    fr = pd.DataFrame(rows)
    fig = plt.figure(figsize=(W, 4.8)); gs = fig.add_gridspec(2, 5, hspace=0.7, wspace=0.95, width_ratios=[1, 1, 0.55, 1, 1])
    ax = fig.add_subplot(gs[:, 0:2]); ax.text(-1.05, 1.03, "a", transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK)
    y = np.arange(len(fr))[::-1]
    col = [COL.get(g, INK) for g in fr.group]
    ax.hlines(y, fr.lo, fr.hi, color=col, lw=1.6)
    ax.scatter(fr.est, y, color=col, s=18, zorder=3, edgecolor="white", linewidth=0.5)
    ax.axvline(0, color=GRAY, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(fr.label, fontsize=5.4)
    ax.set_xlabel("change per decade, % of value at age 50 (95% CI)")
    ax.set_title("Relative change per decade (matched, n = 211)")
    for yy, r_ in zip(y, fr.itertuples()):
        ax.text(1.02, yy, f"{r_.est:+.1f}% ({r_.lo:+.1f}, {r_.hi:+.1f})", transform=ax.get_yaxis_transform(), fontsize=5.0, va="center", color=INK)
    # small multiples: each metric in its own units
    bgm = dm[(dm.panel == "background") & (dm.cohort == "matched")]
    spec = [("L_N_dB", "L_N (dB)", "b"), ("D_young", "D to 45–54 mean (β²)", "c"), ("entropy_bits", "entropy (bits/CpG)", "d")]
    out = {"forest": fr}
    for k, (m, lab, letter) in enumerate(spec):
        ax = fig.add_subplot(gs[k // 2, 3 + k % 2]); tag(ax, letter)
        res = []
        for cell in ("Monocyte", "CD4"):
            d = bgm[bgm.cell_type == cell]
            g = np.arange(45, 76, 1.0)
            f, lo, hi = ols_band(d.age.to_numpy(float), d[m].to_numpy(float), d.female.to_numpy(float), g)
            ax.fill_between(g, lo, hi, color=COL[cell], alpha=0.18, lw=0); ax.plot(g, f, color=COL[cell], label=cell)
            res.append(pd.DataFrame(dict(age=g, fit=f, lo=lo, hi=hi, cell=cell, metric=m)))
        ax.set_ylabel(lab, fontsize=6); ax.set_xlabel("age", fontsize=6)
        ax.set_title({"b": "Residual dispersion", "c": "Same-platform mismatch", "d": "Marginal entropy"}[letter], fontsize=6.5)
        if k == 0:
            ax.legend(frameon=False, fontsize=5.5, loc="upper left")
        out[m] = pd.concat(res)
    ax = fig.add_subplot(gs[1, 4]); tag(ax, "e")
    ax.fill_between(mi.age, mi.ci_low, mi.ci_high, color=THIRD, alpha=0.2, lw=0); ax.plot(mi.age, mi.identity_mi_bits_per_cpg, color=INK)
    ax.set_ylabel("I(C;M) (bits/CpG)", fontsize=6); ax.set_xlabel("age", fontsize=6); ax.set_title("Identity MI", fontsize=6.5)
    save(fig, "Figure4_disorder_vs_information", C.FIG, out)


# =============================================================================================== Fig 5
def fig5():
    sens = pd.read_csv(C.RES / "sensitivity_analysis.csv"); grp = pd.read_csv(C.RES / "identity_mi_by_age_group.csv")
    perf = pd.read_csv(C.RES / "decoder_performance.csv"); prof = pd.read_csv(C.RES / "decoder_profiles.csv")
    perm = np.load(C.RES / "_cache/perm_age_delta.npy"); nd = pd.read_csv(C.RES / "finite_sample_subsampling.csv")
    bs = pd.read_csv(C.RES / "bootstrap_summary.csv").set_index("quantity")
    fig = plt.figure(figsize=(W, 6.4)); gs = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.75, width_ratios=[1.5, 1, 1])
    ax = fig.add_subplot(gs[:, 0]); tag(ax, "a")
    s = sens[~sens.category.isin(["random control panel", "clipping"]) & sens.delta.notna()].copy()
    s = s[s.contrast_age == C.OLD_AGE].reset_index(drop=True)
    y = np.arange(len(s))[::-1]
    ctrl = s.category.isin(["control panel"])
    ax.axvspan(bs.loc["Delta I(75)-I(50)", "ci_low"], bs.loc["Delta I(75)-I(50)", "ci_high"], color=THIRD, alpha=0.12, lw=0)
    ax.hlines(y, s.delta_ci_low, s.delta_ci_high, color=np.where(ctrl, GRAY, INK), lw=1.2)
    ax.scatter(s.delta, y, s=12, color=np.where(ctrl, GRAY, INK), zorder=3)
    ax.axvline(0, color=GRAY, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels([f"{a} [{c}]" for a, c in zip(s.analysis.str.slice(0, 48), s.category)], fontsize=4.9)
    ax.set_xlabel("ΔI(50→75), bits/CpG (95% bootstrap CI)\nshaded: primary 95% CI; gray: control panels")
    ax.set_title("Sensitivity analyses")
    ax = fig.add_subplot(gs[0, 1]); tag(ax, "b")
    rp = sens[sens.category == "random control panel"]
    ctrlp = sens[sens.analysis.isin(["loyfer_invariant_sizematched", "loyfer_invariant_all"])]
    ax.scatter(np.full(len(rp), 1), rp.I_ref, s=8, color=GRAY, label="random panels (20)")
    ax.scatter(np.full(len(ctrlp), 2), ctrlp.I_ref, s=8, color=INK2, label="Loyfer-invariant")
    ax.scatter([0], [bs.loc["I(50)", "estimate"]], s=16, color=THIRD, label="identity panel")
    ax.set_yscale("log"); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["identity", "random", "invariant"], fontsize=6)
    ax.set_ylabel("I(50) (bits/CpG, log scale)"); ax.set_title("Control panels")
    ax = fig.add_subplot(gs[0, 2]); tag(ax, "c")
    ax.hist(perm, bins=40, color=GRAY, alpha=0.7)
    ax.axvline(bs.loc["Delta I(75)-I(50)", "estimate"], color=INK, lw=1.2)
    pr = pd.read_csv(C.RES / "permutation_results.csv").iloc[0]
    ax.text(0.03, 0.97, f"observed ΔI {bs.loc['Delta I(75)-I(50)', 'estimate']:+.4f}\nage-permutation p = {pr.p_two_sided:.2f}",
            transform=ax.transAxes, va="top", fontsize=5.8)
    ax.set_xlabel("ΔI(50→75) under age permutation"); ax.set_ylabel("permutations"); ax.set_title("Age-permutation null")
    ax = fig.add_subplot(gs[1, 1]); tag(ax, "d")
    for cell in ("Monocyte", "CD4"):
        d = prof[prof.cell_type == cell]
        ax.scatter(d.age, d.atlas_axis_t, s=3, color=COL[cell], alpha=0.4, linewidths=0, label=cell, rasterized=True)
    ax.axhline(0.5, color=GRAY, lw=0.6, ls="--")
    ax.set_xlabel("recorded age"); ax.set_ylabel("Loyfer atlas-axis coordinate t\n(1 = monocyte ref., 0 = CD4 ref.)", fontsize=6)
    r = perf[perf.decoder.str.startswith("Loyfer-fixed atlas axis (CV")].iloc[0]
    ax.text(0.97, 0.42, f"rule t > ½:\nbalanced accuracy {r.rule_t_gt_half_balanced_accuracy:.3f}", transform=ax.transAxes, ha="right", va="center", fontsize=5.4)
    ax.legend(frameon=False, fontsize=5.4, loc="center left", bbox_to_anchor=(0.0, 0.58)); ax.set_title("Loyfer-fixed decoder")
    ax = fig.add_subplot(gs[1, 2]); tag(ax, "e")
    ax.errorbar(grp.age_band, grp.balanced_mean, yerr=[grp.balanced_mean - grp.balanced_p2_5, grp.balanced_p97_5 - grp.balanced_mean],
                fmt="o", color=THIRD, ms=4, label=f"balanced n={int(grp.balanced_n.iloc[0])}")
    ax.scatter(grp.age_band, grp.identity_mi_bits_per_cpg, s=10, color=INK, marker="_", label="all donors")
    ax.set_ylim(0.160, 0.190)
    ax.text(0.03, 0.04, f"label-swap null ≈ {grp.label_swap_null_mean.mean():.4f} bits/CpG\n(65+ band has n = {int(grp.balanced_n.iloc[0])}: no subsampling spread)",
            transform=ax.transAxes, fontsize=5.0, color=INK2)
    ax.set_ylabel("band identity MI (bits/CpG)"); ax.set_xlabel("age band"); ax.set_title("Balanced subsampling")
    ax.legend(frameon=False, fontsize=5.3, loc="upper right")
    save(fig, "Figure5_robustness", C.FIG, dict(sensitivity=s, controls=pd.concat([rp, ctrlp]), perm=pd.DataFrame(dict(delta=perm)),
                                               decoder=prof, bands=grp, finite_n=nd))


# =============================================================================================== supplementary
def supp():
    meta = A.metadata(); geno = pd.read_csv(C.META / "genotype_concordance_with_ids.csv")
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.6)); fig.subplots_adjust(hspace=0.55, wspace=0.45)
    ax = axes[0, 0]; tag(ax, "a")
    for cell in ("Monocyte", "CD4"):
        ax.hist(meta[meta.cell_type == cell].chrx_island_mean, bins=60, histtype="step", color=COL[cell], lw=1.2, label=cell, density=True)
    ax.set_xlabel("mean β, chrX CpG-island probes"); ax.set_ylabel("density"); ax.legend(frameon=False); ax.set_title("Array-inferred sex")
    ax = axes[0, 1]; tag(ax, "b")
    ax.hist(geno.r_claimed, bins=40, color=INK, alpha=0.7, label="claimed pair")
    ax.hist(geno.r_next_other, bins=40, color=GRAY, alpha=0.7, label="best other array")
    ax.axvline(0.9, color=INK2, ls="--", lw=0.6); ax.set_xlabel("genotype correlation (65 SNP probes)"); ax.set_ylabel("CD4 arrays")
    ax.legend(frameon=False, fontsize=5.5); ax.set_title("Donor matching verification")
    ax = axes[0, 2]; tag(ax, "c")
    for cell in ("Monocyte", "CD4"):
        d = meta[(meta.cell_type == cell)]
        ax.scatter(d.chip.astype(str).rank(method="dense"), d.age_recorded, s=2, color=COL[cell], alpha=0.5, label=cell, rasterized=True)
    ax.set_xlabel("chip (rank; series share no chips)"); ax.set_ylabel("recorded age")
    ax.set_title("Batch × age\n(blue monocyte, orange CD4)")
    ax = axes[1, 0]; tag(ax, "d")
    ab = pd.read_csv(C.RES / "age_by_sex_matched.csv", index_col=0)
    xb = np.arange(len(ab))
    ax.bar(xb - 0.2, ab["F"], width=0.38, color=INK2, label="F (array-inferred)")
    ax.bar(xb + 0.2, ab["M"], width=0.38, color="#d9d9d9", label="M (array-inferred)")
    for i, (f_, m_) in enumerate(zip(ab["F"], ab["M"])):
        ax.text(i - 0.2, f_ + 0.5, str(f_), ha="center", fontsize=5.5); ax.text(i + 0.2, m_ + 0.5, str(m_), ha="center", fontsize=5.5)
    ax.set_xticks(xb); ax.set_xticklabels(ab.index); ax.set_ylabel("matched participants"); ax.set_xlabel("age band")
    ax.set_ylim(0, ab.values.max() * 1.6); ax.legend(frameon=False, fontsize=5.0, ncol=1, loc="upper right")
    ax.set_title(f"Age × sex (matched)\nmissing β: {int((meta.missing_frac > 0).sum())} arrays")
    ax = axes[1, 1]; tag(ax, "e")
    pur = pd.read_csv(C.RES / "purity_contamination_summary.csv")
    p = pairs_ = A.matched()
    for cell, col in (("Monocyte", "mono_tcell"), ("CD4", "cd4_mono")):
        ax.scatter(p.age, p[col], s=4, color=COL[cell], alpha=0.5, label=f"{cell}: {col.split('_')[1]} score", rasterized=True)
    ax.set_xlabel("recorded age"); ax.set_ylabel("expression contamination score"); ax.legend(frameon=False, fontsize=5.5)
    ax.set_title("Purity proxies (matched)")
    ax = axes[1, 2]; tag(ax, "f")
    loo = pd.read_csv(C.RES / "influence_leave_one_out.csv")
    ax.scatter(loo.age, loo.change * 1e3, s=5, color=INK, alpha=0.6)
    ax.axhline(0, color=GRAY, lw=0.6); ax.set_xlabel("recorded age of omitted donor"); ax.set_ylabel("change in ΔI (×10⁻³ bits/CpG)")
    ax.set_title("Leave-one-donor-out influence")
    save(fig, "SuppFig1_QC_batch_influence", C.SUPP, dict(genotype=geno.drop(columns=["participant", "best_match"]), loo=loo, purity=pur))

    syn = pd.read_csv(C.RES / "synthetic_scenarios_raw.csv"); bias = pd.read_csv(C.RES / "synthetic_bias_by_n.csv")
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.3)); fig.subplots_adjust(wspace=0.45)
    ax = axes[0]; tag(ax, "a")
    order = ["A", "B", "C", "F"]
    for k, s_ in enumerate(order):
        d = syn[syn.scenario == s_]
        yv = d.f2_delta_mi if s_ == "F" else d.delta_mi
        ax.scatter(np.full(len(d), k) + np.random.default_rng(k).uniform(-0.15, 0.15, len(d)), yv, s=5, color=INK, alpha=0.6)
        ax.scatter([k + 0.3], [d.truth_delta_mi.mean()], marker="_", s=80, color=THIRD)
    ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(["A disorder\nstable C", "B converge", "C diverge", "F technical\npull"], fontsize=5.5)
    ax.set_ylabel("estimated ΔI 50→75 (bits/CpG)"); ax.set_title("Scenarios A–C, F (20 reps)\nteal tick = true ΔI")
    ax = axes[1]; tag(ax, "b")
    for sep, c in ((0.0, INK), (0.6, THIRD)):
        d = bias[bias.separation == sep]
        ax.errorbar(d.n_per_type, d.bias, yerr=d.sd / np.sqrt(50), fmt="o-", color=c, ms=3, label=f"true separation {sep}")
    ax.set_xscale("log"); ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_xlabel("donors per cell type"); ax.set_ylabel("plug-in bias (bits/CpG)"); ax.legend(frameon=False, fontsize=5.5)
    ax.set_title("Scenario E: finite-sample bias")
    ax = axes[2]; tag(ax, "c")
    d = syn[syn.scenario == "D"]
    ax.scatter(np.zeros(len(d)), d.mi_frac20 - d.truth_mi, s=5, color=INK); ax.scatter(np.ones(len(d)), d.mi_frac50 - d.truth_mi, s=5, color=INK)
    ax.scatter(np.full(len(d), 2), d.mi_frac80 - d.truth_mi, s=5, color=INK); ax.axhline(0, color=GRAY, lw=0.6)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["20%", "50%", "80%"]); ax.set_xlabel("share of type-1 samples")
    ax.set_ylabel("estimate − truth (bits/CpG)"); ax.set_title("Scenario D: abundance")
    save(fig, "SuppFig2_synthetic_validation", C.SUPP, dict(scenarios=syn, bias=bias))

    sens = pd.read_csv(C.RES / "sensitivity_analysis.csv")
    cex = pd.read_csv(C.RES / "cross_entropy_by_age.csv")
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.8)); fig.subplots_adjust(wspace=0.95)
    ax = axes[0]; tag(ax, "a")
    s = sens[sens.category.isin(["panel size", "CD4 reference", "high-confidence", "CD4 subtype-variable CpGs", "existing panel", "platform coverage"])]
    s = s.sort_values("I_ref")
    yy = np.arange(len(s))
    ax.barh(yy, s.I_ref, color="#d9d9d9", height=0.7)
    ax.set_yticks(yy); ax.set_yticklabels([a.replace("identity_", "").replace("_", " ") for a in s.analysis], fontsize=4.8)
    for y_, r_ in zip(yy, s.itertuples()):
        ax.text(r_.I_ref + 0.005, y_, f"ΔI {r_.delta:+.4f}", va="center", fontsize=4.6)
    ax.set_xlabel("I(50) (bits/CpG)"); ax.set_xlim(0, 0.5); ax.set_title("Panels and CD4 references")
    ax = axes[1]; tag(ax, "b")
    k = cex[cex.kind == "reverse KL clip sensitivity"]
    for (panel, coh, cell), d in k.groupby(["panel", "cohort", "cell_type"]):
        ax.plot(d.eps, d.slope_per_decade, "o-" if panel == "background" else "s--", ms=3, lw=1, color=COL[cell],
                label=f"{cell}, {coh.replace('_', ' ')}, {'background' if panel == 'background' else 'identity'}")
    ax.set_xscale("log"); ax.set_xlabel("clip ε for reference q"); ax.set_ylabel("reverse-KL slope (bits/CpG/decade)")
    ax.legend(frameon=False, fontsize=4.6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.28)); ax.set_title("Clipping sensitivity (reverse KL)")
    ax = axes[2]; tag(ax, "c")
    nd = pd.read_csv(C.RES / "finite_sample_subsampling.csv")
    ax.errorbar(nd.n_participants, nd.mean_I50, yerr=nd.sd_I50, fmt="o-", color=INK, ms=3)
    ax.set_xlabel("participants (subsample)"); ax.set_ylabel("I(50) (bits/CpG)"); ax.set_title("I(50) vs sample size")
    save(fig, "SuppFig3_panels_clipping_samplesize", C.SUPP, dict(panels=s, clip=k, subsample=nd))


def main() -> int:
    C.verify_lock()
    for f in (fig1, fig2, fig3, fig4, fig5, supp):
        print("drawing", f.__name__, flush=True); f()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

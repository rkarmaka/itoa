"""Stage p05: figures (PDF, SVG, 600-dpi PNG) with every plotted value exported to figures/plot_data/.

Colour roles (dataviz validator, light mode): cell type Monocyte #257de0, CD4 #f47230; panel identity published
#00b894 (aqua), locked 8,577 #6a4ce2 (violet); matched background and all-eligible neutral grays (controls, not a
categorical hue). Methylation heatmaps use the single-hue blue ramp (100 -> 700). Aqua, orange and gray sit below
3:1 contrast on white, so every series is legended or direct-labelled and all values are in plot_data CSVs.

Fig1  published biomarkers in the Loyfer blood atlas (single 450K CpG)
Fig2  younger (45-54) versus older (65+) MESA methylation at the published markers
Fig3  BCE (Loyfer reference), excess BCE (younger MESA reference) and cross-lineage BCE versus continuous age
Fig4  identity MI versus continuous age (population I(a) and donor-level paired JSD)
Fig5  identity minus matched-background contrasts of age-related change (normalized and raw-intensity betas)
Fig6  distribution of individual CpG age effects
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pmcommon as P  # noqa: E402

from itoa.statistics import identity_information as ii  # noqa: E402

BC, BA = P.BC, P.BA
MONO, CD4, PUB, LOCK, GRAY, LGRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#9c9c9c", "#cfcfcf", "#191919", "#666666"
COL = {"Monocyte": MONO, "CD4": CD4}
BLUES = LinearSegmentedColormap.from_list("blue_ramp", ["#f5f9fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
                                                        "#1757ac", "#0e3d7e"])
BLUES.set_bad("#e6e6e6")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "lines.linewidth": 1.5, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False})
W = 180 / 25.4
PROFILE_ORDER = ["Monocyte", "CD4", "CD4_naive", "CD4_central_memory", "CD4_effector_memory", "CD8", "NK", "B", "Granulocyte"]
PROFILE_LABEL = {"Monocyte": "Mono", "CD4": "CD4", "CD4_naive": "CD4 naive", "CD4_central_memory": "CD4 CM",
                 "CD4_effector_memory": "CD4 EM", "CD8": "CD8", "NK": "NK", "B": "B", "Granulocyte": "Gran"}


def save(fig, name, data: dict[str, pd.DataFrame]):
    P.FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(P.FIG / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(P.FIG / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    pdir = P.FIG / "plot_data"; pdir.mkdir(exist_ok=True)
    for k, v in data.items():
        v.to_csv(pdir / f"{name}__{k}.csv", index=False)


def tag(ax, letter, x=-0.16):
    ax.text(x, 1.04, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", color=INK)


def ols_band(x, y, z, grid):
    X = ii.age_design(x, P.REF_AGE, 1, z)
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; r = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    S = XtXi @ (X.T * ((r / (1 - h)) ** 2)) @ X @ XtXi
    G = np.column_stack([np.ones(len(grid)), (grid - P.REF_AGE) / 10, np.zeros(len(grid))])
    fit = G @ b; se = np.sqrt(np.einsum("ij,jk,ik->i", G, S, G))
    return fit, fit - 1.96 * se, fit + 1.96 * se, b[1]


def marker_order(ver):
    an = ver[ver.analysed].copy()
    an["d"] = an.loyfer_CD4_mean - an.loyfer_Monocyte_mean
    an["gorder"] = an.group.map({"Blood-Mono+Macro": 0, "Blood-T": 1})
    return an.sort_values(["gorder", "d"], ascending=[True, False])


# ------------------------------------------------------------------ Fig 1
def fig1(ver):
    prof = pd.read_csv(P.RES / "loyfer_blood_profiles_at_markers.csv", dtype={"donor": str})
    order = marker_order(ver)
    cols = []
    for t in PROFILE_ORDER:
        cols += sorted(prof.profile[prof.cell_type == t].unique())
    M = prof.pivot_table(index="probe_id", columns="profile", values="meth", aggfunc="first").reindex(index=order.probe_id, columns=cols)
    fig = plt.figure(figsize=(W * 0.82, 6.4))
    ax = fig.add_axes([0.20, 0.08, 0.58, 0.84])
    im = ax.imshow(np.ma.masked_invalid(M.to_numpy()), aspect="auto", cmap=BLUES, vmin=0, vmax=1, interpolation="nearest")
    # column groups
    xs = 0
    for t in PROFILE_ORDER:
        n = sum(c.split("|")[0] == t for c in cols)
        ax.axvline(xs - 0.5, color="white", lw=1.6)
        ax.text(xs + n / 2 - 0.5, -1.0, PROFILE_LABEL[t], ha="center", va="bottom", fontsize=6, rotation=90, color=INK)
        xs += n
    ax.set_xticks([]); ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{p}  {str(g).split(';')[0]}" for p, g in zip(order.probe_id, order.s12_gene)], fontsize=4.6)
    nm = int((order.group == "Blood-Mono+Macro").sum())
    ax.axhline(nm - 0.5, color="white", lw=2.2)
    ax.text(-0.46, (nm - 1) / 2, "Loyfer S12\nBlood-Mono+Macro\n(unmethylated in\nmonocyte/macrophage)", transform=ax.get_yaxis_transform(),
            ha="center", va="center", fontsize=6, color=INK, rotation=90)
    ax.text(-0.46, nm + (len(order) - nm - 1) / 2, "Loyfer S12 Blood-T\n(broad T cell:\nCD4 and CD8)", transform=ax.get_yaxis_transform(),
            ha="center", va="center", fontsize=6, color=INK, rotation=90)
    for s in ax.spines.values():
        s.set_visible(False)
    # annotation strip
    ann = [("primary_panel_member", "MESA QC pass"), ("mono_vs_cd4_discriminating", "Mono vs CD4 >= 0.30"),
           ("in_locked_8577", "in locked 8,577")]
    axa = fig.add_axes([0.79, 0.08, 0.09, 0.84], sharey=ax)
    for k, (c, lab) in enumerate(ann):
        v = order[c].astype(bool).to_numpy()
        axa.scatter(np.full(v.sum(), k), np.flatnonzero(v), s=9, marker="s", color=INK, lw=0)
        axa.scatter(np.full((~v).sum(), k), np.flatnonzero(~v), s=9, marker="s", facecolor="white", edgecolor=INK2, lw=0.5)
        axa.text(k, -1.0, lab, rotation=90, ha="center", va="bottom", fontsize=5.5, color=INK)
    axa.set_xlim(-0.6, len(ann) - 0.4); axa.axis("off")
    cax = fig.add_axes([0.90, 0.30, 0.015, 0.3])
    cb = fig.colorbar(im, cax=cax); cb.set_label("Loyfer WGBS methylation\n(single 450K CpG; gray = <10 reads)", fontsize=6)
    cb.outline.set_visible(False)
    fig.suptitle("Published Loyfer 450K biomarkers (Table S12) across Loyfer blood profiles", x=0.2, ha="left", y=1.12,
                 fontsize=8, fontweight="bold")
    data = M.reset_index().melt(id_vars="probe_id", var_name="profile", value_name="meth")
    save(fig, "Fig1_published_markers_loyfer_heatmap", {"heatmap": data,
                                                        "annotations": order[["probe_id", "group", "s12_gene"] + [c for c, _ in ann]]})


# ------------------------------------------------------------------ Fig 2
def fig2(ver):
    pan = P.panels()
    order = marker_order(ver)
    order = order[order.probe_id.isin(pan["published_all"])]
    ids = order.probe_id.tolist()
    pairs = BA.matched()
    yng = pairs[(pairs.age >= P.YOUNG_BAND[0]) & (pairs.age <= P.YOUNG_BAND[1])].sort_values("age")
    old = pairs[pairs.age >= P.OLD_BAND[0]].sort_values("age")
    blocks, data, means = [], [], []
    for cell, key in (("Monocyte", "mono"), ("CD4", "cd4")):
        for lab, grp in (("45-54", yng), ("65+", old)):
            b = BA.betas(key, grp.participant, ids)
            blocks.append((cell, lab, b))
            data.append(pd.DataFrame(b.T, index=ids, columns=grp.donor_code).reset_index().melt(id_vars="index", var_name="donor_code",
                                                                                               value_name="beta")
                        .rename(columns={"index": "probe_id"}).assign(cell_type=cell, age_group=lab))
            means.append(pd.DataFrame(dict(probe_id=ids, cell_type=cell, age_group=lab, mean_beta=b.mean(axis=0), n=len(grp))))
    means = pd.concat(means)
    fig = plt.figure(figsize=(W, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[3.1, 0.9, 1.0], wspace=0.35, left=0.12, right=0.98, top=0.88, bottom=0.1)
    ax = fig.add_subplot(gs[0])
    full = np.hstack([b.T for *_, b in blocks] if False else [np.hstack([b.T, np.full((len(ids), 3), np.nan)]) for *_, b in blocks])
    im = ax.imshow(np.ma.masked_invalid(full), aspect="auto", cmap=BLUES, vmin=0, vmax=1, interpolation="nearest")
    x0 = 0
    for cell, lab, b in blocks:
        n = b.shape[0]
        ax.text(x0 + n / 2, -1.0, f"{cell}\n{lab} (n={n})", ha="center", va="bottom", fontsize=6.2, color=COL[cell], fontweight="bold")
        x0 += n + 3
    ax.set_yticks(range(len(ids))); ax.set_yticklabels(ids, fontsize=4.8); ax.set_xticks([])
    nm = int((order.group == "Blood-Mono+Macro").sum())
    ax.axhline(nm - 0.5, color="white", lw=2)
    ax.text(-0.19, (nm - 1) / 2, "Mono+Macro", transform=ax.get_yaxis_transform(), rotation=90, ha="center", va="center", fontsize=6)
    ax.text(-0.19, nm + (len(ids) - nm - 1) / 2, "broad T", transform=ax.get_yaxis_transform(), rotation=90, ha="center",
            va="center", fontsize=6)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.035, pad=0.02, aspect=40)
    cb.set_label("MESA beta (each column one participant, ordered by age within block)", fontsize=6); cb.outline.set_visible(False)
    tag(ax, "a", -0.12)
    axd = fig.add_subplot(gs[1], sharey=ax)
    mw0 = means.pivot_table(index=["probe_id", "cell_type"], columns="age_group", values="mean_beta").reset_index()
    mw0["diff"] = mw0["65+"] - mw0["45-54"]
    yp = {p: i for i, p in enumerate(ids)}
    for cell, off, mk in (("Monocyte", -0.15, "o"), ("CD4", 0.15, "s")):
        d_ = mw0[mw0.cell_type == cell]
        axd.scatter(d_["diff"], [yp[p] + off for p in d_.probe_id], s=9, color=COL[cell], marker=mk, lw=0, label=cell, zorder=3)
    axd.axvline(0, color=INK2, lw=0.6); axd.axhline(nm - 0.5, color=LGRAY, lw=0.8)
    axd.set_xlabel("mean beta: 65+ minus 45-54"); axd.tick_params(labelleft=False)
    axd.set_title("Older - younger"); axd.legend(fontsize=5.5, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2,
                                                 handletextpad=0.1)
    tag(axd, "b", -0.1)
    ax2 = fig.add_subplot(gs[2])
    mw = means.pivot_table(index=["probe_id", "cell_type"], columns="age_group", values="mean_beta").reset_index()
    for cell in ("Monocyte", "CD4"):
        d = mw[mw.cell_type == cell]
        ax2.scatter(d["45-54"], d["65+"], s=12, color=COL[cell], edgecolor="white", lw=0.4, label=cell, zorder=3)
    ax2.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.set_aspect("equal")
    ax2.set_xlabel("mean beta, age 45-54"); ax2.set_ylabel("mean beta, age 65+")
    ax2.legend(loc="upper left", handletextpad=0.2)
    ax2.set_title("Marker means, older vs younger")
    tag(ax2, "c", -0.3)
    fig.suptitle("Published Loyfer 450K markers in younger versus older MESA participants (matched cohort, normalized betas)",
                 x=0.12, ha="left", fontsize=8, fontweight="bold")
    save(fig, "Fig2_mesa_young_vs_old_patterns", {"donor_betas": pd.concat(data), "marker_means": means})


# ------------------------------------------------------------------ Fig 3
def fig3():
    d = pd.read_csv(P.RES / "normalized/donor_metrics.csv.gz")
    sl = pd.read_csv(P.RES / "normalized/donor_metric_slopes.csv")
    grid = np.linspace(45, 80, 50)
    mets = [("bce_loyfer_bits", "BCE vs fixed Loyfer reference", "bits/CpG", False, True),
            ("excess_bce_kl_young_bits", "Excess BCE vs younger MESA (KL)", "bits/CpG (log scale)", True, True),
            ("cross_lineage_bce_bits", "Cross-lineage BCE", "bits/CpG", False, False)]
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.9), gridspec_kw=dict(hspace=0.75, wspace=0.38))
    out = []
    def slope_txt(cell, pname, m):
        r = sl[(sl.cell_type == cell) & (sl.panel == pname) & (sl.metric == m)].iloc[0]
        return f"{r.estimate_per_decade:+.4f}/decade [{r.boot_ci_low:+.4f}, {r.boot_ci_high:+.4f}]", r
    for i, cell in enumerate(("Monocyte", "CD4")):
        for j, (m, title, ylab, logy, with_bg) in enumerate(mets):
            ax = axes[i, j]
            series = [("published_all", COL[cell], "published (42)")] + ([("bg_published", GRAY, "matched bg")] if with_bg else [])
            lines = []
            for pname, col, plab in series:
                s = d[(d.cell_type == cell) & (d.panel == pname) & (d.metric == m)]
                ax.scatter(s.age, s.value, s=5, color=col, alpha=0.55, lw=0, zorder=2)
                fit, lo, hi, b = ols_band(s.age.to_numpy(float), s.value.to_numpy(float), s.female.to_numpy(float), grid)
                ax.fill_between(grid, lo, hi, color=col, alpha=0.18, lw=0); ax.plot(grid, fit, color=col, lw=1.4)
                lines.append(f"{plab}: {slope_txt(cell, pname, m)[0]}")
                out.append(s.assign(series=plab))
            if not with_bg:
                bgv = d[(d.cell_type == cell) & (d.panel == "bg_published") & (d.metric == m)].value
                lines.append(f"matched bg (not shown): mean {bgv.mean():.3f}; {slope_txt(cell, 'bg_published', m)[0]}")
            ax.text(0.0, 1.03, "\n".join(lines), transform=ax.transAxes, va="bottom", ha="left", fontsize=5.0, color=INK)
            if logy:
                ax.set_yscale("log")
            ax.set_ylabel(ylab, fontsize=6); ax.set_xlabel("recorded age (years)")
            if i == 0:
                ax.text(0.0, 1.32, title, transform=ax.transAxes, fontsize=6.8, fontweight="bold", color=INK, va="bottom")
        axes[i, 0].text(-0.42, 0.5, cell, transform=axes[i, 0].transAxes, rotation=90, va="center", ha="center",
                        fontsize=8, fontweight="bold", color=COL[cell])
    fig.suptitle("Cross-entropy metrics versus continuous age (each point one participant; lines OLS + sex, 95% HC3 band; "
                 "slopes with 95% donor-bootstrap CI)", x=0.02, ha="left", y=1.04, fontsize=7.6, fontweight="bold")
    save(fig, "Fig3_bce_vs_age", {"donor_values": pd.concat(out)})


# ------------------------------------------------------------------ Fig 4
def fig4():
    c = pd.read_csv(P.RES / "normalized/identity_mi_by_age.csv")
    d = pd.read_csv(P.RES / "normalized/donor_metrics.csv.gz")
    sl = pd.read_csv(P.RES / "normalized/donor_metric_slopes.csv")
    ch = pd.read_csv(P.RES / "normalized/identity_mi_change.csv").set_index("panel")
    fig, axes = plt.subplots(2, 2, figsize=(W * 0.78, 4.6), gridspec_kw=dict(wspace=0.5, hspace=0.6))
    axes = axes.ravel()
    series = [("published_all", PUB, "published (42)"), ("published_mono", PUB, "Mono+Macro (23)"),
              ("published_T", PUB, "broad T (19)"), ("locked_8577", LOCK, "locked 8,577")]
    sty = {"published_all": "-", "published_mono": (0, (4, 1.5)), "published_T": (0, (1, 1.2)), "locked_8577": "-"}
    ax = axes[0]
    for k, col, lab in series:
        s = c[c.panel == k]
        ax.plot(s.age, s.identity_mi_bits_per_cpg, color=col, ls=sty[k], lw=1.4, label=lab)
        b = s.dropna(subset=["ci_low"])
        if k in ("published_all", "locked_8577"):
            ax.fill_between(b.age, b.ci_low, b.ci_high, color=col, alpha=0.16, lw=0)
    ax.set_xlabel("age (years)"); ax.set_ylabel("identity MI I(a) (bits/CpG)"); ax.set_title("Population I(a)")
    ax.legend(fontsize=5.3, loc="center right", bbox_to_anchor=(1.0, 0.66), handlelength=2.2)
    tag(ax, "a", -0.22)
    ax = axes[1]
    for k, col, lab in [series[0], series[3]]:
        s = c[c.panel == k]
        ax.plot(s.age, s.delta_from_50, color=col, lw=1.4, label=lab)
        b = s.dropna(subset=["delta_ci_low"])
        ax.fill_between(b.age, b.delta_ci_low, b.delta_ci_high, color=col, alpha=0.16, lw=0)
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlabel("age (years)"); ax.set_ylabel("I(a) - I(50) (bits/CpG)"); ax.set_title("Change from age 50")
    for k, col, y in (("published_all", PUB, 0.30), ("locked_8577", LOCK, 0.17)):
        r = ch.loc[k]
        ax.text(0.03, y, f"{'published' if k.startswith('pub') else 'locked'}: {100 * r.relative_change:+.1f}%\n"
                f"[{100 * r.relative_ci_low:+.1f}, {100 * r.relative_ci_high:+.1f}] at 75", transform=ax.transAxes, va="top",
                fontsize=5.2, color=INK)
    tag(ax, "b", -0.22)
    grid = np.linspace(45, 80, 50)
    out = [c]
    for ax, (k, col, lab), letter in ((axes[2], series[0], "c"), (axes[3], series[3], "d")):
        s = d[(d.panel == k) & (d.metric == "paired_jsd_bits")]
        ax.scatter(s.age, s.value, s=5, color=col, alpha=0.6, lw=0)
        fit, lo, hi, b = ols_band(s.age.to_numpy(float), s.value.to_numpy(float), s.female.to_numpy(float), grid)
        ax.fill_between(grid, lo, hi, color=col, alpha=0.18, lw=0); ax.plot(grid, fit, color=col, lw=1.4)
        r = sl[(sl.panel == k) & (sl.metric == "paired_jsd_bits")].iloc[0]
        ax.text(0.03, 0.03, f"{r.estimate_per_decade:+.4f} bits/CpG per decade\n[{r.boot_ci_low:+.4f}, {r.boot_ci_high:+.4f}]",
                transform=ax.transAxes, fontsize=5.2, color=INK)
        ax.set_title(f"Paired JSD: {lab}"); ax.set_xlabel("recorded age (years)"); ax.set_ylabel("within-participant JSD (bits/CpG)")
        tag(ax, letter, -0.22)
        out.append(s)
    fig.suptitle("Monocyte-CD4 identity information versus continuous age\n(marginal methylation; a-b bands 95% paired donor "
                 "bootstrap, c-d 95% HC3)", x=0.02, ha="left", y=1.02, fontsize=7.6, fontweight="bold")
    save(fig, "Fig4_mi_vs_age", {"curves": c, "paired_jsd": pd.concat(out[1:])})


# ------------------------------------------------------------------ Fig 5
def fig5():
    con = pd.concat([pd.read_csv(P.RES / f"{s}/panel_contrasts.csv") for s in ("normalized", "raw")])
    prim = pd.concat([pd.read_csv(P.RES / f"{s}/primary_test.csv") for s in ("normalized", "raw")])
    specs = [("per-CpG |age effect|", "mean_abs_slope", "per-CpG |b|\n(10^-3 beta per decade)", 1e3),
             ("toward-other-lineage drift", "toward_drift", "drift toward other lineage\n(10^-3 beta per decade)", 1e3),
             ("donor-level metric slope", "excess_bce_kl_young_bits", "excess BCE (KL vs younger MESA)\n(10^-3 bits/CpG per decade)", 1e3),
             ("donor-level metric slope", "bce_loyfer_bits", "BCE vs Loyfer\n(10^-3 bits/CpG per decade)", 1e3),
             ("donor-level metric slope", "L_N_dB", "residual dispersion L_N\n(dB per decade)", 1.0),
             ("donor-level metric slope", "entropy_bits", "methylation entropy\n(10^-3 bits/CpG per decade)", 1e3)]
    cats = [("published_matched_identity", "bg_published", "Monocyte", "published | Mono"),
            ("published_matched_identity", "bg_published", "CD4", "published | CD4"),
            ("locked_matched_identity", "bg_locked", "Monocyte", "locked | Mono"),
            ("locked_matched_identity", "bg_locked", "CD4", "locked | CD4")]
    alias = {"published_matched_identity": ("published_matched_identity", "published_all"),
             "locked_matched_identity": ("locked_matched_identity", "locked_8577")}
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.3), sharey=True, gridspec_kw=dict(hspace=0.7, wspace=0.18))
    rows = []
    for ax, (fam, met, lab, sc) in zip(axes.flat, specs):
        for yi, (a, b, cell, clab) in enumerate(cats):
            for src, mk, off in (("normalized", "o", -0.14), ("raw", "D", 0.14)):
                s = con[(con.family == fam) & (con.metric == met) & (con.cell_type == cell) & (con.panel_b == b) &
                        (con.beta_source == src) & con.panel_a.isin(alias[a])]
                if s.empty:
                    continue
                r = s.iloc[0]
                col = PUB if a.startswith("published") else LOCK
                ax.plot([sc * r.ci_low, sc * r.ci_high], [yi + off] * 2, color=col, lw=1.2)
                ax.scatter([sc * r.estimate], [yi + off], marker=mk, s=16 if mk == "o" else 12,
                           facecolor=col if src == "normalized" else "white", edgecolor=col, lw=0.9, zorder=3)
                rows.append(r.to_dict() | dict(category=clab))
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_yticks(range(len(cats))); ax.set_yticklabels([c[3] for c in cats], fontsize=6)
        ax.set_xlabel("identity minus matched background", fontsize=6); ax.set_title(lab, fontsize=6.4)
    axes[0, 0].invert_yaxis()
    axes.flat[0].scatter([], [], marker="o", color=INK2, s=14, label="normalized")
    axes.flat[0].scatter([], [], marker="D", facecolor="white", edgecolor=INK2, s=11, label="raw intensity")
    axes.flat[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.18), ncol=2, fontsize=5.5)
    p0 = prim[(prim.is_primary) & (prim.beta_source == "normalized")].iloc[0]
    fig.suptitle(f"Age-related change: identity CpGs minus matched non-identity CpGs (95% donor bootstrap). Primary pooled "
                 f"|b| contrast {p0.estimate:+.4f} [{p0.donor_boot_ci_low:+.4f}, {p0.donor_boot_ci_high:+.4f}]",
                 x=0.02, ha="left", y=1.0, fontsize=7.4, fontweight="bold")
    save(fig, "Fig5_identity_vs_matched_background", {"contrasts": pd.DataFrame(rows)})


# ------------------------------------------------------------------ Fig 6
def fig6():
    pan = P.panels()
    a = pd.read_csv(P.RES / "normalized/cpg_age_effects_all.csv.gz",
                    usecols=["probe_id", "cell_type", "slope_per_decade", "in_all_eligible"])
    ms = pd.read_csv(P.RES / "normalized/matched_set_effects.csv")
    fig = plt.figure(figsize=(W, 4.6))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1.25, 1.0], hspace=0.55, wspace=0.42)
    out = []
    for i, cell in enumerate(("Monocyte", "CD4")):
        ax = fig.add_subplot(gs[i, 0])
        v = a[a.cell_type == cell].set_index("probe_id").slope_per_decade
        groups = [("all eligible", pan["all_eligible"], LGRAY), ("matched bg (locked)", pan[f"bg_locked_{cell.lower()}"], GRAY),
                  ("locked 8,577", pan["locked_8577"], LOCK), ("matched bg (published)", pan[f"bg_published_{cell.lower()}"], GRAY),
                  ("published 42", pan["published_all"], PUB)]
        for k, (lab, ids, col) in enumerate(groups):
            x = v.reindex(ids).dropna().to_numpy()
            if len(x) > 100:
                vp = ax.violinplot([x], positions=[k], orientation="horizontal", showextrema=False, widths=0.8,
                                   points=200, bw_method=0.15)
                for b in vp["bodies"]:
                    b.set_facecolor(col); b.set_edgecolor("none"); b.set_alpha(0.75)
                q1, med, q3 = np.percentile(x, [25, 50, 75])
                ax.plot([q1, q3], [k, k], color=INK, lw=1.0); ax.scatter([med], [k], color="white", edgecolor=INK, s=10, zorder=3)
            else:
                jit = (np.random.default_rng(k).random(len(x)) - 0.5) * 0.45
                ax.scatter(x, k + jit, s=7, color=col, edgecolor="white", lw=0.3, zorder=3)
                ax.plot([np.median(x)] * 2, [k - 0.3, k + 0.3], color=INK, lw=1.0)
            out.append(pd.DataFrame(dict(cell_type=cell, panel=lab, slope_per_decade=x)) if len(x) <= 20000 else
                       pd.DataFrame(dict(cell_type=cell, panel=lab, quantile=np.linspace(0, 1, 201),
                                         slope_per_decade=np.quantile(x, np.linspace(0, 1, 201)))))
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_yticks(range(len(groups))); ax.set_yticklabels([g[0] for g in groups], fontsize=6)
        ax.set_xlim(-0.035, 0.035); ax.set_xlabel("per-CpG age effect b (beta per decade)")
        ax.set_title(cell, color=COL[cell]); tag(ax, "ab"[i], -0.45)
        # ECDF of |b|: published vs matched background
        ax = fig.add_subplot(gs[i, 1])
        for lab, ids, col, ls in (("published 42", pan["published_all"], PUB, "-"),
                                  ("matched bg (published)", pan[f"bg_published_{cell.lower()}"], GRAY, "-"),
                                  ("locked 8,577", pan["locked_8577"], LOCK, (0, (4, 1.5))),
                                  ("matched bg (locked)", pan[f"bg_locked_{cell.lower()}"], GRAY, (0, (4, 1.5)))):
            x = np.sort(np.abs(v.reindex(ids).dropna().to_numpy()))
            ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=col, ls=ls, lw=1.2, label=lab)
        ax.set_xlim(0, 0.03); ax.set_xlabel("|b| (beta per decade)"); ax.set_ylabel("cumulative fraction of CpGs")
        ax.set_title(f"{cell}: |b| distribution", color=COL[cell])
        if i == 0:
            ax.legend(fontsize=5.3, loc="lower right")
        tag(ax, "cd"[i], -0.3)
    ax = fig.add_subplot(gs[:, 2])
    msd = ms.dropna(subset=["set_delta_abs"]).copy()
    allm = ms.drop_duplicates("probe_id")[["probe_id", "group"]].merge(
        ms[ms.cell_type == "Monocyte"][["probe_id", "set_delta_abs"]], on="probe_id", how="left")
    allm["g"] = allm.group.map({"Blood-Mono+Macro": 0, "Blood-T": 1})
    order = allm.sort_values(["g", "set_delta_abs"], na_position="first").probe_id.tolist()
    ypos = {p: k for k, p in enumerate(order)}
    for cell, off in (("Monocyte", -0.18), ("CD4", 0.18)):
        s = msd[msd.cell_type == cell]
        ax.scatter(s.set_delta_abs, [ypos[p] + off for p in s.probe_id], s=8, color=COL[cell], label=cell, lw=0, zorder=3,
                   marker="o" if cell == "Monocyte" else "s")
    ax.axvline(0, color=INK2, lw=0.6)
    nm = sum(ms.drop_duplicates("probe_id").group == "Blood-Mono+Macro")
    ax.axhline(nm - 0.5, color=LGRAY, lw=0.8)
    ax.set_yticks(range(len(ypos))); ax.set_yticklabels(list(ypos), fontsize=4.3)
    ax.text(1.02, (nm - 1) / 2, "Mono+Macro", transform=ax.get_yaxis_transform(), rotation=270, va="center", fontsize=6)
    ax.text(1.02, nm + (len(ypos) - nm) / 2, "broad T", transform=ax.get_yaxis_transform(), rotation=270, va="center", fontsize=6)
    ax.set_xlabel("|b| identity - mean |b| matched controls"); ax.set_title("Per-marker matched-set difference")
    ax.legend(fontsize=5.5, loc="lower right"); tag(ax, "e", -0.38)
    fig.suptitle("Distribution of individual CpG age effects (OLS beta ~ age + sex, matched cohort n = 211, normalized betas)",
                 x=0.02, ha="left", fontsize=8, fontweight="bold", y=0.99)
    save(fig, "Fig6_cpg_age_effect_distributions", {"slopes": pd.concat(out), "matched_sets": ms})


def main() -> int:
    P.verify_lock()
    ver = pd.read_csv(P.REF / "published_markers_verified.csv")
    fig1(ver); fig2(ver); fig3(); fig4(); fig5(); fig6()
    P.log_run("p05_figures", {})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

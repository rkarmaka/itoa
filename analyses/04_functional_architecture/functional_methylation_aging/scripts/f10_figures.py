"""Stage f10: Figures 1-5 (PDF, SVG, 600-dpi PNG) and every plotted value in figures/plot_data/.

All panels show measured values or estimates from this analysis; nothing is simulated or conceptual.
Colour encodes the category family (validated categorical palette, slots 1-5 in fixed order: identity, Polycomb,
bivalent, clock, regulatory; background is neutral grey). Cell type is always a facet, never a colour.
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
import fcommon as F  # noqa: E402

from itoa.statistics import identity_information as ii  # noqa: E402

FAM_COL = {"identity": "#257de0", "polycomb": "#f47230", "bivalent": "#00b894", "clock": "#f2a600",
           "regulatory": "#ee7fac", "background": "#8c8c8c", "exclusive": "#8c8c8c", "lineage_information": "#257de0"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PD = F.FIG / "plot_data"
PRIMARY = ["ID_published", "ID_locked", "PC_PRC2_ESC_bound", "PC_H3K27me3_own", "PC_ReprPC_own", "BIV_ESC", "BIV_own",
           "CLK_Horvath2013", "CLK_Hannum2013", "CLK_PhenoAge2018", "REG_TssA_own", "REG_Enh_own", "REG_Tx_own",
           "REG_Het_own", "REG_Quies_own", "REG_CTCF_own"]
LABEL = {"ID_published": "Identity: published (42)", "ID_locked": "Identity: locked panel", "ID_LI_top5": "Identity: top-5% LI",
         "PC_PRC2_ESC_bound": "PRC2-bound (ESC ChIP)", "PC_H3K27me3_own": "H3K27me3 peak (own)",
         "PC_ReprPC_own": "ReprPC state (own)", "BIV_ESC": "Bivalent (ESC)", "BIV_own": "Bivalent (own adult)",
         "CLK_Horvath2013": "Horvath 2013", "CLK_Hannum2013": "Hannum 2013", "CLK_PhenoAge2018": "PhenoAge 2018",
         "REG_TssA_own": "Active TSS", "REG_Enh_own": "Enhancer (H3K4me1)", "REG_Tx_own": "Transcribed",
         "REG_Het_own": "Heterochromatin", "REG_Quies_own": "Quiescent", "REG_CTCF_own": "CTCF peak", "ALL": "All eligible",
         "CLK_union3": "Clock union (3)", "CLK_DunedinPACE2022": "DunedinPACE", "CLK_SkinBlood2018": "Skin & blood",
         "CLK_EpiTOC2016": "EpiTOC (mitotic)", "CLK_CausAge2024": "CausAge", "CLK_DamAge2024": "DamAge",
         "CLK_AdaptAge2024": "AdaptAge", "CLK_Zhang2019": "Zhang 2019", "BIV_ESC_persistent": "Bivalent ESC, persistent",
         "BIV_ESC_resolved_active": "Bivalent ESC, resolved active", "BIV_ESC_resolved_repressed": "Bivalent ESC, resolved repressed",
         "BIV_adult_specific": "Bivalent adult-specific", "PC_PRC2_lymphoid_bound": "PRC2-bound (lymphoid ChIP)",
         "REG_EnhActive_own": "Active enhancer (H3K27ac)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "svg.fonttype": "none", "pdf.fonttype": 42})


def fam(cat):
    d = DEFS.set_index("category").family.to_dict()
    return d.get(cat, "background")


def save(fig, name, data: dict):
    F.FIG.mkdir(exist_ok=True); PD.mkdir(exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(F.FIG / f"{name}.{ext}", bbox_inches="tight")
    fig.savefig(F.FIG / f"{name}.png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    for k, df in data.items():
        df.to_csv(PD / f"{name}_{k}.csv", index=False)


def panel_label(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right", color=INK)


def forest(ax, df, xcol="estimate", lo="ci_lo", hi="ci_hi", order=None, xlabel="", title="", scale=1.0, show_labels=True):
    order = order or list(df.category)
    y = np.arange(len(order))[::-1]
    d = df.set_index("category").reindex(order)
    for yi, (cat, r) in zip(y, d.iterrows()):
        if not np.isfinite(r[xcol]):
            continue
        col = FAM_COL[fam(cat)]
        sig = (r[lo] > 0) or (r[hi] < 0)
        ax.plot([r[lo] * scale, r[hi] * scale], [yi, yi], color=col, lw=1.2, solid_capstyle="round")
        ax.plot(r[xcol] * scale, yi, "o", ms=4.5, mfc=col if sig else "white", mec=col, mew=1.0)
    ax.axvline(0, color=INK2, lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(y); ax.set_yticklabels([LABEL.get(c, c) for c in order] if show_labels else [])
    ax.set_xlabel(xlabel); ax.set_title(title, fontsize=7.5, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def binned(df, value, bins=(45, 50, 55, 60, 65, 70, 80)):
    b = pd.cut(df.age, bins, right=False)
    g = df.groupby(b, observed=True)[value].agg(["mean", "sem", "size"]).reset_index()
    g["age_mid"] = df.groupby(b, observed=True).age.mean().to_numpy()
    return g


# ===================================================================== data
DEFS = pd.read_csv(F.REF / "category_definitions.csv")
TAGP, TAGM = "paired_normalized_primary", "monocyte_normalized_primary"
con = {t: pd.read_csv(F.RES / t / "contrasts.csv") for t in (TAGP, TAGM) if (F.RES / t / "contrasts.csv").exists()}
catstat = {t: pd.read_csv(F.RES / t / "categories.csv") for t in (TAGP, TAGM) if (F.RES / t / "categories.csv").exists()}


def C(tag, cell, metric, spec="primary"):
    d = con[tag]
    return d[(d.cell_type == cell) & (d.metric == metric) & (d.spec == spec)]


def fig1():
    feats = pd.read_csv(F.REF / "cpg_features.csv.gz", usecols=["probe_id"])
    bf = pd.read_csv(F.REF / "baseline_features.csv.gz")
    cats = json.loads((F.REF / "categories.json").read_text())
    ov = pd.read_csv(F.REF / "category_overlap.csv")
    pos = {p: i for i, p in enumerate(feats.probe_id)}
    fig = plt.figure(figsize=(7.2, 9.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.3, 1.05, 0.8], hspace=0.75)
    g0 = gs[0].subgridspec(1, 3, wspace=0.9)
    # a: counts
    ax = fig.add_subplot(g0[0, 0])
    d = DEFS.set_index("category").loc[PRIMARY].reset_index()
    y = np.arange(len(PRIMARY))[::-1]
    for yi, r in zip(y, d.itertuples()):
        ax.barh(yi + 0.18, r.n_monocyte, height=0.34, color=FAM_COL[r.family], edgecolor="white", lw=0.5)
        ax.barh(yi - 0.18, r.n_cd4, height=0.34, color="white", edgecolor=FAM_COL[r.family], hatch="////", lw=0.6)
    ax.set_xscale("log"); ax.set_yticks(y); ax.set_yticklabels([LABEL[c] for c in PRIMARY], fontsize=5.5)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("CpGs (log scale)"); ax.set_title("Primary categories\nsolid: monocyte · hatched: CD4", fontsize=6.5, loc="left")
    panel_label(ax, "a")
    # b: overlap matrix (monocyte)
    ax = fig.add_subplot(g0[0, 1:])
    o = ov[ov.cell_type == "Monocyte"].pivot(index="row", columns="col", values="frac_of_row").loc[PRIMARY, PRIMARY]
    im = ax.imshow(o.to_numpy(), cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", ["#ffffff", "#cce3fd", "#519ced", "#1757ac", "#0e3d7e"]), vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(PRIMARY))); ax.set_xticklabels([LABEL[c] for c in PRIMARY], rotation=60, ha="right", fontsize=5)
    ax.set_yticks(range(len(PRIMARY))); ax.set_yticklabels([LABEL[c] for c in PRIMARY], fontsize=5)
    for i in range(len(PRIMARY)):
        for j in range(len(PRIMARY)):
            v = o.iloc[i, j]
            if v >= 0.05 and i != j:
                ax.text(j, i, f"{v:.2f}"[1:] if v < 1 else "1", ha="center", va="center", fontsize=4.2,
                        color="white" if v > 0.5 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01); cb.set_label("fraction of row category\nalso in column category", fontsize=6)
    ax.set_title("Overlap between categories (monocyte annotations)", fontsize=6.5, loc="left"); panel_label(ax, "b")
    # c, d: baseline mean and log SD (held-out reference subsets), monocyte solid / CD4 hollow
    rows = []
    g1 = gs[1].subgridspec(1, 2, wspace=0.08)
    order = PRIMARY + ["ALL"]
    for k, (col, lab) in enumerate((("young_mean", "Baseline mean β (held-out 45–54 reference)"),
                                    ("young_log_sd", "Baseline log SD of β (held-out reference)"))):
        ax = fig.add_subplot(g1[0, k])
        yy = np.arange(len(order))[::-1] * 1.0
        for ci, cell in enumerate(("Monocyte", "CD4")):
            vals = []
            for c in order:
                ids = cats[c][cell] if c != "ALL" else list(feats.probe_id)
                v = bf[f"{cell}_{col}"].to_numpy()[[pos[p] for p in ids]]
                vals.append(v)
                rows.append(pd.DataFrame(dict(cell_type=cell, category=c, feature=col, q10=[np.quantile(v, .1)],
                                              q25=[np.quantile(v, .25)], median=[np.median(v)], q75=[np.quantile(v, .75)],
                                              q90=[np.quantile(v, .9)], n=[len(v)])))
            bp = ax.boxplot(vals, positions=yy + (0.2 if ci == 0 else -0.2), orientation="horizontal", widths=0.34,
                            showfliers=False, patch_artist=True, medianprops=dict(color=INK, lw=0.7),
                            whiskerprops=dict(color=INK2, lw=0.5), capprops=dict(color=INK2, lw=0.5))
            for patch, c in zip(bp["boxes"], order):
                fc = FAM_COL[fam(c)]
                patch.set_facecolor(fc if ci == 0 else "white"); patch.set_edgecolor(fc if ci else "white")
                if ci:
                    patch.set_hatch("////")
        ax.set_yticks(yy); ax.set_yticklabels([LABEL[c] for c in order] if k == 0 else [], fontsize=5.5)
        ax.tick_params(axis="y", length=0); ax.set_xlabel(lab, fontsize=6.5)
        if k == 0:
            ax.set_title("solid: monocyte (R_mono, n = 197) · hatched: CD4 (R_pair, n = 39)", fontsize=6, loc="left")
        panel_label(ax, "cd"[k])
    # e-h: representative loci (median |t| CpG of four categories; monocyte and CD4 betas vs age)
    cpg = pd.read_csv(F.RES / TAGP / "cpg_effects.csv.gz")
    sel_rows = []
    chosen = []
    for c in ("ID_published", "BIV_ESC", "CLK_Hannum2013", "REG_Quies_own"):
        m = cpg[(cpg.cell_type == "Monocyte") & cpg.probe_id.isin(cats[c]["Monocyte"])].copy()
        m["absz"] = (m.slope_per_decade / m.se_hc3).abs()
        pick = m.iloc[(m.absz - m.absz.median()).abs().argsort().iloc[0]]
        chosen.append((c, pick.probe_id))
    co = pd.read_csv(F.ROOT / "metadata/cohorts_with_ids.csv", dtype={"participant": str})
    out = co[(co.cohort == "paired") & (co.role == "outcome")]
    import f05_compute as C5
    g2 = gs[2].subgridspec(1, 4, wspace=0.45)
    for j, (c, pid) in enumerate(chosen):
        ax = fig.add_subplot(g2[0, j])
        for cell, key, mk in (("Monocyte", "mono", "o"), ("CD4", "cd4", "^")):
            b = C5.load(key, out.participant, [pid])[:, 0].astype(float)
            ax.scatter(out.age, b, s=4, marker=mk, color=FAM_COL[fam(c)] if cell == "Monocyte" else "white",
                       edgecolor=FAM_COL[fam(c)], lw=0.4, alpha=0.8, label=cell)
            r = cpg[(cpg.cell_type == cell) & (cpg.probe_id == pid)].iloc[0]
            xs = np.array([45, 79]); ax.plot(xs, r.fitted_50 + r.slope_per_decade * (xs - 50) / 10, color=INK, lw=0.8,
                                             ls="-" if cell == "Monocyte" else (0, (3, 2)))
            sel_rows.append(pd.DataFrame(dict(category=c, probe_id=pid, cell_type=cell, donor_index=np.arange(len(b)),
                                              age=out.age.to_numpy(), beta=b)))
        ax.set_title(f"{LABEL[c]}\n{pid}", fontsize=6, loc="left"); ax.set_xlabel("Recorded age (y)", fontsize=6)
        if j == 0:
            ax.set_ylabel("β"); ax.legend(fontsize=5, markerscale=1.5, loc="best")
        panel_label(ax, "efgh"[j])
    fig.text(0.01, 0.06, "e–h: CpG closest to the category's median |b/SE| in monocytes (illustrative; paired outcome donors; "
             "lines: OLS fits, solid monocyte, dashed CD4).", fontsize=5.5, color=INK2)
    save(fig, "Figure1_functional_architecture", dict(counts=DEFS[DEFS.category.isin(PRIMARY)], overlap=ov,
                                                       baseline=pd.concat(rows), loci=pd.concat(sel_rows)))


def fig2():
    dm = pd.read_csv(F.RES / TAGP / "donor_metrics.csv.gz")
    show = ["ID_locked", "PC_H3K27me3_own", "BIV_ESC", "CLK_Horvath2013", "REG_TssA_own", "REG_Quies_own", "ALL"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), gridspec_kw=dict(width_ratios=[1.05, 1], hspace=0.45, wspace=0.75))
    rows = []
    for ci, cell in enumerate(("Monocyte", "CD4")):
        ax = axes[ci, 0]
        for c in show:
            d = dm[(dm.cell_type == cell) & (dm.metric == "kl_young") & (dm.column == f"klcat::{c}")].copy()
            if d.empty:
                continue
            base = np.polyfit(d.age, d.value, 1)
            ref50 = np.polyval(base, 50)
            d["rel"] = d.value - ref50
            g = binned(d, "rel")
            col = FAM_COL[fam(c)] if c != "ALL" else FAM_COL["background"]
            ax.errorbar(g.age_mid, g["mean"], yerr=1.96 * g["sem"], fmt="o", ls=(0, (3, 1.5)) if c == "REG_Quies_own" else "-",
                        ms=3, lw=1, color=col, capsize=0, label=LABEL[c])
            g["cell_type"] = cell; g["category"] = c; g["age"] = g.age.astype(str); rows.append(g)
        ax.axhline(0, color=INK2, lw=0.5, ls=(0, (2, 2)))
        ax.set_xlabel("Recorded age (y; bins 45–49 … 65–69, 70–79; plotted at bin mean age)"); ax.set_ylabel("Excess BCE vs held-out 45–54 reference\nminus fitted value at 50 (bits/CpG)")
        ax.set_title(f"{cell}: departure from the younger reference", fontsize=7.5, loc="left")
        if ci == 0:
            ax.legend(fontsize=5.5, ncol=1, loc="upper left")
        panel_label(ax, "ac"[ci])
        cc = C(TAGP, cell, "kl_young")
        forest(axes[ci, 1], cc[cc.category.isin(PRIMARY)], order=PRIMARY, scale=1e3,
               xlabel="Category − matched controls: excess-BCE slope\n(10⁻³ bits/CpG per decade)",
               title=f"{cell}: direct contrast (95% donor bootstrap)")
        panel_label(axes[ci, 1], "bd"[ci])
    fig.text(0.01, -0.01, "Filled markers: 95% donor-bootstrap interval excludes 0 (uncorrected; Holm verdicts in Table/Fig. 5). Points (a, c): binned means ± 1.96 SE; outcome donors only "
             "(the reference subset is held out). Paired cohort, n = 172.", fontsize=5.5, color=INK2)
    kl = pd.concat([C(TAGP, c, "kl_young") for c in ("Monocyte", "CD4")])
    save(fig, "Figure2_departure_from_youth", dict(binned=pd.concat(rows), contrasts=kl[kl.category.isin(PRIMARY)]))


def fig3():
    fig = plt.figure(figsize=(7.4, 8.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 0.9, 1.2], hspace=0.6, wspace=0.45)
    data = {}
    for ci, cell in enumerate(("Monocyte", "CD4")):
        ax = fig.add_subplot(gs[0, ci])
        sc = C(TAGP, cell, "signed_slope")
        forest(ax, sc[sc.category.isin(PRIMARY)], order=PRIMARY, scale=1e3, show_labels=ci == 0,
               xlabel="Category − matched controls:\nmean signed slope (10⁻³ β per decade)", title=f"{cell}: systematic drift")
        s2 = C(TAGP, cell, "S2")
        ax2 = ax.twiny() if False else None
        panel_label(ax, "ab"[ci])
        data[f"signed_{cell}"] = sc
    # c: per-family slope distributions (monocyte, CD4)
    cpg = pd.read_csv(F.RES / TAGP / "cpg_effects.csv.gz")
    cats = json.loads((F.REF / "categories.json").read_text())
    show = ["ID_locked", "PC_H3K27me3_own", "BIV_ESC", "CLK_union3", "REG_TssA_own", "REG_Quies_own"]
    dist = []
    for ci, cell in enumerate(("Monocyte", "CD4")):
        ax = fig.add_subplot(gs[1, ci])
        c_ = cpg[cpg.cell_type == cell].set_index("probe_id")
        allb = c_.slope_per_decade.to_numpy() * 1e3
        bins = np.linspace(-15, 15, 61)
        h, _ = np.histogram(allb, bins, density=True)
        ax.fill_between(bins[:-1], h, step="post", color=FAM_COL["background"], alpha=0.3, lw=0, label="All eligible")
        for cat in show:
            v = c_.loc[cats[cat][cell], "slope_per_decade"].to_numpy() * 1e3
            h, _ = np.histogram(v, bins, density=True)
            ax.step(bins[:-1], h, where="post", color=FAM_COL[fam(cat)], lw=0.9, label=LABEL.get(cat, cat),
                    ls=(0, (3, 1.5)) if cat == "REG_Quies_own" else "-")
            dist.append(pd.DataFrame(dict(cell_type=cell, category=cat, bin_left=bins[:-1], density=h)))
        ax.set_xlabel("Per-CpG age slope (10⁻³ β per decade)"); ax.set_ylabel("Density")
        ax.set_title(f"{cell}: per-CpG slopes (estimates, include noise)", fontsize=7, loc="left")
        if ci == 1:
            ax.legend(fontsize=5, loc="upper right")
        panel_label(ax, "cd"[ci])
    data["slope_distributions"] = pd.concat(dist)
    # e, f: 2D map: each category's noise-corrected RMS systematic change vs its dispersion trend; line to controls
    SHORT = {"ID_published": "ID-pub", "ID_locked": "ID-lock", "PC_PRC2_ESC_bound": "PRC2", "PC_H3K27me3_own": "K27me3",
             "PC_ReprPC_own": "ReprPC", "BIV_ESC": "Biv-ESC", "BIV_own": "Biv-own", "CLK_Horvath2013": "Horvath",
             "CLK_Hannum2013": "Hannum", "CLK_PhenoAge2018": "PhenoAge", "REG_TssA_own": "TssA", "REG_Enh_own": "Enh",
             "REG_Tx_own": "Tx", "REG_Het_own": "Het", "REG_Quies_own": "Quies", "REG_CTCF_own": "CTCF"}
    floor = 2e-4
    cs = catstat[TAGP]
    for ci, cell in enumerate(("Monocyte", "CD4")):
        ax = fig.add_subplot(gs[2, ci])
        k = cs[cs.cell_type == cell].set_index("category")
        s2 = C(TAGP, cell, "S2").set_index("category"); ln = C(TAGP, cell, "L_N_dB").set_index("category")
        pts = []
        for c in PRIMARY:
            col = FAM_COL[fam(c)]
            x = max(k.loc[c, "rms_true"], floor); y = k.loc[c, "L_N_dB_slope"]
            xc = max(np.sqrt(max(s2.loc[c, "control_value"], 0)), floor); yc = ln.loc[c, "control_value"]
            ax.plot([xc * 1e3, x * 1e3], [yc, y], color=col, lw=0.5, alpha=0.6, zorder=1)
            ax.plot(xc * 1e3, yc, "o", ms=2.5, color="#bdbdbd", zorder=2)
            ax.plot([max(k.loc[c, "rms_ci_lo"], floor) * 1e3, max(k.loc[c, "rms_ci_hi"], floor) * 1e3], [y, y], color=col,
                    lw=0.5, alpha=0.35, zorder=2)
            ax.plot([x * 1e3] * 2, [k.loc[c, "L_N_dB_ci_lo"], k.loc[c, "L_N_dB_ci_hi"]], color=col, lw=0.5, alpha=0.35, zorder=2)
            ax.plot(x * 1e3, y, "o", ms=4.5, color=col, mec="white", mew=0.6, zorder=3)
            ax.annotate(SHORT[c], (x * 1e3, y), xytext=(3, 2), textcoords="offset points", fontsize=4.8, color=INK)
            pts.append(dict(cell_type=cell, category=c, rms_true=k.loc[c, "rms_true"], rms_lo=k.loc[c, "rms_ci_lo"],
                            rms_hi=k.loc[c, "rms_ci_hi"], L_N_slope=y, L_N_lo=k.loc[c, "L_N_dB_ci_lo"],
                            L_N_hi=k.loc[c, "L_N_dB_ci_hi"], control_rms=np.sqrt(max(s2.loc[c, "control_value"], 0)),
                            control_L_N=yc))
        allr = k.loc["ALL"]
        ax.axhline(allr.L_N_dB_slope, color=INK2, lw=0.5, ls=(0, (2, 2)))
        ax.axvline(allr.rms_true * 1e3, color=INK2, lw=0.5, ls=(0, (2, 2)))
        ax.set_xscale("log")
        ax.set_xlabel("Systematic change: noise-corrected RMS age slope\n(10⁻³ β per decade, log scale)")
        ax.set_ylabel("Dispersion: L_N slope (dB per decade)")
        ax.set_title(f"{cell}: systematic change vs dispersion", fontsize=7.5, loc="left")
        panel_label(ax, "ef"[ci])
        data[f"map_{cell}"] = pd.DataFrame(pts)
    fig.text(0.01, 0.0, "Error bars: 95% donor-bootstrap intervals (paired cohort, n = 172 outcome donors). e, f: grey points = "
             "each category's matched controls (joined by a line); dashed lines = all eligible CpGs; RMS floored at 0.2 x 10⁻³ "
             "for display.\nDispersion is between-person residual variation, not cell-to-cell variability.", fontsize=5.5, color=INK2)
    save(fig, "Figure3_systematic_vs_dispersion", data)


def fig4():
    mi = pd.read_csv(F.RES / TAGP / "identity_mi.csv")
    cpg = pd.read_csv(F.RES / TAGP / "cpg_effects.csv.gz")
    cats = json.loads((F.REF / "categories.json").read_text())
    feats = pd.read_csv(F.REF / "cpg_features.csv.gz", usecols=["probe_id", "lineage_info_bits", "li_decile"])
    fig = plt.figure(figsize=(7.4, 6.4))
    gs0 = fig.add_gridspec(2, 1, hspace=0.5)
    top = gs0[0].subgridspec(1, 2, width_ratios=[1, 1.6], wspace=1.05)
    gs = gs0[1].subgridspec(1, 3, wspace=0.6)
    data = {}
    # a: I(a) curves (point estimates from fitted means; linear models) for identity panels
    ax = fig.add_subplot(top[0, 0])
    m = cpg[cpg.cell_type == "Monocyte"].set_index("probe_id"); c4 = cpg[cpg.cell_type == "CD4"].set_index("probe_id")
    ages = np.arange(45, 80)
    curves = []
    for cat, col in (("ID_published", "#257de0"), ("ID_locked", "#1757ac"), ("ID_LI_top5", "#84b9f3")):
        ids = cats[cat]["Monocyte"]
        I = []
        for a in ages:
            f = (a - 50) / 25
            pm = np.clip(m.loc[ids, "fitted_50"] + f * (m.loc[ids, "fitted_75"] - m.loc[ids, "fitted_50"]), 0, 1)
            pc_ = np.clip(c4.loc[ids, "fitted_50"] + f * (c4.loc[ids, "fitted_75"] - c4.loc[ids, "fitted_50"]), 0, 1)
            I.append(ii.identity_mi(pm.to_numpy(), pc_.to_numpy()).mean())
        ax.plot(ages, I, color=col, lw=1.2, label=LABEL[cat])
        r = mi.set_index("category").loc[cat]
        ax.errorbar([75], [r.I50 + r.dI], yerr=[[r.dI - r.dI_lo], [r.dI_hi - r.dI]], fmt="none", color=col, lw=0.8, capsize=2)
        curves.append(pd.DataFrame(dict(category=cat, age=ages, I_bits_per_cpg=I)))
    ax.set_xlabel("Recorded age (y)"); ax.set_ylabel("Monocyte–CD4 identity MI\n(bits/CpG, fitted means)")
    ax.legend(fontsize=5, loc="lower left"); ax.set_title("Identity information across age\n(paired; bars: 95% CI at 75)", fontsize=6.5, loc="left")
    panel_label(ax, "a")
    data["mi_curves"] = pd.concat(curves)
    # b: relative change (published vs custom) + other cell-agnostic categories
    ax = fig.add_subplot(top[0, 1])
    order = ["ID_published", "ID_published_mono", "ID_published_T", "ID_locked", "ID_LI_top5", "LI_decile_10", "ALL"]
    d = mi.set_index("category").reindex(order).reset_index()
    d = d.rename(columns={"rel": "estimate", "rel_lo": "ci_lo", "rel_hi": "ci_hi"})
    LABEL.update({f"LI_decile_{k:02d}": f"LI decile {k}" for k in range(1, 11)})
    LABEL.update({"ID_published_mono": "Published Mono+Macro (23)", "ID_published_T": "Published broad-T (19)"})
    forest(ax, d, order=order, scale=100, xlabel="Relative change in identity MI, 50→75 (%)",
           title="Published vs custom identity CpGs (paired; 95% donor bootstrap)")
    ax.axvspan(-100 * F.MAINTAINED_BOUND, 100 * F.MAINTAINED_BOUND, color="#efefef", zorder=0)
    panel_label(ax, "b"); data["mi_relative"] = d
    # c, d: LI deciles: S2 and signed per decile (monocyte, CD4)
    cs = catstat[TAGP]
    dec = cs[cs.category.str.startswith("LI_decile")].copy()
    dec["decile"] = dec.category.str[-2:].astype(int)
    li_mean = feats.groupby("li_decile").lineage_info_bits.mean()
    dec["li_mean"] = dec.decile.map(li_mean)
    for k, (col, lab) in enumerate((("S2", "Noise-corrected mean squared age effect\nS2 (10⁻⁶ (β/decade)²)"),
                                     ("L_N_dB", "L_N slope (dB per decade)"))):
        ax = fig.add_subplot(gs[0, k])
        for cell, mk, ls in (("Monocyte", "o", "-"), ("CD4", "^", (0, (3, 2)))):
            s = dec[dec.cell_type == cell].sort_values("decile")
            if col == "S2":
                y, lo, hi = s.S2_estimate * 1e6, s.S2_ci_lo * 1e6, s.S2_ci_hi * 1e6
            else:
                y, lo, hi = s.L_N_dB_slope, s.L_N_dB_ci_lo, s.L_N_dB_ci_hi
            ax.errorbar(s.decile, y, yerr=[y - lo, hi - y], fmt=mk, ls=ls, color="#257de0", ms=3.5, lw=0.9,
                        mfc="#257de0" if cell == "Monocyte" else "white", capsize=0, label=cell)
        ax.set_xlabel("Loyfer lineage-information decile\n(1 = least, 10 = most)"); ax.set_ylabel(lab)
        ax.set_xticks(range(1, 11)); ax.legend(fontsize=5.5)
        panel_label(ax, "cd"[k])
    data["li_deciles"] = dec
    # e: Q7 coefficients
    ax = fig.add_subplot(gs[0, 2])
    q7 = pd.read_csv(F.RES / TAGP / "q7.csv")
    q = q7[q7.term.str.contains("lineage_info") & (q7.response == "S2 (b^2 - v)")].copy()
    yy, labs = [], []
    for i, (cell, mdl) in enumerate([(c, m_) for c in ("Monocyte", "CD4") for m_ in ("M1", "M2", "M3")]):
        r = q[(q.cell_type == cell) & q.term.str.startswith(mdl)].iloc[0]
        y = 5 - i
        sig = r.ci_lo > 0 or r.ci_hi < 0
        ax.plot([r.ci_lo * 1e6, r.ci_hi * 1e6], [y, y], color="#257de0", lw=1.2)
        ax.plot(r.estimate * 1e6, y, "o" if cell == "Monocyte" else "^", ms=4.5, mfc="#257de0" if sig else "white", mec="#257de0")
        yy.append(y); labs.append(f"{cell} {mdl}")
    ax.axvline(0, color=INK2, lw=0.5, ls=(0, (2, 2)))
    ax.set_yticks(yy); ax.set_yticklabels(labs); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Change in S2 per 0.1 bit lineage information\n(10⁻⁶ (β/decade)²)")
    ax.set_title("Q7: lineage information → systematic change", fontsize=7, loc="left"); panel_label(ax, "e")
    data["q7"] = q
    fig.text(0.01, 0.0, "M1: lineage information only; M2: + baseline mean (spline), log SD, CpG density, probe class, CGI class; "
             "M3: + Polycomb/bivalent/clock indicators and chromatin state. Grey band in b: ±10% (prespecified 'maintained' bound).",
             fontsize=5.5, color=INK2)
    save(fig, "Figure4_lineage_information", data)


SHORT5 = {"ID_published": "ID-pub", "ID_locked": "ID-lock", "CLK_Horvath2013": "Horvath", "CLK_Hannum2013": "Hannum",
          "BIV_own": "Biv-own", "REG_Het_own": "Het", "PC_ReprPC_own": "ReprPC"}


def fig5():
    fig = plt.figure(figsize=(7.4, 8.4))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.3, 1.0, 0.95], hspace=0.65, wspace=0.7)
    data = {}
    cols = [("Paired monocyte", TAGP, "Monocyte"), ("Paired CD4", TAGP, "CD4"), ("Full monocyte cohort", TAGM, "Monocyte")]
    for k, (lab, tag, cell) in enumerate(cols):
        if tag not in con:
            continue
        ax = fig.add_subplot(gs[0, k])
        s = C(tag, cell, "S2")
        forest(ax, s[s.category.isin(PRIMARY)], order=PRIMARY, scale=1e6, show_labels=k == 0,
               xlabel="S2 category − controls\n(10⁻⁶ (β/decade)², symlog axis)", title=lab)
        ax.set_xscale("symlog", linthresh=2, linscale=0.8)
        ax.set_xlim(-150, 1000); ax.set_xticks([-100, -10, 0, 10, 100]); ax.set_xticklabels(["−100", "−10", "0", "10", "100"])
        panel_label(ax, "abc"[k]); data[f"forest_{k}"] = s
    # d: monocyte vs CD4 contrasts (signed)
    ax = fig.add_subplot(gs[1, 0])
    a = C(TAGP, "Monocyte", "signed_slope").set_index("category"); b = C(TAGP, "CD4", "signed_slope").set_index("category")
    pts = []
    for c in PRIMARY:
        ax.plot(a.loc[c, "estimate"] * 1e3, b.loc[c, "estimate"] * 1e3, "o", ms=4, color=FAM_COL[fam(c)], mec="white", mew=0.5)
        pts.append(dict(category=c, monocyte=a.loc[c, "estimate"], cd4=b.loc[c, "estimate"]))
        if c in ("ID_locked", "ID_published", "CLK_Horvath2013", "CLK_Hannum2013", "BIV_own", "REG_Het_own", "PC_ReprPC_own"):
            ax.annotate(SHORT5[c], (a.loc[c, "estimate"] * 1e3, b.loc[c, "estimate"] * 1e3), xytext=(3, -2),
                        textcoords="offset points", fontsize=4.8)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=FAM_COL[f_], label=f_) for f_ in ("identity", "polycomb", "bivalent", "clock", "regulatory")],
              fontsize=4.8, loc="lower right", handlelength=0.8)
    lim = np.nanmax(np.abs(ax.get_xlim() + ax.get_ylim()))
    ax.plot([-lim, lim], [-lim, lim], color=GRID, lw=0.8, zorder=0)
    ax.axhline(0, color=INK2, lw=0.4); ax.axvline(0, color=INK2, lw=0.4)
    ax.set_xlabel("Monocyte: signed contrast\n(10⁻³ β/decade)"); ax.set_ylabel("CD4: signed contrast (10⁻³ β/decade)")
    ax.set_title("Shared vs cell-type-specific", fontsize=7, loc="left"); panel_label(ax, "d")
    data["mono_vs_cd4"] = pd.DataFrame(pts)
    # e, f: replication
    rep = F.RES / "replication_gse59065/comparison_with_mesa.csv"
    if rep.exists():
        r = pd.read_csv(rep)
        for k, (met, sc, unit) in enumerate((("signed_slope", 1e3, "10⁻³ β/decade"), ("S2", 1e6, "10⁻⁶ (β/decade)²"))):
            ax = fig.add_subplot(gs[1, 1 + k])
            s = r[r.metric == met]
            for row in s.itertuples():
                col = FAM_COL[fam(row.category)]
                ax.plot([row.ci_lo_mesa * sc, row.ci_hi_mesa * sc], [row.estimate_gse59065 * sc] * 2, color=col, lw=0.5, alpha=0.6)
                ax.plot([row.estimate_mesa * sc] * 2, [row.ci_lo_gse59065 * sc, row.ci_hi_gse59065 * sc], color=col, lw=0.5, alpha=0.6)
                ax.plot(row.estimate_mesa * sc, row.estimate_gse59065 * sc, "o", ms=4, color=col, mec="white", mew=0.5)
            lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
            ax.plot(lims, lims, color=GRID, lw=0.8, zorder=0)
            ax.axhline(0, color=INK2, lw=0.4); ax.axvline(0, color=INK2, lw=0.4)
            ax.set_xlabel(f"MESA CD4 contrast ({unit})"); ax.set_ylabel(f"GSE59065 CD4 contrast ({unit})")
            ax.set_title(f"Replication: {'signed drift' if met == 'signed_slope' else 'S2'}", fontsize=7, loc="left")
            panel_label(ax, "ef"[k])
        data["replication"] = r
    # g: verdict tiles
    ax = fig.add_subplot(gs[2, :])
    V = pd.read_csv(F.RES / "verdict_matrix.csv") if (F.RES / "verdict_matrix.csv").exists() else None
    if V is not None:
        mets = list(V.columns[1:])
        vmap = {"higher": "#f47230", "lower": "#257de0", "unresolved": "#efefef"}
        for i, row in V.iterrows():
            for j, m_ in enumerate(mets):
                v = str(row[m_])
                key = "higher" if v.startswith("higher") else "lower" if v.startswith("lower") else "unresolved"
                ax.add_patch(plt.Rectangle((j, len(V) - 1 - i), 0.95, 0.9, color=vmap[key], lw=0))
                ax.text(j + 0.475, len(V) - 1 - i + 0.45, v.replace("unresolved", "–"), ha="center", va="center", fontsize=4.5,
                        color=INK)
        ax.set_xlim(0, len(mets)); ax.set_ylim(0, len(V) + 1.3)
        ax.set_xticks(np.arange(len(mets)) + 0.475); ax.set_xticklabels([m_.split(" ")[-1] for m_ in mets], fontsize=5.5)
        for g_i, g_lab in enumerate(["Paired monocytes (n = 172)", "Paired CD4 (n = 172)", "Monocyte cohort (n = 1,003)"]):
            ax.text(4 * g_i + 1.95, len(V) + 0.65, g_lab, ha="center", va="center", fontsize=6, color=INK)
            if g_i:
                ax.axvline(4 * g_i - 0.02, color="white", lw=2.5)
        ax.set_yticks(np.arange(len(V))[::-1] + 0.45); ax.set_yticklabels([LABEL.get(c, c) for c in V.iloc[:, 0]], fontsize=5.5)
        for s_ in ax.spines.values():
            s_.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title("Summary of primary contrasts vs matched controls (Holm-resolved; orange: category higher, "
                     "blue: lower, –: unresolved)", fontsize=6.5, loc="left")
        panel_label(ax, "g"); data["verdicts"] = V
    save(fig, "Figure5_interpretation_replication", data)


def main() -> int:
    F.verify_lock()
    for f in (fig1, fig2, fig3, fig4, fig5):
        print("figure", f.__name__, flush=True)
        f()
    F.log_run("f10_figures", {})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

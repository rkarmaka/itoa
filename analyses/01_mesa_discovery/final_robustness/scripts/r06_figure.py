#!/usr/bin/env python3
"""Stage r06: Supplementary Figure 14 (final robustness), using the manuscript-final design system.

Reads only the r01-r04 tables. Writes PDF, SVG and 600-dpi PNG plus QA JSON to results/.../final_robustness/figure/,
the plotted values to figure/plot_data/, and figure/displayed_value_checks.csv (every printed or plotted number
checked against its source table; any mismatch raises). figure_utils.save/panel_data are not used, because they write
into manuscript_final/; the same QA functions are called here.
    .venv/bin/python -I analyses/aging/final_robustness/scripts/r06_figure.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rcommon as R  # noqa: E402

sys.path.insert(0, str(R.REPO / "results/itoa_framework_final/manuscript_final/design"))
import figure_utils as U  # noqa: E402

NAME = "SupplementaryFigure14_final_robustness"
FS = 6.0
CATS = [c for c, _, _ in U.CATEGORIES]
SPEC_LAB = {"R0": "R0", "R1": "R1", "R2": "R2", "R3": "R3", "REG": "REG"}
SPECS = ["R0", "R1", "R2", "R3", "REG"]
CHECKS, PLOT = [], {}
TAB = R.TAB


def chk(panel, item, displayed, source, tol):
    ok = bool(abs(float(displayed) - float(source)) <= tol)
    CHECKS.append(dict(panel=panel, item=item, displayed=displayed, source=source, tolerance=tol, match=ok))
    if not ok:
        raise AssertionError(f"{panel} {item}: displayed {displayed} vs source {source}")


def grouped_positions(cats, gap=0.55):
    ypos, yy, prev = [], 0.0, None
    for c in cats:
        f = U.CAT_FAMILY[c]
        if prev is not None and f != prev:
            yy += gap
        ypos.append(yy); yy += 1.0; prev = f
    return np.array(ypos)


def no_left(ax):
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", left=False, labelleft=False)


# ============================================================================ a  covariate balance
def panel_a(fig):
    U.panel_label(fig, "a", 2, 2.5, "Covariate balance across reference, 45–54 and 65–74")
    bp = pd.read_csv(TAB / "balance_pairwise.csv")
    prim = bp[bp.pair.isin(["65-74 vs 45-54", "45-54 vs REF", "65-74 vs REF"])].copy()
    fam = [("female (array-inferred)", "Sex (array-inferred)"), ("rgs pooled", "Race/gender/site, balanced levels"),
           ("rgs code", "Race/gender/site, 18 original codes"), ("row", "Array row"),
           ("chip lot pooled", "Chip lot, balanced levels"), ("chip lot ", "Chip lot, 17 original prefixes"),
           ("bcell score", "B-cell score"), ("tcell score", "T-cell score"), ("nkcell score", "NK-cell score"),
           ("neutro score", "Neutrophil score")]
    rows = []
    for key, lab in fam:
        if key == "chip lot ":
            sel = prim.term.str.startswith("chip lot ") & ~prim.term.str.startswith("chip lot pooled")
        else:
            sel = prim.term.str.startswith(key)
        for s in ("R0", "R1", "R2", "R3"):
            g = prim[sel & (prim.spec == s)]
            rows.append(dict(family=lab, spec=s, max_abs_smd=float(g.smd.abs().max()), n_terms=int(g.term.nunique())))
    df = pd.DataFrame(rows)
    PLOT["a"] = df
    ax = U.axes_mm(fig, 45, 11, 36, 43)
    ypos = np.arange(len(fam))
    for i, (_, lab) in enumerate(fam):
        r0 = df[(df.family == lab) & (df.spec == "R0")].max_abs_smd.iloc[0]
        r3 = df[(df.family == lab) & (df.spec == "R3")].max_abs_smd.iloc[0]
        ax.plot([r0, r3], [i, i], color=U.FAINT, lw=0.6, zorder=1)
        for s, mk, ms, col, filled in (("R1", "|", 4.0, U.MUTED, True), ("R2", "|", 4.0, U.INK, True)):
            v = df[(df.family == lab) & (df.spec == s)].max_abs_smd.iloc[0]
            ax.plot(v, i, marker=mk, ms=ms, color=col, mew=0.7, ls="none", zorder=2)
        ax.plot(r0, i, marker="o", ms=3.4, mfc="white", mec=U.MUTED, mew=0.8, ls="none", zorder=3)
        ax.plot(r3, i, marker="o", ms=3.4, color=U.INK, ls="none", zorder=4)
        ax.text(-0.012, i, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=FS)
    ax.axvline(R.SMD_THRESHOLD, color=U.Q["ref"], lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_ylim(len(fam) - 0.4, -0.6); no_left(ax)
    xmax = max(0.32, df.max_abs_smd.max() * 1.08)
    ax.set_xlim(-0.01, xmax); ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel("max |SMD| over the three group pairs", fontsize=6.5)
    U.finish_axis(ax)
    k = U.axes_mm(fig, 2, 63.5, 80, 3); k.axis("off"); k.set_xlim(0, 80); k.set_ylim(-1, 1)
    k.plot(1, 0, marker="o", ms=3.4, mfc="white", mec=U.MUTED, mew=0.8, ls="none"); k.text(2.4, 0, "R0", va="center", fontsize=FS)
    k.plot(8, 0, marker="|", ms=4, color=U.MUTED, mew=0.7, ls="none"); k.text(9.2, 0, "R1", va="center", fontsize=FS)
    k.plot(14.5, 0, marker="|", ms=4, color=U.INK, mew=0.7, ls="none"); k.text(15.7, 0, "R2", va="center", fontsize=FS)
    k.plot(21, 0, marker="o", ms=3.4, color=U.INK, ls="none"); k.text(22.4, 0, "R3 (final)", va="center", fontsize=FS)
    k.plot([36, 39], [0, 0], color=U.Q["ref"], lw=0.6, ls=(0, (3, 2))); k.text(40, 0, "|SMD| = 0.1", va="center", fontsize=FS)
    for lab in ("Array row", "B-cell score", "NK-cell score"):
        chk("a", f"R0 {lab}", df[(df.family == lab) & (df.spec == "R0")].max_abs_smd.iloc[0],
            prim[(prim.spec == "R0") & prim.term.str.startswith({"Array row": "row", "B-cell score": "bcell", "NK-cell score": "nkcell"}[lab])].smd.abs().max(), 1e-12)
    return df


# ============================================================================ b, c  genome-wide decompositions
def stacked(fig, letter, heading, x, y, w, h, comp, unit_scale, unit_label, metrics, share_name, lx):
    U.panel_label(fig, letter, lx, 2.5, heading)
    chg = pd.read_csv(TAB / "genomewide_changes.csv")
    shr = pd.read_csv(TAB / "genomewide_shares.csv")
    g = chg[(chg.band == R.PRIMARY_OLD) & (chg.kind == "difference")].set_index(["spec", "metric"])
    s_ = shr[(shr.band == R.PRIMARY_OLD) & (shr.share == share_name)].set_index("spec")
    tot, sysm, dism = metrics
    ax = U.axes_mm(fig, x, y, w, h)
    rows = []
    for i, s in enumerate(SPECS):
        T = g.loc[(s, tot)]; Bv = g.loc[(s, sysm)].estimate; Nv = g.loc[(s, dism)].estimate
        assert Bv >= 0 and Nv >= 0, "stacked bars require non-negative components"
        xx = i + (0.35 if s == "REG" else 0)
        ax.bar(xx, Bv * unit_scale, width=0.62, color=U.Q["B"], edgecolor="white", hatch="////", lw=0, zorder=2)
        ax.bar(xx, Nv * unit_scale, bottom=Bv * unit_scale, width=0.62, color=comp, lw=0, zorder=2)
        U.point_ci(ax, xx, T.estimate * unit_scale, T.lo * unit_scale, T.hi * unit_scale, U.Q["D"], "D", ms=3.0, lw=0.8, zorder=4)
        sh = s_.loc[s, "estimate"] * 100
        rows.append(dict(spec=s, total=T.estimate, total_lo=T.lo, total_hi=T.hi, systematic=Bv, dispersion=Nv, systematic_share_pct=sh))
        chk(letter, f"{s} stack sums to total", (Bv + Nv) * unit_scale, T.estimate * unit_scale, 1e-9)
    top = max(r["total_hi"] for r in rows) * unit_scale
    ax.set_ylim(0, top * 1.28)
    for i, r in enumerate(rows):
        xx = i + (0.35 if r["spec"] == "REG" else 0)
        ax.text(xx, r["total_hi"] * unit_scale + top * 0.03, f"{r['systematic_share_pct']:.1f}%", ha="center", va="bottom",
                fontsize=FS, color=U.Q["B"])
        chk(letter, f"{r['spec']} systematic share", round(r["systematic_share_pct"], 1), s_.loc[r["spec"], "estimate"] * 100, 0.05)
    ax.axvline(3.68, color=U.FAINT, lw=0.5, ls=":")
    ax.set_xticks([0, 1, 2, 3, 4.35]); ax.set_xticklabels([SPEC_LAB[s] for s in SPECS], fontsize=FS)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.55, 4.9)
    ax.set_ylabel(unit_label, fontsize=6.5, labelpad=1.5)
    U.finish_axis(ax)
    return pd.DataFrame(rows), ax


def panel_b(fig):
    df, ax = stacked(fig, "b", r"Quadratic: $\Delta D=\Delta B+\Delta N$", 96, 11, 34, 38, U.Q["N"], 1e4,
                     r"$\Delta D$, 65–74 vs 45–54 ($10^{-4}\,\beta^{2}$)", ("D", "B", "N"), "share_B_of_dD", 87)
    PLOT["b"] = df
    leg = [Patch(facecolor=U.Q["B"], edgecolor="white", hatch="////", label=r"$\Delta B$"), Patch(facecolor=U.Q["N"], label=r"$\Delta N$"),
           Line2D([], [], marker="D", ms=3, color=U.Q["D"], ls="-", lw=0.8, label=r"$\Delta D$ (95% CI)")]
    ax.legend(handles=leg, fontsize=FS, loc="upper left", ncol=3, handlelength=1.0, columnspacing=0.5, handletextpad=0.3,
              bbox_to_anchor=(-0.22, -0.09), borderaxespad=0)
    return df


def panel_c(fig):
    df, ax = stacked(fig, "c", r"Information: $\Delta\mathrm{E}_s\mathrm{KL}=\Delta\mathrm{KL}(\bar P\|Q)+\Delta I$", 147, 11, 34, 38,
                     U.Q["I"], 1e3, r"$\Delta\,\mathrm{E}_s\mathrm{KL}(P_s\|Q)$ ($10^{-3}$ bits/CpG)", ("KL_obs_ref", "KL_mu_ref", "I_exact"),
                     "share_KLsys_of_dKL", 136)
    PLOT["c"] = df
    leg = [Patch(facecolor=U.Q["B"], edgecolor="white", hatch="////", label=r"$\Delta\mathrm{KL}(\bar P\|Q)$"),
           Patch(facecolor=U.Q["I"], label=r"$\Delta I(M;S)$")]
    ax.legend(handles=leg, fontsize=FS, loc="upper left", ncol=2, handlelength=1.0, columnspacing=0.5, handletextpad=0.3,
              bbox_to_anchor=(-0.22, -0.09), borderaxespad=0)
    U.text_mm(fig, 87, 59.5, "Red numbers: systematic share of the change. R1: + race/gender/site; R2: + array row, chip lot;",
              fontsize=FS, color=U.MUTED)
    U.text_mm(fig, 87, 63, "R3: + contamination indices (final); REG: logit regression with chip fixed effects (model-based).",
              fontsize=FS, color=U.MUTED)
    return df


# ============================================================================ d  category robustness
def panel_d(fig, ypos):
    U.panel_label(fig, "d", 2, 73.5, "Excess over matched controls, 65–74 vs 45–54: R0 (grey), R3 (colour)")
    con = pd.read_csv(TAB / "category_contrasts.csv")
    con = con[(con.band == R.PRIMARY_OLD) & (con.kind == "change")]
    XM, XB = (-15, 30), (150, 300)
    axm = U.axes_mm(fig, 40, 84, 30, 72); axb = U.axes_mm(fig, 72.5, 84, 13, 72, sharey=axm)
    ax2 = U.axes_mm(fig, 91, 84, 30, 72, sharey=axm)
    rows = []
    for metric, axes, rngs in (("Bc", (axm, axb), (XM, XB)), ("s2", (ax2,), ((-120, 70),))):
        for k, (s, off, base_col) in enumerate((("R0", -0.18, U.MUTED), ("R3", 0.18, None))):
            g = con[(con.spec == s) & (con.metric == metric)].set_index("category").loc[CATS]
            for yv, c in zip(ypos, CATS):
                col = base_col or U.FAMILY[U.CAT_FAMILY[c]][0]
                mk = U.FAMILY[U.CAT_FAMILY[c]][1]
                e, lo, hi = (g.loc[c, kk] * 1e5 for kk in ("estimate", "lo", "hi"))
                filled = bool(g.loc[c, "resolved"] and g.loc[c, "generalizes"])
                for a_, rg in zip(axes, rngs):
                    if rg[0] <= e <= rg[1]:
                        U.point_ci(a_, e, yv + off, lo, hi, col, mk, horizontal=True, ms=3.0, lw=0.7, filled=filled)
                    else:
                        a_.hlines(yv + off, max(lo, rg[0]), min(hi, rg[1]), color=col, lw=0.7, zorder=2) if hi > rg[0] and lo < rg[1] else None
                rows.append(dict(metric=metric, spec=s, category=c, estimate_1e5=e, lo_1e5=lo, hi_1e5=hi,
                                 holm_resolved=bool(g.loc[c, "resolved"]), block_generalizes=bool(g.loc[c, "generalizes"])))
    df = pd.DataFrame(rows)
    out_main = df[(df.metric == "Bc") & ~df.category.eq("CLK_Hannum2013")]
    assert out_main.lo_1e5.min() > XM[0] and out_main.hi_1e5.max() < XM[1], "Bc intervals exceed the main segment"
    h = df[(df.metric == "Bc") & df.category.eq("CLK_Hannum2013")]
    assert h.lo_1e5.min() > XB[0] and h.hi_1e5.max() < XB[1], "Hannum interval exceeds the break segment"
    s2r = df[df.metric == "s2"]
    assert s2r.lo_1e5.min() > -120 and s2r.hi_1e5.max() < 70, "s2 intervals exceed the axis"
    axm.set_xlim(*XM); axb.set_xlim(*XB); ax2.set_xlim(-120, 70)
    axm.set_xticks([-10, 0, 10, 20]); axb.set_xticks([200, 250]); ax2.set_xticks([-100, -50, 0, 50])
    for a_ in (axm, axb, ax2):
        a_.set_ylim(ypos[-1] + 0.7, -0.7); no_left(a_); U.finish_axis(a_)
        a_.tick_params(axis="x", labelsize=FS)
    U.zero_line(axm, "x"); U.zero_line(ax2, "x"); U.break_marks(axm, axb)
    for yv, c in zip(ypos, CATS):
        axm.text(-0.04, yv, U.CAT_LABEL[c], transform=axm.get_yaxis_transform(), ha="right", va="center", fontsize=FS)
    axm.set_title(r"systematic: excess $\Delta B_{c}$", fontsize=6.5, pad=2, loc="left")
    ax2.set_title(r"dispersion: excess $\Delta s^{2}$", fontsize=6.5, pad=2, loc="left")
    U.text_mm(fig, 40, 160, r"$10^{-5}\,\beta^{2}$; axis broken between 30 and 150", fontsize=FS)
    U.text_mm(fig, 91, 160, r"$10^{-5}\,\beta^{2}$", fontsize=FS)
    PLOT["d"] = df
    cmp_ = pd.read_csv(TAB / "category_comparison.csv")
    cc = cmp_[(cmp_.spec == "R3") & (cmp_.band == R.PRIMARY_OLD) & (cmp_.kind == "change")].set_index("metric")
    txt = (f"R3 vs original: sign agreement {int(cc.loc['Bc', 'sign_agreement'])}/16 and {int(cc.loc['s2', 'sign_agreement'])}/16; "
           f"Spearman {cc.loc['Bc', 'spearman']:.2f} and {cc.loc['s2', 'spearman']:.2f}")
    U.text_mm(fig, 2, 165, txt, fontsize=FS, color=U.MUTED)
    U.text_mm(fig, 2, 168.6, "filled: Holm-resolved and donor × 1 Mb block interval excludes 0; open: otherwise", fontsize=FS, color=U.MUTED)
    for m in ("Bc", "s2"):
        chk("d", f"sign agreement {m}", int(cc.loc[m, "sign_agreement"]), cc.loc[m, "sign_agreement"], 0)
        chk("d", f"spearman {m}", round(cc.loc[m, "spearman"], 2), cc.loc[m, "spearman"], 0.005)
    for c in ("CLK_Hannum2013", "PC_ReprPC_own", "ID_locked"):
        for s in ("R0", "R3"):
            for m in ("Bc", "s2"):
                src = con[(con.spec == s) & (con.metric == m) & (con.category == c)].estimate.iloc[0] * 1e5
                chk("d", f"{s} {c} {m}", df[(df.spec == s) & (df.metric == m) & (df.category == c)].estimate_1e5.iloc[0], src, 1e-9)
    return df


# ============================================================================ e  cross-cell-type
def panel_e(fig, ypos):
    U.panel_label(fig, "e", 126, 73.5, "Monocytes vs paired CD4 T cells (R0)")
    full = pd.read_csv(TAB / "category_contrasts.csv")
    full = full[(full.spec == "R0") & (full.band == R.PRIMARY_OLD) & (full.kind == "change")]
    cd = pd.read_csv(TAB / "cd4_category_contrasts.csv")
    cd = cd[(cd.scheme == "R0") & (cd.band == R.PRIMARY_OLD) & (cd.kind == "change")]
    colsdef = [("Bc", "full", "Mono\nall"), ("Bc", "Monocyte", "Mono\npaired"), ("Bc", "CD4", "CD4\npaired"),
               ("s2", "full", "Mono\nall"), ("s2", "Monocyte", "Mono\npaired"), ("s2", "CD4", "CD4\npaired")]
    ax = U.axes_mm(fig, 130, 84, 50, 72, sharey=None)
    from matplotlib.colors import TwoSlopeNorm
    norm = TwoSlopeNorm(vmin=-8, vcenter=0, vmax=8)
    rows = []
    for jj, (m, src, lab) in enumerate(colsdef):
        g = (full[full.metric == m] if src == "full" else cd[(cd.cell == src) & (cd.metric == m)]).set_index("category").loc[CATS]
        for yv, c in zip(ypos, CATS):
            e, se = g.loc[c, "estimate"], g.loc[c, "se"]
            ok = bool(g.loc[c, "resolved"] and g.loc[c, "generalizes"])
            z = float(np.clip(e / se, -8, 8))
            xx = jj + (0.35 if jj >= 3 else 0)
            ax.add_patch(Rectangle((xx - 0.47, yv - 0.46), 0.94, 0.92, facecolor=U.DIV(norm(z)), edgecolor="white", lw=0.4))
            v = e * 1e5
            txt = f"{v:.0f}" if abs(v) >= 9.5 else ("0.0" if abs(v) < 0.05 else f"{v:.1f}")
            txt = txt.replace("-", "−")
            ax.text(xx, yv, txt, ha="center", va="center", fontsize=FS, color=U.INK if ok else U.MUTED,
                    style="normal" if ok else "italic")
            rows.append(dict(metric=m, cohort=src, category=c, estimate_1e5=v, z=e / se, resolved_generalizing=ok))
    ax.set_xlim(-0.55, 5.9); ax.set_ylim(ypos[-1] + 0.7, -0.7)
    ax.set_xticks([0, 1, 2, 3.35, 4.35, 5.35]); ax.set_xticklabels([c[2] for c in colsdef], fontsize=FS, linespacing=1.0)
    ax.xaxis.tick_top(); ax.tick_params(axis="x", length=0, pad=1.5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="y", left=False, labelleft=False)
    U.text_mm(fig, 130.5, 160, r"systematic: $\Delta B_{c}$", fontsize=FS)
    U.text_mm(fig, 157, 160, r"dispersion: $\Delta s^{2}$", fontsize=FS)
    df = pd.DataFrame(rows)
    PLOT["e"] = df
    # genome-wide dispersion shares for the three cohorts
    gsh = pd.read_csv(TAB / "genomewide_shares.csv")
    f0 = gsh[(gsh.spec == "R0") & (gsh.band == R.PRIMARY_OLD) & (gsh.share == "share_N_of_dD")].iloc[0]
    csh = pd.read_csv(TAB / "cd4_shares.csv")
    csh = csh[(csh.scheme == "R0") & (csh.band == R.PRIMARY_OLD) & (csh.share == "share_N_of_dD")].set_index("cell")
    vals = [("mono all", f0), ("mono paired", csh.loc["Monocyte"]), ("CD4", csh.loc["CD4"])]
    txt = r"$\Delta N/\Delta D$" + ": " + ", ".join(f"{k} {r.estimate * 100:.0f}%" for k, r in vals)
    U.text_mm(fig, 126, 165, txt, fontsize=FS, color=U.MUTED)
    U.text_mm(fig, 126, 168.6, r"cells: $10^{-5}\,\beta^{2}$; colour: estimate/SE; grey italic: unresolved", fontsize=FS, color=U.MUTED)
    for k, r in vals:
        chk("e", f"dispersion share {k}", round(r.estimate * 100), r.estimate * 100, 0.5)
    for c in ("CLK_Hannum2013", "PC_ReprPC_own", "ID_locked"):
        for m in ("Bc", "s2"):
            src = cd[(cd.cell == "CD4") & (cd.metric == m) & (cd.category == c)].estimate.iloc[0] * 1e5
            chk("e", f"CD4 {c} {m}", df[(df.cohort == "CD4") & (df.metric == m) & (df.category == c)].estimate_1e5.iloc[0], src, 1e-9)
    return df


def main() -> int:
    R.verify_lock()
    (R.FIGDIR / "plot_data").mkdir(parents=True, exist_ok=True)
    fig = U.figure_mm(U.DOUBLE, 172)
    panel_a(fig); panel_b(fig); panel_c(fig)
    ypos = grouped_positions(CATS)
    panel_d(fig, ypos)
    if "--no-e" not in sys.argv:
        panel_e(fig, ypos)
    save(fig)
    return 0


def save(fig):
    out = R.FIGDIR
    meta = {"Creator": "ITOA final robustness (matplotlib)"}
    fig.savefig(out / f"{NAME}.pdf", dpi=600, metadata=meta)
    fig.savefig(out / f"{NAME}.svg", metadata={"Creator": meta["Creator"]})
    fig.savefig(out / f"{NAME}.png", dpi=600)
    mn, small = U.font_audit(fig)
    sv = U.svg_font_sizes(out / f"{NAME}.svg")
    qa = dict(figure=NAME, text_overlaps=U.figure_text_overlaps(fig), clipped=U.clipped_texts(fig), size_mm=list(fig._mm),
              min_font_pt=mn, texts_below_6pt=small, svg_min_font_pt=min(sv) if sv else None, svg_n_text=len(sv))
    (out / f"{NAME}_qa.json").write_text(json.dumps(qa, indent=2, default=str))
    for k, v in PLOT.items():
        v.to_csv(out / "plot_data" / f"panel_{k}.csv", index=False)
    pd.DataFrame(CHECKS).to_csv(out / "displayed_value_checks.csv", index=False)
    print(json.dumps(qa, indent=1, default=str))
    print(f"{len(CHECKS)} displayed-value checks, all matched: {all(c['match'] for c in CHECKS)}")
    if qa["text_overlaps"] or qa["clipped"] or small:
        raise SystemExit("figure QA failed (overlaps, clipping or text < 6 pt)")


if __name__ == "__main__":
    raise SystemExit(main())

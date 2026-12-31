#!/usr/bin/env python3
"""Main Figure 1 — A unified information-theoretic framework for epigenetic aging.

"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "style"))
import fig_style as S  # noqa: E402

C = S.COLORS
FIG_NAME = "Figure_1"
OUT_DIR = S.target_dir(FIG_NAME)
SCRIPT = "plotting_code/01_make_figure1.py"
REC = S.ProvenanceRecorder(FIG_NAME)


def hb(p: float) -> float:
    return float(S.Hb(np.array([p]))[0])


# ------------------------------------------------------------------ Panel a: Epigenetic states
IDEAL = np.array([
    [1, 1, 0, 1, 0, 1, 0, 1],
    [1, 1, 0, 0, 0, 1, 0, 1],
    [1, 1, 0, 1, 0, 1, 0, 1],
    [1, 1, 0, 0, 0, 1, 0, 1],
    [1, 1, 0, 1, 0, 1, 0, 1],
    [1, 1, 0, 0, 0, 1, 0, 1],
])
PSTAR = IDEAL.mean(axis=0)
DET = (PSTAR == 0) | (PSTAR == 1)


def _flip(M: np.ndarray, cells) -> np.ndarray:
    out = M.copy()
    for r, c in cells:
        out[r, c] = 1 - out[r, c]
    return out


YOUNG = _flip(IDEAL, [(1, 2), (4, 5)])
AGED = _flip(YOUNG, [(0, 2), (3, 2), (5, 5), (2, 6)])


def panel_a(fig) -> None:
    S.panel_label(fig, "a", 2.0, 2.0, "Epigenetic states and reference departure (theoretical)")
    pitch = 3.0
    w = 8 * pitch
    h = 6 * pitch
    y0 = 14.5
    xs = (18.5, 80.5, 142.5)
    specs = [
        (xs[0], IDEAL, r"Ideal state $P^{*}$", "theoretical; not observable", r"$p^{*}_{j}$", C["total"], True),
        (xs[1], YOUNG, r"Younger reference $Q$", "empirically measured", r"$q_{j}$", C["young"], False),
        (xs[2], AGED, r"Later state $P_{t}$", "empirically measured", r"$p_{j}(t)$", C["old"], False),
    ]
    rows = []
    for x, M, title, sub, flab, accent, first in specs:
        ax = S.axes_mm(fig, x, y0, w, h)
        ax.set_xlim(-0.5, 7.5)
        ax.set_ylim(5.5, -0.5)
        ax.axis("off")
        for i in range(6):
            for j in range(8):
                if DET[j] and M[i, j] != IDEAL[i, j]:
                    ax.add_patch(Rectangle(
                        (j - 0.46, i - 0.46), 0.92, 0.92,
                        facecolor="#E3E3E3", edgecolor="none", zorder=0
                    ))
                S.draw_cpg(ax, j, i, int(M[i, j]), r=0.28, lw=0.65)
        axf = S.axes_mm(fig, x, y0 + h + 1.5, w, 5.4)
        fracs = M.mean(axis=0)
        axf.bar(range(8), fracs, width=0.52, color=accent, alpha=0.80, lw=0)
        axf.plot([-0.5, 7.5], [0, 0], color=C["muted"], lw=0.55)
        axf.plot([-0.5, 7.5], [1, 1], color=C["faint"], lw=0.45, ls=":")
        axf.set_xlim(-0.5, 7.5)
        axf.set_ylim(0, 1.05)
        axf.axis("off")
        axf.text(-0.85, 0.48, flab, ha="right", va="center", fontsize=7.2, color=C["ink"])
        S.text_mm(fig, x, y0 - 7.3, title, fontsize=7.2, fontweight="bold", color=accent)
        S.text_mm(fig, x, y0 - 3.9, sub, fontsize=6.5, color=C["muted"])
        if first:
            ax.text(-1.1, 2.5, "molecules", rotation=90, ha="right", va="center", fontsize=6.5, color=C["muted"])
            for j in range(8):
                axf.text(j, -0.22, str(j + 1), ha="center", va="top", fontsize=6.2, color=C["muted"])
            axf.text(-0.85, -0.22, "CpG", ha="right", va="top", fontsize=6.2, color=C["muted"])
        for j, val in enumerate(fracs):
            rows.append({"state": title, "cpg_site": j + 1, "methylation_fraction": float(val)})

    yc = y0 + h / 2.0
    for x0, x1, lab in [
        (xs[0] + w + 3.5, xs[1] - 7.0, "pre-reference changes\n(unobserved)"),
        (xs[1] + w + 3.5, xs[2] - 7.0, "reference departure\n(cross-sectional)"),
    ]:
        ax = S.axes_mm(fig, x0, yc - 6.0, x1 - x0, 11.0)
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.add_patch(FancyArrowPatch((0.02, 0.28), (0.98, 0.28), arrowstyle="-|>", mutation_scale=7.0, lw=0.8, color=C["muted"]))
        ax.text(0.5, 0.50, lab, ha="center", va="bottom", fontsize=6.5, color=C["muted"], linespacing=1.15)

    ky = y0 + h + 13.0
    axk = S.axes_mm(fig, 18.5, ky - 1.6, 155.0, 3.4)
    axk.axis("off")
    axk.set_xlim(0, 155)
    axk.set_ylim(-1.7, 1.7)
    axk.set_aspect("equal")
    S.draw_cpg(axk, 1.1, 0, 1, r=1.05, lw=0.65)
    axk.text(3.2, 0, "methylated (1)", va="center", fontsize=6.5, color=C["ink"])
    S.draw_cpg(axk, 27.5, 0, 0, r=1.05, lw=0.65)
    axk.text(29.6, 0, "unmethylated (0)", va="center", fontsize=6.5, color=C["ink"])
    axk.add_patch(Rectangle((57.0, -1.2), 2.4, 2.4, facecolor="#E3E3E3", edgecolor="none"))
    axk.text(60.6, 0, r"differs from deterministic $P^{*}$", va="center", fontsize=6.5, color=C["ink"])
    axk.text(108.5, 0, r"site 4: intermediate $p^{*}_{4}=0.5$", va="center", fontsize=6.5, color=C["muted"])

    REC.check("a", "p*_4 intermediate", PSTAR[3], 0.5, 0.0)
    REC.check("a", "q_3 youthful site 3", YOUNG.mean(axis=0)[2], 1.0 / 6.0, 1e-12)
    REC.save_source_data(pd.DataFrame(rows), "a")
    REC.panel("a", "Ready from verified results", "theoretical", "analytical",
              "make_figure1.py", SCRIPT, "binary states P*, Q, P_t and site methylation fractions",
              "6 molecules x 8 CpGs (illustrative)", "theoretical", "probability", "none (exact)")


# ------------------------------------------------------------------ Panel b: Systematic vs Dispersion (D = B + N)
def panel_b(fig) -> None:
    yb = 49.0
    S.panel_label(fig, "b", 2.0, yb, r"Systematic change and dispersion ($D = B + N$)")
    q = 0.30
    scen = [
        ("Young ref.", 0.30, 0.0009, C["young"]),
        ("Systematic", 0.36, 0.0009, C["sys"]),
        ("Dispersion", 0.30, 0.0045, C["disp"]),
    ]
    xs = np.linspace(0.0, 1.0, 10001)
    ax = S.axes_mm(fig, 5.5, yb + 7.5, 52.0, 29.0)
    rows = []
    for k, (lab, mu, var, col) in enumerate(scen):
        off = 2 - k
        dens = S.beta_pdf(xs, mu, var)
        m_num = float(np.trapezoid(xs * dens, xs))
        v_num = float(np.trapezoid((xs - m_num) ** 2 * dens, xs))
        REC.check("b", f"{lab} mean", m_num, mu, 1e-5)
        REC.check("b", f"{lab} var", v_num, var, 1e-6)
        sc = dens / dens.max() * 0.78
        ax.fill_between(xs, off, off + sc, color=col, alpha=0.22, lw=0)
        ax.plot(xs, off + sc, color=col, lw=1.15)
        ax.text(0.015, off + 0.44, lab, fontsize=6.8, color=col, fontweight="bold", va="center")
        B = (mu - q) ** 2
        N = var
        rows.append({"scenario": lab, "q": q, "mu": mu, "B": B, "N": N, "D": B + N})
    ax.axvline(q, color=C["total"], lw=0.7, ls="--", zorder=0)
    ax.text(q, 2.94, r"$q=0.3$", ha="center", va="bottom", fontsize=6.7, color=C["total"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0.0, 0.62)
    ax.set_ylim(-0.06, 2.95)
    ax.set_xticks([0, 0.3, 0.6])
    ax.set_xlabel(r"sample methylation fraction $p$")
    S.finish_axis(ax)

    df = pd.DataFrame(rows)
    ax2 = S.axes_mm(fig, 63.0, yb + 7.5, 29.0, 29.0, sharey=ax)
    for i, r in df.iterrows():
        yy = 2 - i + 0.36
        ax2.barh(yy, r["N"] * 1e3, color=C["disp"], height=0.52, edgecolor="white", lw=0.6)
        if r["B"] > 0:
            ax2.barh(yy, r["B"] * 1e3, left=r["N"] * 1e3, color=C["sys"], height=0.52,
                     edgecolor="white", lw=0.6, hatch="////")
        ax2.text(r["D"] * 1e3 + 0.18, yy, f"{r['D']*1e3:.1f}", va="center", fontsize=6.5, color=C["ink"])
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", left=False, labelleft=False)
    ax2.set_xlim(0, 6.2)
    ax2.set_xticks([0, 2, 4])
    ax2.set_xlabel(r"$D$ ($10^{-3}\,\beta^{2}$)")
    ax2.text(0.1, 2.94, r"$N$", color=C["disp"], fontsize=7.2, fontweight="bold", va="bottom")
    ax2.text(1.5, 2.94, r"$B$", color=C["sys"], fontsize=7.2, fontweight="bold", va="bottom")
    ax2.plot([5.55, 5.75, 5.75, 5.55], [1.36, 1.36, 0.36, 0.36], color=C["muted"], lw=0.7, clip_on=False)
    ax2.text(5.95, 0.86, "equal $D$", rotation=90, va="center", ha="left", fontsize=6.5, color=C["muted"])
    S.finish_axis(ax2)

    S.text_mm(fig, 6.0, yb + 44.0, r"$D = \mathbb{E}[(p-q)^2] = (\mu-q)^2 + \mathrm{Var}(p) = B + N$", fontsize=7.2)
    REC.check("b", "equal D", df.loc[1, "D"], df.loc[2, "D"], 1e-12)
    REC.save_source_data(df, "b")
    REC.panel("b", "Ready from verified results", "theoretical", "analytical",
              "make_figure1.py", SCRIPT, "Beta densities with equal D = B + N",
              "analytical distributions", "theoretical", "beta^2", "none (exact)")


# ------------------------------------------------------------------ Panel c: Relative change in dB (log ratio)
def panel_c(fig) -> None:
    yc = 49.0
    S.panel_label(fig, "c", 104.0, yc, "Relative change in decibels")
    ax = S.axes_mm(fig, 116.5, yc + 8.5, 59.0, 27.5)
    ratio = np.geomspace(0.25, 4.0, 400)
    db = 10.0 * np.log10(ratio)
    ax.axhspan(0, 6.8, color="#F8F8F8", zorder=0)
    ax.axhline(0, color=C["faint"], lw=0.65, ls="--", zorder=1)
    ax.axvline(1.0, color=C["faint"], lw=0.65, ls="--", zorder=1)
    ax.plot(ratio, db, color=C["total"], lw=1.4, zorder=3)

    milestones = [
        (0.5, -3.0103, C["reprog"], "D", r"$0.5\times$: $-3.0$ dB", (-4, 8), "right"),
        (1.0, 0.0, C["ctrl"], "o", r"$1\times$: $0$ dB", (6, -10), "left"),
        (2.0, 3.0103, C["disp"], "o", r"$2\times$: $+3.0$ dB", (6, -11), "left"),
        (4.0, 6.0206, C["total"], "s", r"$4\times$: $+6.0$ dB", (-8, -2), "right"),
    ]
    for rv, dv, col, mk, lab, (dx, dy), ha in milestones:
        ax.plot([rv], [dv], marker=mk, ms=4.6, mfc=col, mec="white", mew=0.6, zorder=5)
        ax.annotate(lab, (rv, dv), xytext=(dx, dy), textcoords="offset points",
                    fontsize=6.5, color=col if rv != 1.0 else C["muted"], ha=ha, va="center")

    ax.set_xscale("log", base=2)
    ax.set_xlim(0.22, 4.5)
    ax.set_xticks([0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels([r"$0.25\times$", r"$0.5\times$", r"$1\times$", r"$2\times$", r"$4\times$"])
    ax.set_ylim(-6.5, 7.2)
    ax.set_yticks([-6, -3, 0, 3, 6])
    ax.set_xlabel(r"ratio $X(t) / X(t_0)$ (positive quantity $X > 0$)")
    ax.set_ylabel(r"$L_X(t)$ (dB)")
    S.finish_axis(ax)

    # Revised terminology: "logarithmic ratio" / "relative change" (not "proportional")
    S.text_mm(fig, 108.5, yc + 44.3, r"$L_X(t) = 10\log_{10}[X(t)/X(t_0)]$ (log ratio; not additive)",
              fontsize=6.5, color=C["muted"])
    REC.check("c", "doubling dB", 10.0 * np.log10(2.0), 3.0103, 1e-4)
    REC.save_source_data(pd.DataFrame({"ratio": ratio, "L_X_dB": db}), "c")
    REC.panel("c", "Revised wording (log ratio / relative change)", "theoretical", "analytical",
              "framework/mathematical_definitions/core_identities.py", SCRIPT, "L_X(t) = 10 log10(X(t)/X(t0))",
              "analytical curve", "theoretical", "dB", "none (exact)")


# ------------------------------------------------------------------ Panel d: Reference departure vs entropy
def panel_d(fig) -> None:
    yd = 97.5
    S.panel_label(fig, "d", 2.0, yd, r"Reference departure versus entropy (promoter $q = 0$)")
    p = np.linspace(0.0, 1.0, 501)
    H = S.Hb(p)
    J = S.jsd_bernoulli(p, np.zeros_like(p))
    D = p ** 2

    ax1 = S.axes_mm(fig, 13.0, yd + 7.5, 44.0, 18.0)
    ax1.plot(p, H, color=C["ent"], lw=1.45)
    ax1.plot(p, J, color=C["total"], lw=1.15, ls="--")
    ax1.text(0.50, 1.05, r"$H(p)$", color=C["ent"], fontweight="bold", fontsize=7.2, ha="center", va="bottom")
    ax1.text(0.85, 0.34, r"$\mathrm{JSD}(p,q)$", color=C["total"], fontsize=6.6, ha="center", va="top")
    ax1.set_ylabel("bits")
    ax1.set_ylim(0, 1.18)
    ax1.set_yticks([0, 0.5, 1])
    ax1.set_xticklabels([])

    ax2 = S.axes_mm(fig, 13.0, yd + 27.5, 44.0, 11.0)
    ax2.plot(p, D, color=C["total"], lw=1.2)
    ax2.text(0.05, 0.78, r"$(p-q)^2$", fontsize=6.8, color=C["total"], va="center")
    ax2.set_ylabel(r"$\beta^2$")
    ax2.set_ylim(0, 1.08)
    ax2.set_yticks([0, 1])
    ax2.set_xlabel(r"methylation fraction $p$ (reference $q = 0$)")

    pts = np.array([0.2, 0.5, 0.8])
    for ax_, vals in [(ax1, S.Hb(pts)), (ax2, pts ** 2)]:
        ax_.plot(pts, vals, ls="none", marker="o", ms=4.5, mfc="white", mec=C["ink"], mew=0.9, zorder=5)
        ax_.set_xlim(0, 1)
        ax_.set_xticks([0, 0.5, 1])
        S.finish_axis(ax_)
    ax2.set_xticklabels(["0", "0.5", "1"])
    for lab, xx in zip(["1", "2", "3"], pts):
        ax1.text(xx, hb(xx) - 0.14, lab, ha="center", va="top", fontsize=6.7, fontweight="bold", color=C["ink"])

    nx = 59.5
    notes = [
        ("1 → 2:", r"$H$ rises, $D$ rises"),
        ("2 → 3:", r"$H$ falls, $D$ rises"),
        ("1 vs 3:", r"equal $H$, unequal $D$"),
    ]
    for k, (a_, b_) in enumerate(notes):
        S.text_mm(fig, nx, yd + 7.5 + k * 4.8, a_, fontsize=6.5, fontweight="bold", color=C["ink"])
        S.text_mm(fig, nx + 10.5, yd + 7.5 + k * 4.8, b_, fontsize=6.5, color=C["ink"])
    # Explicit JSD boundary-reference explanation requested in revision
    S.text_mm(fig, nx, yd + 22.8,
              "JSD used at boundary\n$q=0$ (finite; KL diverges).",
              fontsize=6.3, color=C["ink"], linespacing=1.18)
    S.text_mm(fig, nx, yd + 32.0,
              "Dispersion raises $H(M)$\nwith zero mean shift.",
              fontsize=6.3, color=C["muted"], linespacing=1.18)

    REC.check("d", "H(0.2)==H(0.8)", hb(0.2), hb(0.8), 1e-12)
    REC.check("d", "H(0.5)=1", hb(0.5), 1.0, 1e-12)
    REC.check("d", "JSD(1,0)=1", float(S.jsd_bernoulli(np.array([1.0]), np.array([0.0]))[0]), 1.0, 1e-12)
    REC.save_source_data(pd.DataFrame({"p": p, "H_bits": H, "JSD_p_q0_bits": J, "sq_departure": D}), "d")
    REC.panel("d", "Revised (explicit JSD boundary-reference explanation)", "theoretical", "analytical",
              "make_figure1.py", SCRIPT, "H(p), JSD(p,0), (p-0)^2",
              "analytical curve", "theoretical", "bits; beta^2", "none (exact)",
              "JSD remains finite at boundary q=0 where KL(p||q) diverges.")


# ------------------------------------------------------------------ Panel e: Prominent unified decomposition
def panel_e(fig) -> None:
    ye = 97.5
    S.panel_label(fig, "e", 92.5, ye, "Information-theoretic decomposition (central bridge)")
    ax = S.axes_mm(fig, 93.0, ye + 6.0, 86.0, 41.0)
    ax.axis("off")
    ax.set_xlim(0, 86.0)
    ax.set_ylim(41.0, 0)

    shared_box = FancyBboxPatch(
        (64.2, 13.3), 21.0, 26.6,
        boxstyle="round,pad=0.5,rounding_size=1.8",
        facecolor="#FDEEE6", edgecolor=C["mi"], lw=1.0, zorder=0
    )
    ax.add_patch(shared_box)
    ax.text(74.7, 14.9, "shared term", ha="center", va="top", fontsize=6.3, fontweight="bold", color=C["mi"])

    cols = dict(left=35.8, eq=39.0, mid=51.0, plus=62.3, right=74.7)
    FS = 8.4

    y1 = 5.6
    ax.text(0.4, y1 - 2.6, "Squared\ndeparture ($\\beta^2$)", fontsize=6.3, color=C["muted"], va="top", linespacing=1.12)
    ax.text(cols["left"], y1, r"$D$", color=C["total"], fontsize=FS, fontweight="bold", ha="right", va="center")
    ax.text(cols["eq"], y1, "=", color=C["ink"], fontsize=FS, ha="center", va="center")
    ax.text(cols["mid"], y1, r"$B$", color=C["sys"], fontsize=FS, fontweight="bold", ha="center", va="center")
    ax.text(cols["plus"], y1, "+", color=C["ink"], fontsize=FS, ha="center", va="center")
    ax.text(cols["right"], y1, r"$N$", color=C["disp"], fontsize=FS, fontweight="bold", ha="center", va="center")
    ax.text(cols["mid"], y1 + 3.4, "systematic", fontsize=6.2, color=C["sys"], ha="center", va="top")
    ax.text(cols["right"], y1 + 3.4, "dispersion", fontsize=6.2, color=C["disp"], ha="center", va="top")

    ax.plot([0.4, 84.6], [11.8, 11.8], color=C["grid"], lw=0.7)

    y2 = 21.0
    ax.text(0.4, y2 - 2.8, "Ref. divergence\n(bits)", fontsize=6.3, color=C["muted"], va="top", linespacing=1.12)
    ax.text(cols["left"], y2, r"$\mathbb{E}[\mathrm{KL}(P_i\|Q)]$", color=C["total"], fontsize=7.4, ha="right", va="center")
    ax.text(cols["eq"], y2, "=", color=C["ink"], fontsize=FS, ha="center", va="center")
    ax.text(cols["mid"], y2, r"$\mathrm{KL}(\bar{P}\|Q)$", color=C["sys"], fontsize=7.4, ha="center", va="center")
    ax.text(cols["plus"], y2, "+", color=C["ink"], fontsize=FS, ha="center", va="center")
    ax.text(cols["right"], y2, r"$I(M;S)$", color=C["mi"], fontsize=8.2, fontweight="bold", ha="center", va="center")
    ax.text(cols["mid"], y2 + 3.6, "systematic shift", fontsize=6.2, color=C["sys"], ha="center", va="top")

    y3 = 32.2
    ax.text(0.4, y3 - 2.8, "Pooled entropy\n(bits; no ref.)", fontsize=6.3, color=C["muted"], va="top", linespacing=1.12)
    ax.text(cols["left"], y3, r"$H(M)$", color=C["ink"], fontsize=8.0, ha="right", va="center")
    ax.text(cols["eq"], y3, "=", color=C["ink"], fontsize=FS, ha="center", va="center")
    ax.text(cols["mid"], y3, r"$H(M\mid S)$", color=C["ent"], fontsize=7.8, fontweight="bold", ha="center", va="center")
    ax.text(cols["plus"], y3, "+", color=C["ink"], fontsize=FS, ha="center", va="center")
    ax.text(cols["right"], y3, r"$I(M;S)$", color=C["mi"], fontsize=8.2, fontweight="bold", ha="center", va="center")
    ax.text(cols["mid"], y3 + 3.6, "within-sample", fontsize=6.2, color=C["ent"], ha="center", va="top")
    ax.text(cols["right"], y3 + 3.6, "sample-assoc. MI", fontsize=6.2, color=C["mi"], ha="center", va="top")

    ax.add_patch(FancyArrowPatch((74.7, y2 + 2.3), (74.7, y3 - 2.3), arrowstyle="<->",
                                 mutation_scale=5.5, lw=0.85, color=C["mi"]))

    P = np.array([0.15, 0.30, 0.45])
    q = 0.25
    mu = float(P.mean())
    D = float(np.mean((P - q) ** 2))
    B = float((mu - q) ** 2)
    N = float(P.var())
    I_ms = float(hb(mu) - S.Hb(P).mean())
    ekl = float(S.kl_bernoulli(P, q).mean())
    kl_mu = float(S.kl_bernoulli(mu, q))
    REC.check("e", "D = B + N", D - (B + N), 0.0, 1e-15)
    REC.check("e", "E[KL] = KL(Pbar||Q) + I", ekl - (kl_mu + I_ms), 0.0, 1e-12)
    REC.check("e", "H(M) = H(M|S) + I", hb(mu) - (float(S.Hb(P).mean()) + I_ms), 0.0, 1e-15)
    REC.save_source_data(pd.DataFrame([
        {"identity": "quadratic", "lhs": D, "term1": B, "term2": N, "residual": D - B - N},
        {"identity": "kl_decomposition", "lhs": ekl, "term1": kl_mu, "term2": I_ms, "residual": ekl - kl_mu - I_ms},
        {"identity": "entropy_chain_rule", "lhs": hb(mu), "term1": float(S.Hb(P).mean()), "term2": I_ms,
         "residual": hb(mu) - float(S.Hb(P).mean()) - I_ms},
    ]), "e")
    REC.panel("e", "Retained (typography refined)", "theoretical", "analytical",
              "framework/mathematical_definitions/core_identities.py; make_figure1.py", SCRIPT,
              "D=B+N, E[KL(P_i||Q)]=KL(Pbar||Q)+I(M;S), H(M)=H(M|S)+I(M;S)",
              "exact mathematical identities", "theoretical", "beta^2; bits", "none (exact <= 1e-15)")


# ------------------------------------------------------------------ Panel f: Directional models (e+, e- notation)
def panel_f(fig) -> None:
    yf = 148.0
    S.panel_label(fig, "f", 2.0, yf, r"Directional gain/loss models ($e^{+}, e^{-}$; theoretical)")
    ax1 = S.axes_mm(fig, 12.5, yf + 8.5, 35.5, 29.5)
    t = np.linspace(0, 40, 300)
    ep_sym = 0.03
    for p0 in (0.92, 0.08):
        p_sym = 0.5 + (p0 - 0.5) * np.exp(-2 * ep_sym * t)
        ax1.plot(t, p_sym, color=C["total"], lw=1.25)
    ep, em = 0.016, 0.064
    pinf = ep / (ep + em)
    for p0 in (0.92, 0.08):
        p_asym = pinf + (p0 - pinf) * np.exp(-(ep + em) * t)
        ax1.plot(t, p_asym, color=C["sys"], lw=1.25, ls="--")
    ax1.axhline(0.5, color=C["faint"], lw=0.6, ls=":")
    ax1.axhline(pinf, color=C["sys"], lw=0.6, ls=":", alpha=0.7)
    ax1.text(39.0, 0.65, r"$e^{+}=e^{-}$: $p_\infty=0.5$", ha="right", va="bottom", fontsize=6.3, color=C["total"])
    ax1.text(39.0, 0.04, r"$e^{-}>e^{+}$: $p_\infty=0.2$", ha="right", va="bottom", fontsize=6.3, color=C["sys"])
    ax1.set_xlim(0, 40)
    ax1.set_ylim(0, 1.0)
    ax1.set_xticks([0, 20, 40])
    ax1.set_yticks([0, 0.5, 1])
    ax1.set_xlabel("time (arb. units)")
    ax1.set_ylabel(r"methylation $p(t)$")
    S.finish_axis(ax1)

    ax2 = S.axes_mm(fig, 65.0, yf + 8.5, 37.5, 29.5)
    q = np.linspace(0, 1, 201)
    dp_sym = -2 * ep_sym * (q - 0.5)
    dp_asym = -(ep + em) * (q - pinf)
    ax2.axhline(0, color=C["faint"], lw=0.65, ls="--")
    ax2.axvline(0.5, color=C["faint"], lw=0.65, ls=":")
    ax2.plot(q, dp_sym, color=C["total"], lw=1.25, label=r"Symmetric ($e^{+}=e^{-}$)")
    ax2.plot(q, dp_asym, color=C["sys"], lw=1.25, ls="--", label=r"Loss-biased ($e^{-}>e^{+}$)")
    ax2.plot([0.5], [0.0], marker="o", ms=4.3, mfc="white", mec=C["total"], mew=0.9, zorder=5)
    ax2.plot([pinf], [0.0], marker="s", ms=4.3, mfc="white", mec=C["sys"], mew=0.9, zorder=5)
    ax2.text(0.54, 0.006, r"$p_\infty=0.5$", fontsize=6.4, color=C["total"], va="bottom")
    ax2.text(0.22, -0.022, r"$p_\infty=0.2$", fontsize=6.4, color=C["sys"], va="top")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-0.075, 0.052)
    ax2.set_xticks([0, 0.5, 1])
    ax2.set_yticks([-0.06, -0.03, 0, 0.03])
    ax2.set_xlabel(r"initial methylation $q$")
    ax2.set_ylabel(r"expected $dp/dt$")
    ax2.legend(loc="upper right", fontsize=6.2, handlelength=1.4)
    S.finish_axis(ax2)

    S.text_mm(fig, 12.5, yf + 47.8,
              r"$dp/dt = e^{+}(1-p) - e^{-}p = (e^{+}+e^{-})(p_\infty - p),\quad p_\infty = e^{+}/(e^{+}+e^{-})$",
              fontsize=6.4, color=C["muted"])

    REC.check("f", "asymmetric equilibrium", pinf, 0.2, 1e-12)
    REC.save_source_data(pd.DataFrame({"q": q, "dp_dt_symmetric": dp_sym, "dp_dt_asymmetric": dp_asym}), "f")
    REC.panel("f", "Revised (consistent e+/e- rate notation)", "theoretical", "analytical",
              "framework/mathematical_definitions/core_identities.py; eq:channel", SCRIPT,
              "symmetric (e+=e-) vs asymmetric (e->e+) trajectories and expected dp/dt vs q",
              "analytical curves", "theoretical", "methylation fraction; rate", "none (exact)")


# ------------------------------------------------------------------ Panel g: Information retention & recovery
def panel_g(fig) -> None:
    yg = 148.0
    S.panel_label(fig, "g", 107.0, yg, "Information retention vs mismatch")
    e = np.linspace(0.0, 1.0, 501)
    I_ret = 1.0 - S.Hb(e)

    ax1 = S.axes_mm(fig, 119.0, yg + 8.5, 57.5, 17.5)
    ax1.plot(e, I_ret, color=C["reprog"], lw=1.4)
    for ee in (0.0, 0.5, 1.0):
        ax1.plot([ee], [1.0 - hb(ee)], marker="o", ms=4.2, mfc=C["reprog"], mec="white", mew=0.6, zorder=5, clip_on=False)
    ax1.text(0.04, 0.94, "exact\nfidelity", fontsize=6.3, ha="left", va="top", color=C["ink"])
    ax1.text(0.50, 0.14, "no retained\nhistory", fontsize=6.3, ha="center", va="bottom", color=C["muted"])
    ax1.text(0.96, 0.94, "inversion:\ninfo retained", fontsize=6.3, ha="right", va="top", color=C["ink"])
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.15)
    ax1.set_yticks([0, 0.5, 1])
    ax1.set_xticklabels([])
    ax1.set_ylabel(r"$I(M_0;M_t)$ (bits)")
    S.finish_axis(ax1)

    ax2 = S.axes_mm(fig, 119.0, yg + 28.0, 57.5, 10.0)
    ax2.axvspan(0.0, 0.5, color="#F0F0F0", lw=0, zorder=0)
    ax2.plot(e, e, color=C["total"], lw=1.15)
    ax2.text(0.25, 0.68, "continuous-time\nsymmetric decay", fontsize=6.2, ha="center", va="center", color=C["muted"])
    ax2.text(0.98, 0.14, r"mismatch $= e$", fontsize=6.4, ha="right", va="center", color=C["total"])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.06)
    ax2.set_yticks([0, 1])
    ax2.set_xticks([0, 0.5, 1])
    ax2.set_ylabel("prob.")
    ax2.set_xlabel(r"channel flip probability $e$")
    S.finish_axis(ax2)

    S.text_mm(fig, 108.0, yg + 47.8,
              r"Return toward $Q$ $\neq$ historical $I(M_0;M_t)$ recovery.",
              fontsize=6.4, color=C["muted"])

    REC.check("g", "I(e=1)", 1.0 - hb(1.0), 1.0, 1e-12)
    REC.check("g", "I(e=0.5)", 1.0 - hb(0.5), 0.0, 1e-12)
    REC.save_source_data(pd.DataFrame({"flip_prob_e": e, "I_M0_Mt_bits": I_ret, "mismatch_prob": e}), "g")
    REC.panel("g", "Retained (typography refined)", "theoretical", "analytical",
              "make_figure1.py", SCRIPT, "balanced BSC I(M0;Mt) = 1 - H(e) vs mismatch e",
              "analytical curve", "theoretical", "bits; probability", "none (exact)")


def main() -> None:
    fig = S.figure_mm(S.FULL_WIDTH_MM, 202.0)
    panel_a(fig)
    panel_b(fig)
    panel_c(fig)
    panel_d(fig)
    panel_e(fig)
    panel_f(fig)
    panel_g(fig)

    panel_boxes = {
        "a": (0.5, 0.5, 179.5, 48.0),
        "b": (0.5, 48.0, 102.0, 96.5),
        "c": (102.5, 48.0, 179.5, 96.5),
        "d": (0.5, 96.5, 91.5, 146.5),
        "e": (91.5, 96.5, 179.5, 146.5),
        "f": (0.5, 147.0, 105.5, 201.5),
        "g": (106.0, 147.0, 179.5, 201.5),
    }
    qa = S.save_figure(fig, OUT_DIR, FIG_NAME, panel_boxes=panel_boxes)
    REC.write()
    print(json.dumps({k: qa[k] for k in ("figure", "size_mm", "n_overlaps", "clipped", "min_font_pt", "texts_below_6pt")}, indent=2))
    if qa["text_overlaps"]:
        print("OVERLAPS:", qa["text_overlaps"])


if __name__ == "__main__":
    main()

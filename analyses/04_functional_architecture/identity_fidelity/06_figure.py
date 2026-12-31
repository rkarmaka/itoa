"""Identity-fidelity study, stage 06: first figure (monocyte marker fidelity in MESA).

Table-driven from stage 02-05 outputs. Band means and their donor-bootstrap intervals are
descriptive and computed here; every plotted value is exported. Slopes are read, not refitted.
Panels: A donor-level excess mismatch vs recorded age; B identity and control distances by age
band; C signed atlas-contrast score by age band; D excess-slope estimates across the locked
sensitivity set (+ post-hoc median); E signed-slope estimates; F site counts and donor coverage.
Writes results/identity_fidelity/06_figures/Fig_identity_fidelity_monocyte.{pdf,svg,png},
*_plotted_values.csv, *_checks.csv, *_legend.md.
Usage: .venv/bin/python -I analyses/identity_fidelity/06_figure.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from itoa.plotting.figure_components import AXIS, GRID, HIGHLIGHT, INK, MM, SECONDARY, style  # noqa: E402

ID = dict(color="#257de0", marker="o", ls="-", label="Identity CpGs", short="Identity")          # categorical slot 1
CT = dict(color="#f47230", marker="s", ls=(0, (4, 1.8)), label="Matched controls", short="Controls")  # slot 2; direct-labelled
NAME = "Fig_identity_fidelity_monocyte"


def band_label(b):
    return "80–83" if b == 80 else f"{b}–{b + 4}"


def band_means(df, col, rng, n_boot=2000):
    rows = []
    for b, g in df.groupby("band"):
        v = g[col].to_numpy(float)
        bs = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_boot)])
        rows.append(dict(band=b, x=g.ExactAge.mean(), n=len(v), mean=v.mean(), lo=np.percentile(bs, 2.5),
                         hi=np.percentile(bs, 97.5), median=np.median(v)))
    return pd.DataFrame(rows)


def series(ax, t, s, scale, offset=0.0):
    ax.fill_between(t.x, (t.lo - offset) * scale, (t.hi - offset) * scale, color=s["color"], alpha=0.18, lw=0)
    ax.plot(t.x, (t["mean"] - offset) * scale, color=s["color"], ls=s["ls"], lw=1.3, marker=s["marker"], ms=3.6,
            mfc=s["color"], mec="white", mew=0.6)


def forest(ax, rows, delta, xlabel, title):
    """rows: (label, est, lo, hi, kind) top first; kind in {'ci', 'range', 'posthoc'}."""
    y = -np.arange(len(rows), dtype=float)
    ax.axvspan(-delta, delta, color=HIGHLIGHT, lw=0, zorder=0)
    ax.axvline(0, color=AXIS, lw=0.7, zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    for yi, (lab, est, lo, hi, kind) in zip(y, rows):
        ls = "-" if kind == "ci" else ((0, (1, 1.2)) if kind == "range" else (0, (4, 1.8)))
        mfc = INK if kind == "ci" else "white"
        ax.hlines(yi, lo, hi, color=INK, lw=1.2, linestyles=ls, zorder=2)
        ax.plot(est, yi, marker="o" if kind != "range" else "|", ms=4, mfc=mfc, mec=INK, mew=0.9, color=INK, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=6); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(y[-1] - 0.6, 0.6); ax.set_xlabel(xlabel); ax.set_title(title, loc="left", pad=4)
    ax.text(delta, y[-1] - 0.55, " ±δ", color=SECONDARY, fontsize=6, va="bottom", ha="left")


def main() -> int:
    C.FIGURES.mkdir(parents=True, exist_ok=True)
    o = pd.read_csv(C.AGE / "donor_outcomes.csv", dtype={"DonorID": str})
    o["band"] = (np.floor(o.ExactAge / 5) * 5).astype(int)
    sl = pd.read_csv(C.AGE / "slopes.csv"); ph = pd.read_csv(C.AGE / "posthoc_median_regression.csv")
    lock = json.loads((C.LOCK / "lock.json").read_text()); me = lock["meaningful_effects"]
    pan = json.loads((C.PANEL / "panel_manifest.json").read_text())
    audit = json.loads((C.AUDIT / "audit_summary.json").read_text())["mesa_monocyte"]
    get = lambda m, y: sl[(sl.model == m) & (sl.outcome == y)].iloc[0]
    rng = np.random.default_rng(11)
    bid, bct = band_means(o, "D_id", rng), band_means(o, "D_control", rng)
    sid, sct = band_means(o, "S_id", rng), band_means(o, "S_control", rng)
    s0id, s0ct = sid.loc[sid.band == 45, "mean"].iloc[0], sct.loc[sct.band == 45, "mean"].iloc[0]
    K = 1e3      # distances shown x 10^-3
    P = 100      # signed scores in percentage points of beta

    with style():
        fig = plt.figure(figsize=(180 * MM, 125 * MM))
        gs = fig.add_gridspec(1, 3, wspace=0.42, left=0.065, right=0.955, top=0.95, bottom=0.6)
        gs2 = fig.add_gridspec(1, 2, wspace=1.0, left=0.2, right=0.735, top=0.47, bottom=0.08)
        gs3 = fig.add_gridspec(1, 1, left=0.775, right=0.985, top=0.47, bottom=0.08)
        axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))
        axD, axE = (fig.add_subplot(gs2[0, i]) for i in range(2))
        axF = fig.add_subplot(gs3[0, 0])

        # A: donor-level excess mismatch
        e = o.E.to_numpy() * K; lo, hi = np.percentile(e, [1, 99]); pad = 0.12 * (hi - lo)
        ylo, yhi = lo - pad, hi + pad
        clipped = np.clip(e, ylo, yhi)
        axA.axhline(0, color=AXIS, lw=0.7)
        axA.scatter(o.ExactAge + rng.uniform(-0.3, 0.3, len(o)), clipped, s=2.2, color=SECONDARY, alpha=0.35, lw=0, zorder=1)
        med = o.groupby("band").agg(x=("ExactAge", "mean"), med=("E", "median"))
        axA.plot(med.x, med.med * K, color=INK, marker="D", ms=3.2, lw=1.0, mfc="white", mew=0.9, zorder=3)
        axA.set_ylim(ylo, yhi); axA.set_xlim(44, 84)
        n_hi, n_lo = int((e > yhi).sum()), int((e < ylo).sum())
        axA.text(0.98, 0.98, f"{n_hi} donor{'s' if n_hi != 1 else ''} above axis", transform=axA.transAxes, ha="right", va="top", fontsize=5.6, color=SECONDARY)
        if n_lo:
            axA.text(0.98, 0.02, f"{n_lo} donor{'s' if n_lo != 1 else ''} below axis", transform=axA.transAxes, ha="right", va="bottom", fontsize=5.6, color=SECONDARY)
        axA.text(med.x.iloc[0], med.med.iloc[0] * K + 0.07 * (yhi - ylo), "band median", fontsize=5.6, color=INK)
        p = get("primary_full", "E")
        axA.set_title("A  Excess mismatch, identity − control", loc="left", pad=4)
        axA.set_xlabel("Recorded age (years)"); axA.set_ylabel("$D_{id} - D_{control}$ (×10$^{-3}$)")
        axA.text(0.02, 0.03, f"Adjusted slope {p.estimate_per_decade * K:+.2f} ×10$^{{-3}}$/decade\n"
                 f"95% CI {p.boot_ci_low * K:+.2f} to {p.boot_ci_high * K:+.2f}", transform=axA.transAxes,
                 va="bottom", fontsize=5.6, color=INK)
        axA.grid(axis="y", color=GRID, lw=0.5, zorder=0)

        # B: identity and control distances by band
        axB.axhline(me["reference_expected_identity_distance"] * K, color=AXIS, lw=0.7, ls=(0, (2, 2)))
        series(axB, bid, ID, K); series(axB, bct, CT, K)
        axB.text(57, me["reference_expected_identity_distance"] * K - 0.05, "reference level", fontsize=5.6,
                 color=SECONDARY, va="top")
        from matplotlib.lines import Line2D
        axB.legend(handles=[Line2D([], [], color=s["color"], ls=s["ls"], marker=s["marker"], ms=3.6, mec="white", mew=0.6,
                                   label=s["label"]) for s in (ID, CT)], loc="upper left", frameon=False, handlelength=2.2)
        for t, s in [(bid, ID), (bct, CT)]:
            axB.text(t.x.iloc[-1] + 0.8, t["mean"].iloc[-1] * K, s["short"], fontsize=5.8, va="center", color=INK)
        axB.set_xlim(44, 90); axB.set_xticks([45, 55, 65, 75, 85])
        axB.set_title("B  Squared distance from reference", loc="left", pad=4)
        axB.set_xlabel("Recorded age (band mean)"); axB.set_ylabel("Mean $D$ per band (×10$^{-3}$)")
        axB.grid(axis="y", color=GRID, lw=0.5, zorder=0)

        # C: signed atlas-contrast score relative to the 45-49 evaluation band
        axC.axhline(0, color=AXIS, lw=0.7)
        series(axC, sid, ID, P, s0id); series(axC, sct, CT, P, s0ct)
        for t, s, off in [(sid, ID, s0id), (sct, CT, s0ct)]:
            axC.text(t.x.iloc[-1] + 0.8, (t["mean"].iloc[-1] - off) * P, s["short"], fontsize=5.8, va="center", color=INK)
        axC.set_xlim(44, 90); axC.set_xticks([45, 55, 65, 75, 85])
        axC.set_title("C  Signed atlas-contrast score", loc="left", pad=4)
        axC.set_xlabel("Recorded age (band mean)"); axC.set_ylabel("Change from 45–49 band (pp β)")
        axC.text(0.02, 0.03, "below 0: toward comparator lineages", transform=axC.transAxes, fontsize=5.6, color=SECONDARY)
        axC.grid(axis="y", color=GRID, lw=0.5, zorder=0)

        # D: excess-slope estimates
        draws = sl[(sl.model == "primary_full") & sl.outcome.str.match(r"^E_draw\d+$")]
        phE = ph[ph.outcome == "E"].iloc[0]
        rowsD = [("Primary, chip-adjusted", *[get("primary_full", "E")[k] for k in ("estimate_per_decade", "boot_ci_low", "boot_ci_high")], "ci"),
                 ("Reference re-estimated", *[get("primary_full_reference_resampled", "E")[k] for k in ("estimate_per_decade", "boot_ci_low", "boot_ci_high")], "ci"),
                 ("No chip effects", *[get("no_chip", "E")[k] for k in ("estimate_per_decade", "boot_ci_low", "boot_ci_high")], "ci"),
                 ("Unadjusted", *[get("unadjusted", "E")[k] for k in ("estimate_per_decade", "boot_ci_low", "boot_ci_high")], "ci"),
                 (f"Usable-age chips only ({audit['usable_chips']})", *[get("usable_chips_full", "E")[k] for k in ("estimate_per_decade", "boot_ci_low", "boot_ci_high")], "ci"),
                 (f"Chromatin-matched ({pan['chromatin_matched']['n_matched']})", *[get("primary_full", "E_chromatin")[k] for k in ("estimate_per_decade", "boot_ci_low", "boot_ci_high")], "ci"),
                 (f"{len(draws)} other draws (range)", draws.estimate_per_decade.median(), draws.estimate_per_decade.min(), draws.estimate_per_decade.max(), "range"),
                 ("Median, post hoc", phE.estimate_per_decade, phE.ci_low, phE.ci_high, "posthoc")]
        forest(axD, [(r[0], r[1] * K, r[2] * K, r[3] * K, r[4]) for r in rowsD], me["excess_per_decade"] * K,
               "Slope of $D_{id} - D_{control}$ (×10$^{-3}$ per decade)", "D  Excess-mismatch slope")

        # E: signed-slope estimates
        phS = ph.set_index("outcome")
        rowsE = [("Identity", *[get("primary_full", "S_id")[k] for k in ("estimate_per_decade", "boot_ci_low", "boot_ci_high")], "ci"),
                 ("Controls", *[get("primary_full", "S_control")[k] for k in ("estimate_per_decade", "boot_ci_low", "boot_ci_high")], "ci"),
                 ("Identity − controls", *[get("primary_full", "S_diff")[k] for k in ("estimate_per_decade", "boot_ci_low", "boot_ci_high")], "ci"),
                 ("Identity, median (post hoc)", phS.loc["S_id", "estimate_per_decade"], phS.loc["S_id", "ci_low"], phS.loc["S_id", "ci_high"], "posthoc"),
                 ("Id. − ctrl, median (post hoc)", phS.loc["S_diff", "estimate_per_decade"], phS.loc["S_diff", "ci_low"], phS.loc["S_diff", "ci_high"], "posthoc")]
        forest(axE, [(r[0], r[1] * P, r[2] * P, r[3] * P, r[4]) for r in rowsE], me["signed_per_decade"] * P,
               "Signed slope (pp β per decade)", "E  Signed atlas-contrast slope")

        # F: site counts and donor coverage
        axF.axis("off"); axF.set_title("F  Sites and donors", loc="left", pad=4)
        cover = o.groupby("band").size()
        lines = [("Identity CpGs", f"{pan['n_identity_locked']}"),
                 ("   hypo / hyper in monocytes", f"{pan['by_direction'].get('hypo', 0)} / {pan['by_direction'].get('hyper', 0)}"),
                 ("Matched controls, primary", f"{pan['n_identity_locked']}"),
                 ("Chromatin-matched pairs", f"{pan['chromatin_matched']['n_matched']}"),
                 ("Reference donors, 45–49", f"{audit['n_reference']}"),
                 ("", "")] + [(f"Evaluation donors, {band_label(b)}", f"{n}") for b, n in cover.items()] + \
                [("Evaluation donors, total", f"{len(o)}")]
        for i, (k, v) in enumerate(lines):
            axF.text(0.0, 1 - i * 0.068, k, transform=axF.transAxes, fontsize=6, va="top", color=INK)
            axF.text(1.0, 1 - i * 0.068, v, transform=axF.transAxes, fontsize=6, va="top", ha="right", color=INK)

        for ext in ("pdf", "svg", "png"):
            fig.savefig(C.FIGURES / f"{NAME}.{ext}", dpi=300)
        plt.close(fig)

    pv = pd.concat([bid.assign(series="D_id"), bct.assign(series="D_control"),
                    sid.assign(series="S_id", baseline_45_49=s0id), sct.assign(series="S_control", baseline_45_49=s0ct)])
    pv.to_csv(C.FIGURES / f"{NAME}_plotted_values.csv", index=False)
    pd.DataFrame([dict(panel="D", label=r[0], estimate=r[1], low=r[2], high=r[3], kind=r[4]) for r in rowsD] +
                 [dict(panel="E", label=r[0], estimate=r[1], low=r[2], high=r[3], kind=r[4]) for r in rowsE]
                 ).to_csv(C.FIGURES / f"{NAME}_plotted_estimates.csv", index=False)
    checks = [dict(check="band means reproduce donor mean", value=float(abs((bid["mean"] * bid.n).sum() / bid.n.sum() - o.D_id.mean())), ok=None),
              dict(check="donors plotted = evaluation donors", value=len(o), ok=len(o) == audit["n_evaluation"]),
              dict(check="panel D primary = slopes.csv", value=float(rowsD[0][1]), ok=bool(rowsD[0][1] == get("primary_full", "E").estimate_per_decade))]
    checks[0]["ok"] = checks[0]["value"] < 1e-12
    pd.DataFrame(checks).to_csv(C.FIGURES / f"{NAME}_checks.csv", index=False)
    legend = f"""**Figure. Monocyte identity CpGs in MESA CD14+ monocytes: departure from an age-45–49 reference and direction relative to the atlas contrast.**
Identity CpGs (n = {pan['n_identity_locked']}; {pan['by_direction'].get('hypo', 0)} hypomethylated, {pan['by_direction'].get('hyper', 0)} hypermethylated in monocytes) were defined in the Loyfer WGBS atlas (3 donors; monocyte beyond each of granulocyte, B, NK, CD4 T and CD8 T by ≥ {pan['tau_used']} in every donor) before any age effect was estimated; matched controls are weakly cell-type-specific CpGs (atlas lineage range ≤ {C.CONTROL_MAX_RANGE}) matched on design type, CpG-island relation, reference mean and reference SD. The reference is the mean of {audit['n_reference']} MESA donors with recorded age 45–49 on the same array and preprocessing; {len(o)} other donors are scored. Recorded age is the GEO age (described as Exam 1 age; cells were collected at Exam 5).
(A) Per-donor excess mismatch $D_{{id}} - D_{{control}}$ (grey points; values beyond the 1st–99th percentiles are drawn at the axis limit and counted) with band medians; slope from the chip-adjusted model (racegendersite, four contamination scores, chip), 95% donor-bootstrap interval.
(B) Band means of $D_{{id}}$ and $D_{{control}}$ with 95% donor-bootstrap intervals (descriptive; computed per band; means are sensitive to a few donors with grossly shifted identity-site methylation, listed in `posthoc_outlier_donors.csv`); dashed line: expected reference-level identity distance $\\bar s^2(1 + 1/n_{{ref}})$.
(C) Band means of the signed score (mean of sign × β, sign from the atlas monocyte-minus-comparator contrast; controls carry their identity partner's sign) relative to the 45–49 evaluation band; below zero = toward comparator lineages.
(D, E) Slopes per decade with 95% intervals: solid, locked analyses (donor bootstrap, 2,000 replicates); dotted, range of point estimates over {len(draws)} alternative matched-control draws (not an interval); dashed, post-hoc median regression (asymptotic interval; not in the analysis lock). Grey band: prespecified meaningful effect ±δ (D: {me['excess_per_decade']:.2g} per decade, 10% of the reference-level identity distance; E: {me['signed_per_decade']:.2g} β per decade, 1% of the mean atlas contrast).
(F) Site counts and evaluation donors per recorded-age band.
Cross-sectional data; slopes are not measured transition rates. Distances include measurement error and within-gate composition, and the signed shift can arise from cell-intrinsic change, monocyte-subset composition or residual contamination; the data do not separate these (an atlas-based composition score did not pass its prespecified cross-platform validation threshold).
"""
    (C.FIGURES / f"{NAME}_legend.md").write_text(legend)
    print(pd.DataFrame(checks).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())

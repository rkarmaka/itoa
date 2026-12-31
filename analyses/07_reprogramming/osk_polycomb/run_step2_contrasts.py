"""Step 2: 1:1 stratified control matching, category-minus-control contrasts, figure, and ES-Bruce4 direction check.

Reads pre-committed ``experiments/osk_mouse_rrbs_polycomb/design.json``, verifies Step 0 and Step 1 gates,
matches controls independently per category (Polycomb, Bivalent) without replacement across the 22 exact q bins,
computes primary (signed shift) and secondary (linear D_c and dB L_Dc) per-animal category-minus-control contrasts,
descriptive group B_c/N_c decompositions, Figure 6e-style q-bin profiles + contrast panel, and ES-Bruce4
direction-only sensitivity agreement.

Never writes per-CpG tables or raw data.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Avoid Matplotlib font/config cache warnings in sandboxed environments
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "itoa_mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from itoa.io.bismark_zip import load_counts, read_sample_sheet
from itoa.io.mm10_annotations import compute_local_cpg_density, read_gencode_protein_coding_tss_windows
from itoa.statistics.region_contrasts import (
    assign_q_bins,
    compute_balance_summary,
    evaluate_animal_contrasts,
    group_quadratic_summary,
    match_controls_1to1_stratified,
    per_animal_quadratic,
    q_bin_metadata,
    reference_profile,
    systematic_share,
)

# Import shared cohort/region helpers from Step 0 and Step 1 scripts
import sys
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from run_step0_reproduction import resolve_sample_indices
from run_step1_regions import ESC_LINES, classify_universe_for_esc_line


def _sign_label(x: float) -> str:
    if not np.isfinite(x):
        return "nan"
    if x > 0.0:
        return "positive"
    if x < 0.0:
        return "negative"
    return "zero"


def _analyze_esc_line(
    esc_name: str,
    k: np.ndarray,
    n: np.ndarray,
    positions: pd.DataFrame,
    q: np.ndarray,
    sd_ref: np.ndarray,
    v_ref_sq: np.ndarray,
    q_bins: np.ndarray,
    local_cpg_density: np.ndarray,
    mean_depth: np.ndarray,
    idx: dict,
    annot_dir: Path,
    tss_windows: dict[str, np.ndarray],
    rng_seed: int,
    smd_flag_threshold: float,
    compute_profiles: bool = True,
) -> dict:
    cfg = ESC_LINES[esc_name]
    masks, region_meta = classify_universe_for_esc_line(
        positions,
        annot_dir / cfg["h3k27me3_file"],
        annot_dir / cfg["h3k4me3_file"],
        tss_windows,
    )
    pool_idx = np.flatnonzero(masks["control_pool"])
    match_feats = np.column_stack([sd_ref, local_cpg_density.astype(np.float64), mean_depth])
    bal_feats = np.column_stack([q, sd_ref, local_cpg_density.astype(np.float64), mean_depth])
    bal_names = ["q", "ref_sd", "local_cpg_density", "mean_depth"]

    bin_meta = q_bin_metadata(n_interior=20)
    p_all = k.astype(np.float64) / n.astype(np.float64)
    diff_all = p_all - q[None, :]

    balance_rows: list[dict] = []
    match_summary: dict[str, dict] = {}
    contrast_rows: list[dict] = []
    group_rows: list[dict] = []
    profile_rows: list[dict] = []
    animal_rows: list[dict] = []

    for cat in ("polycomb", "bivalent"):
        cat_idx = np.flatnonzero(masks[cat])
        rng = np.random.default_rng(rng_seed)
        matched_local = match_controls_1to1_stratified(
            match_feats[cat_idx],
            match_feats[pool_idx],
            q_bins[cat_idx],
            q_bins[pool_idx],
            rng,
        )
        valid = matched_local >= 0
        matched_cat_idx = cat_idx[valid]
        matched_ctrl_idx = pool_idx[matched_local[valid]]

        # Strict matching integrity checks
        assert len(matched_cat_idx) == len(matched_ctrl_idx)
        assert len(np.unique(matched_ctrl_idx)) == len(matched_ctrl_idx), "Control reused within category"
        assert np.array_equal(q_bins[matched_cat_idx], q_bins[matched_ctrl_idx]), "Exact q-bin mismatch"
        assert np.all(masks["control_pool"][matched_ctrl_idx]), "Matched control outside control pool"

        # Per-bin unmatched diagnostics
        unmatched_by_bin = {}
        if not valid.all():
            for b in range(22):
                n_un = int((q_bins[cat_idx[~valid]] == b).sum())
                if n_un > 0:
                    unmatched_by_bin[bin_meta[b]["bin_label"]] = n_un

        match_summary[cat] = {
            "n_category_cpgs": int(len(cat_idx)),
            "n_control_pool_cpgs": int(len(pool_idx)),
            "n_matched": int(len(matched_cat_idx)),
            "n_unmatched": int((~valid).sum()),
            "match_rate": float(len(matched_cat_idx) / float(len(cat_idx))),
            "unmatched_by_bin": unmatched_by_bin,
        }

        # Balance before and after matching
        pre_bal = compute_balance_summary(
            bal_feats[cat_idx], bal_feats[pool_idx], bal_names, smd_flag_threshold=smd_flag_threshold
        )
        post_bal = compute_balance_summary(
            bal_feats[matched_cat_idx], bal_feats[matched_ctrl_idx], bal_names, smd_flag_threshold=smd_flag_threshold
        )
        for stage, rows_b in (("unmatched_pool", pre_bal), ("matched_1to1", post_bal)):
            for r in rows_b:
                balance_rows.append({
                    "esc_line": esc_name,
                    "category": cat,
                    "stage": stage,
                    "n_treated": int(len(cat_idx) if stage == "unmatched_pool" else len(matched_cat_idx)),
                    "n_control": int(len(pool_idx) if stage == "unmatched_pool" else len(matched_ctrl_idx)),
                    **r,
                })

        # Per-animal outcomes for category, matched control, and category minus matched control
        cat_anim = per_animal_quadratic(k, n, idx["R"], idx["Y"], matched_cat_idx, q_all=q, v_ref_sq_all=v_ref_sq)
        ctrl_anim = per_animal_quadratic(k, n, idx["R"], idx["Y"], matched_ctrl_idx, q_all=q, v_ref_sq_all=v_ref_sq)

        diff_shift = cat_anim["shift"] - ctrl_anim["shift"]
        diff_Dc = cat_anim["D_c"] - ctrl_anim["D_c"]
        diff_LdB = cat_anim["L_Dc_dB_vs_young"] - ctrl_anim["L_Dc_dB_vs_young"]

        # Store animal-level summary rows (19 animals only, never per-CpG)
        idx_to_id = {v: s for s, v in idx["id_to_idx"].items()}
        for i in range(k.shape[0]):
            animal_rows.append({
                "esc_line": esc_name,
                "category": cat,
                "sample_id": idx_to_id[i],
                "n_matched_cpg": int(len(matched_cat_idx)),
                "cat_shift": float(cat_anim["shift"][i]),
                "ctrl_shift": float(ctrl_anim["shift"][i]),
                "diff_shift": float(diff_shift[i]),
                "cat_D_c": float(cat_anim["D_c"][i]),
                "ctrl_D_c": float(ctrl_anim["D_c"][i]),
                "diff_D_c": float(diff_Dc[i]),
                "cat_L_Dc_dB": float(cat_anim["L_Dc_dB_vs_young"][i]) if np.isfinite(cat_anim["L_Dc_dB_vs_young"][i]) else None,
                "ctrl_L_Dc_dB": float(ctrl_anim["L_Dc_dB_vs_young"][i]) if np.isfinite(ctrl_anim["L_Dc_dB_vs_young"][i]) else None,
                "diff_L_Dc_dB": float(diff_LdB[i]) if np.isfinite(diff_LdB[i]) else None,
            })

        metric_specs = [
            ("category_minus_control", "shift", "fraction", "primary", diff_shift),
            ("category_minus_control", "shift_pp", "percentage_points", "primary", diff_shift * 100.0),
            ("category_minus_control", "D_c", "beta^2", "secondary", diff_Dc),
            ("category_minus_control", "L_Dc_dB", "dB", "secondary", diff_LdB),
            ("category", "shift_pp", "percentage_points", "component", cat_anim["shift"] * 100.0),
            ("matched_control", "shift_pp", "percentage_points", "component", ctrl_anim["shift"] * 100.0),
            ("category", "D_c", "beta^2", "component", cat_anim["D_c"]),
            ("matched_control", "D_c", "beta^2", "component", ctrl_anim["D_c"]),
            ("category", "L_Dc_dB", "dB", "component", cat_anim["L_Dc_dB_vs_young"]),
            ("matched_control", "L_Dc_dB", "dB", "component", ctrl_anim["L_Dc_dB_vs_young"]),
        ]
        for arm, metric, units, priority, vec in metric_specs:
            for crow in evaluate_animal_contrasts(vec, idx["Y"], idx["A"], idx["old_pairs"], idx["young_pairs"]):
                contrast_rows.append({
                    "esc_line": esc_name,
                    "category": cat,
                    "arm": arm,
                    "metric": metric,
                    "units": units,
                    "priority": priority,
                    "n_matched_cpg": int(len(matched_cat_idx)),
                    **crow,
                })

        # Descriptive group-level B_c and N_c
        for arm_name, s_idx in (("category", matched_cat_idx), ("matched_control", matched_ctrl_idx)):
            g_summaries = {}
            for g in ("Y", "YT", "A", "T"):
                gs = group_quadratic_summary(k, n, idx[g], idx["R"], s_idx)
                g_summaries[g] = gs
                group_rows.append({
                    "esc_line": esc_name,
                    "category": cat,
                    "arm": arm_name,
                    "group": g,
                    **gs,
                })
            # Also store descriptive systematic share for age and OSK in old
            for cname, g1, g0 in (("age_A_minus_Y", "A", "Y"), ("osk_T_minus_A", "T", "A")):
                dBc = g_summaries[g1]["B_c"] - g_summaries[g0]["B_c"]
                dNc = g_summaries[g1]["N_c"] - g_summaries[g0]["N_c"]
                group_rows.append({
                    "esc_line": esc_name,
                    "category": cat,
                    "arm": arm_name,
                    "group": cname,
                    "n_animals": g_summaries[g1]["n_animals"],
                    "n_cpg": g_summaries[g1]["n_cpg"],
                    "D": g_summaries[g1]["D"] - g_summaries[g0]["D"],
                    "B": g_summaries[g1]["B"] - g_summaries[g0]["B"],
                    "N": g_summaries[g1]["N"] - g_summaries[g0]["N"],
                    "B_c": dBc,
                    "N_c": dNc,
                    "D_c": dBc + dNc,
                    "s2": g_summaries[g1]["s2"] - g_summaries[g0]["s2"],
                    "read_var": g_summaries[g1]["read_var"] - g_summaries[g0]["read_var"],
                    "shift": g_summaries[g1]["shift"] - g_summaries[g0]["shift"],
                    "mu": g_summaries[g1]["mu"] - g_summaries[g0]["mu"],
                    "q": g_summaries[g1]["q"],
                    "identity_residual": systematic_share(dBc, dNc),  # stored separately below too
                    "systematic_share": systematic_share(dBc, dNc),
                })

        # Fine-bin q profiles (for Figure 6e-style panels) using each category and its OWN matched controls
        if compute_profiles:
            cat_bins = q_bins[matched_cat_idx]
            ctrl_bins = q_bins[matched_ctrl_idx]
            for b in bin_meta:
                b_id = b["bin"]
                c_b = matched_cat_idx[cat_bins == b_id]
                m_b = matched_ctrl_idx[ctrl_bins == b_id]
                assert len(c_b) == len(m_b)
                if len(c_b) == 0:
                    continue
                cat_b_shift = diff_all[:, c_b].mean(axis=1, dtype=np.float64) * 100.0
                ctrl_b_shift = diff_all[:, m_b].mean(axis=1, dtype=np.float64) * 100.0
                diff_b_shift = cat_b_shift - ctrl_b_shift
                for arm_name, vec in (
                    ("category", cat_b_shift),
                    ("matched_control", ctrl_b_shift),
                    ("category_minus_control", diff_b_shift),
                ):
                    for crow in evaluate_animal_contrasts(vec, idx["Y"], idx["A"], idx["old_pairs"], idx["young_pairs"]):
                        profile_rows.append({
                            "esc_line": esc_name,
                            "category": cat,
                            "arm": arm_name,
                            "bin": b_id,
                            "bin_label": b["bin_label"],
                            "q_mid": b["q_mid"],
                            "is_boundary": b["is_boundary"],
                            "n_cpg": int(len(c_b)),
                            **crow,
                        })

    # Clean up identity_residual column for delta rows in group_rows
    for gr in group_rows:
        if gr["group"] in ("age_A_minus_Y", "osk_T_minus_A"):
            gr["identity_residual"] = None
        else:
            gr.setdefault("systematic_share", None)

    return {
        "esc_line": esc_name,
        "region_meta": region_meta,
        "match_summary": match_summary,
        "balance": pd.DataFrame(balance_rows),
        "contrasts": pd.DataFrame(contrast_rows),
        "groups": pd.DataFrame(group_rows),
        "profiles": pd.DataFrame(profile_rows),
        "animals": pd.DataFrame(animal_rows),
    }


def make_figure(
    profiles_df: pd.DataFrame,
    contrasts_df: pd.DataFrame,
    out_png: Path,
) -> None:
    """Create 3-panel Figure 6e-style profile (each category + own matched controls) + primary contrast panel."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15, 1.15]})

    colors = {
        "age": "#C0392B",      # crimson
        "osk_old": "#1F618D",  # steel blue
        "osk_young": "#7F8C8D",
    }

    # Determine shared y-limits across Panels A and B (all plotted interior + boundary bins with n >= 20)
    prof_plot = profiles_df[
        (profiles_df["arm"].isin(["category", "matched_control"]))
        & (profiles_df["contrast"].isin(["age", "osk_old"]))
        & (profiles_df["n_cpg"] >= 20)
    ]
    y_min = float(np.nanmin(prof_plot["ci_low"])) if len(prof_plot) else -2.0
    y_max = float(np.nanmax(prof_plot["ci_high"])) if len(prof_plot) else 6.0
    pad = 0.08 * (y_max - y_min) if y_max > y_min else 0.5
    shared_ylim = (y_min - pad, y_max + pad)

    panel_specs = [
        (axes[0], "polycomb", "A. Polycomb vs. matched controls\n(E14TG2a.4 H3K27me3 only, n = 52,428)"),
        (axes[1], "bivalent", "B. Bivalent vs. matched controls\n(E14TG2a.4 H3K27me3 ∩ H3K4me3 near TSS, n = 240,883)"),
    ]

    for ax, cat, title in panel_specs:
        sub = profiles_df[(profiles_df["category"] == cat) & (profiles_df["n_cpg"] >= 20)].copy()
        ax.axhline(0.0, color="#666666", lw=0.8, ls=":", zorder=1)
        ax.axvline(0.0, color="#CCCCCC", lw=0.6, ls="--", zorder=0)
        ax.axvline(1.0, color="#CCCCCC", lw=0.6, ls="--", zorder=0)

        for contrast_key, clabel in (("age", "Age (Old − Young)"), ("osk_old", "OSK in Old (T − A)")):
            col = colors[contrast_key]
            for arm_key, ls, lw, alpha_fill, mk, alabel in (
                ("category", "-", 2.0, 0.14, "o", f"{cat.capitalize()} (95% CI): {clabel}"),
                ("matched_control", "--", 1.5, 0.0, "s", f"1:1 matched ctrl: {clabel}"),
            ):
                d = sub[(sub["contrast"] == contrast_key) & (sub["arm"] == arm_key)].sort_values("bin")
                if d.empty:
                    continue
                interior = d[~d["is_boundary"]]
                boundary = d[d["is_boundary"]]
                ax.plot(
                    interior["q_mid"], interior["delta"],
                    color=col, linestyle=ls, linewidth=lw, marker=mk, markersize=3.2,
                    label=alabel, zorder=4 if arm_key == "category" else 3,
                )
                if alpha_fill > 0 and np.isfinite(interior["ci_low"]).all():
                    ax.fill_between(
                        interior["q_mid"], interior["ci_low"], interior["ci_high"],
                        color=col, alpha=alpha_fill, linewidth=0, zorder=2,
                    )
                if not boundary.empty:
                    ax.scatter(
                        boundary["q_mid"], boundary["delta"],
                        color=col, marker="D" if arm_key == "category" else "^",
                        s=28, facecolors=col if arm_key == "category" else "white",
                        edgecolors=col, linewidths=1.1, zorder=5,
                    )

        ax.set_title(title, pad=8, fontweight="bold")
        ax.set_xlabel("Reference methylation q\n(filled diamonds: category, open triangles: ctrl at exact q = 0, 1)")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(shared_ylim)
        if cat == "polycomb":
            ax.set_ylabel("Signed methylation change (percentage points)")
        ax.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=7.9)

    # Panel C: Primary category-minus-control contrasts with 95% CIs
    ax_c = axes[2]
    ax_c.axvline(0.0, color="#555555", lw=0.9, ls="--", zorder=1)

    prim = contrasts_df[
        (contrasts_df["arm"] == "category_minus_control") & (contrasts_df["metric"] == "shift_pp")
    ].copy()

    order_rows = [
        ("polycomb", "age", "Polycomb: Age\n(Welch, Y=3 vs A=4)"),
        ("polycomb", "osk_old", "Polycomb: OSK in Old\n(paired, n=4)"),
        ("polycomb", "osk_young", "Polycomb: OSK in Young\n(paired check, n=3)"),
        ("bivalent", "age", "Bivalent: Age\n(Welch, Y=3 vs A=4)"),
        ("bivalent", "osk_old", "Bivalent: OSK in Old\n(paired, n=4)"),
        ("bivalent", "osk_young", "Bivalent: OSK in Young\n(paired check, n=3)"),
    ]
    y_positions = [5.6, 4.5, 3.4, 2.0, 0.9, -0.2]
    ax_c.axhline(2.7, color="#DDDDDD", lw=0.9, ls="-", zorder=0)

    x_vals = []
    for y_pos, (cat, ckey, _) in zip(y_positions, order_rows):
        row = prim[(prim["category"] == cat) & (prim["contrast"] == ckey)].iloc[0]
        est = float(row["delta"])
        lo = float(row["ci_low"])
        hi = float(row["ci_high"])
        x_vals.extend([est, lo, hi])
        col = colors[ckey]
        ax_c.errorbar(
            est, y_pos,
            xerr=[[est - lo], [hi - est]],
            fmt="o", color=col, ecolor=col, elinewidth=1.8, capsize=3.5, markersize=6, zorder=4,
        )
        pair_txt = ""
        if pd.notna(row["pairs_down"]) and pd.notna(row["pairs_up"]):
            pair_txt = f" [{int(row['pairs_down'])}↓/{int(row['pairs_up'])}↑]"
        ax_c.text(
            est, y_pos + 0.22,
            f"{est:+.2f} pp{pair_txt}",
            fontsize=8.0, color="#222222", ha="center", va="bottom",
        )

    xmin, xmax = min(x_vals + [0.0]), max(x_vals + [0.0])
    xpad = 0.28 * (xmax - xmin) if xmax > xmin else 0.5
    ax_c.set_xlim(xmin - xpad, xmax + xpad)
    ax_c.set_ylim(-0.9, 6.45)
    ax_c.set_yticks(y_positions)
    ax_c.set_yticklabels([lbl for _, _, lbl in order_rows])
    ax_c.set_xlabel("Category − matched control Δ(p − q)\n(percentage points, 95% CI)")
    ax_c.set_title("C. Primary matched contrasts\n(category minus matched controls)", pad=8, fontweight="bold")

    fig.suptitle(
        "Mouse OSK RRBS (mm10, E14TG2a.4 ENCODE4): Polycomb & Bivalent Methylation Changes vs. 1:1 Matched Controls",
        fontsize=11.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.935))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


def run_step2(
    design_path: Path,
    zip_path: Path,
    sheet_path: Path,
    cache_path: Path,
    annot_dir: Path,
    out_dir: Path,
) -> dict:
    design = json.loads(design_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify Step 0 and Step 1 gates passed before running Step 2
    step0 = json.loads((out_dir / "step0_reproduction.json").read_text())
    step1 = json.loads((out_dir / "step1_regions.json").read_text())
    if not step0.get("gate_passed"):
        raise RuntimeError("Step 0 reproduction gate has not passed")
    if not step1.get("primary_coverage_gate_passed"):
        raise RuntimeError("Step 1 primary coverage gate has not passed")

    sheet = read_sample_sheet(sheet_path)
    idx = resolve_sample_indices(sheet)
    k, n, positions, _ = load_counts(zip_path, sheet, cache=cache_path, min_coverage=10)
    q, sd_ref, v_ref_sq = reference_profile(k, n, idx["R"])
    q_bins = assign_q_bins(q, n_interior=20)
    mean_depth = n.mean(axis=0, dtype=np.float64)

    print("Computing mm10 +/-50 bp local CpG density from mm10.2bit ...", flush=True)
    local_cpg_density = compute_local_cpg_density(annot_dir / "mm10.2bit", positions, flank_bp=50)
    print(
        f"  local CpG density: min={local_cpg_density.min()}, median={np.median(local_cpg_density):.1f}, "
        f"mean={local_cpg_density.mean():.2f}, max={local_cpg_density.max()}",
        flush=True,
    )

    tss_windows, _ = read_gencode_protein_coding_tss_windows(
        annot_dir / "gencode.vM25.annotation.gtf.gz", flank_bp=1000
    )

    rng_seed = int(design["matching"]["rng_seed"])
    smd_thresh = float(design["matching"]["balance_diagnostics"]["smd_flag_threshold"])

    print("Running primary annotation (E14TG2a.4) ...", flush=True)
    primary = _analyze_esc_line(
        "E14TG2a.4", k, n, positions, q, sd_ref, v_ref_sq, q_bins, local_cpg_density, mean_depth,
        idx, annot_dir, tss_windows, rng_seed, smd_thresh, compute_profiles=True,
    )

    print("Running sensitivity annotation (ES-Bruce4) ...", flush=True)
    bruce4 = _analyze_esc_line(
        "ES-Bruce4", k, n, positions, q, sd_ref, v_ref_sq, q_bins, local_cpg_density, mean_depth,
        idx, annot_dir, tss_windows, rng_seed, smd_thresh, compute_profiles=False,
    )

    # Save primary summary CSVs (small aggregates only; NEVER per-CpG tables)
    primary["balance"].to_csv(out_dir / "step2_balance.csv", index=False)
    primary["contrasts"].to_csv(out_dir / "step2_contrasts.csv", index=False)
    primary["groups"].to_csv(out_dir / "step2_group_decomposition.csv", index=False)
    primary["profiles"].to_csv(out_dir / "step2_qbin_profiles.csv", index=False)
    primary["animals"].to_csv(out_dir / "step2_animal_outcomes.csv", index=False)

    # Generate primary Figure
    fig_path = out_dir / "figure_polycomb_bivalent_profiles_and_contrasts.png"
    make_figure(primary["profiles"], primary["contrasts"], fig_path)

    # Direction-only agreement report for ES-Bruce4 (strictly per specification)
    p_prim = primary["contrasts"][
        (primary["contrasts"]["arm"] == "category_minus_control") & (primary["contrasts"]["metric"] == "shift")
    ].set_index(["category", "contrast"])
    b_prim = bruce4["contrasts"][
        (bruce4["contrasts"]["arm"] == "category_minus_control") & (bruce4["contrasts"]["metric"] == "shift")
    ].set_index(["category", "contrast"])

    direction_checks = []
    for cat in ("polycomb", "bivalent"):
        for ckey in ("age", "osk_old", "osk_young"):
            p_sign = _sign_label(float(p_prim.loc[(cat, ckey), "delta"]))
            b_sign = _sign_label(float(b_prim.loc[(cat, ckey), "delta"]))
            direction_checks.append({
                "category": cat,
                "contrast": ckey,
                "e14tg2a_direction": p_sign,
                "bruce4_direction": b_sign,
                "direction_agrees": bool(p_sign == b_sign and p_sign in ("positive", "negative")),
            })

    bruce4_balance_flagged = bruce4["balance"][
        (bruce4["balance"]["stage"] == "matched_1to1") & (bruce4["balance"]["smd_flagged"])
    ][["category", "feature", "smd"]].to_dict(orient="records")

    bruce4_report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "primary_esc": "E14TG2a.4",
        "check_esc": "ES-Bruce4",
        "reporting_scope": "Direction agreement only on primary category-minus-control signed methylation change effects.",
        "bruce4_match_summary": bruce4["match_summary"],
        "bruce4_matched_smd_flags_gt_0.1": bruce4_balance_flagged,
        "direction_agreement": direction_checks,
        "all_six_agree": all(r["direction_agrees"] for r in direction_checks),
        "age_and_osk_old_all_agree": all(
            r["direction_agrees"] for r in direction_checks if r["contrast"] in ("age", "osk_old")
        ),
    }
    (out_dir / "step2_bruce4_direction_check.json").write_text(json.dumps(bruce4_report, indent=2) + "\n")

    # Main Step 2 JSON summary
    primary_flagged = primary["balance"][
        (primary["balance"]["stage"] == "matched_1to1") & (primary["balance"]["smd_flagged"])
    ][["category", "feature", "smd"]].to_dict(orient="records")

    summary_json = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "design_file": str(design_path),
        "primary_esc": "E14TG2a.4",
        "rng_seed": rng_seed,
        "local_cpg_density_summary": {
            "flank_bp": 50,
            "min": int(local_cpg_density.min()),
            "median": float(np.median(local_cpg_density)),
            "mean": float(np.mean(local_cpg_density, dtype=np.float64)),
            "max": int(local_cpg_density.max()),
        },
        "match_summary": primary["match_summary"],
        "matched_balance_smd_flags_gt_0.1": primary_flagged,
        "primary_contrasts_shift_pp": primary["contrasts"][
            (primary["contrasts"]["arm"] == "category_minus_control") & (primary["contrasts"]["metric"] == "shift_pp")
        ].to_dict(orient="records"),
        "secondary_contrasts_D_c_and_dB": primary["contrasts"][
            (primary["contrasts"]["arm"] == "category_minus_control")
            & (primary["contrasts"]["metric"].isin(["D_c", "L_Dc_dB"]))
        ].to_dict(orient="records"),
        "figure_path": str(fig_path),
        "bruce4_direction_summary": {
            "all_six_agree": bruce4_report["all_six_agree"],
            "age_and_osk_old_all_agree": bruce4_report["age_and_osk_old_all_agree"],
            "direction_agreement": direction_checks,
        },
    }
    # Sanitize NaN -> None for strict JSON
    def _clean(obj):
        if isinstance(obj, dict):
            return {k_: _clean(v_) for k_, v_ in obj.items()}
        if isinstance(obj, list):
            return [_clean(v_) for v_ in obj]
        if isinstance(obj, float) and not np.isfinite(obj):
            return None
        return obj

    (out_dir / "step2_results.json").write_text(json.dumps(_clean(summary_json), indent=2, allow_nan=False) + "\n")
    return summary_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 2 matched controls, contrasts, figure, and Bruce4 check.")
    parser.add_argument("--design", type=Path, default=Path("experiments/osk_mouse_rrbs_polycomb/design.json"))
    parser.add_argument("--zip", type=Path, default=Path("data/sun/RRBS_Bismark.zip"))
    parser.add_argument("--sheet", type=Path, default=Path("data/sun/sample_sheet.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/sun/derived/rrbs_counts_min10_current.npz"))
    parser.add_argument("--annot-dir", type=Path, default=Path("data/annotations/mm10_encode4"))
    parser.add_argument("--out", type=Path, default=Path("results/osk_mouse_rrbs_polycomb"))
    args = parser.parse_args()

    res = run_step2(args.design, args.zip, args.sheet, args.cache, args.annot_dir, args.out)
    print(json.dumps({
        "match_summary": res["match_summary"],
        "matched_balance_smd_flags_gt_0.1": res["matched_balance_smd_flags_gt_0.1"],
        "bruce4_direction_summary": res["bruce4_direction_summary"],
    }, indent=2))


if __name__ == "__main__":
    main()

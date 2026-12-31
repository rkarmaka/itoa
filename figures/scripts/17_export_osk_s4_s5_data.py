#!/usr/bin/env python3
"""Deterministic export of locked OSK RRBS quantities for Supplementary Figures S4 and S5.

Uses ONLY exact verified functions from src/itoa (count_framework.py, region_contrasts.py)
operating on the source-hashed RRBS count cache data/sun/derived/rrbs_counts_min10_current.npz
(1,861,550 autosomal CpGs >=10x across all 19 mouse libraries) and ITOA_OSK_ADDENDUM/metadata/sample_sheet.csv.

Exports (written to manuscript_release/supplementary/source_data/exports/):
1. osk_s4_equal_depth_it_decomposition.csv
   - Equal-depth (d=10, hypergeometric subsampling) AND full-depth plug-in KL & entropy decompositions:
     E[KL(P_i || Q)] = KL(P_bar || Q) + I(M;S) and H(M) = H(M|S) + I(M;S)
   - Both equal-group-size (size=3 via all C(4,3)=4 subsets for A and T) AND full-group (n=3 vs n=4)
   - Both strictly interior 0 < q < 1 CpGs (no clipping) AND all 1,861,550 CpGs (q clipped at 1e-6)
   - Second independent seed check (seed=20261222 vs primary seed=20261221)
2. osk_s5_all10_ref_splits.csv
   - Exact quadratic decomposition (D_c, B_c, N_c, L_Dc dB, L_Nc dB, systematic shares, % reversals)
     across all C(5,2) = 10 two-young reference splits of {YR1-C, YR2-C, Y1-C, Y2-C, Y3-C}.
   - Primary split (YR1-C, YR2-C) verified to machine precision against step0_genome_wide_groups.csv.
3. osk_s5_regional_dispersion_db.csv
   - Exact genome-wide and regional (Polycomb, Bivalent, matched controls) dispersion-specific
     L_Nc (dB) derived directly from step0_genome_wide_groups.csv and step2_group_decomposition.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
import itoa.statistics  # noqa: E402
# Canonical count_framework and region_contrasts are directly in src/itoa/statistics/

from itoa.statistics.count_framework import (  # noqa: E402
    equal_depth,
    information,
    size_matched_information,
)
from itoa.statistics.region_contrasts import (  # noqa: E402
    evaluate_animal_contrasts,
    group_quadratic_summary,
    per_animal_quadratic,
    reference_profile,
    systematic_share,
)

OUT_DIR = Path(os.environ.get("ITOA_OUTPUT_DIR", str(REPO / "validation_outputs" / "osk_exports")))

YOUNG_ALL = ["YR1-C", "YR2-C", "Y1-C", "Y2-C", "Y3-C"]
OLD_CTRL = ["O1-C", "O2-C", "O3-C", "O4-C"]
OLD_OSK = ["O1-D", "O2-D", "O3-D", "O4-D"]
OLD_PAIRS = [("O1-C", "O1-D"), ("O2-C", "O2-D"), ("O3-C", "O3-D"), ("O4-C", "O4-D")]


def main() -> None:
    global OUT_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-private-osk", action="store_true", help="Explicit authorization required for private collaborator OSK data.")
    ap.add_argument("--private-osk-dir", type=Path, default=None, help="Directory containing derived/rrbs_counts_min10_current.npz.")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    if not args.allow_private_osk:
        raise SystemExit("BLOCKED: Pass --allow-private-osk and --private-osk-dir <PATH> to run private OSK export.")
    osk_dir = args.private_osk_dir or (Path(os.environ["ITOA_PRIVATE_OSK_DIR"]) if os.environ.get("ITOA_PRIVATE_OSK_DIR") else None)
    if osk_dir is None:
        raise SystemExit("BLOCKED: --private-osk-dir or ITOA_PRIVATE_OSK_DIR is required.")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    OUT_DIR = out_dir
    meta_dir = REPO / "data" / "processed" / "osk_metadata"
    sheet = pd.read_csv(meta_dir / "sample_sheet.csv", dtype=str)
    meta = json.loads((meta_dir / "rrbs_counts_min10_current.json").read_text())
    assert sheet["sample_id"].tolist() == meta["fingerprint"]["samples"], "Sample order mismatch!"

    cache_path = osk_dir / "derived" / "rrbs_counts_min10_current.npz"
    if not cache_path.exists():
        cache_path = osk_dir / "rrbs_counts_min10_current.npz"
    with np.load(cache_path, allow_pickle=False) as data:
        k = data["methylated"].astype(np.int64)
        n = data["coverage"].astype(np.int64)
    n_samples, n_cpg = k.shape
    assert n_samples == 19 and n_cpg == 1_861_550, f"Unexpected shape {k.shape}"
    id2idx = {sid: i for i, sid in enumerate(sheet["sample_id"].tolist())}

    # =========================================================================
    # PART 1: S4 — Equal-depth (d=10) KL & entropy decomposition + size=3 match
    # =========================================================================
    idx_R = [id2idx[s] for s in ["YR1-C", "YR2-C"]]
    idx_groups = {
        "Y": [id2idx[s] for s in ["Y1-C", "Y2-C", "Y3-C"]],
        "YT": [id2idx[s] for s in ["Y1-D", "Y2-D", "Y3-D"]],
        "A": [id2idx[s] for s in OLD_CTRL],
        "T": [id2idx[s] for s in OLD_OSK],
    }

    q_full, _, _ = reference_profile(k, n, idx_R)
    interior_mask = (q_full > 0.0) & (q_full < 1.0)
    n_interior = int(interior_mask.sum())
    q_int = q_full[interior_mask]
    q_clip = np.clip(q_full, 1e-6, 1.0 - 1e-6)

    d_arr = np.full(n_cpg, 10, dtype=np.int64)
    k_eq1 = equal_depth(k, n, d_arr, seed=20261221)
    k_eq2 = equal_depth(k, n, d_arr, seed=20261222)
    n_eq = np.full_like(k_eq1, 10)

    s4_rows = []
    for mode_label, k_src, n_src, seed_str in [
        ("equal_depth_d10_seed1", k_eq1, n_eq, "20261221"),
        ("equal_depth_d10_seed2", k_eq2, n_eq, "20261222"),
        ("full_depth", k, n, "none"),
    ]:
        for domain_label, mask, q_use in [
            ("strict_interior_0_lt_q_lt_1", interior_mask, q_int),
            ("all_cpgs_q_clipped_1e-6", slice(None), q_clip),
        ]:
            n_sites = n_interior if domain_label.startswith("strict") else n_cpg
            # Skip full-depth on seed2 or redundant combos? Keep all clean combos!
            if mode_label == "equal_depth_d10_seed2" and domain_label != "strict_interior_0_lt_q_lt_1":
                continue
            for gname, gidx in idx_groups.items():
                kg = k_src[gidx][:, mask]
                ng = n_src[gidx][:, mask]
                # 1) Full-group plug-in
                d_full = information(kg, ng, q_use)
                kl_res = float(np.max(np.abs(d_full["KL_residual"])))
                ent_res = float(np.max(np.abs(d_full["H_pooled"] - d_full["H_within"] - d_full["I"])))
                assert kl_res < 1e-12, f"KL residual too large: {kl_res}"
                assert ent_res < 1e-12, f"Entropy residual too large: {ent_res}"
                s4_rows.append({
                    "mode": mode_label,
                    "seed": seed_str,
                    "domain": domain_label,
                    "n_cpg": n_sites,
                    "sizing": "full_group",
                    "group": gname,
                    "n_animals": len(gidx),
                    "eval_size": len(gidx),
                    "n_subsets": 1,
                    "E_KL": float(np.mean(d_full["E_KL"], dtype=np.float64)),
                    "KL_mean": float(np.mean(d_full["KL_mean"], dtype=np.float64)),
                    "I_MS": float(np.mean(d_full["I"], dtype=np.float64)),
                    "H_pooled": float(np.mean(d_full["H_pooled"], dtype=np.float64)),
                    "H_within": float(np.mean(d_full["H_within"], dtype=np.float64)),
                    "E_KL_min": np.nan, "E_KL_max": np.nan,
                    "KL_mean_min": np.nan, "KL_mean_max": np.nan,
                    "I_MS_min": np.nan, "I_MS_max": np.nan,
                    "H_pooled_min": np.nan, "H_pooled_max": np.nan,
                    "H_within_min": np.nan, "H_within_max": np.nan,
                    "max_abs_kl_residual": kl_res,
                    "max_abs_ent_residual": ent_res,
                })
                # 2) Equal-group-size (size=3) via all C(n_g, 3) subsets
                sm = size_matched_information(kg, ng, q_use, size=3)
                assert abs(sm["KL_residual"]) < 1e-13
                s4_rows.append({
                    "mode": mode_label,
                    "seed": seed_str,
                    "domain": domain_label,
                    "n_cpg": n_sites,
                    "sizing": "size_matched_n3",
                    "group": gname,
                    "n_animals": len(gidx),
                    "eval_size": 3,
                    "n_subsets": int(sm["n_subsets"]),
                    "E_KL": sm["E_KL"],
                    "KL_mean": sm["KL_mean"],
                    "I_MS": sm["I"],
                    "H_pooled": sm["H_pooled"],
                    "H_within": sm["H_within"],
                    "E_KL_min": sm["E_KL_min"], "E_KL_max": sm["E_KL_max"],
                    "KL_mean_min": sm["KL_mean_min"], "KL_mean_max": sm["KL_mean_max"],
                    "I_MS_min": sm["I_min"], "I_MS_max": sm["I_max"],
                    "H_pooled_min": sm["H_pooled_min"], "H_pooled_max": sm["H_pooled_max"],
                    "H_within_min": sm["H_within_min"], "H_within_max": sm["H_within_max"],
                    "max_abs_kl_residual": abs(float(sm["KL_residual"])),
                    "max_abs_ent_residual": abs(float(sm["H_pooled"] - sm["H_within"] - sm["I"])),
                })

    df_s4 = pd.DataFrame(s4_rows)
    df_s4.to_csv(OUT_DIR / "osk_s4_equal_depth_it_decomposition.csv", index=False)
    print(f"Wrote S4 export ({len(df_s4)} rows, strict interior CpGs = {n_interior:,} / {n_cpg:,})")

    # Print key S4 summary
    sub = df_s4[(df_s4["mode"] == "equal_depth_d10_seed1") & (df_s4["domain"] == "strict_interior_0_lt_q_lt_1") & (df_s4["sizing"] == "size_matched_n3")]
    print("\n--- S4 Primary (d=10, 0<q<1, size=3) ---")
    print(sub[["group", "E_KL", "KL_mean", "I_MS", "H_pooled", "H_within"]].to_string(index=False))

    # =========================================================================
    # PART 2: S5 — All C(5,2)=10 two-young reference splits & regional L_Nc
    # =========================================================================
    idx_A = [id2idx[s] for s in OLD_CTRL]
    idx_T = [id2idx[s] for s in OLD_OSK]
    old_pair_idx = [(id2idx[c], id2idx[t]) for c, t in OLD_PAIRS]

    split_rows = []
    for r_pair in combinations(YOUNG_ALL, 2):
        r_list = list(r_pair)
        y_list = [s for s in YOUNG_ALL if s not in r_list]
        yt_list = ["D" + s[1:] for s in y_list]
        r_idx = [id2idx[s] for s in r_list]
        y_idx = [id2idx[s] for s in y_list]
        yt_idx = [id2idx[s] for s in yt_list]
        y_pair_idx = [(id2idx[c], id2idx[t]) for c, t in zip(y_list, yt_list)]

        q_sp, _, v_ref_sq = reference_profile(k, n, r_idx)
        animal = per_animal_quadratic(k, n, r_idx, y_idx, q_all=q_sp, v_ref_sq_all=v_ref_sq)
        c_dB = {c["contrast"]: c for c in evaluate_animal_contrasts(animal["L_Dc_dB_vs_young"], y_idx, idx_A, old_pair_idx, y_pair_idx)}

        grps = {g: group_quadratic_summary(k, n, gidx, r_idx) for g, gidx in [("Y", y_idx), ("YT", yt_idx), ("A", idx_A), ("T", idx_T)]}
        dBc_age = grps["A"]["B_c"] - grps["Y"]["B_c"]
        dNc_age = grps["A"]["N_c"] - grps["Y"]["N_c"]
        dDc_age = grps["A"]["D_c"] - grps["Y"]["D_c"]
        dBc_osk = grps["T"]["B_c"] - grps["A"]["B_c"]
        dNc_osk = grps["T"]["N_c"] - grps["A"]["N_c"]
        dDc_osk = grps["T"]["D_c"] - grps["A"]["D_c"]

        L_Nc_age = float(10.0 * np.log10(grps["A"]["N_c"] / grps["Y"]["N_c"])) if (grps["A"]["N_c"] > 0 and grps["Y"]["N_c"] > 0) else np.nan
        L_Nc_osk = float(10.0 * np.log10(grps["T"]["N_c"] / grps["A"]["N_c"])) if (grps["T"]["N_c"] > 0 and grps["A"]["N_c"] > 0) else np.nan
        L_Nc_yng = float(10.0 * np.log10(grps["YT"]["N_c"] / grps["Y"]["N_c"])) if (grps["YT"]["N_c"] > 0 and grps["Y"]["N_c"] > 0) else np.nan
        L_Dc_grp_age = float(10.0 * np.log10(grps["A"]["D_c"] / grps["Y"]["D_c"])) if (grps["A"]["D_c"] > 0 and grps["Y"]["D_c"] > 0) else np.nan
        L_Dc_grp_osk = float(10.0 * np.log10(grps["T"]["D_c"] / grps["A"]["D_c"])) if (grps["T"]["D_c"] > 0 and grps["A"]["D_c"] > 0) else np.nan

        split_rows.append({
            "ref_pair": "+".join(r_list),
            "is_primary": (r_list == ["YR1-C", "YR2-C"]),
            "Y_animals": ",".join(y_list),
            "age_L_Dc_dB": float(c_dB["age"]["delta"]),
            "age_L_Dc_ci_lo": float(c_dB["age"]["ci_low"]),
            "age_L_Dc_ci_hi": float(c_dB["age"]["ci_high"]),
            "osk_old_L_Dc_dB": float(c_dB["osk_old"]["delta"]),
            "osk_old_L_Dc_ci_lo": float(c_dB["osk_old"]["ci_low"]),
            "osk_old_L_Dc_ci_hi": float(c_dB["osk_old"]["ci_high"]),
            "osk_old_pairs_down": int(c_dB["osk_old"]["pairs_down"]),
            "osk_young_L_Dc_dB": float(c_dB["osk_young"]["delta"]),
            "osk_young_L_Dc_ci_lo": float(c_dB["osk_young"]["ci_low"]),
            "osk_young_L_Dc_ci_hi": float(c_dB["osk_young"]["ci_high"]),
            "L_Dc_grp_age_dB": L_Dc_grp_age,
            "L_Dc_grp_osk_dB": L_Dc_grp_osk,
            "L_Nc_age_dB": L_Nc_age,
            "L_Nc_osk_dB": L_Nc_osk,
            "L_Nc_yng_dB": L_Nc_yng,
            "Y_Dc": grps["Y"]["D_c"], "A_Dc": grps["A"]["D_c"], "T_Dc": grps["T"]["D_c"],
            "Y_Bc": grps["Y"]["B_c"], "A_Bc": grps["A"]["B_c"], "T_Bc": grps["T"]["B_c"],
            "Y_Nc": grps["Y"]["N_c"], "A_Nc": grps["A"]["N_c"], "T_Nc": grps["T"]["N_c"],
            "age_sys_share_pct": float(systematic_share(dBc_age, dNc_age) * 100.0),
            "osk_sys_share_pct": float(systematic_share(dBc_osk, dNc_osk) * 100.0),
            "rev_Dc_pct": float(-dDc_osk / dDc_age * 100.0) if dDc_age > 0 else np.nan,
            "rev_Bc_pct": float(-dBc_osk / dBc_age * 100.0) if dBc_age > 0 else np.nan,
            "rev_Nc_pct": float(-dNc_osk / dNc_age * 100.0) if dNc_age > 0 else np.nan,
        })

    df_s5 = pd.DataFrame(split_rows)
    # Machine-precision verification of primary split against locked step0_genome_wide_groups.csv
    gw_lock = pd.read_csv(REPO / "results" / "reprogramming" / "osk_polycomb_bivalent" / "step0_genome_wide_groups.csv").set_index("group")
    p_row = df_s5[df_s5["is_primary"]].iloc[0]
    assert abs(p_row["A_Dc"] - float(gw_lock.loc["A", "D_c"])) < 1e-15, "Primary A D_c mismatch!"
    assert abs(p_row["T_Bc"] - float(gw_lock.loc["T", "B_c"])) < 1e-15, "Primary T B_c mismatch!"
    assert abs(p_row["A_Nc"] - float(gw_lock.loc["A", "N_c"])) < 1e-15, "Primary A N_c mismatch!"
    assert abs(p_row["age_L_Dc_dB"] - 4.72) < 0.01, f"Primary age dB mismatch: {p_row['age_L_Dc_dB']}"
    assert abs(p_row["osk_old_L_Dc_dB"] - (-1.10)) < 0.01, f"Primary osk dB mismatch: {p_row['osk_old_L_Dc_dB']}"

    df_s5.to_csv(OUT_DIR / "osk_s5_all10_ref_splits.csv", index=False)
    print(f"\nWrote S5 all-10 splits export ({len(df_s5)} rows); primary split verified <1e-15!")
    print(df_s5[["ref_pair", "age_L_Dc_dB", "osk_old_L_Dc_dB", "L_Nc_age_dB", "L_Nc_osk_dB", "age_sys_share_pct", "osk_sys_share_pct", "rev_Dc_pct"]].to_string(index=False))

    # Regional L_Nc dB from locked step0 & step2 tables
    gd = pd.read_csv(REPO / "results" / "reprogramming" / "osk_polycomb_bivalent" / "step2_group_decomposition.csv")
    reg_rows = []
    # Genome-wide row
    reg_rows.append({
        "region": "Genome-wide (1.86M)",
        "n_cpg": int(gw_lock.loc["A", "n_cpg"]),
        "N_c_Y": float(gw_lock.loc["Y", "N_c"]),
        "N_c_YT": float(gw_lock.loc["YT", "N_c"]),
        "N_c_A": float(gw_lock.loc["A", "N_c"]),
        "N_c_T": float(gw_lock.loc["T", "N_c"]),
        "L_Nc_age_dB": float(10.0 * np.log10(gw_lock.loc["A", "N_c"] / gw_lock.loc["Y", "N_c"])),
        "L_Nc_osk_dB": float(10.0 * np.log10(gw_lock.loc["T", "N_c"] / gw_lock.loc["A", "N_c"])),
        "L_Nc_yng_dB": float(10.0 * np.log10(gw_lock.loc["YT", "N_c"] / gw_lock.loc["Y", "N_c"])),
        "L_Dc_grp_age_dB": float(10.0 * np.log10(gw_lock.loc["A", "D_c"] / gw_lock.loc["Y", "D_c"])),
        "L_Dc_grp_osk_dB": float(10.0 * np.log10(gw_lock.loc["T", "D_c"] / gw_lock.loc["A", "D_c"])),
        "rev_Nc_pct": float(-(gw_lock.loc["T", "N_c"] - gw_lock.loc["A", "N_c"]) / (gw_lock.loc["A", "N_c"] - gw_lock.loc["Y", "N_c"]) * 100.0),
    })
    for (cat, arm), lbl in [
        (("polycomb", "category"), "Polycomb (52.4k)"),
        (("polycomb", "matched_control"), "Polycomb ctrl (52.4k)"),
        (("bivalent", "category"), "Bivalent (240.9k)"),
        (("bivalent", "matched_control"), "Bivalent ctrl (240.9k)"),
    ]:
        subg = gd[(gd["esc_line"] == "E14TG2a.4") & (gd["category"] == cat) & (gd["arm"] == arm)].set_index("group")
        reg_rows.append({
            "region": lbl,
            "n_cpg": int(subg.loc["A", "n_cpg"]),
            "N_c_Y": float(subg.loc["Y", "N_c"]),
            "N_c_YT": float(subg.loc["YT", "N_c"]),
            "N_c_A": float(subg.loc["A", "N_c"]),
            "N_c_T": float(subg.loc["T", "N_c"]),
            "L_Nc_age_dB": float(10.0 * np.log10(subg.loc["A", "N_c"] / subg.loc["Y", "N_c"])),
            "L_Nc_osk_dB": float(10.0 * np.log10(subg.loc["T", "N_c"] / subg.loc["A", "N_c"])),
            "L_Nc_yng_dB": float(10.0 * np.log10(subg.loc["YT", "N_c"] / subg.loc["Y", "N_c"])),
            "L_Dc_grp_age_dB": float(10.0 * np.log10(subg.loc["A", "D_c"] / subg.loc["Y", "D_c"])),
            "L_Dc_grp_osk_dB": float(10.0 * np.log10(subg.loc["T", "D_c"] / subg.loc["A", "D_c"])),
            "rev_Nc_pct": float(-(subg.loc["T", "N_c"] - subg.loc["A", "N_c"]) / (subg.loc["A", "N_c"] - subg.loc["Y", "N_c"]) * 100.0),
        })
    df_reg = pd.DataFrame(reg_rows)
    df_reg.to_csv(OUT_DIR / "osk_s5_regional_dispersion_db.csv", index=False)
    print("\n--- S5 Regional L_Nc (dB) ---")
    print(df_reg[["region", "L_Nc_age_dB", "L_Nc_osk_dB", "L_Dc_grp_age_dB", "L_Dc_grp_osk_dB", "rev_Nc_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Mouse OSK RRBS Strand-Merged & Sensitivity Validation.

Reads strictly read-only from the local private collaborator archive:
  - $ITOA_PRIVATE_OSK_DIR/RRBS_Bismark.zip
  - $ITOA_PRIVATE_OSK_DIR/sample_sheet.csv
  - $ITOA_DATA_ROOT/annotations/mm10_encode4/{mm10.2bit, gencode.vM25.annotation.gtf.gz, ENCFF*.bed.gz}
Never copies raw cytosine records or private binary count caches into itoa; writes ONLY
aggregate validation statistics and summary tables to final_validation/validated_results/osk_validation/.

Performs:
  1. Exact verification of original 19-library design (16 analyzed, 3 excluded: YR1-D*, YR2-D*, O5-D*) and Step 0 gate.
  2. Exact mm10.2bit-verified complementary-strand CpG dyad merging across all 19 Bismark .cov.gz libraries
     (checking exact 2-bp reference sequence: + strand C of 'CG' -> dyad pos; - strand C (G on +) of 'CG' -> dyad pos-1;
     verifying zero erroneous neighbor merging), reporting coverage distributions and retained dyad counts at >=10x, >=20x, >=30x.
  3. Complete side-by-side analysis on BOTH original strand-specific records (1,861,550) AND strand-merged CpG dyads:
       - Per-animal D_c, L_Dc (dB), shift; group B_c, N_c, systematic shares, descriptive reversal fractions R_D, R_B, R_N
       - Standardized equal-depth (m=10, group size=3) KL, I(M;S), H(M), H(M|S) decomposition
       - Youthful-reference MI I_10, I_20, I_single, recovery fraction R_I
       - 20 interior q-bin directional profiles (Old vs Young, Old+OSK vs Old, Young+OSK vs Young)
       - E14TG2a.4 & ES-Bruce4 Polycomb and Bivalent 1:1 matched regional contrasts
  4. Small-sample & animal-level inference suite (both original & strand-merged):
       - Paired t-test (n=4 old pairs, n=3 young pairs)
       - Unpaired Welch t-test (n=4 vs n=4 AND sensitivity including unpaired O5-D*: n=5 vs n=4)
       - Exact paired sign-flip test (2^4 = 16; min two-sided P = 0.125)
       - Individual animal effect sizes & leave-one-animal-out (LOAO) sensitivity
       - All C(5,2) = 10 valid two-young reference splits (preserving paired Y/YT matching)
       - Read-depth sensitivity (>=10x, >=20x, >=30x)
  5. Age x treatment interaction test: (Old_OSK - Old_Ctrl) - (Young_OSK - Young_Ctrl) via Welch t-test and
     exact C(7,3) = 35 permutation test across the 7 paired animals.
"""
from __future__ import annotations

import gzip
import itertools
import json
import os
import sys
import time
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import py2bit
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(1, str(REPO / "analyses/07_reprogramming/osk_mutual_information"))
sys.path.insert(2, str(REPO / "analyses/07_reprogramming/osk_polycomb"))

from itoa.io.bismark_zip import AUTOSOMES, POSITION_SCALE, load_counts, read_sample_sheet  # noqa: E402
from itoa.io.mm10_annotations import (  # noqa: E402
    AUTOSOME_NAMES,
    read_encode_bed,
    read_gencode_protein_coding_tss_windows,
)
from itoa.statistics.count_framework import equal_depth, size_matched_information  # noqa: E402
from itoa.statistics.region_contrasts import (  # noqa: E402
    assign_q_bins,
    build_polycomb_and_bivalent_regions,
    evaluate_animal_contrasts,
    group_quadratic_summary,
    match_controls_1to1_stratified,
    per_animal_quadratic,
    positions_in_intervals,
    q_bin_metadata,
    reference_profile,
    systematic_share,
)
from mi import H_bits, mi_qk, mi_single, qbins  # noqa: E402

DATA_ROOT = Path(os.environ.get("ITOA_DATA_ROOT", str(REPO.parent / "itoa" / "data")))
SUN_DIR = Path(os.environ.get("ITOA_PRIVATE_OSK_DIR", str(DATA_ROOT / "sun")))
ZIP_PATH = SUN_DIR / "RRBS_Bismark.zip"
SHEET_PATH = SUN_DIR / "sample_sheet.csv"
CACHE_PATH = SUN_DIR / "derived/rrbs_counts_min10_current.npz"
ANNOT_DIR = DATA_ROOT / "annotations/mm10_encode4"
TWOBIT_PATH = ANNOT_DIR / "mm10.2bit"
OUT_DIR = REPO / "final_validation/validated_results/osk_validation"

ROLES = {
    "R": ["YR1-C", "YR2-C"],
    "Y": ["Y1-C", "Y2-C", "Y3-C"],
    "A": ["O1-C", "O2-C", "O3-C", "O4-C"],
    "T": ["O1-D", "O2-D", "O3-D", "O4-D"],
    "YT": ["Y1-D", "Y2-D", "Y3-D"],
    "excluded": ["YR1-D*", "YR2-D*", "O5-D*"],
}
YOUNG_ANIMALS = ["3B", "3F", "3G", "3H", "3IR"]
OLD_ANIMALS = ["122", "132", "135", "136"]
OLD_PAIRS = [("O1-C", "O1-D"), ("O2-C", "O2-D"), ("O3-C", "O3-D"), ("O4-C", "O4-D")]
YOUNG_PAIRS = [("Y1-C", "Y1-D"), ("Y2-C", "Y2-D"), ("Y3-C", "Y3-D")]

ESC_LINES = {
    "E14TG2a.4": ("ENCFF266LHB.bed.gz", "ENCFF187DLC.bed.gz"),
    "ES-Bruce4": ("ENCFF105NKG.bed.gz", "ENCFF331RHM.bed.gz"),
}


def exact_paired_sign_flip_p(diffs: np.ndarray) -> float:
    """Two-sided exact paired sign-flip permutation p-value (all 2^n sign combinations)."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    obs = abs(float(d.mean()))
    ge = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        m = abs(float(np.mean(d * np.asarray(signs))))
        if m >= obs - 1e-12:
            ge += 1
    return float(ge / (2 ** n))


def exact_two_sample_perm_p(x: np.ndarray, y: np.ndarray) -> float:
    """Two-sided exact permutation p-value for difference of means between two independent groups."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    nx, ny = len(x), len(y)
    comb = np.concatenate([x, y])
    obs = abs(float(x.mean() - y.mean()))
    total = 0
    ge = 0
    for idx in itertools.combinations(range(nx + ny), nx):
        total += 1
        idx_set = set(idx)
        mx = comb[list(idx)].mean()
        my = comb[[i for i in range(nx + ny) if i not in idx_set]].mean()
        if abs(float(mx - my)) >= obs - 1e-12:
            ge += 1
    return float(ge / total)


def welch_test(a: np.ndarray, b: np.ndarray) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = float(b.mean() - a.mean())
    va, vb = float(a.var(ddof=1) / len(a)), float(b.var(ddof=1) / len(b))
    se = float(np.sqrt(va + vb))
    df = float((va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)))
    tstat = d / se if se > 0 else np.nan
    pval = float(2.0 * stats.t.sf(abs(tstat), df))
    half = float(stats.t.ppf(0.975, df) * se)
    return {"diff": d, "se": se, "df": df, "t": float(tstat), "p_two_sided": pval, "ci_low": d - half, "ci_high": d + half}


def paired_test(ctrl: np.ndarray, trt: np.ndarray) -> dict:
    dd = np.asarray(trt, float) - np.asarray(ctrl, float)
    n = len(dd)
    d = float(dd.mean())
    se = float(dd.std(ddof=1) / np.sqrt(n))
    tstat = d / se if se > 0 else np.nan
    pval = float(2.0 * stats.t.sf(abs(tstat), n - 1))
    half = float(stats.t.ppf(0.975, n - 1) * se)
    return {
        "diff": d,
        "se": se,
        "df": n - 1,
        "t": float(tstat),
        "p_paired_t": pval,
        "p_exact_sign_flip": exact_paired_sign_flip_p(dd),
        "ci_low": d - half,
        "ci_high": d + half,
        "n_down": int((dd < 0).sum()),
        "n_up": int((dd > 0).sum()),
        "individual_diffs": [float(v) for v in dd],
    }


def load_strand_merged_from_zip(zip_path: Path, sheet: pd.DataFrame, twobit_path: Path, min_cov: int = 10):
    """Parse all 19 Bismark .cov.gz files, verify every autosomal coordinate against mm10.2bit,
    collapse complementary Watson (+) and Crick (-) CpG dyad cytosines onto the canonical 1-based
    + strand C coordinate, and return the common universe across all 19 libraries at >= min_cov.
    """
    t0 = time.time()
    tb = py2bit.open(str(twobit_path))
    chrom_seqs: dict[str, bytes] = {}
    for ch in AUTOSOME_NAMES:
        chrom_seqs[ch] = tb.sequence(ch).upper().encode("ascii")
    tb.close()
    print(f"Loaded mm10 autosome sequences ({len(chrom_seqs)} chroms) in {time.time() - t0:.1f}s", flush=True)

    # Map archive filenames
    per_sample_dyad = {}
    per_sample_qc = []
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if not n.startswith("__MACOSX/") and not n.endswith("/")]
        member_map = {}
        for fn in sheet["file"].tolist():
            hits = [n for n in names if PurePosixPath(n).name == fn]
            assert len(hits) == 1, f"Expected 1 member for {fn}, got {hits}"
            member_map[fn] = hits[0]

        for row in sheet.itertuples(index=False):
            sid = row.sample_id
            with zf.open(member_map[row.file]) as raw_fh:
                with gzip.open(raw_fh, "rt") as gz:
                    df = pd.read_csv(
                        gz,
                        sep="\t",
                        header=None,
                        names=["chrom", "pos", "end", "pct", "m", "u"],
                        dtype={"chrom": str, "pos": np.int64, "end": np.int64, "pct": np.float64, "m": np.int64, "u": np.int64},
                    )
            n_total = len(df)
            auto_mask = df["chrom"].isin(AUTOSOMES)
            df = df[auto_mask].copy()
            n_auto = len(df)

            # Vectorized mm10 CG dyad verification per chromosome
            dyad_keys_parts = []
            m_parts = []
            u_parts = []
            n_plus_c = 0
            n_minus_g = 0
            n_non_cg = 0
            for ch, grp in df.groupby("chrom", sort=False):
                seq_arr = np.frombuffer(chrom_seqs[ch], dtype=np.uint8)
                L = len(seq_arr)
                pos1 = grp["pos"].to_numpy(dtype=np.int64)
                pos0 = pos1 - 1  # 0-based index
                in_bounds = (pos0 >= 0) & (pos0 < L)
                pos0 = pos0[in_bounds]
                pos1 = pos1[in_bounds]
                mv = grp["m"].to_numpy(dtype=np.int64)[in_bounds]
                uv = grp["u"].to_numpy(dtype=np.int64)[in_bounds]

                base = seq_arr[pos0]
                next_base = np.where(pos0 + 1 < L, seq_arr[np.minimum(pos0 + 1, L - 1)], 0)
                prev_base = np.where(pos0 > 0, seq_arr[np.maximum(pos0 - 1, 0)], 0)

                is_plus = (base == ord("C")) & (next_base == ord("G"))
                is_minus = (base == ord("G")) & (prev_base == ord("C"))
                is_cg = is_plus | is_minus

                n_plus_c += int(is_plus.sum())
                n_minus_g += int(is_minus.sum())
                n_non_cg += int((~is_cg).sum())

                # Canonical dyad 1-based position = pos1 for + strand C, pos1 - 1 for - strand G
                canon_pos = np.where(is_plus, pos1, pos1 - 1)[is_cg]
                c_num = AUTOSOMES[ch]
                dyad_keys_parts.append(c_num * POSITION_SCALE + canon_pos)
                m_parts.append(mv[is_cg])
                u_parts.append(uv[is_cg])

            all_keys = np.concatenate(dyad_keys_parts)
            all_m = np.concatenate(m_parts)
            all_u = np.concatenate(u_parts)

            # Group by canonical dyad key (exact sum of m and u across both strands)
            order = np.argsort(all_keys, kind="mergesort")
            sk = all_keys[order]
            sm = all_m[order]
            su = all_u[order]

            uniq_keys, first_idx, counts = np.unique(sk, return_index=True, return_counts=True)
            assert int(counts.max()) <= 2, f"Unexpected >2 records per CpG dyad in {sid}: max={counts.max()}"
            m_sum = np.add.reduceat(sm, first_idx)
            u_sum = np.add.reduceat(su, first_idx)
            cov_sum = m_sum + u_sum

            keep = cov_sum >= min_cov
            per_sample_dyad[sid] = (uniq_keys[keep], m_sum[keep].astype(np.int32), cov_sum[keep].astype(np.int32), counts[keep].astype(np.int8))
            per_sample_qc.append({
                "sample_id": sid,
                "raw_records_total": int(n_total),
                "raw_records_autosomal": int(n_auto),
                "mm10_plus_C_records": int(n_plus_c),
                "mm10_minus_G_records": int(n_minus_g),
                "mm10_non_CG_records": int(n_non_cg),
                "unique_autosomal_dyads_any_cov": int(len(uniq_keys)),
                "dyads_both_strands_any_cov": int((counts == 2).sum()),
                "dyads_single_strand_any_cov": int((counts == 1).sum()),
                "dyads_ge_min_cov": int(keep.sum()),
                "dyads_both_strands_ge_min_cov": int((counts[keep] == 2).sum()),
                "median_cov_all_dyads": float(np.median(cov_sum)),
                "median_cov_ge10_dyads": float(np.median(cov_sum[keep])),
            })
            print(
                f"  {sid:6s}: auto_rec={n_auto:,} (+C={n_plus_c:,}, -G={n_minus_g:,}, nonCG={n_non_cg}) -> "
                f"uniq_dyads={len(uniq_keys):,} (both_strands={(counts==2).sum():,}), >=10x={int(keep.sum()):,}",
                flush=True,
            )

    # Intersect dyad keys across all 19 libraries
    sids = sheet["sample_id"].tolist()
    common = per_sample_dyad[sids[0]][0]
    for sid in sids[1:]:
        common = np.intersect1d(common, per_sample_dyad[sid][0], assume_unique=True)

    K = np.empty((len(sids), len(common)), dtype=np.int32)
    N = np.empty((len(sids), len(common)), dtype=np.int32)
    n_strands = np.empty((len(sids), len(common)), dtype=np.int8)
    for i, sid in enumerate(sids):
        keys, m_arr, cov_arr, cnt_arr = per_sample_dyad[sid]
        pos_in = np.searchsorted(keys, common)
        K[i] = m_arr[pos_in]
        N[i] = cov_arr[pos_in]
        n_strands[i] = cnt_arr[pos_in]

    inv_auto = {v: k for k, v in AUTOSOMES.items()}
    c_nums = common // POSITION_SCALE
    c_pos = common % POSITION_SCALE
    positions = pd.DataFrame({"chrom": [inv_auto[int(c)] for c in c_nums], "pos": c_pos.astype(np.int64)})
    return K, N, positions, n_strands, pd.DataFrame(per_sample_qc)


def run_full_suite(
    label: str,
    K: np.ndarray,
    N: np.ndarray,
    positions: pd.DataFrame,
    sheet: pd.DataFrame,
    tss_windows: dict,
    cpg_index_mm10: dict[str, np.ndarray],
) -> dict:
    """Run complete OSK mathematical, statistical, regional, MI, split, and interaction suite on (K, N)."""
    t0 = time.time()
    id_to_idx = {sid: i for i, sid in enumerate(sheet["sample_id"].tolist())}
    idx_R = [id_to_idx[s] for s in ROLES["R"]]
    idx_Y = [id_to_idx[s] for s in ROLES["Y"]]
    idx_A = [id_to_idx[s] for s in ROLES["A"]]
    idx_T = [id_to_idx[s] for s in ROLES["T"]]
    idx_YT = [id_to_idx[s] for s in ROLES["YT"]]
    idx_O5D = id_to_idx["O5-D*"]
    old_pairs = [(id_to_idx[c], id_to_idx[t]) for c, t in OLD_PAIRS]
    young_pairs = [(id_to_idx[c], id_to_idx[t]) for c, t in YOUNG_PAIRS]

    n_sites = int(K.shape[1])
    q, sd_ref, v_ref_sq = reference_profile(K, N, idx_R)

    # 1. Per-animal quadratic metrics (all 19 libraries including O5-D*!)
    animal = per_animal_quadratic(K, N, idx_R, idx_Y, q_all=q, v_ref_sq_all=v_ref_sq)
    per_animal_rows = []
    role_of = {}
    for rk, lst in ROLES.items():
        for s in lst:
            role_of[s] = rk
    for i, row in sheet.iterrows():
        sid = row["sample_id"]
        per_animal_rows.append({
            "representation": label,
            "sample_id": sid,
            "animal_id": row["animal_id"],
            "age_group": row["age_group"],
            "condition": row["condition"],
            "role": role_of[sid],
            "mean_cov": float(N[i].mean()),
            "median_cov": float(np.median(N[i])),
            "mean_p": float((K[i] / N[i]).mean()),
            "shift": float(animal["shift"][i]),
            "D_raw": float(animal["D"][i]),
            "D_c": float(animal["D_c"][i]),
            "L_Dc_dB_vs_young": float(animal["L_Dc_dB_vs_young"][i]),
        })
    per_animal_df = pd.DataFrame(per_animal_rows)

    # 2. Primary + alternative inference (paired t, exact sign-flip, unpaired Welch, unpaired + O5-D*, interaction)
    def full_contrast_battery(vals: np.ndarray, metric_name: str) -> dict:
        y_v = vals[idx_Y]
        a_v = vals[idx_A]
        t_v = vals[idx_T]
        yt_v = vals[idx_YT]
        t_plus_v = np.append(t_v, vals[idx_O5D])
        old_d = t_v - a_v
        yng_d = yt_v - y_v
        inter_welch = welch_test(yng_d, old_d)
        inter_perm = exact_two_sample_perm_p(old_d, yng_d)
        # Leave-one-animal-out on old paired contrast
        loao = []
        for drop_i, an in enumerate(OLD_ANIMALS):
            sub_a = np.delete(a_v, drop_i)
            sub_t = np.delete(t_v, drop_i)
            pt = paired_test(sub_a, sub_t)
            loao.append({"dropped_animal": an, "diff": pt["diff"], "ci_low": pt["ci_low"], "ci_high": pt["ci_high"], "p_paired_t": pt["p_paired_t"]})
        return {
            "metric": metric_name,
            "age_A_minus_Y_welch": welch_test(y_v, a_v),
            "age_A_minus_Y_exact_perm_p": exact_two_sample_perm_p(a_v, y_v),
            "osk_old_paired": paired_test(a_v, t_v),
            "osk_old_unpaired_welch_n4v4": welch_test(a_v, t_v),
            "osk_old_unpaired_welch_n5v4_incl_O5D": welch_test(a_v, t_plus_v),
            "osk_young_paired": paired_test(y_v, yt_v),
            "osk_young_unpaired_welch": welch_test(y_v, yt_v),
            "age_x_treatment_interaction_old_minus_young": {**inter_welch, "p_exact_perm_35": inter_perm},
            "loao_old_paired": loao,
        }

    inf_LdB = full_contrast_battery(animal["L_Dc_dB_vs_young"], "L_Dc_dB_vs_young")
    inf_Dc = full_contrast_battery(animal["D_c"], "D_c")
    inf_shift = full_contrast_battery(animal["shift"], "shift")

    # 3. Group quadratic decomposition (B_c, N_c, systematic shares, reversal fractions)
    groups = {g: group_quadratic_summary(K, N, idxs, idx_R) for g, idxs in [("Y", idx_Y), ("YT", idx_YT), ("A", idx_A), ("T", idx_T)]}
    dDc_age = groups["A"]["D_c"] - groups["Y"]["D_c"]
    dBc_age = groups["A"]["B_c"] - groups["Y"]["B_c"]
    dNc_age = groups["A"]["N_c"] - groups["Y"]["N_c"]
    dDc_osk = groups["T"]["D_c"] - groups["A"]["D_c"]
    dBc_osk = groups["T"]["B_c"] - groups["A"]["B_c"]
    dNc_osk = groups["T"]["N_c"] - groups["A"]["N_c"]
    group_decomp = {
        "groups": groups,
        "age_delta": {"dDc": float(dDc_age), "dBc": float(dBc_age), "dNc": float(dNc_age), "sys_share": float(systematic_share(dBc_age, dNc_age))},
        "osk_old_delta": {"dDc": float(dDc_osk), "dBc": float(dBc_osk), "dNc": float(dNc_osk), "sys_share": float(systematic_share(dBc_osk, dNc_osk))},
        "reversal_descriptive": {
            "R_D": float(-dDc_osk / dDc_age) if dDc_age != 0 else np.nan,
            "R_B": float(-dBc_osk / dBc_age) if dBc_age != 0 else np.nan,
            "R_N": float(-dNc_osk / dNc_age) if dNc_age != 0 else np.nan,
        },
        "L_Nc_dB": {
            "age_A_vs_Y": float(10.0 * np.log10(groups["A"]["N_c"] / groups["Y"]["N_c"])) if (groups["A"]["N_c"] > 0 and groups["Y"]["N_c"] > 0) else np.nan,
            "osk_T_vs_A": float(10.0 * np.log10(groups["T"]["N_c"] / groups["A"]["N_c"])) if (groups["T"]["N_c"] > 0 and groups["A"]["N_c"] > 0) else np.nan,
        },
    }

    # 4. Standardized equal-depth (m=10, group size=3) KL / entropy / MI decomposition
    interior = (q > 0.0) & (q < 1.0)
    k_eq = equal_depth(K[:, interior], N[:, interior], depth=np.full(int(interior.sum()), 10, dtype=np.int64), seed=20261228)
    n_eq = np.full_like(k_eq, 10)
    q_int = q[interior]
    kl_Y = size_matched_information(k_eq[idx_Y], n_eq[idx_Y], q_int, size=3)
    kl_YT = size_matched_information(k_eq[idx_YT], n_eq[idx_YT], q_int, size=3)
    kl_A = size_matched_information(k_eq[idx_A], n_eq[idx_A], q_int, size=3)
    kl_T = size_matched_information(k_eq[idx_T], n_eq[idx_T], q_int, size=3)
    dKL_age = kl_A["E_KL"] - kl_Y["E_KL"]
    dKLsys_age = kl_A["KL_mean"] - kl_Y["KL_mean"]
    dKL_osk = kl_T["E_KL"] - kl_A["E_KL"]
    dKLsys_osk = kl_T["KL_mean"] - kl_A["KL_mean"]
    kl_decomp = {
        "n_interior_sites": int(interior.sum()),
        "Y": kl_Y, "YT": kl_YT, "A": kl_A, "T": kl_T,
        "dKL_age": float(dKL_age), "dKLsys_age": float(dKLsys_age), "dI_age": float(kl_A["I"] - kl_Y["I"]),
        "sys_share_kl_age": float(dKLsys_age / dKL_age) if dKL_age != 0 else np.nan,
        "dKL_osk": float(dKL_osk), "dKLsys_osk": float(dKLsys_osk), "dI_osk": float(kl_T["I"] - kl_A["I"]),
        "sys_share_kl_osk": float(dKLsys_osk / dKL_osk) if dKL_osk != 0 else np.nan,
        "R_KL_descriptive": float(-dKL_osk / dKL_age) if dKL_age != 0 else np.nan,
    }

    # 5. Youthful-reference MI (I_10, I_20, I_single)
    bins10 = qbins(q)
    HQ10 = H_bits(np.bincount(bins10, minlength=22).astype(float))
    deep20 = (N >= 20).all(axis=0)
    bins20 = qbins(q[deep20])
    HQ20 = H_bits(np.bincount(bins20, minlength=22).astype(float))
    I10 = np.full(len(sheet), np.nan)
    I20 = np.full(len(sheet), np.nan)
    Ising = np.full(len(sheet), np.nan)
    for i in range(len(sheet)):
        I10[i], _ = mi_qk(K[i], N[i], bins10, 10)
        I20[i], _ = mi_qk(K[i, deep20], N[i, deep20], bins20, 20)
        Ising[i] = mi_single(q, K[i].astype(float) / N[i].astype(float))
    per_animal_df["I10_bits"] = I10
    per_animal_df["I20_bits"] = I20
    per_animal_df["I_single_bits"] = Ising

    inf_I10 = full_contrast_battery(I10, "I10_bits")
    inf_I20 = full_contrast_battery(I20, "I20_bits")
    inf_Ising = full_contrast_battery(Ising, "I_single_bits")
    R_I10 = float((I10[idx_T].mean() - I10[idx_A].mean()) / (I10[idx_Y].mean() - I10[idx_A].mean()))
    R_I20 = float((I20[idx_T].mean() - I20[idx_A].mean()) / (I20[idx_Y].mean() - I20[idx_A].mean()))
    mi_summary = {
        "n_sites_I10": n_sites, "H_Q_10": HQ10,
        "n_sites_I20": int(deep20.sum()), "H_Q_20": HQ20,
        "group_means_I10": {"Y": float(I10[idx_Y].mean()), "YT": float(I10[idx_YT].mean()), "A": float(I10[idx_A].mean()), "T": float(I10[idx_T].mean())},
        "group_means_I20": {"Y": float(I20[idx_Y].mean()), "YT": float(I20[idx_YT].mean()), "A": float(I20[idx_A].mean()), "T": float(I20[idx_T].mean())},
        "R_I10_descriptive": R_I10,
        "R_I20_descriptive": R_I20,
        "I10": inf_I10,
        "I20": inf_I20,
        "I_single": inf_Ising,
    }

    # 6. All C(5,2) = 10 valid two-young reference splits
    split_rows = []
    for ref_pair in itertools.combinations(YOUNG_ANIMALS, 2):
        eval_y = [a for a in YOUNG_ANIMALS if a not in ref_pair]
        r_idx = [id_to_idx[f"C{a}"] for a in ref_pair]
        y_idx = [id_to_idx[f"C{a}"] for a in eval_y]
        yt_idx = [id_to_idx[f"D{a}"] for a in eval_y]
        qs, _, vrs = reference_profile(K, N, r_idx)
        an_s = per_animal_quadratic(K, N, r_idx, y_idx, q_all=qs, v_ref_sq_all=vrs)
        p_osk_db = paired_test(an_s["L_Dc_dB_vs_young"][idx_A], an_s["L_Dc_dB_vs_young"][idx_T])
        p_osk_dc = paired_test(an_s["D_c"][idx_A], an_s["D_c"][idx_T])
        p_yng_db = paired_test(an_s["L_Dc_dB_vs_young"][y_idx], an_s["L_Dc_dB_vs_young"][yt_idx])
        w_age_db = welch_test(an_s["L_Dc_dB_vs_young"][y_idx], an_s["L_Dc_dB_vs_young"][idx_A])
        gY = group_quadratic_summary(K, N, y_idx, r_idx)
        gA = group_quadratic_summary(K, N, idx_A, r_idx)
        gT = group_quadratic_summary(K, N, idx_T, r_idx)
        bs = qbins(qs)
        i10_s = {s: mi_qk(K[id_to_idx[s]], N[id_to_idx[s]], bs, 10)[0] for s in ([f"C{a}" for a in eval_y] + ROLES["A"] + ROLES["T"])}
        p_osk_i10 = paired_test([i10_s[s] for s in ROLES["A"]], [i10_s[s] for s in ROLES["T"]])
        w_age_i10 = welch_test([i10_s[f"C{a}"] for a in eval_y], [i10_s[s] for s in ROLES["A"]])
        split_rows.append({
            "representation": label,
            "ref_animals": "+".join(ref_pair),
            "age_L_Dc_dB": w_age_db["diff"],
            "osk_old_L_Dc_dB": p_osk_db["diff"],
            "osk_old_L_Dc_ci_lo": p_osk_db["ci_low"],
            "osk_old_L_Dc_ci_hi": p_osk_db["ci_high"],
            "osk_old_L_Dc_p": p_osk_db["p_paired_t"],
            "osk_old_n_down": p_osk_db["n_down"],
            "osk_old_Dc_1e4": p_osk_dc["diff"] * 1e4,
            "osk_old_Dc_p": p_osk_dc["p_paired_t"],
            "osk_young_L_Dc_dB": p_yng_db["diff"],
            "sys_share_age_pct": 100.0 * systematic_share(gA["B_c"] - gY["B_c"], gA["N_c"] - gY["N_c"]),
            "sys_share_osk_pct": 100.0 * systematic_share(gT["B_c"] - gA["B_c"], gT["N_c"] - gA["N_c"]),
            "R_D_pct": 100.0 * (gA["D_c"] - gT["D_c"]) / (gA["D_c"] - gY["D_c"]),
            "R_B_pct": 100.0 * (gA["B_c"] - gT["B_c"]) / (gA["B_c"] - gY["B_c"]),
            "R_N_pct": 100.0 * (gA["N_c"] - gT["N_c"]) / (gA["N_c"] - gY["N_c"]),
            "age_I10_bits": w_age_i10["diff"],
            "osk_old_I10_bits": p_osk_i10["diff"],
            "osk_old_I10_p": p_osk_i10["p_paired_t"],
            "R_I10_pct": 100.0 * p_osk_i10["diff"] / (-w_age_i10["diff"]),
        })
    splits_df = pd.DataFrame(split_rows)

    # 7. Directional 20 interior q-bin profiles
    p_all = K.astype(np.float64) / N.astype(np.float64)
    diff_all = p_all - q[None, :]
    q_bins_22 = assign_q_bins(q, n_interior=20)
    bmeta = q_bin_metadata(n_interior=20)
    qbin_rows = []
    for bm in bmeta:
        mask = q_bins_22 == bm["bin"]
        if not mask.any():
            continue
        sh = diff_all[:, mask].mean(axis=1)
        age_w = welch_test(sh[idx_Y], sh[idx_A])
        osk_p = paired_test(sh[idx_A], sh[idx_T])
        yng_p = paired_test(sh[idx_Y], sh[idx_YT])
        qbin_rows.append({
            "representation": label,
            "bin": bm["bin"],
            "bin_label": bm["bin_label"],
            "q_mid": bm["q_mid"],
            "n_sites": int(mask.sum()),
            "age_shift_pp": age_w["diff"] * 100.0,
            "osk_old_shift_pp": osk_p["diff"] * 100.0,
            "osk_young_shift_pp": yng_p["diff"] * 100.0,
            "osk_old_n_down": osk_p["n_down"],
        })
    qbin_df = pd.DataFrame(qbin_rows)

    # 8. Coverage threshold sensitivity (>=10x, >=20x, >=30x)
    cov_rows = []
    for thr in (10, 20, 30):
        cm = (N >= thr).all(axis=0)
        if int(cm.sum()) < 1000:
            continue
        Kc, Nc = K[:, cm], N[:, cm]
        qc, _, vrc = reference_profile(Kc, Nc, idx_R)
        ac = per_animal_quadratic(Kc, Nc, idx_R, idx_Y, q_all=qc, v_ref_sq_all=vrc)
        pa_db = paired_test(ac["L_Dc_dB_vs_young"][idx_A], ac["L_Dc_dB_vs_young"][idx_T])
        wa_db = welch_test(ac["L_Dc_dB_vs_young"][idx_Y], ac["L_Dc_dB_vs_young"][idx_A])
        gY = group_quadratic_summary(Kc, Nc, idx_Y, idx_R)
        gA = group_quadratic_summary(Kc, Nc, idx_A, idx_R)
        gT = group_quadratic_summary(Kc, Nc, idx_T, idx_R)
        cov_rows.append({
            "representation": label,
            "min_cov": thr,
            "n_sites": int(cm.sum()),
            "age_L_Dc_dB": wa_db["diff"],
            "osk_old_L_Dc_dB": pa_db["diff"],
            "osk_old_L_Dc_ci_lo": pa_db["ci_low"],
            "osk_old_L_Dc_ci_hi": pa_db["ci_high"],
            "osk_old_L_Dc_p_paired": pa_db["p_paired_t"],
            "osk_old_n_down": pa_db["n_down"],
            "sys_share_age_pct": 100.0 * systematic_share(gA["B_c"] - gY["B_c"], gA["N_c"] - gY["N_c"]),
            "sys_share_osk_pct": 100.0 * systematic_share(gT["B_c"] - gA["B_c"], gT["N_c"] - gA["N_c"]),
            "R_D_pct": 100.0 * (gA["D_c"] - gT["D_c"]) / (gA["D_c"] - gY["D_c"]),
            "R_B_pct": 100.0 * (gA["B_c"] - gT["B_c"]) / (gA["B_c"] - gY["B_c"]),
            "R_N_pct": 100.0 * (gA["N_c"] - gT["N_c"]) / (gA["N_c"] - gY["N_c"]),
        })
    cov_df = pd.DataFrame(cov_rows)

    # 9. Regional Polycomb & Bivalent 1:1 matched contrasts (E14TG2a.4 & ES-Bruce4)
    # Local CpG density (+/- 500 bp) on mm10
    chroms_arr = positions["chrom"].to_numpy()
    pos_arr = positions["pos"].to_numpy(dtype=np.int64)
    cpg_dens = np.zeros(n_sites, dtype=np.float64)
    for ch in AUTOSOME_NAMES:
        m_ch = chroms_arr == ch
        if not m_ch.any():
            continue
        ref_pos = cpg_index_mm10[ch]
        p_ch = pos_arr[m_ch]
        lo_i = np.searchsorted(ref_pos, p_ch - 500, side="left")
        hi_i = np.searchsorted(ref_pos, p_ch + 500, side="right")
        cpg_dens[m_ch] = np.maximum(hi_i - lo_i - 1, 0)
    log_dens = np.log2(cpg_dens + 1.0)
    log_sd = np.log(np.maximum(sd_ref, 1e-6))
    log_cov = np.log2(np.median(N, axis=0))
    feats = np.column_stack([q, log_sd, log_dens, log_cov])

    reg_rows = []
    for esc_name, (k27_fn, k4_fn) in ESC_LINES.items():
        k27, _ = read_encode_bed(ANNOT_DIR / k27_fn)
        k4, _ = read_encode_bed(ANNOT_DIR / k4_fn)
        regions = build_polycomb_and_bivalent_regions(k27, k4, tss_windows, AUTOSOME_NAMES)
        in_p = positions_in_intervals(chroms_arr, pos_arr, regions["polycomb"]["merged"])
        in_b = positions_in_intervals(chroms_arr, pos_arr, regions["bivalent"]["merged"])
        in_any = positions_in_intervals(chroms_arr, pos_arr, regions["all_h3k27me3"]["merged"])
        in_both = in_p & in_b
        masks = {"polycomb": in_p & ~in_both, "bivalent": in_b & ~in_both}
        ctrl_pool = np.flatnonzero(~in_any)

        for cat_name, cat_mask in masks.items():
            t_idx = np.flatnonzero(cat_mask)
            matched_local = match_controls_1to1_stratified(
                feats[t_idx],
                feats[ctrl_pool],
                q_bins_22[t_idx],
                q_bins_22[ctrl_pool],
                rng=np.random.default_rng(20261228),
            )
            ok_m = matched_local >= 0
            mt = t_idx[ok_m]
            mc = ctrl_pool[matched_local[ok_m]]
            an_t = per_animal_quadratic(K[:, mt], N[:, mt], idx_R, idx_Y, q_all=q[mt], v_ref_sq_all=v_ref_sq[mt])
            an_c = per_animal_quadratic(K[:, mc], N[:, mc], idx_R, idx_Y, q_all=q[mc], v_ref_sq_all=v_ref_sq[mc])
            # Category minus control paired animal contrasts
            osk_dc_cat = paired_test(an_t["D_c"][idx_A], an_t["D_c"][idx_T])
            osk_dc_ctrl = paired_test(an_c["D_c"][idx_A], an_c["D_c"][idx_T])
            osk_dc_exc = paired_test(an_t["D_c"][idx_A] - an_c["D_c"][idx_A], an_t["D_c"][idx_T] - an_c["D_c"][idx_T])
            osk_db_exc = paired_test(
                an_t["L_Dc_dB_vs_young"][idx_A] - an_c["L_Dc_dB_vs_young"][idx_A],
                an_t["L_Dc_dB_vs_young"][idx_T] - an_c["L_Dc_dB_vs_young"][idx_T],
            )
            age_dc_cat = welch_test(an_t["D_c"][idx_Y], an_t["D_c"][idx_A])
            age_dc_ctrl = welch_test(an_c["D_c"][idx_Y], an_c["D_c"][idx_A])
            reg_rows.append({
                "representation": label,
                "esc_line": esc_name,
                "category": cat_name,
                "n_category_sites": int(len(t_idx)),
                "n_matched": int(len(mt)),
                "match_rate": float(len(mt) / max(len(t_idx), 1)),
                "age_Dc_cat_1e4": age_dc_cat["diff"] * 1e4,
                "age_Dc_ctrl_1e4": age_dc_ctrl["diff"] * 1e4,
                "osk_Dc_cat_1e4": osk_dc_cat["diff"] * 1e4,
                "osk_Dc_ctrl_1e4": osk_dc_ctrl["diff"] * 1e4,
                "osk_Dc_excess_1e4": osk_dc_exc["diff"] * 1e4,
                "osk_Dc_excess_ci_lo_1e4": osk_dc_exc["ci_low"] * 1e4,
                "osk_Dc_excess_ci_hi_1e4": osk_dc_exc["ci_high"] * 1e4,
                "osk_Dc_excess_p": osk_dc_exc["p_paired_t"],
                "osk_Dc_excess_n_down": osk_dc_exc["n_down"],
                "osk_dB_excess": osk_db_exc["diff"],
                "osk_dB_excess_ci_lo": osk_db_exc["ci_low"],
                "osk_dB_excess_ci_hi": osk_db_exc["ci_high"],
                "osk_dB_excess_p": osk_db_exc["p_paired_t"],
                "rev_pct_cat": 100.0 * (-osk_dc_cat["diff"] / age_dc_cat["diff"]) if age_dc_cat["diff"] != 0 else np.nan,
                "rev_pct_ctrl": 100.0 * (-osk_dc_ctrl["diff"] / age_dc_ctrl["diff"]) if age_dc_ctrl["diff"] != 0 else np.nan,
            })
    reg_df = pd.DataFrame(reg_rows)

    print(f"Completed full suite for {label} ({n_sites:,} sites) in {time.time() - t0:.1f}s", flush=True)
    return {
        "representation": label,
        "n_sites": n_sites,
        "L_Dc_dB": inf_LdB,
        "D_c": inf_Dc,
        "shift": inf_shift,
        "group_decomp": group_decomp,
        "equal_depth_kl": kl_decomp,
        "youthful_ref_mi": mi_summary,
        "all_10_ref_splits_summary": {
            "osk_L_Dc_dB_min": float(splits_df["osk_old_L_Dc_dB"].min()),
            "osk_L_Dc_dB_max": float(splits_df["osk_old_L_Dc_dB"].max()),
            "osk_L_Dc_p_max": float(splits_df["osk_old_L_Dc_p"].max()),
            "n_splits_4of4_down": int((splits_df["osk_old_n_down"] == 4).sum()),
            "R_D_pct_range": [float(splits_df["R_D_pct"].min()), float(splits_df["R_D_pct"].max())],
            "R_I10_pct_range": [float(splits_df["R_I10_pct"].min()), float(splits_df["R_I10_pct"].max())],
            "osk_I10_bits_range": [float(splits_df["osk_old_I10_bits"].min()), float(splits_df["osk_old_I10_bits"].max())],
        },
        "dfs": {
            "per_animal": per_animal_df,
            "splits": splits_df,
            "qbins": qbin_df,
            "cov_sens": cov_df,
            "regions": reg_df,
        },
    }


def build_mm10_cpg_index(twobit_path: Path) -> dict[str, np.ndarray]:
    tb = py2bit.open(str(twobit_path))
    out = {}
    for ch in AUTOSOME_NAMES:
        seq = np.frombuffer(tb.sequence(ch).upper().encode("ascii"), dtype=np.uint8)
        idx = np.flatnonzero((seq[:-1] == ord("C")) & (seq[1:] == ord("G"))) + 1  # 1-based + strand C
        out[ch] = idx.astype(np.int64)
    tb.close()
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sheet = read_sample_sheet(SHEET_PATH)
    tss_windows, _ = read_gencode_protein_coding_tss_windows(ANNOT_DIR / "gencode.vM25.annotation.gtf.gz", flank_bp=1000)
    cpg_idx = build_mm10_cpg_index(TWOBIT_PATH)

    # 1. Original strand-specific representation
    print("=== Loading ORIGINAL strand-specific RRBS counts ===", flush=True)
    K_orig, N_orig, pos_orig, _ = load_counts(ZIP_PATH, sheet, cache=CACHE_PATH, min_coverage=10)
    res_orig = run_full_suite("strand_specific_original", K_orig, N_orig, pos_orig, sheet, tss_windows, cpg_idx)

    # Verify exact reproduction gate on original representation
    age_db = res_orig["L_Dc_dB"]["age_A_minus_Y_welch"]
    osk_db = res_orig["L_Dc_dB"]["osk_old_paired"]
    assert round(age_db["diff"], 2) == 4.72 and round(osk_db["diff"], 2) == -1.10, "Original OSK gate mismatch!"
    print("ORIGINAL GATE VERIFIED EXACTLY (+4.72 dB age, -1.10 dB OSK paired)", flush=True)

    # 2. Exact mm10.2bit-verified complementary-strand merged CpG dyads
    print("\n=== Building mm10.2bit-verified STRAND-MERGED CpG dyad counts ===", flush=True)
    K_mrg, N_mrg, pos_mrg, n_strands, qc_df = load_strand_merged_from_zip(ZIP_PATH, sheet, TWOBIT_PATH, min_cov=10)
    qc_df.to_csv(OUT_DIR / "strand_merging_per_library_qc.csv", index=False)

    # Dyad strand coverage summary on common universe
    both_all19 = int((n_strands == 2).all(axis=0).sum())
    both_any19 = int((n_strands == 2).any(axis=0).sum())
    single_all19 = int((n_strands == 1).all(axis=0).sum())
    mean_strands_per_dyad = float(n_strands.mean())
    merge_meta = {
        "original_strand_specific_common_sites_ge10": int(K_orig.shape[1]),
        "strand_merged_unique_dyads_common_ge10": int(K_mrg.shape[1]),
        "reduction_ratio": float(K_mrg.shape[1] / K_orig.shape[1]),
        "common_dyads_both_strands_in_all_19_libs": both_all19,
        "common_dyads_both_strands_in_at_least_1_lib": both_any19,
        "common_dyads_single_strand_in_all_19_libs": single_all19,
        "mean_strands_observed_per_common_dyad": mean_strands_per_dyad,
        "total_non_CG_autosomal_records_across_19_libs": int(qc_df["mm10_non_CG_records"].sum()),
        "orig_median_cov_across_common_sites": float(np.median(N_orig)),
        "merged_median_cov_across_common_dyads": float(np.median(N_mrg)),
        "orig_mean_cov_across_common_sites": float(N_orig.mean()),
        "merged_mean_cov_across_common_dyads": float(N_mrg.mean()),
    }
    print("STRAND MERGING SUMMARY:", json.dumps(merge_meta, indent=2), flush=True)

    res_mrg = run_full_suite("strand_merged_mm10_dyads", K_mrg, N_mrg, pos_mrg, sheet, tss_windows, cpg_idx)

    # Save combined CSVs and master JSON (aggregate stats only — ZERO raw cytosine data!)
    for key in ("per_animal", "splits", "qbins", "cov_sens", "regions"):
        pd.concat([res_orig["dfs"][key], res_mrg["dfs"][key]], ignore_index=True).to_csv(
            OUT_DIR / f"osk_{key}_orig_vs_merged.csv", index=False
        )

    summary = {
        "strand_merging_qc": merge_meta,
        "strand_specific_original": {k: v for k, v in res_orig.items() if k != "dfs"},
        "strand_merged_mm10_dyads": {k: v for k, v in res_mrg.items() if k != "dfs"},
    }
    (OUT_DIR / "osk_complete_validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Print crisp side-by-side comparison table
    print("\n=== SIDE-BY-SIDE COMPARISON: ORIGINAL STRAND-SPECIFIC vs STRAND-MERGED mm10 DYADS ===")
    for name, r in [("ORIGINAL (1,861,550 records)", res_orig), ("STRAND-MERGED (dyads)", res_mrg)]:
        print(f"\n--- {name} (n_sites = {r['n_sites']:,}) ---")
        print(f"  Age L_Dc (dB, Welch):        {r['L_Dc_dB']['age_A_minus_Y_welch']['diff']:+.3f} [{r['L_Dc_dB']['age_A_minus_Y_welch']['ci_low']:+.3f}, {r['L_Dc_dB']['age_A_minus_Y_welch']['ci_high']:+.3f}] p={r['L_Dc_dB']['age_A_minus_Y_welch']['p_two_sided']:.4f}")
        po = r["L_Dc_dB"]["osk_old_paired"]
        uo = r["L_Dc_dB"]["osk_old_unpaired_welch_n4v4"]
        u5 = r["L_Dc_dB"]["osk_old_unpaired_welch_n5v4_incl_O5D"]
        py = r["L_Dc_dB"]["osk_young_paired"]
        ix = r["L_Dc_dB"]["age_x_treatment_interaction_old_minus_young"]
        print(f"  OSK Old L_Dc (paired n=4):   {po['diff']:+.3f} [{po['ci_low']:+.3f}, {po['ci_high']:+.3f}] p_t={po['p_paired_t']:.4f}, p_flip={po['p_exact_sign_flip']:.3f} ({po['n_down']}/4 down)")
        print(f"  OSK Old L_Dc (unpaired 4v4): {uo['diff']:+.3f} [{uo['ci_low']:+.3f}, {uo['ci_high']:+.3f}] p_W={uo['p_two_sided']:.4f}")
        print(f"  OSK Old L_Dc (unp +O5-D*):   {u5['diff']:+.3f} [{u5['ci_low']:+.3f}, {u5['ci_high']:+.3f}] p_W={u5['p_two_sided']:.4f}")
        print(f"  OSK Young L_Dc (paired n=3): {py['diff']:+.3f} [{py['ci_low']:+.3f}, {py['ci_high']:+.3f}] p_t={py['p_paired_t']:.4f}")
        print(f"  Age x Trt Inter (Old-Yng):   {ix['diff']:+.3f} [{ix['ci_low']:+.3f}, {ix['ci_high']:+.3f}] p_W={ix['p_two_sided']:.4f}, p_perm35={ix['p_exact_perm_35']:.4f}")
        gd = r["group_decomp"]
        print(f"  Linear Dc OSK (paired 1e-4): {r['D_c']['osk_old_paired']['diff']*1e4:+.2f} [{r['D_c']['osk_old_paired']['ci_low']*1e4:+.2f}, {r['D_c']['osk_old_paired']['ci_high']*1e4:+.2f}] p={r['D_c']['osk_old_paired']['p_paired_t']:.4f}")
        print(f"  Sys shares (Age / OSK):      {gd['age_delta']['sys_share']*100:.2f}% / {gd['osk_old_delta']['sys_share']*100:.2f}%")
        print(f"  Reversal (R_D / R_B / R_N):  {gd['reversal_descriptive']['R_D']*100:.2f}% / {gd['reversal_descriptive']['R_B']*100:.2f}% / {gd['reversal_descriptive']['R_N']*100:.2f}%")
        kl = r["equal_depth_kl"]
        print(f"  Equal-depth KL (1e-3 bits):  Age +{kl['dKL_age']*1e3:.3f} (sys {kl['sys_share_kl_age']*100:.1f}%), OSK {kl['dKL_osk']*1e3:+.3f} (sys {kl['sys_share_kl_osk']*100:.1f}%)")
        mi = r["youthful_ref_mi"]
        print(f"  I_10 (bits): Age {mi['I10']['age_A_minus_Y_welch']['diff']:+.4f} (p={mi['I10']['age_A_minus_Y_welch']['p_two_sided']:.4f}), OSK {mi['I10']['osk_old_paired']['diff']:+.4f} [{mi['I10']['osk_old_paired']['ci_low']:+.4f}, {mi['I10']['osk_old_paired']['ci_high']:+.4f}] (p={mi['I10']['osk_old_paired']['p_paired_t']:.4f}), R_I={mi['R_I10_descriptive']*100:.1f}%")
        print(f"  I_20 (bits): Age {mi['I20']['age_A_minus_Y_welch']['diff']:+.4f} (p={mi['I20']['age_A_minus_Y_welch']['p_two_sided']:.4f}), OSK {mi['I20']['osk_old_paired']['diff']:+.4f} (p={mi['I20']['osk_old_paired']['p_paired_t']:.4f}), R_I={mi['R_I20_descriptive']*100:.1f}%")
        print(f"  All 10 ref splits OSK dB:    [{r['all_10_ref_splits_summary']['osk_L_Dc_dB_min']:+.3f}, {r['all_10_ref_splits_summary']['osk_L_Dc_dB_max']:+.3f}] ({r['all_10_ref_splits_summary']['n_splits_4of4_down']}/10 all 4 down)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

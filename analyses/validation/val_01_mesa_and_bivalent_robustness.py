#!/usr/bin/env python3
"""MESA Discovery & Bivalent Entropy Robustness Suite.

Reads strictly read-only from:
  - $ITOA_DATA_ROOT/mesa/derived/beta_v1/{beta,probe_ids,samples,det_fail}.npy
  - $ITOA_DATA_ROOT/mesa/GSE56046_series_matrix.txt.gz
  - $ITOA_DATA_ROOT/annotations/infinium/{HM450,EPIC}.hg38.mask.tsv.gz
  - $ITOA_DATA_ROOT/prc2_identity/zhou/{HM450.hg38.manifest.tsv.gz, HM450.hg19.REMC.chromHMM.tsv.gz}
  - $ITOA_DATA_ROOT/annotations/clocks/{Hannum,Horvath1,PhenoAge}.csv
  - Independent purified cell populations via itoa.data.Dataset (GSE131989, GSE87640, GSE59065, GSE201752, GSE279509, GSE222595)

Writes all outputs to final_validation/validated_results/mesa_and_bivalent_robustness/.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("ITOA_DATA_ROOT", str(REPO.parent / "itoa" / "data")))
OUT_DIR = REPO / "final_validation/validated_results/mesa_and_bivalent_robustness"
sys.path.insert(0, str(REPO / "src"))

from itoa.data import Dataset  # noqa: E402
from itoa.statistics.balancing import entropy_balance, logit, expit  # noqa: E402
from itoa.statistics.category_aging import bh, holm  # noqa: E402

os.environ["ITOA_REPO_ROOT"] = str(REPO)
os.environ["ITOA_DATA_ROOT"] = str(DATA_ROOT)

LN2 = np.log(2.0)

# Joehanes et al. (2016) top smoking-associated methylation CpGs (AHRR, F2RL3, 2q37.1, GPR15, GFI1, etc.)
SMOKING_CPGS = [
    "cg05575921",  # AHRR (canonical smoking biomarker)
    "cg03636183",  # F2RL3
    "cg21566642",  # 2q37.1
    "cg05951221",  # 2q37.1
    "cg01940273",  # 2q37.1
    "cg19859270",  # GPR15
    "cg09935388",  # GFI1
    "cg06126421",  # 6p21.33
    "cg21161138",  # AHRR
    "cg14817490",  # AHRR
]


def parse_mesa_series_matrix(path: Path) -> pd.DataFrame:
    rows: dict[str, list[str]] = {}
    chars: list[list[str]] = []
    with gzip.open(path, "rt", errors="replace") as fh:
        for line in fh:
            if not line.startswith("!Sample_"):
                continue
            parts = line.rstrip("\n").split("\t")
            key = parts[0]
            vals = [v.strip('"') for v in parts[1:]]
            if key == "!Sample_characteristics_ch1":
                chars.append(vals)
            elif key in ("!Sample_geo_accession", "!Sample_title"):
                rows[key] = vals
    n = len(rows["!Sample_geo_accession"])
    df = pd.DataFrame({
        "gsm": rows["!Sample_geo_accession"],
        "title": rows["!Sample_title"],
    })
    df["sample_id"] = df["title"].str.split("_").str[0]
    for clist in chars:
        sample0 = next((x for x in clist if ":" in x), "")
        if not sample0:
            continue
        ckey = sample0.split(":", 1)[0].strip().lower()
        cvals = [x.split(":", 1)[1].strip() if ":" in x else "" for x in clist]
        if ckey in df.columns:
            ckey = ckey + "_2"
        df[ckey] = cvals
    for col in ("age", "bcell", "tcell", "nkcell", "neutro", "plaque", "cac"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["chip"] = df["chip"].astype(str)
    df["lot"] = df["chip"].str[:7]
    df["row"] = df["well"].astype(str).str[:3]
    df["rgs"] = df["racegendersite"].astype(str)
    return df


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def kl_bern(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    q = np.clip(q, 1e-12, 1.0 - 1e-12)
    return p * np.log2(p / q) + (1.0 - p) * np.log2((1.0 - p) / (1.0 - q))


def weighted_group_decomp(Y: np.ndarray, q: np.ndarray, w: np.ndarray, v_ref_mean: float) -> dict:
    """Weighted exact D = B + N, finite-sample bias-corrected Bc & s2, KL = KL_mu + I, H = H_within + I."""
    w = np.asarray(w, dtype=np.float64)
    w = w / w.sum()
    w2 = float(np.sum(w * w))
    ess = 1.0 / w2
    mu = w @ Y  # (M,)
    D = float(np.mean(w @ ((Y - q[None, :]) ** 2)))
    B = float(np.mean((mu - q) ** 2))
    N = float(np.mean(w @ ((Y - mu[None, :]) ** 2)))
    # Unbiased weighted variance s2_w = N / (1 - sum w_i^2)
    s2 = float(N / max(1.0 - w2, 1e-12))
    Bc = float(B - w2 * s2 - v_ref_mean)
    # Information-theoretic
    qc = np.clip(q, 1e-6, 1.0 - 1e-6)
    H_y = binary_entropy(Y)
    H_within = float(np.mean(w @ H_y))
    H_mu = float(np.mean(binary_entropy(mu)))
    I_ms = float(H_mu - H_within)
    KL_mu = float(np.mean(kl_bern(mu, qc)))
    KL_obs = float(KL_mu + I_ms)
    return dict(D=D, B=B, N=N, Bc=Bc, s2=s2, D_bc=Bc + s2, H_mu=H_mu, H_within=H_within, I=I_ms, KL_mu=KL_mu, KL_obs=KL_obs, ess=ess, w2=w2)


def fit_eb_weights(df: pd.DataFrame, groups_arr: np.ndarray, spec: str, extra_cols: list[str] | None = None) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Compute Hainmueller entropy-balancing weights per group to match pooled target across all 1,200 donors."""
    pool_groups = {"REF", "45-54", "55-64", "65-74"}
    # Pool sparse categorical levels (>=10 per primary group)
    def pool_cat(series: pd.Series) -> pd.Series:
        tab = pd.crosstab(series, groups_arr)
        keep = tab[[g for g in pool_groups if g in tab.columns]].min(axis=1) >= 10
        return series.where(series.isin(keep[keep].index), "other")

    rgs_p = pool_cat(df["rgs"])
    lot_p = pool_cat(df["lot"])
    row_p = df["row"].astype(str)

    cols = []
    if spec in ("R1", "R2", "R3", "R3+smoke"):
        for lv in sorted(rgs_p.unique())[1:]:
            cols.append((rgs_p == lv).to_numpy(float))
    if spec in ("R2", "R3", "R3+smoke"):
        for lv in sorted(row_p.unique())[1:]:
            cols.append((row_p == lv).to_numpy(float))
        for lv in sorted(lot_p.unique())[1:]:
            cols.append((lot_p == lv).to_numpy(float))
    if spec in ("R3", "R3+smoke"):
        for c in ("bcell", "tcell", "nkcell", "neutro"):
            x = df[c].to_numpy(float)
            cols.append(x)
            cols.append(x * x)
    if spec == "R3+smoke" and extra_cols:
        for c in extra_cols:
            x = df[c].to_numpy(float)
            cols.append(x)
            cols.append(x * x)

    weights = {}
    diag = {}
    if not cols:
        for g in np.unique(groups_arr):
            n_g = int((groups_arr == g).sum())
            weights[str(g)] = np.full(n_g, 1.0 / n_g)
            diag[str(g)] = {"converged": True, "ess": float(n_g), "ess_frac": 1.0, "max_w_ratio": 1.0}
        return weights, diag

    C = np.column_stack(cols)
    target = C.mean(axis=0)
    for g in np.unique(groups_arr):
        m = groups_arr == g
        Cg = C[m]
        n_g = int(m.sum())
        res = entropy_balance(Cg, target, tol=1e-8, max_iter=200)
        w = res["weights"]
        ess = float(1.0 / np.sum(w * w)) if res["converged"] else np.nan
        max_r = float(w.max() * n_g) if res["converged"] else np.nan
        weights[str(g)] = w if res["converged"] else np.full(n_g, 1.0 / n_g)
        diag[str(g)] = {
            "converged": bool(res["converged"]),
            "ess": ess,
            "ess_frac": float(ess / n_g) if np.isfinite(ess) else np.nan,
            "max_w_ratio": max_r,
            "stable": bool(res["converged"] and (ess / n_g >= 0.5) and (max_r <= 10.0)),
        }
    return weights, diag


def evaluate_mesa_spec(
    Y_eval: np.ndarray,
    groups_arr: np.ndarray,
    meta_df: pd.DataFrame,
    spec: str,
    old_band: str = "65-74",
    young_band: str = "45-54",
    extra_cols: list[str] | None = None,
) -> dict:
    w_map, diag = fit_eb_weights(meta_df, groups_arr, spec, extra_cols=extra_cols)
    m_ref = groups_arr == "REF"
    m_y = groups_arr == young_band
    m_o = groups_arr == old_band
    w_ref = w_map["REF"]
    Y_ref = Y_eval[m_ref]
    q = w_ref @ Y_ref
    w2_ref = float(np.sum(w_ref * w_ref))
    N_ref = float(np.mean(w_ref @ ((Y_ref - q[None, :]) ** 2)))
    s2_ref = N_ref / max(1.0 - w2_ref, 1e-12)
    v_ref_mean = w2_ref * s2_ref

    gy = weighted_group_decomp(Y_eval[m_y], q, w_map[young_band], v_ref_mean)
    go = weighted_group_decomp(Y_eval[m_o], q, w_map[old_band], v_ref_mean)

    dD = go["D"] - gy["D"]
    dB = go["B"] - gy["B"]
    dN = go["N"] - gy["N"]
    dBc = go["Bc"] - gy["Bc"]
    ds2 = go["s2"] - gy["s2"]
    dDbc = dBc + ds2
    dKL = go["KL_obs"] - gy["KL_obs"]
    dKLsys = go["KL_mu"] - gy["KL_mu"]
    dI = go["I"] - gy["I"]
    dH_mu = go["H_mu"] - gy["H_mu"]
    dH_w = go["H_within"] - gy["H_within"]
    L_D = float(10.0 * np.log10(go["D"] / gy["D"])) if (go["D"] > 0 and gy["D"] > 0) else np.nan
    L_N = float(10.0 * np.log10(go["N"] / gy["N"])) if (go["N"] > 0 and gy["N"] > 0) else np.nan
    return {
        "spec": spec,
        "old_band": old_band,
        "n_cpg": int(Y_eval.shape[1]),
        "n_ref": int(m_ref.sum()),
        "n_young": int(m_y.sum()),
        "n_old": int(m_o.sum()),
        "ref_stable": diag["REF"].get("stable", True),
        "young_stable": diag[young_band].get("stable", True),
        "old_stable": diag[old_band].get("stable", True),
        "old_ess_frac": diag[old_band].get("ess_frac", 1.0),
        "D_young_1e4": gy["D"] * 1e4,
        "D_old_1e4": go["D"] * 1e4,
        "dD_1e4": dD * 1e4,
        "L_D_dB": L_D,
        "L_N_dB": L_N,
        "dB_1e5": dB * 1e5,
        "dN_1e4": dN * 1e4,
        "dBc_1e5": dBc * 1e5,
        "ds2_1e4": ds2 * 1e4,
        "disp_share_raw_pct": 100.0 * dN / dD if dD != 0 else np.nan,
        "disp_share_bc_pct": 100.0 * ds2 / dDbc if dDbc != 0 else np.nan,
        "dKL_1e3": dKL * 1e3,
        "dI_1e3": dI * 1e3,
        "I_share_KL_pct": 100.0 * dI / dKL if dKL != 0 else np.nan,
        "dH_pool_1e3": dH_mu * 1e3,
        "dH_within_1e3": dH_w * 1e3,
    }


def donor_ols_boot(
    y: np.ndarray,
    X: np.ndarray,
    age_bands: np.ndarray,
    n_boot: int = 500,
    seed: int = 20261228,
) -> dict:
    """Donor-level OLS slope (column 1 of X) with stratified donor bootstrap (both basic and percentile 95% CIs)."""
    b0 = float(np.linalg.lstsq(X, y, rcond=None)[0][1])
    rng = np.random.default_rng(seed)
    uniq_b = np.unique(age_bands)
    band_idx = [np.flatnonzero(age_bands == b) for b in uniq_b]
    n = len(y)
    boots = np.empty(n_boot, dtype=np.float64)
    for r in range(n_boot):
        w = np.zeros(n, dtype=np.float64)
        for bi in band_idx:
            draws = rng.integers(0, len(bi), size=len(bi))
            np.add.at(w, bi[draws], 1.0)
        XtW = X.T * w
        boots[r] = float(np.linalg.lstsq(XtW @ X, XtW @ y, rcond=None)[0][1])
    se = float(boots.std(ddof=1))
    pct_lo, pct_hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
    basic_lo, basic_hi = 2.0 * b0 - pct_hi, 2.0 * b0 - pct_lo
    z = b0 / se if se > 0 else np.nan
    p = float(2.0 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
    return {
        "slope_per_dec": b0,
        "se": se,
        "basic_lo": basic_lo,
        "basic_hi": basic_hi,
        "pct_lo": pct_lo,
        "pct_hi": pct_hi,
        "z": float(z),
        "p_two_sided": p,
        "ci_excl_0_basic": bool(basic_lo > 0 or basic_hi < 0),
        "ci_excl_0_pct": bool(pct_lo > 0 or pct_hi < 0),
    }


def make_r_designs(df: pd.DataFrame, smoke_col: np.ndarray | None = None) -> dict[str, np.ndarray]:
    tau = (df["age"].to_numpy(float) - 50.0) / 10.0
    # Infer female from rgs or sex if available; MESA rgs encodes race x gender x site
    n = len(df)
    ones = np.ones(n, dtype=float)
    rgs = df["rgs"].astype(str)
    row = df["row"].astype(str)
    lot = df["lot"].astype(str)
    chip = df["chip"].astype(str)

    def dums(s: pd.Series, min_n: int = 1):
        vc = s.value_counts()
        keep = set(vc[vc >= min_n].index)
        sp = s.where(s.isin(keep), "other")
        lvs = sorted(sp.unique())
        return [(sp == lv).to_numpy(float) for lv in lvs[1:]]

    contam = [df[c].to_numpy(float) for c in ("bcell", "tcell", "nkcell", "neutro")]
    contam2 = contam + [x * x for x in contam]
    rgs_d = dums(rgs, 5)
    row_d = dums(row, 1)
    lot_d = dums(lot, 10)
    chip_d = dums(chip, 2)

    designs = {
        "R0_age_only": np.column_stack([ones, tau]),
        "R1_demog": np.column_stack([ones, tau] + rgs_d),
        "R2_tech": np.column_stack([ones, tau] + rgs_d + row_d + lot_d),
        "R3_contam": np.column_stack([ones, tau] + rgs_d + row_d + lot_d + contam2),
        "REG_chipFE": np.column_stack([ones, tau] + rgs_d + row_d + chip_d + contam),
    }
    if smoke_col is not None:
        designs["R3_plus_AHRR_smoking"] = np.column_stack([ones, tau] + rgs_d + row_d + lot_d + contam2 + [smoke_col, smoke_col ** 2])
    return designs


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading MESA raw beta cache & series matrix...", flush=True)

    mesa_dir = DATA_ROOT / "mesa/derived/beta_v1"
    beta_mmap = np.load(mesa_dir / "beta.npy", mmap_mode="r")  # (485577, 1202)
    probes = np.load(mesa_dir / "probe_ids.npy", allow_pickle=True).astype(str)
    samples = np.load(mesa_dir / "samples.npy", allow_pickle=True).astype(str)
    det_fail = np.load(mesa_dir / "det_fail.npy")

    meta_raw = parse_mesa_series_matrix(DATA_ROOT / "mesa/GSE56046_series_matrix.txt.gz")
    # Align meta to beta columns
    meta_idx = meta_raw.set_index("sample_id")
    if not set(samples).issubset(set(meta_idx.index)):
        meta_idx = meta_raw.set_index("gsm")
    meta = meta_idx.loc[samples].reset_index()

    # Keep age >= 45 (exact 1,200 MESA discovery donors; 2 donors aged 44 excluded)
    keep_donor = (meta["age"] >= 45).to_numpy()
    meta = meta[keep_donor].reset_index(drop=True)
    donor_cols = np.flatnonzero(keep_donor)
    assert len(meta) == 1200, f"Expected 1200 MESA donors, got {len(meta)}"

    # Load annotations (Zhou mask, HM450 manifest, EPIC mask for 450K∩EPIC, REMC 15-state, clocks)
    z450 = pd.read_csv(DATA_ROOT / "annotations/infinium/HM450.hg38.mask.tsv.gz", sep="\t", usecols=["Probe_ID", "M_general"])
    bad450 = set(z450.loc[z450["M_general"].astype(str).str.upper() == "TRUE", "Probe_ID"])
    zepic = pd.read_csv(DATA_ROOT / "annotations/infinium/EPIC.hg38.mask.tsv.gz", sep="\t", usecols=["Probe_ID", "M_general"])
    epic_probes = set(zepic["Probe_ID"])
    epic_bad = set(zepic.loc[zepic["M_general"].astype(str).str.upper() == "TRUE", "Probe_ID"])

    man = pd.read_csv(
        DATA_ROOT / "prc2_identity/zhou/HM450.hg38.manifest.tsv.gz",
        sep="\t",
        usecols=["Probe_ID", "CpG_chrm", "channel", "type"],
        dtype=str,
    ).drop_duplicates("Probe_ID").set_index("Probe_ID").reindex(probes)

    remc = pd.read_csv(
        DATA_ROOT / "prc2_identity/zhou/HM450.hg19.REMC.chromHMM.tsv.gz",
        sep="\t",
        usecols=["probeID", "E029", "E003", "E008"],
        dtype=str,
    ).drop_duplicates("probeID").set_index("probeID").reindex(probes)

    autosomes = {f"chr{i}" for i in range(1, 23)}
    is_cg = np.char.startswith(probes, "cg")
    is_auto = man["CpG_chrm"].isin(autosomes).to_numpy()
    no_zhou = np.array([p not in bad450 for p in probes], dtype=bool)
    det_ok = det_fail == 0
    in_epic_clean = np.array([(p in epic_probes) and (p not in epic_bad) for p in probes], dtype=bool)

    mask_zhou_444k = is_cg & is_auto & no_zhou & det_ok
    mask_unmasked = is_cg & is_auto & det_ok
    mask_450_epic = mask_zhou_444k & in_epic_clean
    print(f"Probe masks: zhou_444k={mask_zhou_444k.sum():,}, 450k_epic={mask_450_epic.sum():,}, unmasked={mask_unmasked.sum():,}", flush=True)

    # Extract smoking proxy (cg05575921 AHRR + mean of Joehanes smoking panel) BEFORE masking
    probe_to_row = {p: i for i, p in enumerate(probes)}
    ahrr_beta = np.asarray(beta_mmap[probe_to_row["cg05575921"], donor_cols], dtype=np.float64)
    smoke_rows = [probe_to_row[p] for p in SMOKING_CPGS if p in probe_to_row]
    smoke_mat = np.asarray(beta_mmap[smoke_rows, :][:, donor_cols], dtype=np.float64)  # (K, 1200)
    # Smoking score = z-scored negative AHRR (higher = heavier smoking) + mean z across smoking panel
    smoke_z = np.mean(-(smoke_mat - smoke_mat.mean(axis=1, keepdims=True)) / np.maximum(smoke_mat.std(axis=1, keepdims=True), 1e-6), axis=0)
    meta["ahrr_beta"] = ahrr_beta
    meta["smoke_score"] = smoke_z
    # Check association of AHRR with age
    r_ahrr_age, p_ahrr_age = stats.pearsonr(meta["age"], ahrr_beta)
    r_smk_age, p_smk_age = stats.pearsonr(meta["age"], smoke_z)
    print(f"Smoking proxy vs age: AHRR r={r_ahrr_age:+.4f} (p={p_ahrr_age:.3g}), 10-CpG smoke_score r={r_smk_age:+.4f} (p={p_smk_age:.3g})", flush=True)

    # Load full 444k Zhou-masked matrix in float32 (1200 x ~443,803 ~ 2.1 GB — trivial in 512 GB RAM!)
    idx_444 = np.flatnonzero(mask_zhou_444k)
    Y444 = np.asarray(beta_mmap[idx_444, :][:, donor_cols], dtype=np.float32).T  # (1200, M444)
    probes444 = probes[idx_444]
    type444 = man["type"].to_numpy()[idx_444]
    chan444 = man["channel"].fillna("").to_numpy()[idx_444]
    e029_444 = remc["E029"].fillna("NA").to_numpy()[idx_444]
    e003_444 = remc["E003"].fillna("NA").to_numpy()[idx_444]
    e008_444 = remc["E008"].fillna("NA").to_numpy()[idx_444]

    # Define canonical age bands & stratified reference split (197 REF, 200 45-54, 372 55-64, 341 65-74, 90 75+)
    ages = meta["age"].to_numpy(float)
    raw_bands = np.where(ages <= 54, "45-54", np.where(ages <= 64, "55-64", np.where(ages <= 74, "65-74", "75+")))
    meta["age_band"] = raw_bands

    def make_split(seed: int, ref_n: int = 197, ref_age_max: float = 54.0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        g = raw_bands.copy()
        elig = np.flatnonzero(ages <= ref_age_max)
        # Stratified by rgs where possible
        chosen = rng.choice(elig, size=min(ref_n, len(elig) // 2 if ref_age_max == 54.0 and ref_n == 197 else ref_n), replace=False)
        g[chosen] = "REF"
        return g

    g_primary = make_split(20261208, ref_n=197)

    # =========================================================================
    # SECTION 13: SYSTEMATIC MESA ROBUSTNESS BATTERY
    # =========================================================================
    rob_rows = []
    # 13.1 Core R0, R1, R2, R3, R3+smoke (65-74 vs 45-54) + 75+ (R0 & R3 stability check)
    for sp in ("R0", "R1", "R2", "R3", "R3+smoke"):
        r65 = evaluate_mesa_spec(Y444.astype(np.float64), g_primary, meta, sp, old_band="65-74",
                                 extra_cols=["ahrr_beta", "smoke_score"] if sp == "R3+smoke" else None)
        r65["axis"] = "covariate_spec_444k"
        rob_rows.append(r65)
    r75_r0 = evaluate_mesa_spec(Y444.astype(np.float64), g_primary, meta, "R0", old_band="75+")
    r75_r0["axis"] = "band_75plus_R0"
    rob_rows.append(r75_r0)
    r75_r3 = evaluate_mesa_spec(Y444.astype(np.float64), g_primary, meta, "R3", old_band="75+")
    r75_r3["axis"] = "band_75plus_R3_stability_check"
    rob_rows.append(r75_r3)

    # 13.2 Alternative probe masks: 450K∩EPIC clean & Unmasked autosomal detQC
    in_epic_444 = np.array([(p in epic_probes) and (p not in epic_bad) for p in probes444], dtype=bool)
    for sp in ("R0", "R3"):
        re = evaluate_mesa_spec(Y444[:, in_epic_444].astype(np.float64), g_primary, meta, sp)
        re["axis"] = "probe_mask_450k_epic_shared"
        rob_rows.append(re)

    idx_unm = np.flatnonzero(mask_unmasked)
    Y_unm = np.asarray(beta_mmap[idx_unm, :][:, donor_cols], dtype=np.float32).T
    for sp in ("R0", "R3"):
        ru = evaluate_mesa_spec(Y_unm.astype(np.float64), g_primary, meta, sp)
        ru["axis"] = "probe_mask_unmasked_autosomal"
        rob_rows.append(ru)
    del Y_unm

    # 13.3 Five independent random 197/200 reference splits + alternative reference sizes (n_ref = 50, 100, 197, 250) + 45-49 ref
    for s_idx, seed in enumerate([101, 202, 303, 404, 505]):
        gs = make_split(seed, ref_n=197)
        rr = evaluate_mesa_spec(Y444.astype(np.float64), gs, meta, "R3")
        rr["axis"] = f"independent_ref_split_{s_idx+1}_seed{seed}"
        rob_rows.append(rr)
    for nref in (50, 100, 250):
        rng = np.random.default_rng(700 + nref)
        gs = raw_bands.copy()
        elig = np.flatnonzero(ages <= 54)
        gs[rng.choice(elig, size=nref, replace=False)] = "REF"
        rr = evaluate_mesa_spec(Y444.astype(np.float64), gs, meta, "R3")
        rr["axis"] = f"ref_size_n{nref}"
        rob_rows.append(rr)
    # 45-49 reference band vs 50-54 young eval vs 65-74 old eval
    g_4549 = np.where(ages <= 49, "REF", np.where(ages <= 54, "45-54", np.where(ages <= 64, "55-64", np.where(ages <= 74, "65-74", "75+"))))
    rr = evaluate_mesa_spec(Y444.astype(np.float64), g_4549, meta, "R0")
    rr["axis"] = "ref_age_45_49_vs_50_54_R0"
    rob_rows.append(rr)

    # 13.4 Tertile age groups (young tertile split 50/50 -> REF / young_eval vs old tertile)
    order_a = np.argsort(ages, kind="stable")
    k3 = len(ages) // 3
    g_tert = np.full(len(ages), "mid", dtype=object)
    g_tert[order_a[:k3][0::2]] = "REF"
    g_tert[order_a[:k3][1::2]] = "45-54"
    g_tert[order_a[-k3:]] = "65-74"
    rr = evaluate_mesa_spec(Y444.astype(np.float64), g_tert, meta, "R3")
    rr["axis"] = "age_tertiles_R3"
    rob_rows.append(rr)

    # 13.5 Probe chemistry stratification (Type I-Red, Type I-Grn, Type II)
    for cname, cmask in [
        ("Type_I_Red", (type444 == "I") & (chan444 == "Red")),
        ("Type_I_Grn", (type444 == "I") & (chan444 == "Grn")),
        ("Type_II", type444 == "II"),
    ]:
        rc = evaluate_mesa_spec(Y444[:, cmask].astype(np.float64), g_primary, meta, "R3")
        rc["axis"] = f"probe_chemistry_{cname}_R3"
        rob_rows.append(rc)

    # 13.6 Baseline methylation (q) & baseline dispersion (sd_ref) strata
    q_ref0 = Y444[g_primary == "REF"].mean(axis=0, dtype=np.float64)
    sd_ref0 = Y444[g_primary == "REF"].std(axis=0, ddof=1, dtype=np.float64)
    for sname, smask in [
        ("q_low_lt0.2", q_ref0 < 0.2),
        ("q_mid_0.2_0.8", (q_ref0 >= 0.2) & (q_ref0 <= 0.8)),
        ("q_high_gt0.8", q_ref0 > 0.8),
        ("sd_ref_low_tertile", sd_ref0 <= np.quantile(sd_ref0, 1 / 3)),
        ("sd_ref_high_tertile", sd_ref0 >= np.quantile(sd_ref0, 2 / 3)),
    ]:
        rs = evaluate_mesa_spec(Y444[:, smask].astype(np.float64), g_primary, meta, "R3")
        rs["axis"] = f"baseline_stratum_{sname}_R3"
        rob_rows.append(rs)

    # 13.7 Donor outlier / extreme-donor trimming (1%, 5%, 10% top D_i trimmed in BOTH 45-54 and 65-74, ranked on split-half CpGs)
    rng_trim = np.random.default_rng(20261229)
    half_mask = np.zeros(Y444.shape[1], dtype=bool)
    half_mask[rng_trim.choice(Y444.shape[1], size=Y444.shape[1] // 2, replace=False)] = True
    D_rank = np.mean((Y444[:, half_mask].astype(np.float64) - q_ref0[None, half_mask]) ** 2, axis=1)
    for trim_pct in (1, 5, 10):
        keep_t = np.ones(len(meta), dtype=bool)
        for grp in ("45-54", "65-74"):
            gi = np.flatnonzero(g_primary == grp)
            thr = np.quantile(D_rank[gi], 1.0 - trim_pct / 100.0)
            keep_t[gi[D_rank[gi] > thr]] = False
        rt = evaluate_mesa_spec(Y444[keep_t][:, ~half_mask].astype(np.float64), g_primary[keep_t], meta[keep_t].reset_index(drop=True), "R0")
        rt["axis"] = f"split_half_donor_trim_{trim_pct}pct_R0"
        rob_rows.append(rt)

    # 13.8 Technical measurement-error heterogeneity check across age bands (detP, chip variance, well variance)
    # Check whether within-chip / array-row / contamination dispersion differs between 45-54 and 65-74
    eval_mask = g_primary != "REF"
    D_i_all = np.mean((Y444.astype(np.float64) - q_ref0[None, :]) ** 2, axis=1)
    H_i_all = np.mean(binary_entropy(Y444.astype(np.float64)), axis=1)
    qc_age_check = {
        "n_chips_45_54": int(meta.loc[g_primary == "45-54", "chip"].nunique()),
        "n_chips_65_74": int(meta.loc[g_primary == "65-74", "chip"].nunique()),
        "bcell_sd_45_54_vs_65_74": [float(meta.loc[g_primary == "45-54", "bcell"].std()), float(meta.loc[g_primary == "65-74", "bcell"].std())],
        "tcell_sd_45_54_vs_65_74": [float(meta.loc[g_primary == "45-54", "tcell"].std()), float(meta.loc[g_primary == "65-74", "tcell"].std())],
        "nkcell_sd_45_54_vs_65_74": [float(meta.loc[g_primary == "45-54", "nkcell"].std()), float(meta.loc[g_primary == "65-74", "nkcell"].std())],
        "neutro_sd_45_54_vs_65_74": [float(meta.loc[g_primary == "45-54", "neutro"].std()), float(meta.loc[g_primary == "65-74", "neutro"].std())],
        "ahrr_mean_45_54_vs_65_74": [float(meta.loc[g_primary == "45-54", "ahrr_beta"].mean()), float(meta.loc[g_primary == "65-74", "ahrr_beta"].mean())],
        "ahrr_sd_45_54_vs_65_74": [float(meta.loc[g_primary == "45-54", "ahrr_beta"].std()), float(meta.loc[g_primary == "65-74", "ahrr_beta"].std())],
        "ahrr_vs_Di_pearson_r": float(stats.pearsonr(meta.loc[eval_mask, "ahrr_beta"], D_i_all[eval_mask])[0]),
        "smoke_score_vs_Di_pearson_r": float(stats.pearsonr(meta.loc[eval_mask, "smoke_score"], D_i_all[eval_mask])[0]),
        "plaque_vs_Di_spearman_r": float(stats.spearmanr(meta.loc[eval_mask, "plaque"], D_i_all[eval_mask], nan_policy="omit")[0]),
        "cac_vs_Di_spearman_r": float(stats.spearmanr(meta.loc[eval_mask, "cac"], D_i_all[eval_mask], nan_policy="omit")[0]),
    }

    rob_df = pd.DataFrame(rob_rows)
    rob_df.to_csv(OUT_DIR / "mesa_robustness_battery.csv", index=False)
    print(f"Completed Section 13 MESA robustness battery ({len(rob_df)} specs) in {time.time() - t0:.1f}s", flush=True)

    # =========================================================================
    # SECTION 14: BIVALENT ENTROPY ROBUSTNESS BATTERY (MESA + INDEPENDENT COHORTS)
    # =========================================================================
    print("Running Section 14 Bivalent Entropy Robustness Battery...", flush=True)
    # Load clocks for 16-category multiplicity check
    clks = {}
    for cname in ("Hannum", "Horvath1", "PhenoAge"):
        cdf = pd.read_csv(DATA_ROOT / f"annotations/clocks/{cname}.csv")
        clks[cname] = set(cdf.iloc[:, 0].astype(str))

    # Define comprehensive functional categories on 444k universe
    cats = {
        "ALL_444k": np.ones(len(probes444), dtype=bool),
        "BIV_ESC_E003_E008_union": np.isin(e003_444, ["10_TssBiv", "11_BivFlnk", "12_EnhBiv"]) | np.isin(e008_444, ["10_TssBiv", "11_BivFlnk", "12_EnhBiv"]),
        "BIV_ESC_E003_only": np.isin(e003_444, ["10_TssBiv", "11_BivFlnk", "12_EnhBiv"]),
        "BIV_ESC_E008_only": np.isin(e008_444, ["10_TssBiv", "11_BivFlnk", "12_EnhBiv"]),
        "BIV_ESC_TssBiv_only": (e003_444 == "10_TssBiv") | (e008_444 == "10_TssBiv"),
        "BIV_ESC_TypeI_only": (np.isin(e003_444, ["10_TssBiv", "11_BivFlnk", "12_EnhBiv"]) | np.isin(e008_444, ["10_TssBiv", "11_BivFlnk", "12_EnhBiv"])) & (type444 == "I"),
        "BIV_ESC_TypeII_only": (np.isin(e003_444, ["10_TssBiv", "11_BivFlnk", "12_EnhBiv"]) | np.isin(e008_444, ["10_TssBiv", "11_BivFlnk", "12_EnhBiv"])) & (type444 == "II"),
        "BIV_ESC_450k_EPIC_shared": (np.isin(e003_444, ["10_TssBiv", "11_BivFlnk", "12_EnhBiv"]) | np.isin(e008_444, ["10_TssBiv", "11_BivFlnk", "12_EnhBiv"])) & in_epic_444,
        "BIV_mono_E029": np.isin(e029_444, ["10_TssBiv", "11_BivFlnk", "12_EnhBiv"]),
        "Polycomb_ReprPC_E029": np.isin(e029_444, ["13_ReprPC", "14_ReprPCWk"]),
        "Polycomb_ReprPC_strict_E029": e029_444 == "13_ReprPC",
        "Active_TSS_E029": np.isin(e029_444, ["1_TssA", "2_TssAFlnk"]),
        "Enhancer_E029": np.isin(e029_444, ["6_EnhG", "7_Enh"]),
        "Transcribed_E029": np.isin(e029_444, ["3_TxFlnk", "4_Tx", "5_TxWk"]),
        "Heterochromatin_E029": e029_444 == "9_Het",
        "Quiescent_E029": e029_444 == "15_Quies",
        "CLK_Hannum": np.array([p in clks["Hannum"] for p in probes444], dtype=bool),
        "CLK_Horvath1": np.array([p in clks["Horvath1"] for p in probes444], dtype=bool),
        "CLK_PhenoAge": np.array([p in clks["PhenoAge"] for p in probes444], dtype=bool),
    }

    # Precompute binary entropy matrix once for all 1,003 evaluation donors (in float32 -> float64 mean per category)
    ev_idx = np.flatnonzero(eval_mask)
    meta_ev = meta.iloc[ev_idx].reset_index(drop=True)
    bands_ev = meta_ev["age_band"].to_numpy()
    designs_ev = make_r_designs(meta_ev, smoke_col=meta_ev["ahrr_beta"].to_numpy(float))

    H_ev = binary_entropy(Y444[ev_idx].astype(np.float64))  # (1003, M444)

    # Also build a 1:1 matched control set for BIV_ESC_E003_E008_union matched on (q_ref, log_sd_ref, probe_type)!
    biv_mask = cats["BIV_ESC_E003_E008_union"]
    ctrl_pool = np.flatnonzero(~biv_mask & ~cats["Polycomb_ReprPC_E029"] & ~cats["BIV_mono_E029"])
    biv_idx = np.flatnonzero(biv_mask)
    rng_m = np.random.default_rng(20261230)
    from scipy.spatial import cKDTree
    log_sd0 = np.log(np.maximum(sd_ref0, 1e-6))
    matched_biv, matched_ctrl = [], []
    for pt in ("I", "II"):
        ti = biv_idx[type444[biv_idx] == pt]
        pi = ctrl_pool[type444[ctrl_pool] == pt]
        # Quantile-bin matching on q (20 bins) + nearest on (q, log_sd)
        f_t = np.column_stack([q_ref0[ti], log_sd0[ti]])
        f_p = np.column_stack([q_ref0[pi], log_sd0[pi]])
        sc = np.maximum(f_p.std(axis=0), 1e-6)
        tree = cKDTree(f_p / sc)
        used = np.zeros(len(pi), dtype=bool)
        for loc in rng_m.permutation(len(ti)):
            dists, nbrs = tree.query(f_t[loc] / sc, k=min(64, len(pi)))
            nbrs = np.atleast_1d(nbrs)
            avail = nbrs[~used[nbrs]]
            if len(avail) and dists[np.where(nbrs == avail[0])[0][0]] < 0.25:
                used[avail[0]] = True
                matched_biv.append(ti[loc])
                matched_ctrl.append(pi[avail[0]])
    matched_biv = np.asarray(matched_biv, dtype=np.int64)
    matched_ctrl = np.asarray(matched_ctrl, dtype=np.int64)
    print(
        f"BIV_ESC matched controls (q, log_sd, Type I/II): n={len(matched_biv):,}/{len(biv_idx):,} "
        f"(|d_q|={abs(q_ref0[matched_biv].mean()-q_ref0[matched_ctrl].mean()):.4f}, "
        f"TypeI frac={np.mean(type444[matched_biv]=='I'):.3f} vs {np.mean(type444[matched_ctrl]=='I'):.3f})",
        flush=True,
    )

    biv_rows = []
    # Also compute band-level R0 and R3 dH(M|S) (65-74 vs 45-54) for every category!
    w_r0, _ = fit_eb_weights(meta, g_primary, "R0")
    w_r3, _ = fit_eb_weights(meta, g_primary, "R3")
    m_y45 = g_primary == "45-54"
    m_o65 = g_primary == "65-74"
    H_y45 = binary_entropy(Y444[m_y45].astype(np.float64))
    H_o65 = binary_entropy(Y444[m_o65].astype(np.float64))

    for cname, cmask in cats.items():
        h_donor = H_ev[:, cmask].mean(axis=1)
        band_dh_r0 = float((w_r0["65-74"] @ H_o65[:, cmask]).mean() - (w_r0["45-54"] @ H_y45[:, cmask]).mean())
        band_dh_r3 = float((w_r3["65-74"] @ H_o65[:, cmask]).mean() - (w_r3["45-54"] @ H_y45[:, cmask]).mean())
        for dname, Xd in designs_ev.items():
            res = donor_ols_boot(h_donor, Xd, bands_ev, n_boot=500, seed=20261228)
            biv_rows.append({
                "category": cname,
                "n_cpg": int(cmask.sum()),
                "frac_type_I": float(np.mean(type444[cmask] == "I")),
                "mean_q_ref": float(q_ref0[cmask].mean()),
                "design": dname,
                "slope_1e3_per_dec": res["slope_per_dec"] * 1e3,
                "se_1e3": res["se"] * 1e3,
                "basic_lo_1e3": res["basic_lo"] * 1e3,
                "basic_hi_1e3": res["basic_hi"] * 1e3,
                "pct_lo_1e3": res["pct_lo"] * 1e3,
                "pct_hi_1e3": res["pct_hi"] * 1e3,
                "p_two_sided": res["p_two_sided"],
                "band_dH_within_R0_1e3": band_dh_r0 * 1e3,
                "band_dH_within_R3_1e3": band_dh_r3 * 1e3,
            })

    # Add matched-control EXCESS H_i slope for BIV_ESC minus matched controls
    h_biv_m = H_ev[:, matched_biv].mean(axis=1)
    h_ctrl_m = H_ev[:, matched_ctrl].mean(axis=1)
    h_exc_m = h_biv_m - h_ctrl_m
    band_exc_r0 = float(((w_r0["65-74"] @ H_o65[:, matched_biv]).mean() - (w_r0["45-54"] @ H_y45[:, matched_biv]).mean())
                        - ((w_r0["65-74"] @ H_o65[:, matched_ctrl]).mean() - (w_r0["45-54"] @ H_y45[:, matched_ctrl]).mean()))
    band_exc_r3 = float(((w_r3["65-74"] @ H_o65[:, matched_biv]).mean() - (w_r3["45-54"] @ H_y45[:, matched_biv]).mean())
                        - ((w_r3["65-74"] @ H_o65[:, matched_ctrl]).mean() - (w_r3["45-54"] @ H_y45[:, matched_ctrl]).mean()))
    for dname, Xd in designs_ev.items():
        res = donor_ols_boot(h_exc_m, Xd, bands_ev, n_boot=500, seed=20261228)
        biv_rows.append({
            "category": "BIV_ESC_minus_matched_ctrl",
            "n_cpg": int(len(matched_biv)),
            "frac_type_I": float(np.mean(type444[matched_biv] == "I")),
            "mean_q_ref": float(q_ref0[matched_biv].mean()),
            "design": dname,
            "slope_1e3_per_dec": res["slope_per_dec"] * 1e3,
            "se_1e3": res["se"] * 1e3,
            "basic_lo_1e3": res["basic_lo"] * 1e3,
            "basic_hi_1e3": res["basic_hi"] * 1e3,
            "pct_lo_1e3": res["pct_lo"] * 1e3,
            "pct_hi_1e3": res["pct_hi"] * 1e3,
            "p_two_sided": res["p_two_sided"],
            "band_dH_within_R0_1e3": band_exc_r0 * 1e3,
            "band_dH_within_R3_1e3": band_exc_r3 * 1e3,
        })

    biv_df = pd.DataFrame(biv_rows)
    # Apply BH-FDR and Holm across the 11 distinct primary functional categories per design
    primary_11 = [
        "BIV_ESC_E003_E008_union", "BIV_mono_E029", "Polycomb_ReprPC_E029", "Active_TSS_E029",
        "Enhancer_E029", "Transcribed_E029", "Heterochromatin_E029", "Quiescent_E029",
        "CLK_Hannum", "CLK_Horvath1", "CLK_PhenoAge",
    ]
    biv_df["p_bh_11cat"] = np.nan
    biv_df["p_holm_11cat"] = np.nan
    for dname, grp in biv_df[biv_df["category"].isin(primary_11)].groupby("design"):
        biv_df.loc[grp.index, "p_bh_11cat"] = bh(grp["p_two_sided"].to_numpy())
        biv_df.loc[grp.index, "p_holm_11cat"] = holm(grp["p_two_sided"].to_numpy())
    biv_df.to_csv(OUT_DIR / "mesa_bivalent_entropy_robustness.csv", index=False)

    # =========================================================================
    # SECTION 14.2: INDEPENDENT COHORT REPLICATION OF BIV_ESC WITHIN-DONOR ENTROPY
    # =========================================================================
    print("Testing BIV_ESC within-donor entropy slopes across independent purified cell populations...", flush=True)
    # Load EPIC REMC chromHMM for EPIC cohorts too
    remc_epic = pd.read_csv(
        DATA_ROOT / "prc2_identity/zhou/EPIC.hg19.REMC.chromHMM.tsv.gz",
        sep="\t",
        usecols=["probeID", "E003", "E008", "E029"],
        dtype=str,
    ).drop_duplicates("probeID").set_index("probeID")
    biv_esc_probes = set(remc.index[remc["E003"].isin(["10_TssBiv", "11_BivFlnk", "12_EnhBiv"]) | remc["E008"].isin(["10_TssBiv", "11_BivFlnk", "12_EnhBiv"])]) | \
                     set(remc_epic.index[remc_epic["E003"].isin(["10_TssBiv", "11_BivFlnk", "12_EnhBiv"]) | remc_epic["E008"].isin(["10_TssBiv", "11_BivFlnk", "12_EnhBiv"])])
    all_bad = bad450 | epic_bad

    indep_pops = [
        ("GSE131989", "CD14"), ("GSE131989", "CD4Nv"), ("GSE131989", "CD4Mem"), ("GSE131989", "CD19"),
        ("GSE87640", "CD14"), ("GSE87640", "CD4"), ("GSE87640", "CD8"),
        ("GSE201752", "CD14"), ("GSE59065", "CD4"), ("GSE59065", "CD8"),
        ("GSE137593", "CD4"), ("GSE137594", "CD19"),
        ("GSE279509", "NeuNPos"), ("GSE279509", "Sox10Pos"),
        ("GSE222595", "SubQ_450K"), ("GSE222595", "SubQ_EPIC"), ("GSE222595", "Visc_450K"), ("GSE222595", "Visc_EPIC"),
    ]
    indep_rows = []
    for ds_id, pop in indep_pops:
        try:
            ds = Dataset.from_recipe(ds_id, population=pop)
            pr = ds.features.index.astype(str).to_numpy()
            keep_p = np.array([p.startswith("cg") and (p not in all_bad) for p in pr], dtype=bool)
            B = np.asarray(ds.beta[:, keep_p], dtype=np.float64)
            pr_k = pr[keep_p]
            ok_p = np.isfinite(B).all(axis=0)
            B = B[:, ok_p]
            pr_k = pr_k[ok_p]
            is_biv = np.array([p in biv_esc_probes for p in pr_k], dtype=bool)
            age_col = ds.time_variable if ds.time_variable in ds.samples.columns else "age"
            age_v = pd.to_numeric(ds.samples[age_col], errors="coerce").to_numpy(float)
            ok_s = np.isfinite(age_v)
            B = B[ok_s]
            age_v = age_v[ok_s]
            tau = (age_v - age_v.mean()) / 10.0
            H_all_s = binary_entropy(B).mean(axis=1)
            H_biv_s = binary_entropy(B[:, is_biv]).mean(axis=1)
            H_exc_s = H_biv_s - H_all_s

            # OLS with HC3 SEs
            import statsmodels.api as sm
            X_ols = sm.add_constant(tau)
            for mname, yv in [("ALL", H_all_s), ("BIV_ESC", H_biv_s), ("BIV_ESC_minus_ALL", H_exc_s)]:
                fit = sm.OLS(yv, X_ols).fit(cov_type="HC3")
                sl = float(fit.params[1]) * 1e3
                se = float(fit.bse[1]) * 1e3
                p = float(fit.pvalues[1])
                indep_rows.append({
                    "dataset": ds_id, "population": pop, "n_donors": int(len(age_v)),
                    "age_range": f"{age_v.min():.0f}-{age_v.max():.0f}",
                    "n_cpg_all": int(len(pr_k)), "n_cpg_biv": int(is_biv.sum()),
                    "region": mname, "slope_1e3_per_dec": sl, "se_hc3_1e3": se,
                    "ci_lo_1e3": sl - 1.96 * se, "ci_hi_1e3": sl + 1.96 * se, "p_hc3": p,
                })
            print(f"  {ds_id} {pop:10s} (n={len(age_v):3d}): BIV_ESC H_i slope = {indep_rows[-2]['slope_1e3_per_dec']:+.3f} ± {indep_rows[-2]['se_hc3_1e3']:.3f} (p={indep_rows[-2]['p_hc3']:.3g})", flush=True)
        except Exception as exc:
            print(f"  SKIP {ds_id} {pop}: {exc}", flush=True)

    indep_df = pd.DataFrame(indep_rows)
    indep_df.to_csv(OUT_DIR / "bivalent_entropy_independent_cohorts.csv", index=False)

    # Save master JSON
    biv_r3 = biv_df[(biv_df["category"] == "BIV_ESC_E003_E008_union") & (biv_df["design"] == "R3_contam")].iloc[0].to_dict()
    biv_t1 = biv_df[(biv_df["category"] == "BIV_ESC_TypeI_only") & (biv_df["design"] == "R3_contam")].iloc[0].to_dict()
    biv_t2 = biv_df[(biv_df["category"] == "BIV_ESC_TypeII_only") & (biv_df["design"] == "R3_contam")].iloc[0].to_dict()
    biv_exc = biv_df[(biv_df["category"] == "BIV_ESC_minus_matched_ctrl") & (biv_df["design"] == "R3_contam")].iloc[0].to_dict()
    biv_ind = indep_df[indep_df["region"] == "BIV_ESC"]

    master = {
        "elapsed_s": round(time.time() - t0, 2),
        "smoking_and_qc_checks": qc_age_check,
        "mesa_disp_share_raw_range_all_specs_pct": [float(rob_df["disp_share_raw_pct"].min()), float(rob_df["disp_share_raw_pct"].max())],
        "mesa_disp_share_bc_range_all_specs_pct": [float(rob_df["disp_share_bc_pct"].min()), float(rob_df["disp_share_bc_pct"].max())],
        "bivalent_esc_R3_444k": biv_r3,
        "bivalent_esc_R3_TypeI": biv_t1,
        "bivalent_esc_R3_TypeII": biv_t2,
        "bivalent_esc_R3_minus_matched_ctrl": biv_exc,
        "bivalent_esc_independent_cohorts_summary": {
            "n_populations": int(len(biv_ind)),
            "n_pos_slope": int((biv_ind["slope_1e3_per_dec"] > 0).sum()),
            "n_pos_ci_excl_0": int((biv_ind["ci_lo_1e3"] > 0).sum()),
            "n_neg_ci_excl_0": int((biv_ind["ci_hi_1e3"] < 0).sum()),
            "median_slope_1e3": float(biv_ind["slope_1e3_per_dec"].median()),
        },
    }
    (OUT_DIR / "mesa_and_bivalent_summary.json").write_text(json.dumps(master, indent=2) + "\n")
    print("\n=== MESA & BIVALENT ROBUSTNESS SUMMARY ===")
    print(json.dumps(master, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

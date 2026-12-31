#!/usr/bin/env python3
"""Cross-Platform Validation (GSE222595 450K vs EPIC) & Directional Patterns Validation.

Key metadata verification from raw GEO series matrices:
  - GSE222595: 450K samples (HA1-HA96, cohort='discovery', GPL13534) and EPIC samples (HA97-HA192,
    cohort='replication', GPL21145) are TWO INDEPENDENT DONOR COHORTS (0 shared donors across platforms;
    SubQ and Visc ARE paired within each platform!).
  - GSE131989: Donor ID is encoded as (disease, subject_number) from sample title (e.g. 'RA CD14 43' -> 'RA_43'),
    with high shared-donor overlap across CD14, CD4Nv, CD4Mem, and CD19.
  - GSE87640: Shared donor ID is 'patient_number' (e.g. 8930, 8931, 9003) across CD14, CD4, and CD8.

Outputs written to final_validation/validated_results/cross_platform_and_directional/.
"""
from __future__ import annotations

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
OUT_DIR = REPO / "final_validation/validated_results/cross_platform_and_directional"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(1, str(REPO / "analyses/03_directional_patterns/exploratory_hyp"))

os.environ["ITOA_REPO_ROOT"] = str(REPO)
os.environ["ITOA_DATA_ROOT"] = str(DATA_ROOT)

from itoa.data import Dataset  # noqa: E402
from e6_contrast import paired_cluster_contrast_from_replicates  # noqa: E402

W = 0.025
NB = int(round(1.0 / W))


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def extract_donor_ids(ds_id: str, samp: pd.DataFrame) -> np.ndarray:
    if ds_id == "GSE87640" and "patient_number" in samp.columns:
        return samp["patient_number"].astype(str).to_numpy()
    if ds_id == "GSE131989":
        # Title format: 'RA CD14 43', 'control CD4Nv 29' -> disease + '_' + trailing number
        dids = []
        for r in samp.itertuples(index=False):
            toks = str(r.title).strip().split()
            dis = str(getattr(r, "disease", toks[0]))
            num = toks[-1]
            dids.append(f"{dis}_{num}")
        return np.asarray(dids, dtype=str)
    if ds_id == "GSE222595":
        # Within 450K (discovery) and within EPIC (replication), title 'adipocyte-control-rep1' etc.
        # Keep cohort prefix so discovery (450K) and replication (EPIC) never collide!
        dids = []
        for r in samp.itertuples(index=False):
            coh = str(getattr(r, "cohort", "unk"))
            t = str(getattr(r, "title", ""))
            # Rep number uniquely identifies donor across SubQ/Visc within cohort
            dids.append(f"{coh}__{t}")
        return np.asarray(dids, dtype=str)
    return samp["replicate_id"].astype(str).to_numpy()


def load_clean_pop(ds_id: str, pop: str, bad_probes: set[str]):
    ds = Dataset.from_recipe(ds_id, population=pop)
    probes = ds.features.index.astype(str).to_numpy()
    keep = np.array([p.startswith("cg") and (p not in bad_probes) for p in probes], dtype=bool)
    B = np.asarray(ds.beta[:, keep], dtype=np.float64)
    pr = probes[keep]
    ok_p = np.isfinite(B).all(axis=0)
    B = B[:, ok_p]
    pr = pr[ok_p]
    age_col = ds.time_variable if ds.time_variable in ds.samples.columns else "age"
    age = pd.to_numeric(ds.samples[age_col], errors="coerce").to_numpy(float)
    ok_s = np.isfinite(age)
    B = B[ok_s]
    age = age[ok_s]
    samp = ds.samples.iloc[ok_s].reset_index(drop=True)
    did = extract_donor_ids(ds_id, samp)
    return B, age, pr, did, samp


def tertile_split(age: np.ndarray):
    n = len(age)
    order = np.argsort(age, kind="stable")
    k = n // 3
    young = order[:k]
    old = order[n - k:]
    ref = young[0::2]
    yev = young[1::2]
    rest = np.setdiff1d(np.arange(n), ref)
    return ref, yev, old, rest


def band_metrics(B: np.ndarray, ref: np.ndarray, yev: np.ndarray, old: np.ndarray, compute_info: bool = True) -> dict:
    q = B[ref].mean(axis=0)
    vref = float(np.mean(B[ref].var(axis=0, ddof=1)) / len(ref))

    def grp(idx):
        Y = B[idx]
        mu = Y.mean(axis=0)
        v = Y.var(axis=0, ddof=1)
        s2 = float(np.mean(v))
        n_g = len(idx)
        N = s2 * (n_g - 1.0) / n_g
        B_raw = float(np.mean((mu - q) ** 2))
        D = B_raw + N
        Bc = float(B_raw - s2 / n_g - vref)
        if compute_info:
            H_mu = float(np.mean(binary_entropy(mu)))
            H_w = float(np.mean(binary_entropy(Y)))
            I = float(H_mu - H_w)
        else:
            H_mu = H_w = I = np.nan
        return dict(D=D, Bc=Bc, s2=s2, H_mu=H_mu, H_w=H_w, I=I)

    gy, go = grp(yev), grp(old)
    return {
        "D_young_1e4": gy["D"] * 1e4,
        "D_old_1e4": go["D"] * 1e4,
        "s2_young_1e4": gy["s2"] * 1e4,
        "s2_old_1e4": go["s2"] * 1e4,
        "dD_1e4": (go["D"] - gy["D"]) * 1e4,
        "dBc_1e4": (go["Bc"] - gy["Bc"]) * 1e4,
        "ds2_1e4": (go["s2"] - gy["s2"]) * 1e4,
        "L_D_dB": float(10.0 * np.log10(go["D"] / gy["D"])) if (go["D"] > 0 and gy["D"] > 0) else np.nan,
        "dH_pool_1e3": (go["H_mu"] - gy["H_mu"]) * 1e3,
        "dH_within_1e3": (go["H_w"] - gy["H_w"]) * 1e3,
        "dI_1e3": (go["I"] - gy["I"]) * 1e3,
    }


def fast_band_boot_dD_ds2(B: np.ndarray, ref: np.ndarray, yev: np.ndarray, old: np.ndarray, n_boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact BLAS-vectorized bootstrap for dD_1e4 and ds2_1e4 using multiplicity weight matrices."""
    rng = np.random.default_rng(seed)
    B_ref, B_y, B_o = B[ref], B[yev], B[old]
    B2_y, B2_o = B_y * B_y, B_o * B_o
    nr, ny, no = len(ref), len(yev), len(old)

    def make_w(n_g: int) -> np.ndarray:
        draws = rng.integers(0, n_g, size=(n_boot, n_g))
        W = np.zeros((n_boot, n_g), dtype=np.float64)
        for r in range(n_boot):
            W[r] = np.bincount(draws[r], minlength=n_g) / float(n_g)
        return W

    Wr, Wy, Wo = make_w(nr), make_w(ny), make_w(no)
    dD_out = np.empty(n_boot, dtype=np.float64)
    ds2_out = np.empty(n_boot, dtype=np.float64)
    chunk = 50
    for s in range(0, n_boot, chunk):
        e = min(s + chunk, n_boot)
        Q = Wr[s:e] @ B_ref
        MY = Wy[s:e] @ B_y
        MO = Wo[s:e] @ B_o
        NY = np.mean((Wy[s:e] @ B2_y) - MY * MY, axis=1)
        NO = np.mean((Wo[s:e] @ B2_o) - MO * MO, axis=1)
        s2Y = NY * (ny / (ny - 1.0))
        s2O = NO * (no / (no - 1.0))
        DY = np.mean((MY - Q) ** 2, axis=1) + NY
        DO = np.mean((MO - Q) ** 2, axis=1) + NO
        dD_out[s:e] = (DO - DY) * 1e4
        ds2_out[s:e] = (s2O - s2Y) * 1e4
    return dD_out, ds2_out


def directional_stats_from_indices(B: np.ndarray, age: np.ndarray, ref_idx: np.ndarray, slope_idx: np.ndarray) -> dict:
    q = B[ref_idx].mean(axis=0)
    bidx = np.clip((q / W).astype(np.int64), 0, NB - 1)
    cnt = np.bincount(bidx, minlength=NB).astype(np.float64)
    c = (np.arange(NB) + 0.5) * W
    ok = cnt >= 100
    wl = np.flatnonzero((c >= 0.05 - 1e-9) & (c <= 0.45 + 1e-9) & ok)
    wh = np.flatnonzero((c >= 0.55 - 1e-9) & (c <= 0.95 + 1e-9) & ok)

    a = age[slope_idx] / 10.0
    a = a - a.mean()
    denom = float(a @ a)
    if denom <= 0:
        return dict(fgl=np.nan, fgh=np.nan, gain=np.nan, peak_gain=np.nan, zero_q=np.nan)
    Y = B[slope_idx]
    Y = Y - Y.mean(axis=0)
    sl = (a @ Y) / denom

    tot = np.bincount(bidx, weights=sl, minlength=NB)
    pos = np.bincount(bidx, weights=(sl > 0).astype(np.float64), minlength=NB)
    with np.errstate(invalid="ignore", divide="ignore"):
        m_bin = tot / cnt
        f_bin = pos / cnt
    fgl = float(np.mean(f_bin[wl])) if len(wl) else np.nan
    fgh = float(np.mean(f_bin[wh])) if len(wh) else np.nan
    gain = float(np.mean(m_bin[wl])) if len(wl) else np.nan
    below = ok & (c < 0.5)
    pg = float(np.max(m_bin[below])) if below.any() else np.nan
    ok_idx = np.flatnonzero(ok & (c >= 0.05) & (c <= 0.95))
    zq = np.nan
    for i in range(len(ok_idx) - 1):
        i0, i1 = ok_idx[i], ok_idx[i + 1]
        if m_bin[i0] > 0 and m_bin[i1] <= 0:
            zq = float(c[i0] + (c[i1] - c[i0]) * (m_bin[i0] / (m_bin[i0] - m_bin[i1])))
            break
    return dict(fgl=fgl, fgh=fgh, gain=gain, peak_gain=pg, zero_q=zq)


def directional_contrast_resampling(
    B_a: np.ndarray, age_a: np.ndarray, did_a: np.ndarray,
    B_b: np.ndarray, age_b: np.ndarray, did_b: np.ndarray,
    *,
    qhalf: bool = False,
    n_boot: int = 400,
    seed: int = 20261228,
) -> dict:
    """Shared-donor paired cluster bootstrap when donors overlap; strictly independent bootstrap when disjoint."""
    ref_a, _, _, rest_a = tertile_split(age_a)
    ref_b, _, _, rest_b = tertile_split(age_b)
    if qhalf:
        ref_a = ref_a[0::2]
        ref_b = ref_b[0::2]

    def prep_fixed(B, age, ref, rest, did):
        q = B[ref].mean(axis=0)
        bidx = np.clip((q / W).astype(np.int64), 0, NB - 1)
        cnt = np.bincount(bidx, minlength=NB).astype(np.float64)
        c = (np.arange(NB) + 0.5) * W
        ok = cnt >= 100
        wl = np.flatnonzero((c >= 0.05 - 1e-9) & (c <= 0.45 + 1e-9) & ok)
        below = ok & (c < 0.5)
        dmap = {}
        for idx in rest:
            dmap.setdefault(str(did[idx]), []).append(int(idx))
        pt = directional_stats_from_indices(B, age, ref, rest)
        return dict(B=B, age=age, bidx=bidx, cnt=cnt, wl=wl, below=below, dmap=dmap, rest=rest, pt=pt)

    pa = prep_fixed(B_a, age_a, ref_a, rest_a, did_a)
    pb = prep_fixed(B_b, age_b, ref_b, rest_b, did_b)
    sa, sb = set(pa["dmap"].keys()), set(pb["dmap"].keys())
    shared = sorted(sa & sb)
    union = sorted(sa | sb)

    def eval_sub_batch(p, idx_list: list[np.ndarray]) -> dict[str, np.ndarray]:
        """Exact BLAS-vectorized slope evaluation over a batch of bootstrap index arrays."""
        n_b = len(idx_list)
        out_m = {m: np.full(n_b, np.nan, dtype=np.float64) for m in ("fgl", "peak_gain", "gain")}
        B_rest = p["B"][p["rest"]]
        a_rest = p["age"][p["rest"]] / 10.0
        pos_map = {int(orig): i for i, orig in enumerate(p["rest"])}
        n_r = len(p["rest"])
        U = np.zeros((n_b, n_r), dtype=np.float64)
        valid = np.zeros(n_b, dtype=bool)
        for r, keep_idx in enumerate(idx_list):
            if len(keep_idx) < 5:
                continue
            loc = np.array([pos_map[int(k)] for k in keep_idx], dtype=np.int64)
            w = np.bincount(loc, minlength=n_r).astype(np.float64)
            sw = w.sum()
            abar = float((w @ a_rest) / sw)
            da = a_rest - abar
            denom = float(w @ (da * da))
            if denom <= 0:
                continue
            U[r] = (w * da) / denom
            valid[r] = True
        v_idx = np.flatnonzero(valid)
        bidx = p["bidx"]
        cnt = p["cnt"]
        wl = p["wl"]
        below = p["below"]
        chunk = 40
        for s in range(0, len(v_idx), chunk):
            sl_idx = v_idx[s:s + chunk]
            SL = U[sl_idx] @ B_rest  # (chunk, M) exact OLS slopes!
            for j, r in enumerate(sl_idx):
                sl = SL[j]
                tot = np.bincount(bidx, weights=sl, minlength=NB)
                pos = np.bincount(bidx, weights=(sl > 0).astype(np.float64), minlength=NB)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mb = tot / cnt
                    fb = pos / cnt
                if len(wl):
                    out_m["fgl"][r] = float(np.mean(fb[wl]))
                    out_m["gain"][r] = float(np.mean(mb[wl]))
                if below.any():
                    out_m["peak_gain"][r] = float(np.max(mb[below]))
        return out_m

    rng = np.random.default_rng(seed)
    ka_list, kb_list = [], []
    if len(shared) > 0:
        inference_mode = "paired_donor_cluster"
        n_cl = len(union)
        for _ in range(n_boot):
            draw = rng.integers(0, n_cl, size=n_cl)
            ka, kb = [], []
            for ci in draw:
                d = union[ci]
                if d in pa["dmap"]:
                    ka.extend(pa["dmap"][d])
                if d in pb["dmap"]:
                    kb.extend(pb["dmap"][d])
            ka_list.append(np.asarray(ka, dtype=np.int64))
            kb_list.append(np.asarray(kb, dtype=np.int64))
    else:
        inference_mode = "independent"
        for _ in range(n_boot):
            ka_list.append(rng.choice(pa["rest"], size=len(pa["rest"]), replace=True))
            kb_list.append(rng.choice(pb["rest"], size=len(pb["rest"]), replace=True))
    ra = eval_sub_batch(pa, ka_list)
    rb = eval_sub_batch(pb, kb_list)

    out = {
        "inference_mode": inference_mode,
        "n_a": len(sa),
        "n_b": len(sb),
        "n_shared_slope": len(shared),
        "val_a": pa["pt"],
        "val_b": pb["pt"],
    }
    for m in ("fgl", "peak_gain", "gain"):
        out[m] = paired_cluster_contrast_from_replicates(pa["pt"][m], pb["pt"][m], ra[m], rb[m], method="bootstrap")
    return out


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Probe masks & probe type annotations
    z450 = pd.read_csv(DATA_ROOT / "annotations/infinium/HM450.hg38.mask.tsv.gz", sep="\t", usecols=["Probe_ID", "M_general"])
    zepic = pd.read_csv(DATA_ROOT / "annotations/infinium/EPIC.hg38.mask.tsv.gz", sep="\t", usecols=["Probe_ID", "M_general"])
    bad450 = set(z450.loc[z450["M_general"].astype(str).str.upper() == "TRUE", "Probe_ID"])
    badepic = set(zepic.loc[zepic["M_general"].astype(str).str.upper() == "TRUE", "Probe_ID"])
    bad_all = bad450 | badepic

    man450 = pd.read_csv(DATA_ROOT / "prc2_identity/zhou/HM450.hg38.manifest.tsv.gz", sep="\t", usecols=["Probe_ID", "type"], dtype=str).drop_duplicates("Probe_ID").set_index("Probe_ID")["type"].to_dict()
    manepic = pd.read_csv(DATA_ROOT / "prc2_identity/zhou/EPIC.hg38.manifest.tsv.gz", sep="\t", usecols=["Probe_ID", "type"], dtype=str).drop_duplicates("Probe_ID").set_index("Probe_ID")["type"].to_dict()
    ptype_map = {**manepic, **man450}

    remc450 = pd.read_csv(DATA_ROOT / "prc2_identity/zhou/HM450.hg19.REMC.chromHMM.tsv.gz", sep="\t", usecols=["probeID", "E003", "E008"], dtype=str).drop_duplicates("probeID").set_index("probeID")
    biv_esc = set(remc450.index[remc450["E003"].isin(["10_TssBiv", "11_BivFlnk", "12_EnhBiv"]) | remc450["E008"].isin(["10_TssBiv", "11_BivFlnk", "12_EnhBiv"])])
    prc2_esc = set(remc450.index[remc450["E003"].isin(["13_ReprPC", "14_ReprPCWk"]) | remc450["E008"].isin(["13_ReprPC", "14_ReprPCWk"])])
    hannum = set(pd.read_csv(DATA_ROOT / "annotations/clocks/Hannum.csv").iloc[:, 0].astype(str))
    horvath = set(pd.read_csv(DATA_ROOT / "annotations/clocks/Horvath1.csv").iloc[:, 0].astype(str))

    # =========================================================================
    # PART 1: SECTION 15 — GSE222595 450K (DISCOVERY) vs EPIC (REPLICATION) AUDIT
    # =========================================================================
    print("=== Section 15: GSE222595 450K Discovery vs EPIC Replication Cross-Platform Validation ===", flush=True)
    cp_rows = []
    cohort_comp_rows = []
    for tissue in ("SubQ", "Visc"):
        B4, age4, pr4, did4, s4 = load_clean_pop("GSE222595", f"{tissue}_450K", bad_all)
        BE, ageE, prE, didE, sE = load_clean_pop("GSE222595", f"{tissue}_EPIC", bad_all)

        # Verify cohort independence (0 shared donors across 450K discovery vs EPIC replication)
        shared_gsm = set(s4["gsm"]) & set(sE["gsm"])
        shared_title = set(s4["title"]) & set(sE["title"])
        shared_cpgs = np.intersect1d(pr4, prE)
        pos4 = pd.Series(np.arange(len(pr4)), index=pr4).loc[shared_cpgs].to_numpy()
        posE = pd.Series(np.arange(len(prE)), index=prE).loc[shared_cpgs].to_numpy()
        B4_s = B4[:, pos4]
        BE_s = BE[:, posE]
        sh_idx = pd.Index(shared_cpgs)
        epic_only_mask = ~pd.Index(prE).isin(sh_idx)
        BE_only = BE[:, epic_only_mask]

        ref4, yev4, old4, rest4 = tertile_split(age4)
        refE, yevE, oldE, restE = tertile_split(ageE)

        # Compare cohort demographics & CpG mean methylation profiles across the two platforms
        mu4 = B4_s.mean(axis=0)
        muE = BE_s.mean(axis=0)
        r_site_mean = float(stats.pearsonr(mu4, muE)[0])
        mae_site_mean = float(np.mean(np.abs(muE - mu4)))
        bias_site_mean = float(np.mean(muE - mu4))
        cohort_comp_rows.append({
            "tissue": tissue,
            "n_450k_discovery": len(age4),
            "n_epic_replication": len(ageE),
            "shared_donors_across_platforms": len(shared_title),
            "age_range_450k": f"{age4.min():.1f}-{age4.max():.1f}",
            "age_span_old_minus_young_450k": float(age4[old4].mean() - age4[yev4].mean()),
            "age_range_epic": f"{ageE.min():.1f}-{ageE.max():.1f}",
            "age_span_old_minus_young_epic": float(ageE[oldE].mean() - ageE[yevE].mean()),
            "frac_female_450k": float((s4["Sex"] == "F").mean()),
            "frac_female_epic": float((sE["Sex"] == "F").mean()),
            "frac_obese_450k": float((s4["obesity_group"] != "control").mean()),
            "frac_obese_epic": float((sE["obesity_group"] != "control").mean()),
            "n_450k_native_cpgs": len(pr4),
            "n_epic_native_cpgs": len(prE),
            "n_shared_450k_epic_cpgs": len(shared_cpgs),
            "n_epic_only_cpgs": int(epic_only_mask.sum()),
            "site_mean_pearson_r_shared": r_site_mean,
            "site_mean_mae_shared": mae_site_mean,
            "site_mean_bias_EPIC_minus_450K": bias_site_mean,
            "cross_donor_var_ratio_EPIC_over_450K_young": float(BE_s[yevE].var(axis=0, ddof=1).mean() / B4_s[yev4].var(axis=0, ddof=1).mean()),
            "cross_donor_var_ratio_EPIC_over_450K_old": float(BE_s[oldE].var(axis=0, ddof=1).mean() / B4_s[old4].var(axis=0, ddof=1).mean()),
        })

        # Compare native vs shared 450K∩EPIC vs EPIC-only vs Type I vs Type II vs functional regions
        pt_s = np.array([ptype_map.get(p, "NA") for p in shared_cpgs])
        m_prc2 = sh_idx.isin(prc2_esc)
        m_biv = sh_idx.isin(biv_esc)
        m_han = sh_idx.isin(hannum)
        m_hor = sh_idx.isin(horvath)
        subsets = [
            ("native_all_probes", B4, BE, len(pr4), len(prE)),
            ("shared_450k_epic", B4_s, BE_s, len(shared_cpgs), len(shared_cpgs)),
            ("epic_only_probes_vs_shared_450k", B4_s, BE_only, len(shared_cpgs), int(epic_only_mask.sum())),
            ("shared_Type_I", B4_s[:, pt_s == "I"], BE_s[:, pt_s == "I"], int((pt_s == "I").sum()), int((pt_s == "I").sum())),
            ("shared_Type_II", B4_s[:, pt_s == "II"], BE_s[:, pt_s == "II"], int((pt_s == "II").sum()), int((pt_s == "II").sum())),
            ("shared_PRC2_ESC", B4_s[:, m_prc2], BE_s[:, m_prc2], int(m_prc2.sum()), int(m_prc2.sum())),
            ("shared_BIV_ESC", B4_s[:, m_biv], BE_s[:, m_biv], int(m_biv.sum()), int(m_biv.sum())),
            ("shared_Hannum", B4_s[:, m_han], BE_s[:, m_han], int(m_han.sum()), int(m_han.sum())),
            ("shared_Horvath", B4_s[:, m_hor], BE_s[:, m_hor], int(m_hor.sum()), int(m_hor.sum())),
        ]
        for sname, m4, mE, n4, nE in subsets:
            bm4 = band_metrics(m4, ref4, yev4, old4)
            bmE = band_metrics(mE, refE, yevE, oldE)
            ds4 = directional_stats_from_indices(m4, age4, ref4, rest4) if n4 >= 2000 else {}
            dsE = directional_stats_from_indices(mE, ageE, refE, restE) if nE >= 2000 else {}
            # Exact BLAS-vectorized independent donor bootstrap for EPIC - 450K difference
            dD4_b, ds24_b = fast_band_boot_dD_ds2(m4, ref4, yev4, old4, 250, 20261228)
            dDE_b, ds2E_b = fast_band_boot_dD_ds2(mE, refE, yevE, oldE, 250, 20261229)
            diffs_ds2 = ds2E_b - ds24_b
            diffs_dD = dDE_b - dD4_b
            cp_rows.append({
                "tissue": tissue, "subset": sname, "n_450k": len(age4), "n_epic": len(ageE),
                "n_cpg_450k": n4, "n_cpg_epic": nE,
                "s2_y_450k_1e4": bm4["s2_young_1e4"], "s2_o_450k_1e4": bm4["s2_old_1e4"],
                "s2_y_epic_1e4": bmE["s2_young_1e4"], "s2_o_epic_1e4": bmE["s2_old_1e4"],
                "dD_450k_1e4": bm4["dD_1e4"], "dD_epic_1e4": bmE["dD_1e4"],
                "dD_diff_ci_lo": float(np.quantile(diffs_dD, 0.025)), "dD_diff_ci_hi": float(np.quantile(diffs_dD, 0.975)),
                "dBc_450k_1e4": bm4["dBc_1e4"], "dBc_epic_1e4": bmE["dBc_1e4"],
                "ds2_450k_1e4": bm4["ds2_1e4"], "ds2_epic_1e4": bmE["ds2_1e4"],
                "ds2_diff_ci_lo": float(np.quantile(diffs_ds2, 0.025)), "ds2_diff_ci_hi": float(np.quantile(diffs_ds2, 0.975)),
                "L_D_450k_dB": bm4["L_D_dB"], "L_D_epic_dB": bmE["L_D_dB"],
                "dH_within_450k_1e3": bm4["dH_within_1e3"], "dH_within_epic_1e3": bmE["dH_within_1e3"],
                "dI_450k_1e3": bm4["dI_1e3"], "dI_epic_1e3": bmE["dI_1e3"],
                "fgl_450k": ds4.get("fgl", np.nan), "fgl_epic": dsE.get("fgl", np.nan),
                "peak_gain_450k": ds4.get("peak_gain", np.nan), "peak_gain_epic": dsE.get("peak_gain", np.nan),
                "zero_q_450k": ds4.get("zero_q", np.nan), "zero_q_epic": dsE.get("zero_q", np.nan),
            })
            print(
                f"  {tissue} {sname:30s}: ds2 450K={bm4['ds2_1e4']:+6.2f} vs EPIC={bmE['ds2_1e4']:+6.2f} "
                f"| dBc 450K={bm4['dBc_1e4']:+5.2f} vs EPIC={bmE['dBc_1e4']:+5.2f} "
                f"| FGL {ds4.get('fgl', np.nan):.3f} vs {dsE.get('fgl', np.nan):.3f}",
                flush=True,
            )

    pd.DataFrame(cohort_comp_rows).to_csv(OUT_DIR / "gse222595_cohort_and_platform_comparison.csv", index=False)
    pd.DataFrame(cp_rows).to_csv(OUT_DIR / "gse222595_cross_platform_validation.csv", index=False)

    # =========================================================================
    # PART 2: SECTION 17 — SHARED-DONOR DIRECTIONAL CONTRASTS + CHEMISTRY + COMMON CPGS
    # =========================================================================
    print("\n=== Section 17: Shared-Donor Paired Directional Patterns Validation ===", flush=True)
    pops = {}
    for ds_id, pop in [
        ("GSE131989", "CD14"), ("GSE131989", "CD4Nv"), ("GSE131989", "CD4Mem"), ("GSE131989", "CD19"),
        ("GSE87640", "CD14"), ("GSE87640", "CD4"), ("GSE87640", "CD8"),
        ("GSE222595", "SubQ_450K"), ("GSE222595", "SubQ_EPIC"), ("GSE222595", "Visc_450K"), ("GSE222595", "Visc_EPIC"),
    ]:
        pops[(ds_id, pop)] = load_clean_pop(ds_id, pop, bad_all)

    common_all = None
    for _, _, pr, _, _ in pops.values():
        common_all = pr if common_all is None else np.intersect1d(common_all, pr)
    print(f"Common 450K∩EPIC probe universe across all 11 directional populations: {len(common_all):,}", flush=True)

    contrast_specs = [
        ("PRIMARY", "GSE131989", "CD14", "CD4Nv"),
        ("PRIMARY", "GSE87640", "CD14", "CD4"),
        ("DUPLICATE", "GSE131989", "CD14", "CD4Mem"),
        ("DUPLICATE", "GSE87640", "CD14", "CD8"),
        ("NEG_CTRL", "GSE131989", "CD4Mem", "CD4Nv"),
        ("NEG_CTRL", "GSE87640", "CD4", "CD8"),
        ("SECONDARY", "GSE131989", "CD14", "CD19"),
        ("PLATFORM_INDEP", "GSE222595", "SubQ_450K", "SubQ_EPIC"),
        ("PLATFORM_INDEP", "GSE222595", "Visc_450K", "Visc_EPIC"),
    ]

    dir_rows = []
    for block, ds_id, pop_a, pop_b in contrast_specs:
        Ba, aa, pra, da, _ = pops[(ds_id, pop_a)]
        Bb, ab, prb, db, _ = pops[(ds_id, pop_b)]
        pa_com = pd.Series(np.arange(len(pra)), index=pra).loc[common_all].to_numpy()
        pb_com = pd.Series(np.arange(len(prb)), index=prb).loc[common_all].to_numpy()
        pt_com = np.array([ptype_map.get(p, "NA") for p in common_all])

        modes = [
            ("native", Ba, Bb, False),
            ("common_450k_epic", Ba[:, pa_com], Bb[:, pb_com], False),
            ("common_450k_epic_qhalf", Ba[:, pa_com], Bb[:, pb_com], True),
            ("common_Type_I", Ba[:, pa_com[pt_com == "I"]], Bb[:, pb_com[pt_com == "I"]], False),
            ("common_Type_II", Ba[:, pa_com[pt_com == "II"]], Bb[:, pb_com[pt_com == "II"]], False),
        ]
        for mname, mA, mB, qh in modes:
            res = directional_contrast_resampling(mA, aa, da, mB, ab, db, qhalf=qh, n_boot=400, seed=20261228)
            for met in ("fgl", "peak_gain", "gain"):
                r = res[met]
                # Use paired SE/z when donors are shared, independent SE/z when disjoint!
                use_se = r["se_paired"] if res["inference_mode"] == "paired_donor_cluster" else r["se_indep"]
                use_z = r["z_paired"] if res["inference_mode"] == "paired_donor_cluster" else r["z_indep"]
                dir_rows.append({
                    "block": block, "dataset": ds_id, "pop_a": pop_a, "pop_b": pop_b, "probe_set": mname,
                    "inference_mode": res["inference_mode"],
                    "n_a": res["n_a"], "n_b": res["n_b"], "n_shared_slope": res["n_shared_slope"],
                    "metric": met,
                    "val_a": res["val_a"][met], "val_b": res["val_b"][met],
                    "diff": r["diff"], "se_primary": use_se, "se_paired": r["se_paired"], "se_indep": r["se_indep"],
                    "se_ratio_paired_over_indep": float(r["se_paired"] / r["se_indep"]) if r["se_indep"] > 0 else np.nan,
                    "corr_ab": r["corr_ab"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                    "z_primary": use_z, "z_paired": r["z_paired"], "z_indep": r["z_indep"],
                })
            if mname in ("native", "common_450k_epic", "common_Type_I", "common_Type_II"):
                rf = res["fgl"]
                rp = res["peak_gain"]
                print(
                    f"  {block:14s} {ds_id} {pop_a:>9s} vs {pop_b:>9s} [{mname:16s}] {res['inference_mode'][:5]} sh={res['n_shared_slope']:2d} | "
                    f"FGL diff={rf['diff']:+.3f} (z_p={rf['z_paired']:+.2f}, z_i={rf['z_indep']:+.2f}, r={rf['corr_ab']:+.2f}) | "
                    f"peak={rp['diff']*1e3:+.2f}e-3 (z_p={rp['z_paired']:+.2f}, z_i={rp['z_indep']:+.2f})",
                    flush=True,
                )

    dir_df = pd.DataFrame(dir_rows)
    dir_df.to_csv(OUT_DIR / "directional_shared_donor_and_chemistry.csv", index=False)

    # Pooled fixed-effect across the two independent PRIMARY contrasts (GSE131989 CD4Nv-CD14 & GSE87640 CD4-CD14)
    pooled_summary = {}
    for mname in ("native", "common_450k_epic", "common_450k_epic_qhalf", "common_Type_I", "common_Type_II"):
        sub = dir_df[(dir_df["block"] == "PRIMARY") & (dir_df["probe_set"] == mname) & (dir_df["metric"] == "fgl")]
        w_p = 1.0 / (sub["se_primary"].to_numpy() ** 2)
        d_v = sub["diff"].to_numpy()
        p_est = float((w_p * d_v).sum() / w_p.sum())
        p_se = float(1.0 / np.sqrt(w_p.sum()))
        pooled_summary[mname] = {
            "pooled_fgl_diff": p_est,
            "pooled_se_paired": p_se,
            "ci_low": p_est - 1.96 * p_se,
            "ci_high": p_est + 1.96 * p_se,
            "z_paired": p_est / p_se,
        }

    master = {
        "elapsed_s": round(time.time() - t0, 2),
        "n_common_450k_epic_probes": int(len(common_all)),
        "gse222595_cohort_and_platform_comparison": cohort_comp_rows,
        "pooled_primary_fgl_by_probe_set": pooled_summary,
    }
    (OUT_DIR / "cross_platform_and_directional_summary.json").write_text(json.dumps(master, indent=2) + "\n")
    print("\n=== CROSS-PLATFORM & DIRECTIONAL SUMMARY ===")
    print(json.dumps(master, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

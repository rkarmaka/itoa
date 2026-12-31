"""I/O helpers: cohort tables and beta matrices for a set of probes (float64 on return)."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

import common as C
from itoa.io.mesa import load_beta_cache


@lru_cache(maxsize=None)
def caches():
    out = dict(mono=load_beta_cache(C.MONO_CACHE), cd4=load_beta_cache(C.CD4_CACHE))
    if (C.MONO_RAWBETA / "beta.npy").exists():
        out["mono_raw"] = dict(beta=np.load(C.MONO_RAWBETA / "beta.npy", mmap_mode="r"),
                               probe_ids=np.load(C.MONO_RAWBETA / "probe_ids.npy"), samples=np.load(C.MONO_RAWBETA / "samples.npy"))
        out["cd4_raw"] = dict(beta=np.load(C.CD4_RAWBETA / "beta.npy", mmap_mode="r"),
                              probe_ids=np.load(C.CD4_RAWBETA / "probe_ids.npy"), samples=np.load(C.CD4_RAWBETA / "samples.npy"))
    return out


@lru_cache(maxsize=None)
def row_index(key: str) -> dict:
    return {p: i for i, p in enumerate(caches()[key]["probe_ids"].astype(str))}


def panels() -> dict[str, list[str]]:
    return json.loads((C.REF / "panels.json").read_text())


def metadata() -> pd.DataFrame:
    return pd.read_csv(C.META / "sample_metadata_harmonized_with_ids.csv", dtype={"participant": str})


def matched() -> pd.DataFrame:
    """Matched participants (verified pairs) with shared covariates; sorted by donor code."""
    p = pd.read_csv(C.META / "matched_donors_with_ids.csv", dtype={"participant": str})
    p = p[p.matched].copy()
    h = metadata()
    m = h[h.cell_type == "Monocyte"].set_index("participant"); c = h[h.cell_type == "CD4"].set_index("participant")
    p["age"] = p.age_cd4.astype(float)
    p["female"] = (p.sex_cd4 == "F").astype(float)
    p["age_band"] = c.age_band.reindex(p.participant).to_numpy()
    for col in C.CONTAM_MONO:
        p[f"mono_{col}"] = m[col].reindex(p.participant).to_numpy()
    for col in C.CONTAM_CD4:
        p[f"cd4_{col}"] = c[col].reindex(p.participant).to_numpy()
    p["racegendersite"] = c.racegendersite.reindex(p.participant).to_numpy()
    return p.sort_values("donor_code").reset_index(drop=True)


def all_pairs() -> pd.DataFrame:
    """All 214 claimed pairs that are eligible (sensitivity: matching rule not applied)."""
    p = pd.read_csv(C.META / "matched_donors_with_ids.csv", dtype={"participant": str})
    p = p[p.eligible_both].copy()
    p["age"] = p.age_cd4.astype(float); p["female"] = (p.sex_cd4 == "F").astype(float)
    return p.sort_values("donor_code").reset_index(drop=True)


def monocytes() -> pd.DataFrame:
    h = metadata()
    m = h[(h.cell_type == "Monocyte") & h.eligible].copy()
    m["age"] = m.age_recorded.astype(float); m["female"] = (m.sex_inferred == "F").astype(float)
    return m.sort_values("donor_code").reset_index(drop=True)


def cd4_all() -> pd.DataFrame:
    h = metadata()
    m = h[(h.cell_type == "CD4") & h.eligible].copy()
    m["age"] = m.age_recorded.astype(float); m["female"] = (m.sex_inferred == "F").astype(float)
    return m.sort_values("donor_code").reset_index(drop=True)


def betas(key: str, participants, probes) -> np.ndarray:
    """participants x probes float64 matrix from cache ``key`` (mono, cd4, mono_raw, cd4_raw)."""
    c = caches()[key]
    col = {s: i for i, s in enumerate(c["samples"].astype(str))}
    ri = row_index(key)
    rows = np.array([ri[p] for p in probes])
    cols = np.array([col[str(p)] for p in participants])
    order = np.argsort(rows)
    blk = np.asarray(c["beta"][rows[order]], dtype=np.float64)[:, cols]
    out = np.empty_like(blk); out[order] = blk
    if not np.isfinite(out).all():
        raise ValueError(f"non-finite beta in {key}")
    return out.T


def covariates(df: pd.DataFrame, cell: str, level: str) -> np.ndarray | None:
    """Covariate matrix for the age models: 'none', 'sex', or 'full' (sex + contamination + racegendersite)."""
    if level == "none":
        return None
    Z = [df.female.to_numpy(float)]
    if level == "full":
        cols = C.CONTAM_MONO if cell == "Monocyte" else C.CONTAM_CD4
        pref = "mono_" if cell == "Monocyte" else "cd4_"
        for c in cols:
            Z.append(df[pref + c].to_numpy(float) if pref + c in df else df[c].to_numpy(float))
        rgs = df.racegendersite.astype(int)
        levels = sorted(rgs.unique())[1:]
        Z += [(rgs == l).to_numpy(float) for l in levels]
    Z = np.column_stack(Z)
    keep = Z.std(axis=0) > 0
    return Z[:, keep]

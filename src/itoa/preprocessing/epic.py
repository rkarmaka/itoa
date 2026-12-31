"""Illumina EPIC/450k intensity processing: probe signals, beta, detection p-values and sex inference.

Definitions (per sample):
  * Type II probe: methylated M = green[A], unmethylated U = red[A].
  * Type I probe: U = channel[A], M = channel[B] in the probe's colour channel.
  * beta = M / (M + U + offset), offset 100 (Illumina convention); no background or dye correction.
  * Detection p-value (minfi ``detectionP``): negative-control intensities give, per channel, a median mu
    and MAD sigma (constant 1.4826). Type I Red: P(N(2 mu_R, 2 sigma_R) > R[A] + R[B]); Type I Green the same
    with green; Type II: P(N(mu_R + mu_G, sigma_R + sigma_G) > R[A] + G[A]).
  * Sex (minfi ``getSex``): copy number log2(M + U); predicted female when median(Y) - median(X) < -2.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

MAD_CONSTANT = 1.4826


def _lookup(address: np.ndarray, values: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """values at `wanted` addresses; NaN where an address is absent or wanted < 0."""
    order = np.argsort(address)
    sorted_address = address[order]
    pos = np.searchsorted(sorted_address, wanted)
    pos = np.clip(pos, 0, sorted_address.size - 1)
    found = (sorted_address[pos] == wanted) & (wanted >= 0)
    out = np.full(wanted.shape, np.nan, dtype=np.float64)
    out[found] = values[order][pos[found]]
    return out


def probe_signals(green: dict, red: dict, manifest: dict) -> dict[str, np.ndarray]:
    """M, U, minimum bead count and channel totals for every manifest probe (NaN where absent)."""
    if not np.array_equal(np.sort(green["address"]), np.sort(red["address"])):
        raise ValueError("Green and red IDATs list different addresses")
    a, b = manifest["address_a"], manifest["address_b"]
    design, color = manifest["design"], manifest["color"]
    g_a, g_b = _lookup(green["address"], green["mean"], a), _lookup(green["address"], green["mean"], b)
    r_a, r_b = _lookup(red["address"], red["mean"], a), _lookup(red["address"], red["mean"], b)
    n_a = _lookup(green["address"], green["n_beads"].astype(np.float64), a)
    n_b = _lookup(green["address"], green["n_beads"].astype(np.float64), b)
    type2 = design == "II"
    red1 = (design == "I") & (color == "Red")
    grn1 = (design == "I") & (color == "Grn")
    if not np.all(type2 | red1 | grn1):
        raise ValueError("Probe with unknown design or colour")
    m = np.where(type2, g_a, np.where(red1, r_b, g_b))
    u = np.where(type2, r_a, np.where(red1, r_a, g_a))
    beads = np.where(type2, n_a, np.fmin(n_a, n_b))
    beads = np.where(type2 | ~np.isnan(n_b), beads, np.nan)
    return {"m": m, "u": u, "beads": beads, "red_a": r_a, "red_b": r_b, "green_a": g_a, "green_b": g_b,
            "type2": type2, "red1": red1, "grn1": grn1}


def beta(m: np.ndarray, u: np.ndarray, offset: float = 100.0) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    return m / (m + u + offset)


def negative_control_stats(green: dict, red: dict, negative_addresses: np.ndarray) -> dict[str, float]:
    g = _lookup(green["address"], green["mean"], negative_addresses)
    r = _lookup(red["address"], red["mean"], negative_addresses)
    g, r = g[np.isfinite(g)], r[np.isfinite(r)]
    if g.size < 10 or r.size < 10:
        raise ValueError("Too few negative-control probes found")
    return {"green_mu": float(np.median(g)), "green_sd": float(MAD_CONSTANT * np.median(np.abs(g - np.median(g)))),
            "red_mu": float(np.median(r)), "red_sd": float(MAD_CONSTANT * np.median(np.abs(r - np.median(r)))),
            "n_green": int(g.size), "n_red": int(r.size)}


def detection_p(signals: dict, neg: dict) -> np.ndarray:
    """minfi detectionP ('m+u'); NaN where a probe address is absent."""
    if min(neg["red_sd"], neg["green_sd"]) <= 0:
        raise ValueError("Negative-control spread must be positive")
    p = np.full(signals["m"].shape, np.nan)
    t2, r1, g1 = signals["type2"], signals["red1"], signals["grn1"]
    p[r1] = norm.sf(signals["red_a"][r1] + signals["red_b"][r1], loc=2 * neg["red_mu"], scale=2 * neg["red_sd"])
    p[g1] = norm.sf(signals["green_a"][g1] + signals["green_b"][g1], loc=2 * neg["green_mu"], scale=2 * neg["green_sd"])
    p[t2] = norm.sf(signals["red_a"][t2] + signals["green_a"][t2], loc=neg["red_mu"] + neg["green_mu"],
                    scale=neg["red_sd"] + neg["green_sd"])
    return p


def sex_statistic(m: np.ndarray, u: np.ndarray, chrom: np.ndarray) -> dict[str, float]:
    """minfi getSex inputs: median log2(M + U) over chrX and chrY probes and their difference."""
    with np.errstate(divide="ignore", invalid="ignore"):
        cn = np.log2(np.asarray(m, dtype=np.float64) + np.asarray(u, dtype=np.float64))
    x = cn[(chrom == "X") & np.isfinite(cn)]
    y = cn[(chrom == "Y") & np.isfinite(cn)]
    if x.size == 0 or y.size == 0:
        raise ValueError("No X or Y probes")
    x_med, y_med = float(np.median(x)), float(np.median(y))
    return {"x_median": x_med, "y_median": y_med, "y_minus_x": y_med - x_med}


def predicted_sex(y_minus_x: float, cutoff: float = -2.0) -> str:
    return "F" if y_minus_x < cutoff else "M"

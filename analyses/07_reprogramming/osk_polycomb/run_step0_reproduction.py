"""Step 0 reproduction gate for the mouse OSK RRBS Polycomb/bivalent study.

Recomputes all genome-wide Figure 6 values from ``data/sun/RRBS_Bismark.zip`` and ``data/sun/sample_sheet.csv``
using ``src/itoa`` estimators and checks every locked value before any region download or analysis proceeds.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from itoa.io.bismark_zip import load_counts, read_sample_sheet
from itoa.provenance import sha256_file
from itoa.statistics.region_contrasts import (
    assign_q_bins,
    evaluate_animal_contrasts,
    group_quadratic_summary,
    per_animal_quadratic,
    q_bin_metadata,
    reference_profile,
    systematic_share,
)

ROLES = {
    "R": ["YR1-C", "YR2-C"],
    "Y": ["Y1-C", "Y2-C", "Y3-C"],
    "A": ["O1-C", "O2-C", "O3-C", "O4-C"],
    "T": ["O1-D", "O2-D", "O3-D", "O4-D"],
    "YT": ["Y1-D", "Y2-D", "Y3-D"],
    "excluded": ["YR1-D*", "YR2-D*", "O5-D*"],
}

OLD_PAIRS = [("O1-C", "O1-D"), ("O2-C", "O2-D"), ("O3-C", "O3-D"), ("O4-C", "O4-D")]
YOUNG_PAIRS = [("Y1-C", "Y1-D"), ("Y2-C", "Y2-D"), ("Y3-C", "Y3-D")]

EXPECTED_UNIVERSE = 1_861_550
EXPECTED_GATES = {
    "age_dB": (4.72, 2.42, 7.02),          # (delta, ci_low, ci_high), 2 decimals
    "osk_old_dB": (-1.10, -2.01, -0.18),   # (delta, ci_low, ci_high), 2 decimals
    "sys_share_age_pct": 75.0,             # rounded to integer percent
    "sys_share_osk_pct": 84.0,             # rounded to integer percent
    "max_fine_bin_age_pp": 3.24,           # percentage points, 2 decimals
    "max_fine_bin_label": "0.25–0.30",
}


def resolve_sample_indices(sheet: pd.DataFrame) -> dict:
    id_to_idx = {sid: i for i, sid in enumerate(sheet["sample_id"].tolist())}
    expected_all = set(sum(ROLES.values(), []))
    if set(id_to_idx) != expected_all:
        raise ValueError(f"Sample IDs mismatch: got {sorted(id_to_idx)}, expected {sorted(expected_all)}")
    return {
        "id_to_idx": id_to_idx,
        "R": [id_to_idx[s] for s in ROLES["R"]],
        "Y": [id_to_idx[s] for s in ROLES["Y"]],
        "A": [id_to_idx[s] for s in ROLES["A"]],
        "T": [id_to_idx[s] for s in ROLES["T"]],
        "YT": [id_to_idx[s] for s in ROLES["YT"]],
        "old_pairs": [(id_to_idx[c], id_to_idx[t]) for c, t in OLD_PAIRS],
        "young_pairs": [(id_to_idx[c], id_to_idx[t]) for c, t in YOUNG_PAIRS],
    }


def run_step0(
    zip_path: Path,
    sheet_path: Path,
    cache_path: Path,
    out_dir: Path,
    prior_framework_dir: Path | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = read_sample_sheet(sheet_path)
    idx = resolve_sample_indices(sheet)

    k, n, positions, qc = load_counts(zip_path, sheet, cache=cache_path, min_coverage=10)
    n_cpg = int(len(positions))

    q, sd_ref, v_ref_sq = reference_profile(k, n, idx["R"])

    # 1. Genome-wide per-animal quadratic metrics and contrasts
    animal = per_animal_quadratic(k, n, idx["R"], idx["Y"], q_all=q, v_ref_sq_all=v_ref_sq)
    contrasts_dB = {
        c["contrast"]: c
        for c in evaluate_animal_contrasts(
            animal["L_Dc_dB_vs_young"], idx["Y"], idx["A"], idx["old_pairs"], idx["young_pairs"]
        )
    }
    contrasts_Dc = {
        c["contrast"]: c
        for c in evaluate_animal_contrasts(
            animal["D_c"], idx["Y"], idx["A"], idx["old_pairs"], idx["young_pairs"]
        )
    }
    contrasts_shift = {
        c["contrast"]: c
        for c in evaluate_animal_contrasts(
            animal["shift"], idx["Y"], idx["A"], idx["old_pairs"], idx["young_pairs"]
        )
    }

    # 2. Genome-wide group quadratic (B_c, N_c, systematic share)
    groups = {
        g: group_quadratic_summary(k, n, idx[g], idx["R"])
        for g in ("Y", "YT", "A", "T")
    }
    dBc_age = groups["A"]["B_c"] - groups["Y"]["B_c"]
    dNc_age = groups["A"]["N_c"] - groups["Y"]["N_c"]
    sys_age = systematic_share(dBc_age, dNc_age)

    dBc_osk = groups["T"]["B_c"] - groups["A"]["B_c"]
    dNc_osk = groups["T"]["N_c"] - groups["A"]["N_c"]
    sys_osk = systematic_share(dBc_osk, dNc_osk)

    # 3. 22 fine q bins (q=0, 20 x 0.05 interior, q=1)
    q_bins = assign_q_bins(q, n_interior=20)
    bin_meta = q_bin_metadata(n_interior=20)
    fine_rows = []
    # Compute per-animal shift in every bin cleanly in float64
    p_all = k.astype(np.float64) / n.astype(np.float64)
    diff_all = p_all - q[None, :]
    for b in bin_meta:
        b_id = b["bin"]
        mask = q_bins == b_id
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        bin_shifts = diff_all[:, mask].mean(axis=1, dtype=np.float64)
        for c in evaluate_animal_contrasts(bin_shifts, idx["Y"], idx["A"], idx["old_pairs"], idx["young_pairs"]):
            fine_rows.append({
                "bin": b_id,
                "bin_label": b["bin_label"],
                "q_mid": b["q_mid"],
                "n_cpg": cnt,
                "metric": "shift",
                **c,
            })
    fine_df = pd.DataFrame(fine_rows)
    age_interior = fine_df[(fine_df["contrast"] == "age") & (fine_df["bin"].between(1, 20))]
    best_row = age_interior.loc[age_interior["delta"].idxmax()]
    max_fine_age_pp = float(best_row["delta"] * 100.0)
    max_fine_bin_label = str(best_row["bin_label"])

    # Gate checks (exact rounding tolerance)
    age_dB = contrasts_dB["age"]
    osk_dB = contrasts_dB["osk_old"]
    checks = {
        "universe_count": {
            "observed": n_cpg,
            "expected": EXPECTED_UNIVERSE,
            "passed": n_cpg == EXPECTED_UNIVERSE,
        },
        "age_dB": {
            "observed": [age_dB["delta"], age_dB["ci_low"], age_dB["ci_high"]],
            "observed_rounded_2dp": [round(age_dB["delta"], 2), round(age_dB["ci_low"], 2), round(age_dB["ci_high"], 2)],
            "expected_2dp": list(EXPECTED_GATES["age_dB"]),
            "passed": (
                round(age_dB["delta"], 2) == EXPECTED_GATES["age_dB"][0]
                and round(age_dB["ci_low"], 2) == EXPECTED_GATES["age_dB"][1]
                and round(age_dB["ci_high"], 2) == EXPECTED_GATES["age_dB"][2]
            ),
        },
        "osk_old_dB": {
            "observed": [osk_dB["delta"], osk_dB["ci_low"], osk_dB["ci_high"]],
            "observed_rounded_2dp": [round(osk_dB["delta"], 2), round(osk_dB["ci_low"], 2), round(osk_dB["ci_high"], 2)],
            "expected_2dp": list(EXPECTED_GATES["osk_old_dB"]),
            "passed": (
                round(osk_dB["delta"], 2) == EXPECTED_GATES["osk_old_dB"][0]
                and round(osk_dB["ci_low"], 2) == EXPECTED_GATES["osk_old_dB"][1]
                and round(osk_dB["ci_high"], 2) == EXPECTED_GATES["osk_old_dB"][2]
            ),
        },
        "systematic_share_age_pct": {
            "observed": sys_age * 100.0,
            "observed_rounded_0dp": round(sys_age * 100.0),
            "expected_0dp": int(EXPECTED_GATES["sys_share_age_pct"]),
            "passed": round(sys_age * 100.0) == int(EXPECTED_GATES["sys_share_age_pct"]),
        },
        "systematic_share_osk_pct": {
            "observed": sys_osk * 100.0,
            "observed_rounded_0dp": round(sys_osk * 100.0),
            "expected_0dp": int(EXPECTED_GATES["sys_share_osk_pct"]),
            "passed": round(sys_osk * 100.0) == int(EXPECTED_GATES["sys_share_osk_pct"]),
        },
        "largest_fine_bin_age_pp": {
            "observed_pp": max_fine_age_pp,
            "observed_rounded_2dp": round(max_fine_age_pp, 2),
            "observed_bin": max_fine_bin_label,
            "expected_pp_2dp": EXPECTED_GATES["max_fine_bin_age_pp"],
            "expected_bin": EXPECTED_GATES["max_fine_bin_label"],
            "passed": (
                round(max_fine_age_pp, 2) == EXPECTED_GATES["max_fine_bin_age_pp"]
                and max_fine_bin_label == EXPECTED_GATES["max_fine_bin_label"]
            ),
        },
    }

    # Optional machine-precision comparison against saved prior tables
    prior_comparison: dict = {}
    if prior_framework_dir is not None and prior_framework_dir.exists():
        cq = pd.read_csv(prior_framework_dir / "contrasts_quadratic.csv")
        cq_all = cq[cq["stratum"] == "all"].set_index(["metric", "contrast"])
        max_abs_diff_cq = 0.0
        for mname, cdict in [("shift", contrasts_shift), ("D_c", contrasts_Dc), ("L_Dc_dB_vs_young", contrasts_dB)]:
            for cname, crow in cdict.items():
                ref_row = cq_all.loc[(mname, cname)]
                for field in ("delta", "ci_low", "ci_high"):
                    max_abs_diff_cq = max(max_abs_diff_cq, abs(float(crow[field]) - float(ref_row[field])))

        cfb = pd.read_csv(prior_framework_dir / "contrasts_fine_bins.csv")
        merged_fb = fine_df.merge(cfb, on=["bin", "contrast"], suffixes=("_new", "_ref"))
        bin_count_exact = bool((merged_fb["n_cpg_new"] == merged_fb["n_cpg_ref"]).all()) and len(merged_fb) == len(cfb)
        max_abs_diff_fb = float(
            np.max(
                np.abs(
                    merged_fb[["delta_new", "ci_low_new", "ci_high_new"]].to_numpy()
                    - merged_fb[["delta_ref", "ci_low_ref", "ci_high_ref"]].to_numpy()
                )
            )
        )
        prior_comparison = {
            "contrasts_quadratic_all_max_abs_diff": float(max_abs_diff_cq),
            "fine_bins_n_cpg_exact_match": bin_count_exact,
            "fine_bins_contrasts_max_abs_diff": float(max_abs_diff_fb),
        }

    all_passed = all(v["passed"] for v in checks.values())
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "zip_path": str(zip_path),
            "zip_sha256": sha256_file(zip_path),
            "sample_sheet_path": str(sheet_path),
            "sample_sheet_sha256": sha256_file(sheet_path),
            "minimum_coverage": 10,
            "common_autosomal_cpgs": n_cpg,
        },
        "gate_passed": all_passed,
        "checks": checks,
        "prior_table_comparison": prior_comparison,
        "genome_wide_contrasts": {
            "L_Dc_dB_vs_young": contrasts_dB,
            "D_c": contrasts_Dc,
            "shift": contrasts_shift,
        },
        "genome_wide_groups": groups,
        "systematic_shares": {
            "age": {"delta_B_c": float(dBc_age), "delta_N_c": float(dNc_age), "systematic_share": float(sys_age)},
            "osk_old": {"delta_B_c": float(dBc_osk), "delta_N_c": float(dNc_osk), "systematic_share": float(sys_osk)},
        },
    }
    out_json = out_dir / "step0_reproduction.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 0 reproduction gate for mouse OSK RRBS.")
    parser.add_argument("--zip", type=Path, default=Path("data/sun/RRBS_Bismark.zip"))
    parser.add_argument("--sheet", type=Path, default=Path("data/sun/sample_sheet.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/sun/derived/rrbs_counts_min10_current.npz"))
    parser.add_argument("--out", type=Path, default=Path("results/osk_mouse_rrbs_polycomb"))
    parser.add_argument("--prior-framework", type=Path, default=None)
    args = parser.parse_args()

    report = run_step0(args.zip, args.sheet, args.cache, args.out, args.prior_framework)
    print(json.dumps({
        "gate_passed": report["gate_passed"],
        "checks": report["checks"],
        "prior_table_comparison": report["prior_table_comparison"],
    }, indent=2))
    if not report["gate_passed"]:
        raise SystemExit("STEP 0 REPRODUCTION GATE FAILED")


if __name__ == "__main__":
    main()

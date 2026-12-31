#!/usr/bin/env python3
"""Complete independent reproduction of ALL 18 non-MESA replication studies (26 prespecified + 5 exploratory populations)
directly from raw public GEO inputs in parallel, followed by full reconciliation against the frozen 1,223-row ledger
and pre-specified vs ADR-0011 amended multiverse tallies.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PYTHON = Path(sys.executable)
DATA_ROOT = Path(os.environ.get("ITOA_DATA_ROOT", str(REPO.parent / "itoa" / "data")))
OUT_ROOT = REPO / "final_validation/validated_results/replication_studies"
LOG_DIR = REPO / "final_validation/logs/replication_studies"
LEDGER_PATH = REPO / "results/replication/replication_ledger_frozen_1223rows.csv"

STUDY_YAMLS = sorted(
    p for p in (REPO / "config/studies").glob("*.yaml")
    if p.name != "gse56046_cd14_benchmark.yaml"
)


def run_one(yaml_path: Path) -> dict:
    t0 = time.time()
    stem = yaml_path.stem
    log_path = LOG_DIR / f"{stem}.log"
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLCONFIGDIR"] = "/tmp/itoa_mplconfig"
    env["ITOA_REPO_ROOT"] = str(REPO)
    env["ITOA_DATA_ROOT"] = str(DATA_ROOT)
    env["ITOA_RESULTS_ROOT"] = str(OUT_ROOT)
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"

    cmd = [str(PYTHON), "-m", "itoa.cli", "study", "run", str(yaml_path), "--overwrite"]
    proc = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True)
    elapsed = time.time() - t0
    log_path.write_text(
        f"CMD: {' '.join(cmd)}\nRC: {proc.returncode}\nELAPSED_S: {elapsed:.2f}\n"
        f"=== STDOUT ===\n{proc.stdout}\n=== STDERR ===\n{proc.stderr}\n"
    )
    return {"study_id": stem, "rc": proc.returncode, "elapsed_s": round(elapsed, 2)}


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    print(f"Launching {len(STUDY_YAMLS)} replication studies with 8 parallel workers...", flush=True)

    run_records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(run_one, y): y.stem for y in STUDY_YAMLS}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            run_records.append(rec)
            print(f"  DONE {rec['study_id']:38s} rc={rec['rc']} ({rec['elapsed_s']:.1f}s)", flush=True)

    run_records.sort(key=lambda r: r["study_id"])
    pd.DataFrame(run_records).to_csv(OUT_ROOT / "run_status.csv", index=False)

    # Compare every single reproduced study against frozen 1,223-row ledger
    led = pd.read_csv(LEDGER_PATH)
    led_non_mesa = led[led["study_id"] != "gse56046_cd14_benchmark"].copy()

    all_repro = []
    comp_rows = []
    mismatches = []
    for rec in run_records:
        sid = rec["study_id"]
        sp = OUT_ROOT / "studies" / sid / "replication_summary.csv"
        if not sp.exists():
            comp_rows.append({"study_id": sid, "status": "MISSING_OUTPUT", "rc": rec["rc"]})
            continue
        df = pd.read_csv(sp)
        df["study_id"] = sid
        all_repro.append(df)
        sub_l = led_non_mesa[led_non_mesa["study_id"] == sid]
        m = df.merge(
            sub_l,
            on=["study_id", "population", "model", "claim", "estimand"],
            suffixes=("_repro", "_frozen"),
            how="outer",
            indicator=True,
        )
        both = m[m["_merge"] == "both"]
        est_diff = np.nanmax(np.abs(both["estimate_repro"].to_numpy(float) - both["estimate_frozen"].to_numpy(float))) if len(both) else np.nan
        lo_diff = np.nanmax(np.abs(both["ci_low_repro"].to_numpy(float) - both["ci_low_frozen"].to_numpy(float))) if len(both) else np.nan
        hi_diff = np.nanmax(np.abs(both["ci_high_repro"].to_numpy(float) - both["ci_high_frozen"].to_numpy(float))) if len(both) else np.nan
        vdiff = both[both["verdict_repro"] != both["verdict_frozen"]]
        for _, vr in vdiff.iterrows():
            mismatches.append({
                "study_id": sid,
                "population": vr["population"],
                "model": vr["model"],
                "claim": vr["claim"],
                "estimand": vr["estimand"],
                "estimate_repro": vr["estimate_repro"],
                "estimate_frozen": vr["estimate_frozen"],
                "verdict_repro": vr["verdict_repro"],
                "verdict_frozen": vr["verdict_frozen"],
            })
        comp_rows.append({
            "study_id": sid,
            "rc": rec["rc"],
            "elapsed_s": rec["elapsed_s"],
            "n_repro_rows": len(df),
            "n_frozen_rows": len(sub_l),
            "n_matched": len(both),
            "n_only_repro": int((m["_merge"] == "left_only").sum()),
            "n_only_frozen": int((m["_merge"] == "right_only").sum()),
            "max_abs_diff_est": float(est_diff) if np.isfinite(est_diff) else 0.0,
            "max_abs_diff_ci_low": float(lo_diff) if np.isfinite(lo_diff) else 0.0,
            "max_abs_diff_ci_high": float(hi_diff) if np.isfinite(hi_diff) else 0.0,
            "n_verdict_diffs": len(vdiff),
        })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_ROOT / "replication_comparison_vs_frozen.csv", index=False)
    pd.DataFrame(mismatches).to_csv(OUT_ROOT / "replication_verdict_mismatches.csv", index=False)

    repro_all = pd.concat(all_repro, ignore_index=True) if all_repro else pd.DataFrame()
    repro_all.to_csv(OUT_ROOT / "reproduced_replication_all_rows.csv", index=False)

    # Multiverse tally comparison across 26 prespecified replication populations:
    # (1) Primary ADR-0011 JBC + physical span scaling + amended C1/C5
    # (2) Legacy pre-ADR-0011 verdict_legacy (uniform linear scaling + legacy C1/C5)
    # (3) Old multinomial bootstrap (verdict_old_bootstrap)
    # (4) All-quadratic span scaling (verdict_quad_scaling)
    prespec = repro_all[(repro_all["standing"] == "prespecified_replication") & (repro_all["model"] == "primary")].copy()
    mv_rows = []
    key_claims = [
        ("G1", "dD"), ("G2/G3", "dBc"), ("G2", "ds2"), ("E1/E3", "dI"),
        ("C1", "any_category_heterogeneity"), ("C2", "hannum"), ("C2", "horvath"),
        ("C3", "prc2_esc"), ("C3", "biv_esc"), ("C3_compartment", "prc2_minus_tssa_distortion_slope"),
        ("C4", "prc2_lowq_hyper"), ("C4", "biv_lowq_hyper"),
        ("C5", "identity"), ("C5_not_stable", "identity_dBc"),
        ("C6", "tssa"), ("C6", "enh"), ("C6", "tx"),
    ]
    for claim, est in key_claims:
        sub = prespec[(prespec["claim"] == claim) & (prespec["estimand"] == est)]
        if sub.empty:
            continue
        rec = {"claim": claim, "estimand": est, "n_pops": len(sub)}
        for col_name, prefix in [
            ("verdict", "primary_adr0011"),
            ("verdict_legacy", "legacy_prespec"),
            ("verdict_old_bootstrap", "old_bootstrap"),
            ("verdict_quad_scaling", "quad_scaling"),
        ]:
            if col_name not in sub.columns:
                continue
            vals = sub[col_name].fillna("").astype(str)
            # For claims without quad scaling sensitivity, fall back to primary verdict
            if prefix == "quad_scaling":
                vals = np.where(vals == "", sub["verdict"].astype(str), vals)
                vals = pd.Series(vals)
            rec[f"{prefix}_rep"] = int((vals == "replicated").sum())
            rec[f"{prefix}_att"] = int((vals == "attenuated_or_null").sum())
            rec[f"{prefix}_con"] = int((vals == "contradicted").sum())
            rec[f"{prefix}_uni"] = int((vals == "uninformative").sum())
        mv_rows.append(rec)
    mv_df = pd.DataFrame(mv_rows)
    mv_df.to_csv(OUT_ROOT / "replication_multiverse_tallies_26pop.csv", index=False)

    summary = {
        "total_studies": len(STUDY_YAMLS),
        "n_succeeded": int(sum(1 for r in run_records if r["rc"] == 0)),
        "total_elapsed_s": round(time.time() - t_start, 2),
        "total_matched_rows_vs_frozen": int(comp_df["n_matched"].sum()),
        "total_frozen_non_mesa_rows": int(len(led_non_mesa)),
        "max_abs_diff_est_all": float(comp_df["max_abs_diff_est"].max()),
        "max_abs_diff_ci_low_all": float(comp_df["max_abs_diff_ci_low"].max()),
        "max_abs_diff_ci_high_all": float(comp_df["max_abs_diff_ci_high"].max()),
        "total_verdict_diffs_vs_frozen": int(comp_df["n_verdict_diffs"].sum()),
    }
    (OUT_ROOT / "replication_completion_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== REPLICATION COMPLETION SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print(comp_df.to_string(index=False))
    print("\n=== MULTIVERSE TALLIES (26 PRESPECIFIED POPULATIONS) ===")
    print(mv_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

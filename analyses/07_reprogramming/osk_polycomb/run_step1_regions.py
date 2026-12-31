"""Step 1: Build mouse-native (mm10) ENCODE4 Polycomb and Bivalent regions and verify coverage gate.

Outcome-blind: uses only genomic intervals, GENCODE vM25 protein-coding TSSs, and the autosomal RRBS
CpG universe positions (never reads sample methylation values or computes outcomes).
Hard stop if either primary (E14TG2a.4) category has fewer than 2,000 covered RRBS CpGs.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from itoa.io.bismark_zip import load_counts, read_sample_sheet
from itoa.io.mm10_annotations import (
    AUTOSOME_NAMES,
    read_encode_bed,
    read_gencode_protein_coding_tss_windows,
)
from itoa.provenance import sha256_file
from itoa.statistics.region_contrasts import (
    build_polycomb_and_bivalent_regions,
    positions_in_intervals,
)

ESC_LINES = {
    "E14TG2a.4": {
        "role": "primary",
        "h3k27me3_experiment": "ENCSR059MBO",
        "h3k27me3_accession": "ENCFF266LHB",
        "h3k27me3_file": "ENCFF266LHB.bed.gz",
        "h3k4me3_experiment": "ENCSR212KGS",
        "h3k4me3_accession": "ENCFF187DLC",
        "h3k4me3_file": "ENCFF187DLC.bed.gz",
    },
    "ES-Bruce4": {
        "role": "check",
        "h3k27me3_experiment": "ENCSR000CFN",
        "h3k27me3_accession": "ENCFF105NKG",
        "h3k27me3_file": "ENCFF105NKG.bed.gz",
        "h3k4me3_experiment": "ENCSR000CBG",
        "h3k4me3_accession": "ENCFF331RHM",
        "h3k4me3_file": "ENCFF331RHM.bed.gz",
    },
}

MIN_PRIMARY_COVERED_CPGS = 2000


def classify_universe_for_esc_line(
    positions: pd.DataFrame,
    h3k27me3_path: Path,
    h3k4me3_path: Path,
    tss_windows: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict]:
    """Return disjoint boolean masks over ``positions`` plus region/coverage summary metadata."""
    k27, k27_sum = read_encode_bed(h3k27me3_path)
    k4, k4_sum = read_encode_bed(h3k4me3_path)
    regions = build_polycomb_and_bivalent_regions(k27, k4, tss_windows, AUTOSOME_NAMES)

    chroms = positions["chrom"].to_numpy()
    pos = positions["pos"].to_numpy(dtype=np.int64)

    in_poly_raw = positions_in_intervals(chroms, pos, regions["polycomb"]["merged"])
    in_biv_raw = positions_in_intervals(chroms, pos, regions["bivalent"]["merged"])
    in_any_k27 = positions_in_intervals(chroms, pos, regions["all_h3k27me3"]["merged"])

    in_both = in_poly_raw & in_biv_raw
    poly_mask = in_poly_raw & ~in_both
    biv_mask = in_biv_raw & ~in_both
    control_pool_mask = ~in_any_k27
    other_k27_mask = in_any_k27 & ~poly_mask & ~biv_mask & ~in_both

    # Sanity checks: disjoint partition of the universe
    assert not (poly_mask & biv_mask).any()
    assert not (poly_mask & control_pool_mask).any()
    assert not (biv_mask & control_pool_mask).any()
    assert int(poly_mask.sum() + biv_mask.sum() + in_both.sum() + other_k27_mask.sum() + control_pool_mask.sum()) == len(positions)

    masks = {
        "polycomb": poly_mask,
        "bivalent": biv_mask,
        "both_dropped": in_both,
        "other_h3k27me3_excluded": other_k27_mask,
        "control_pool": control_pool_mask,
    }
    meta = {
        "input_peaks": {"h3k27me3": k27_sum, "h3k4me3": k4_sum},
        "regions": {
            "polycomb": {
                "n_raw_regions": regions["polycomb"]["n_raw_regions"],
                "n_merged_regions": regions["polycomb"]["n_merged_regions"],
                "total_bp": regions["polycomb"]["total_bp"],
                "covered_cpgs_pre_drop": int(in_poly_raw.sum()),
                "covered_cpgs": int(poly_mask.sum()),
            },
            "bivalent": {
                "n_raw_regions": regions["bivalent"]["n_raw_regions"],
                "n_merged_regions": regions["bivalent"]["n_merged_regions"],
                "total_bp": regions["bivalent"]["total_bp"],
                "covered_cpgs_pre_drop": int(in_biv_raw.sum()),
                "covered_cpgs": int(biv_mask.sum()),
            },
            "all_h3k27me3": {
                "n_merged_regions": regions["all_h3k27me3"]["n_merged_regions"],
                "total_bp": regions["all_h3k27me3"]["total_bp"],
                "covered_cpgs": int(in_any_k27.sum()),
            },
            "both_dropped_cpgs": int(in_both.sum()),
            "other_h3k27me3_excluded_cpgs": int(other_k27_mask.sum()),
            "control_pool_cpgs": int(control_pool_mask.sum()),
        },
    }
    return masks, meta


def run_step1(
    zip_path: Path,
    sheet_path: Path,
    cache_path: Path,
    annot_dir: Path,
    out_dir: Path,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet = read_sample_sheet(sheet_path)
    _, _, positions, _ = load_counts(zip_path, sheet, cache=cache_path, min_coverage=10)
    n_universe = int(len(positions))

    gtf_path = annot_dir / "gencode.vM25.annotation.gtf.gz"
    tss_windows, tss_summary = read_gencode_protein_coding_tss_windows(gtf_path, flank_bp=1000)

    inv_path = annot_dir / "fetch_inventory.csv"
    inventory = pd.read_csv(inv_path).to_dict(orient="records") if inv_path.exists() else []

    esc_results: dict[str, dict] = {}
    csv_rows: list[dict] = []

    for esc_name, cfg in ESC_LINES.items():
        k27_path = annot_dir / cfg["h3k27me3_file"]
        k4_path = annot_dir / cfg["h3k4me3_file"]
        _, meta = classify_universe_for_esc_line(positions, k27_path, k4_path, tss_windows)
        esc_results[esc_name] = {
            **cfg,
            "genome_build": "mm10",
            "h3k27me3_sha256": sha256_file(k27_path),
            "h3k4me3_sha256": sha256_file(k4_path),
            **meta,
        }
        reg = meta["regions"]
        for cat in ("polycomb", "bivalent"):
            csv_rows.append({
                "esc_line": esc_name,
                "role": cfg["role"],
                "genome_build": "mm10",
                "h3k27me3_accession": cfg["h3k27me3_accession"],
                "h3k4me3_accession": cfg["h3k4me3_accession"],
                "category": cat,
                "n_raw_regions": reg[cat]["n_raw_regions"],
                "n_merged_regions": reg[cat]["n_merged_regions"],
                "total_bp": reg[cat]["total_bp"],
                "covered_cpgs_pre_drop": reg[cat]["covered_cpgs_pre_drop"],
                "both_dropped_cpgs": reg["both_dropped_cpgs"],
                "covered_cpgs": reg[cat]["covered_cpgs"],
                "pct_universe": 100.0 * reg[cat]["covered_cpgs"] / float(n_universe),
                "control_pool_cpgs": reg["control_pool_cpgs"],
            })
        csv_rows.append({
            "esc_line": esc_name,
            "role": cfg["role"],
            "genome_build": "mm10",
            "h3k27me3_accession": cfg["h3k27me3_accession"],
            "h3k4me3_accession": cfg["h3k4me3_accession"],
            "category": "control_pool",
            "n_raw_regions": None,
            "n_merged_regions": None,
            "total_bp": None,
            "covered_cpgs_pre_drop": reg["control_pool_cpgs"],
            "both_dropped_cpgs": reg["both_dropped_cpgs"],
            "covered_cpgs": reg["control_pool_cpgs"],
            "pct_universe": 100.0 * reg["control_pool_cpgs"] / float(n_universe),
            "control_pool_cpgs": reg["control_pool_cpgs"],
        })

    primary_reg = esc_results["E14TG2a.4"]["regions"]
    primary_gate_passed = (
        primary_reg["polycomb"]["covered_cpgs"] >= MIN_PRIMARY_COVERED_CPGS
        and primary_reg["bivalent"]["covered_cpgs"] >= MIN_PRIMARY_COVERED_CPGS
    )

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "genome_build": "mm10",
        "liftover_used": False,
        "universe_cpgs": n_universe,
        "gencode_vM25": {
            "file": str(gtf_path),
            "sha256": sha256_file(gtf_path),
            **tss_summary,
        },
        "mm10_2bit": {
            "file": str(annot_dir / "mm10.2bit"),
            "sha256": sha256_file(annot_dir / "mm10.2bit") if (annot_dir / "mm10.2bit").exists() else None,
        },
        "fetch_inventory": inventory,
        "min_primary_covered_cpgs": MIN_PRIMARY_COVERED_CPGS,
        "primary_coverage_gate_passed": primary_gate_passed,
        "esc_lines": esc_results,
    }

    pd.DataFrame(csv_rows).to_csv(out_dir / "step1_coverage_regions.csv", index=False)
    (out_dir / "step1_regions.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Step 1 mm10 region construction and coverage gate.")
    parser.add_argument("--zip", type=Path, default=Path("data/sun/RRBS_Bismark.zip"))
    parser.add_argument("--sheet", type=Path, default=Path("data/sun/sample_sheet.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/sun/derived/rrbs_counts_min10_current.npz"))
    parser.add_argument("--annot-dir", type=Path, default=Path("data/annotations/mm10_encode4"))
    parser.add_argument("--out", type=Path, default=Path("results/osk_mouse_rrbs_polycomb"))
    args = parser.parse_args()

    report = run_step1(args.zip, args.sheet, args.cache, args.annot_dir, args.out)
    print(json.dumps({
        "primary_coverage_gate_passed": report["primary_coverage_gate_passed"],
        "gencode_vM25": report["gencode_vM25"],
        "esc_summary": {
            name: val["regions"] for name, val in report["esc_lines"].items()
        },
    }, indent=2))
    if not report["primary_coverage_gate_passed"]:
        raise SystemExit("STEP 1 COVERAGE GATE FAILED (< 2,000 covered CpGs in a primary category)")


if __name__ == "__main__":
    main()

"""Rebuild the GSE186458 v4 five-CpG slope table from its figure packet.

Usage:
    python3 experiments/loyfer_v4_slope_table/build_loyfer_v4_slope_table.py ITOA_FIGURE_REVIEW_PACKET.zip output.csv

The archive must contain the per-sample metrics, archived slopes and metadata.
"""

import argparse
import csv
from collections import defaultdict
from io import StringIO
from math import fsum, isclose
from pathlib import Path
from zipfile import ZipFile


ROOT = "ITOA_FIGURE_HANDOFF/"
PLOT_DATA = ROOT + "figs2_to_6/fig4/plot_data/"
POLYCOMB = "13_ReprPC"
ACTIVE_PROMOTER = "1_TssA"


def archive_table(archive, name):
    return list(csv.DictReader(StringIO(archive.read(name).decode("utf-8-sig"))))


def slope_per_decade(ages, entropy):
    mean_age = fsum(ages) / len(ages)
    mean_entropy = fsum(entropy) / len(entropy)
    age_variation = fsum((age - mean_age) ** 2 for age in ages)
    covariance = fsum(
        (age - mean_age) * (value - mean_entropy)
        for age, value in zip(ages, entropy)
    )
    return 10 * covariance / age_variation


def checked_slopes(archive):
    donors_by_region = defaultdict(dict)
    for row in archive_table(archive, PLOT_DATA + "a1_loyfer_per_sample_metrics.csv"):
        key = (row["cell_type"], row["label"])
        donors = donors_by_region[key]
        sample = row["sample_id"]
        if sample in donors:
            raise ValueError(f"Duplicate sample {sample} in {key}")
        donors[sample] = (float(row["age"]), float(row["h_joint"]))

    archived = {
        (row["cell_type"], row["label"]): row
        for row in archive_table(archive, PLOT_DATA + "a1_loyfer_continuous_age_slopes.csv")
    }
    metadata = archive_table(archive, ROOT + "fig1/candidate_A/panel_b_data.csv")
    for row in metadata:
        lineage = row["cell_type"]
        pc = (lineage, POLYCOMB)
        tss = (lineage, ACTIVE_PROMOTER)
        pc_donors, tss_donors = donors_by_region[pc], donors_by_region[tss]
        if pc_donors.keys() != tss_donors.keys():
            raise ValueError(f"Region-specific sample sets differ for {lineage}")
        ages = [age for age, _ in pc_donors.values()]
        if ages != [tss_donors[sample][0] for sample in pc_donors]:
            raise ValueError(f"Region-specific ages differ for {lineage}")
        pc_slope = slope_per_decade(ages, [value for _, value in pc_donors.values()])
        tss_slope = slope_per_decade(ages, [tss_donors[sample][1] for sample in pc_donors])
        contrast = pc_slope - tss_slope
        checks = (
            (pc_slope, archived[pc]["slope_per_10yr_h_joint"]),
            (tss_slope, archived[tss]["slope_per_10yr_h_joint"]),
            (contrast, row["diff_h_joint_13_minus_1"]),
        )
        if not all(isclose(value, float(expected), abs_tol=1e-12) for value, expected in checks):
            raise ValueError(f"Refitted slopes disagree with archive for {lineage}")
        if len(ages) != int(row["n_eval_donors"]):
            raise ValueError(f"Sample count disagrees with archive for {lineage}")

        yield {
            "analysis": "archived_v4_five_CpG",
            "cell_type": lineage,
            "block_cpgs": 5,
            "n_eval_donors": len(ages),
            "age_min_years": min(ages),
            "age_max_years": max(ages),
            "n_blocks_polycomb": row["n_blocks_13_ReprPC"],
            "n_blocks_active_promoter": row["n_blocks_1_TssA"],
            "polycomb_slope_bits_per_block_per_decade": pc_slope,
            "active_promoter_slope_bits_per_block_per_decade": tss_slope,
            "polycomb_minus_active_slope_bits_per_block_per_decade": contrast,
            "in_v4_deduplicated_subset": row["in_dedup_8_lineages"],
            "shared_donor_tcell_subset": row["shared_donor_tcell_subset"],
            "lab_batch_age_confounded": row["lab_batch_age_confounded"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ZipFile(args.packet) as archive:
        rows = list(checked_slopes(archive))
    if len(rows) != 10 or len({row["cell_type"] for row in rows}) != 10:
        raise ValueError("Expected ten unique archived v4 lineage rows")
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified {len(rows) * 2} region slopes and {len(rows)} contrasts.")


if __name__ == "__main__":
    main()

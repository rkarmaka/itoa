"""Unit tests for mouse mm10 region/matching mathematics and annotation I/O adapters."""
from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t as student_t

from itoa.io.mm10_annotations import (
    count_cg_in_sequence_windows,
    read_encode_bed,
    read_gencode_protein_coding_tss_windows,
)
from itoa.statistics.region_contrasts import (
    assign_q_bins,
    build_polycomb_and_bivalent_regions,
    compute_balance_summary,
    evaluate_animal_contrasts,
    group_quadratic_summary,
    intersect_intervals,
    intervals_overlap_mask,
    match_controls_1to1_stratified,
    merge_intervals,
    per_animal_quadratic,
    positions_in_intervals,
    q_bin_metadata,
    systematic_share,
)


def test_q_bins_22_exact_boundaries():
    meta = q_bin_metadata(n_interior=20)
    assert len(meta) == 22
    assert meta[0]["bin_label"] == "q = 0"
    assert meta[21]["bin_label"] == "q = 1"

    q = np.array([0.0, 1e-9, 0.05, 0.05 + 1e-9, 0.15, 0.25, 0.30, 0.95, 1.0 - 1e-9, 1.0])
    bins = assign_q_bins(q, n_interior=20)
    assert bins.tolist() == [0, 1, 1, 2, 3, 5, 6, 19, 20, 21]

    with pytest.raises(ValueError):
        assign_q_bins(np.array([-0.01, 0.5]))
    with pytest.raises(ValueError):
        assign_q_bins(np.array([0.5, 1.01]))


def test_interval_algebra_and_1based_positions():
    merged = merge_intervals(np.array([[10, 20], [5, 10], [25, 30], [15, 22]]))
    assert merged.tolist() == [[5, 22], [25, 30]]

    inter = intersect_intervals(np.array([[0, 100], [200, 300]]), np.array([[50, 250]]))
    assert inter.tolist() == [[50, 100], [200, 250]]

    ov = intervals_overlap_mask(np.array([[0, 10], [10, 20], [19, 30]]), np.array([[10, 15]]))
    assert ov.tolist() == [False, True, False]

    # 1-based cytosine pos lies in [start, end) iff start < pos <= end (i.e. start <= pos - 1 < end)
    chroms = np.array(["chr1", "chr1", "chr1", "chr1", "chr1", "chr2"])
    pos = np.array([1, 10, 11, 20, 21, 15])
    hit = positions_in_intervals(chroms, pos, {"chr1": np.array([[10, 20]])})
    assert hit.tolist() == [False, False, True, True, False, False]


def test_polycomb_and_bivalent_region_rules():
    # chr1 peaks:
    # - [100, 500): H3K27me3 only -> Polycomb
    # - [1000, 2000): H3K27me3 overlapping H3K4me3 [1200, 1600) near TSS [1500, 3501) -> Bivalent [1200, 1600) unclipped
    # - [5000, 6000): H3K27me3 overlapping H3K4me3 [5200, 5400) far from TSS -> neither category (but in all_h3k27me3)
    k27 = {"chr1": np.array([[100, 500], [1000, 2000], [5000, 6000]])}
    k4 = {"chr1": np.array([[1200, 1600], [5200, 5400], [9000, 9500]])}
    tss = {"chr1": np.array([[1500, 3501]])}

    res = build_polycomb_and_bivalent_regions(k27, k4, tss, ["chr1"])
    assert res["polycomb"]["merged"]["chr1"].tolist() == [[100, 500]]
    assert res["polycomb"]["total_bp"] == 400
    assert res["bivalent"]["merged"]["chr1"].tolist() == [[1200, 1600]]
    assert res["bivalent"]["total_bp"] == 400
    assert res["all_h3k27me3"]["merged"]["chr1"].tolist() == [[100, 500], [1000, 2000], [5000, 6000]]


def test_per_animal_and_group_quadratic_identity_and_nonpositive_dB():
    rng = np.random.default_rng(42)
    n_samples, n_sites = 9, 400
    n_reads = rng.integers(30, 80, size=(n_samples, n_sites))
    base_p = rng.uniform(0.15, 0.85, size=n_sites)
    # R: 0,1; Y: 2,3,4; A: 5,6,7,8 (with animal-level spread so true D_c(Y) > 0, plus +0.06 shift in A)
    probs = np.clip(base_p[None, :] + rng.normal(0.0, 0.04, size=(n_samples, n_sites)), 0.01, 0.99)
    probs[5:] = np.clip(probs[5:] + 0.06, 0.01, 0.99)
    k_reads = rng.binomial(n_reads, probs)

    ref_idx = [0, 1]
    y_idx = [2, 3, 4]
    a_idx = [5, 6, 7, 8]

    anim = per_animal_quadratic(k_reads, n_reads, ref_idx, y_idx)
    gy = group_quadratic_summary(k_reads, n_reads, y_idx, ref_idx)
    ga = group_quadratic_summary(k_reads, n_reads, a_idx, ref_idx)

    assert abs(gy["identity_residual"]) < 1e-12
    assert abs(ga["identity_residual"]) < 1e-12
    # Exact algebraic equivalence: mean_A(D_c,i) - mean_Y(D_c,i) == D_c_group(A) - D_c_group(Y)
    diff_anim = float(anim["D_c"][a_idx].mean() - anim["D_c"][y_idx].mean())
    diff_group = float(ga["D_c"] - gy["D_c"])
    assert np.isclose(diff_anim, diff_group, rtol=0.0, atol=1e-13)

    # Verify dB formula on positive D_c
    y_mean = float(anim["D_c"][y_idx].mean())
    assert np.isclose(anim["L_Dc_dB_vs_young"][5], 10.0 * np.log10(anim["D_c"][5] / y_mean))

    # Non-positive D_c must yield NaN (never silently clipped)
    k_const = np.full((5, 50), 10, dtype=np.int64)
    n_const = np.full((5, 50), 20, dtype=np.int64)
    anim_const = per_animal_quadratic(k_const, n_const, [0, 1], [2, 3])
    assert np.all(anim_const["D_c"] < 0.0)
    assert np.all(np.isnan(anim_const["L_Dc_dB_vs_young"]))
    assert np.isclose(systematic_share(0.75, 0.25), 0.75)


def test_match_controls_1to1_matches_bruteforce_with_tree_compaction():
    rng_data = np.random.default_rng(123)
    n_t, n_p = 60, 120
    t_feats = rng_data.normal(size=(n_t, 3))
    p_feats = rng_data.normal(size=(n_p, 3))
    t_strata = rng_data.integers(0, 3, size=n_t)
    p_strata = rng_data.integers(0, 3, size=n_p)

    # Run with small rebuild threshold so compaction is exercised
    matched_fast = match_controls_1to1_stratified(
        t_feats, p_feats, t_strata, p_strata,
        rng=np.random.default_rng(999),
        rebuild_query_threshold=4,
    )

    # Brute-force reference with identical seed and scale
    rng_ref = np.random.default_rng(999)
    sc = np.where(p_feats.std(axis=0, ddof=0) > 0, p_feats.std(axis=0, ddof=0), 1.0)
    ts_, ps_ = t_feats / sc, p_feats / sc
    matched_ref = np.full(n_t, -1, dtype=np.int64)
    for s in np.unique(t_strata):
        t_idx = np.flatnonzero(t_strata == s)
        p_idx = np.flatnonzero(p_strata == s)
        used = np.zeros(len(p_idx), dtype=bool)
        for ti in rng_ref.permutation(t_idx):
            avail = np.flatnonzero(~used)
            if not len(avail):
                break
            dists = np.linalg.norm(ps_[p_idx[avail]] - ts_[ti], axis=1)
            pick = avail[int(np.argmin(dists))]
            used[pick] = True
            matched_ref[ti] = p_idx[pick]

    assert np.array_equal(matched_fast, matched_ref)
    valid = matched_fast >= 0
    assert valid.all()
    assert len(np.unique(matched_fast[valid])) == valid.sum()
    assert np.array_equal(t_strata[valid], p_strata[matched_fast[valid]])

    bal = compute_balance_summary(t_feats[valid], p_feats[matched_fast[valid]], ["f1", "f2", "f3"], smd_flag_threshold=0.1)
    assert len(bal) == 3 and all("smd_flagged" in row for row in bal)


def test_evaluate_animal_contrasts_matches_scipy():
    vals = np.array([0.0, 0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 2.5, 3.2, 4.1, 4.8, 1.1, 1.4, 2.2])
    y_idx = [2, 3, 4]
    a_idx = [5, 6, 7, 8]
    old_pairs = [(5, 9), (6, 10), (7, 11), (8, 12)]
    young_pairs = [(2, 13), (3, 14), (4, 15)]

    out = {c["contrast"]: c for c in evaluate_animal_contrasts(vals, y_idx, a_idx, old_pairs, young_pairs)}
    # Check paired OSK in old directly
    diffs = np.array([vals[t] - vals[c] for c, t in old_pairs])
    mean_d = diffs.mean()
    se_d = diffs.std(ddof=1) / np.sqrt(len(diffs))
    rad = student_t.ppf(0.975, len(diffs) - 1) * se_d
    assert np.isclose(out["osk_old"]["delta"], mean_d)
    assert np.isclose(out["osk_old"]["ci_low"], mean_d - rad)
    assert np.isclose(out["osk_old"]["ci_high"], mean_d + rad)
    assert out["osk_old"]["pairs_down"] == 4
    assert out["osk_old"]["pairs_up"] == 0
    assert out["age"]["pairs_down"] is None


def test_mm10_io_bed_gtf_and_cpg_density(tmp_path: Path):
    bed_path = tmp_path / "peaks.bed.gz"
    with gzip.open(bed_path, "wt") as fh:
        fh.write("chr1\t100\t200\tpeak1\n")
        fh.write("chrX\t10\t50\tpeakX\n")
        fh.write("chr19\t500\t900\tpeak2\n")
    iv, bsum = read_encode_bed(bed_path)
    assert bsum == {"total_peaks": 3, "autosomal_peaks": 2, "non_autosomal_peaks": 1}
    assert iv["chr1"].tolist() == [[100, 200]]
    assert iv["chr19"].tolist() == [[500, 900]]

    gtf_path = tmp_path / "gencode.gtf.gz"
    with gzip.open(gtf_path, "wt") as fh:
        fh.write("# comment\n")
        fh.write('chr1\tHAVANA\ttranscript\t5000\t8000\t.\t+\t.\tgene_type "protein_coding"; transcript_type "protein_coding";\n')
        fh.write('chr1\tHAVANA\ttranscript\t5000\t8000\t.\t-\t.\tgene_type "protein_coding"; transcript_type "protein_coding";\n')
        fh.write('chr1\tHAVANA\ttranscript\t100\t200\t.\t+\t.\tgene_type "lncRNA"; transcript_type "lncRNA";\n')
        fh.write('chr1\tHAVANA\texon\t5000\t5100\t.\t+\t.\tgene_type "protein_coding"; transcript_type "protein_coding";\n')
        fh.write('chrY\tHAVANA\ttranscript\t5000\t8000\t.\t+\t.\tgene_type "protein_coding"; transcript_type "protein_coding";\n')
    tss_iv, tsum = read_gencode_protein_coding_tss_windows(gtf_path, flank_bp=1000)
    assert tsum["autosomal_protein_coding_transcripts"] == 2
    assert tsum["autosomal_unique_tss"] == 2
    assert tsum["non_autosomal_protein_coding_transcripts"] == 1
    # + strand tss1=5000 -> tss0=4999 -> [3999, 6000); - strand tss1=8000 -> tss0=7999 -> [6999, 9000)
    assert tss_iv["chr1"].tolist() == [[3999, 6000], [6999, 9000]]

    # Exact CpG density window check against direct Python string count at every position
    seq = "CGAATCGCGTACCGATACGGCCGAACG"
    seq_u8 = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    all_pos = np.arange(1, len(seq) + 1, dtype=np.int64)
    for flank in (0, 2, 5, 50):
        obs = count_cg_in_sequence_windows(seq_u8, all_pos, flank_bp=flank)
        exp = [seq[max(0, p0 - flank) : min(len(seq), p0 + flank + 1)].count("CG") for p0 in range(len(seq))]
        assert obs.tolist() == exp

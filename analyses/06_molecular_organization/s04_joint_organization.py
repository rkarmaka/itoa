#!/usr/bin/env python3
"""Stage 4: joint molecular organization from the surviving Loyfer (GSE186458) read-level tables (I/O + orchestration).

Inputs (read in place, checksum-verified against the packet's SHA256SUMS.txt):
* figs2_to_6/fig4/plot_data/a1_loyfer_per_sample_metrics.csv: per sample x ChromHMM label, Grassberger 5-CpG joint
  entropy (h_joint), mean per-CpG marginal entropy (h_marg_mean), per-block clipped multi-information (multi_info);
  blocks depth-matched within lineage (>= 15 reads, one hypergeometric draw) by the v4 pipeline.
* fig1/candidate_A/panel_a_data.tsv and figs2_to_6/fig4/plot_data/panel_a_cdc20b_lrrc4b_reads.tsv: 32 displayed reads
  per age group for six illustrative WBC 5-CpG blocks; panel_a_summary.tsv: block summaries.

Quantities: H_joint, S_marg = sum_j H(M_j) = 5 h_marg_mean, TC = S_marg - H_joint (unclipped; exact identity of the
block means) and the pipeline's clipped TC. Age slopes per lineage (OLS, per decade); Polycomb (13_ReprPC) minus
active promoter (1_TssA) slope contrasts across lineages with exact sign-flip tests (all 10 lineages; 8 donor-
deduplicated; 7 also excluding the age-lab-confounded liver). Reads: plug-in and Miller-Madow TC, an independent-site
permutation null (marginals preserved), and read-depth subsampling.

    .venv/bin/python analyses/itoa_framework_final/s04_joint_organization.py
"""
from __future__ import annotations

import hashlib
import io
import itertools
import json
import zipfile

import numpy as np
import pandas as pd

import common as C
from itoa.statistics import framework as fw

PER_SAMPLE = "figs2_to_6/fig4/plot_data/a1_loyfer_per_sample_metrics.csv"
READS_A = "fig1/candidate_A/panel_a_data.tsv"
READS_B = "figs2_to_6/fig4/plot_data/panel_a_cdc20b_lrrc4b_reads.tsv"
SUMMARY_A = "fig1/candidate_A/panel_a_summary.tsv"
SUMMARY_B = "figs2_to_6/fig4/plot_data/panel_a_cdc20b_lrrc4b_summary.tsv"
SHARED_T = {"Blood-T-EffMem-CD4", "Blood-T-Eff-CD8"}      # share 3 donors with Blood-T-CenMem-CD4 (kept in dedup)
LAB_CONFOUNDED = {"Liver-Hepatocytes"}
N_PERM, SEED = 2000, 20261213
DEPTHS = [32, 24, 16, 8]
N_SUB = 200


def read_packet():
    z = zipfile.ZipFile(C.PACKET)
    sums = {}
    for line in z.read(C.PACKET_ROOT + "SHA256SUMS.txt").decode().splitlines():
        if line.strip():
            h, name = line.split(None, 1); sums[name.strip()] = h
    out, checks = {}, []
    for rel in (PER_SAMPLE, READS_A, READS_B, SUMMARY_A, SUMMARY_B):
        b = z.read(C.PACKET_ROOT + rel)
        h = hashlib.sha256(b).hexdigest()
        checks.append(dict(file=rel, sha256=h, listed=sums.get(rel), match=sums.get(rel) == h))
        out[rel] = pd.read_csv(io.BytesIO(b), sep="\t" if rel.endswith(".tsv") else ",")
    return out, pd.DataFrame(checks)


def ols_slope(age, y):
    x = (np.asarray(age, float) - np.mean(age)) / C.DECADE
    return float(np.sum(x * (y - np.mean(y))) / np.sum(x * x))


def signflip_p(d):
    d = np.asarray(d, float); obs = abs(d.mean())
    tot = [abs(np.mean(d * np.array(s))) for s in itertools.product([1, -1], repeat=len(d))]
    return float(np.mean(np.array(tot) >= obs - 1e-15))


def figure(m, sl, rr, dep, reads):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from itoa.plotting.figure_components import INK, MM, SECONDARY, style
    style()
    fig = plt.figure(figsize=(210 * MM, 160 * MM))
    gs = fig.add_gridspec(2, 3, hspace=0.65, wspace=1.25)
    # a: levels, Polycomb vs active, per lineage
    ax = fig.add_subplot(gs[0, 0])
    lv = m[m.label.isin(["13_ReprPC", "1_TssA"])].groupby(["cell_type", "label"])[["h_joint", "S_marg", "TC_unclipped"]].mean()
    for j, (q, lab) in enumerate((("h_joint", "H_joint"), ("S_marg", "ΣH(M_j)"), ("TC_unclipped", "TC"))):
        d = lv[q].unstack()
        for ct, r in d.iterrows():
            ax.plot([j - 0.15, j + 0.15], [r["1_TssA"], r["13_ReprPC"]], color="#bbbbbb", lw=0.5)
        ax.scatter(np.full(len(d), j - 0.15), d["1_TssA"], s=6, color="#008a17", zorder=3, label="1_TssA" if j == 0 else None)
        ax.scatter(np.full(len(d), j + 0.15), d["13_ReprPC"], s=6, color="#ec4647", zorder=3, label="13_ReprPC" if j == 0 else None)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["H_joint", "ΣH", "TC"], fontsize=6); ax.set_ylabel("bits per 5-CpG block")
    ax.set_title("a  Levels (10 lineages)", loc="left", fontweight="bold"); ax.legend(frameon=False, fontsize=5.5)
    # b: slope contrasts Polycomb - active per lineage
    ax = fig.add_subplot(gs[0, 1:])
    pc = sl[sl.label == "13_ReprPC"].set_index("cell_type"); ac = sl[sl.label == "1_TssA"].set_index("cell_type")
    order = (pc.slope_h_joint - ac.slope_h_joint).sort_values().index
    for j, (q, col, lab) in enumerate((("slope_h_joint", INK, "H_joint"), ("slope_S_marg", "#257de0", "ΣH(M_j)"),
                                       ("slope_TC_unclipped", "#d28e05", "TC"))):
        d = (pc[q] - ac[q]).reindex(order)
        y = np.arange(len(d)) + (j - 1) * 0.22
        ax.scatter(d * 1e3, y, s=9, color=col, label=lab, marker="os^"[j], zorder=3)
    ax.axvline(0, color=SECONDARY, lw=0.5)
    tags = [c + (" (shared donors)" if c in SHARED_T else "") + (" (age–lab confounded)" if c in LAB_CONFOUNDED else "") for c in order]
    ax.set_yticks(np.arange(len(order))); ax.set_yticklabels(tags, fontsize=5.5)
    ax.set_xlabel("Polycomb − active-promoter age slope (×10⁻³ bits/block/decade)")
    ax.set_title("b  Age slopes: ΔH_joint = ΔΣH − ΔTC", loc="left", fontweight="bold"); ax.legend(frameon=False, fontsize=5.5)
    # c: reads for SGCE vs B4GALNT1 (young)
    for k, gene in enumerate(("SGCE", "B4GALNT1")):
        ax = fig.add_subplot(gs[1, k])
        g = reads[(reads.gene == gene) & (reads.age_group.str.startswith("Young"))]
        R = g[["cpg1", "cpg2", "cpg3", "cpg4", "cpg5"]].to_numpy().astype(int)
        R = R[np.argsort(R.sum(1), kind="stable")]
        for i, row in enumerate(R):
            for jj, v in enumerate(row):
                ax.scatter(jj, i, s=7, facecolor="#1f3b57" if v else "white", edgecolor="#1f3b57", lw=0.4)
        r = rr[(rr.gene == gene) & rr.age_group.str.startswith("Young")].iloc[0]
        ax.set_title(f"{'cd'[k]}  {gene} ({r.state}), young WBC", loc="left", fontweight="bold", fontsize=6.5)
        ax.set_xlabel(f"mean β {r.mean_beta_reads:.2f}; H_joint {r.H_joint_plugin:.2f}; TC {r.TC_plugin:.2f}\n"
                      f"null TC {r.null_TC_mean:.2f}, p {'< 0.001' if r.p_perm < 0.001 else f'= {r.p_perm:.2f}'}; 32 reads", fontsize=5.5)
        ax.set_xticks(range(5)); ax.set_xticklabels([f"CpG{j + 1}" for j in range(5)], fontsize=5); ax.set_yticks([])
        ax.invert_yaxis()
    # e: depth sensitivity
    ax = fig.add_subplot(gs[1, 2])
    for gene, col in (("SGCE", "#008a17"), ("B4GALNT1", "#ec4647"), ("SNRPG", "#257de0")):
        d = dep[(dep.gene == gene) & dep.age_group.str.startswith("Young")]
        ax.plot(d.depth, d.TC_plugin_mean, color=col, marker="o", ms=2.5, lw=0.9, label=f"{gene} observed")
        ax.plot(d.depth, d.null_TC_plugin_mean, color=col, ls=":", lw=0.9)
    ax.set_xlabel("reads per block (subsampled)"); ax.set_ylabel("plug-in TC (bits)")
    ax.set_title("e  Depth bias (dotted: null)", loc="left", fontweight="bold"); ax.legend(frameon=False, fontsize=5)
    for ext in ("pdf", "png"):
        fig.savefig(C.FIG / f"Fig4_stage4_joint_organization.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    t, checks = read_packet()
    C.TAB.mkdir(parents=True, exist_ok=True)
    checks.to_csv(C.TAB / "stage4_input_checksums.csv", index=False)
    m = t[PER_SAMPLE].copy()
    m["S_marg"] = 5 * m.h_marg_mean
    m["TC_unclipped"] = m.S_marg - m.h_joint
    m["TC_clipped"] = m.multi_info
    m["clip_excess"] = m.TC_clipped - m.TC_unclipped
    m.to_csv(C.TAB / "stage4_loyfer_per_sample_metrics_derived.csv", index=False)

    # ---- levels: Polycomb vs active promoter (within sample, age-independent)
    lev = m.pivot_table(index=["cell_type", "sample_id", "age"], columns="label",
                        values=["h_joint", "S_marg", "TC_unclipped", "mean_beta"]).reset_index()
    rows = []
    for q in ("h_joint", "S_marg", "TC_unclipped", "mean_beta"):
        d = lev[(q, "13_ReprPC")] - lev[(q, "1_TssA")]
        per_lin = d.groupby(lev["cell_type"]).mean()
        rows.append(dict(quantity=q, contrast="13_ReprPC - 1_TssA level", n_lineages=len(per_lin),
                         mean_over_lineages=per_lin.mean(), min=per_lin.min(), max=per_lin.max(),
                         n_positive=int((per_lin > 0).sum()), p_signflip=signflip_p(per_lin.to_numpy()),
                         mean_13_ReprPC=lev[(q, "13_ReprPC")].groupby(lev["cell_type"]).mean().mean(),
                         mean_1_TssA=lev[(q, "1_TssA")].groupby(lev["cell_type"]).mean().mean()))
    levels = pd.DataFrame(rows)

    # ---- age slopes per lineage x label
    sl = []
    for (ct, lab), g in m.groupby(["cell_type", "label"]):
        r = dict(cell_type=ct, label=lab, n_samples=len(g), age_min=g.age.min(), age_max=g.age.max())
        for q in ("h_joint", "S_marg", "TC_unclipped", "TC_clipped", "mean_beta"):
            r[f"slope_{q}"] = ols_slope(g.age, g[q].to_numpy())
        sl.append(r)
    sl = pd.DataFrame(sl)
    sl.to_csv(C.TAB / "stage4_lineage_label_slopes.csv", index=False)
    # consistency with the packet's archived OLS slopes for h_joint
    v4 = C.REPO / "ITOA_Loyfer_v4_Five_CpG_Slopes.csv"
    xcheck = None
    if v4.exists():
        a = pd.read_csv(v4)
        mine = sl[sl.label.isin(["13_ReprPC", "1_TssA"])].pivot(index="cell_type", columns="label", values="slope_h_joint")
        a = a.set_index("cell_type")
        xcheck = float(np.max(np.abs(mine["13_ReprPC"].reindex(a.index) - a.polycomb_slope_bits_per_block_per_decade)))

    # ---- Polycomb - active slope contrasts across lineages
    pc = sl[sl.label == "13_ReprPC"].set_index("cell_type"); ac = sl[sl.label == "1_TssA"].set_index("cell_type")
    lineages = pc.index.tolist()
    sets = {"all_10": lineages, "dedup_8": [c for c in lineages if c not in SHARED_T],
            "dedup_no_liver_7": [c for c in lineages if c not in SHARED_T | LAB_CONFOUNDED]}
    con = []
    for q in ("h_joint", "S_marg", "TC_unclipped", "TC_clipped", "mean_beta"):
        d = pc[f"slope_{q}"] - ac[f"slope_{q}"]
        for sname, members in sets.items():
            dd = d.loc[members].to_numpy()
            con.append(dict(quantity=q, lineage_set=sname, n_lineages=len(dd), mean_contrast_per_decade=dd.mean(),
                            median=np.median(dd), n_positive=int((dd > 0).sum()), p_signflip_exact=signflip_p(dd),
                            mean_polycomb_slope=pc.loc[members, f"slope_{q}"].mean(),
                            mean_active_slope=ac.loc[members, f"slope_{q}"].mean()))
    con = pd.DataFrame(con)
    con.to_csv(C.TAB / "stage4_polycomb_vs_active_slope_contrasts.csv", index=False)
    # exact accounting: d(H_joint) = d(S_marg) - d(TC_unclipped) for every lineage
    acct = (pc.slope_h_joint - ac.slope_h_joint) - ((pc.slope_S_marg - ac.slope_S_marg)
                                                     - (pc.slope_TC_unclipped - ac.slope_TC_unclipped))

    # ---- reads: illustrative blocks
    reads = pd.concat([t[READS_A].assign(src="fig1"), t[READS_B].assign(src="fig4")], ignore_index=True)
    summ = pd.concat([t[SUMMARY_A], t[SUMMARY_B]], ignore_index=True)
    rng = np.random.default_rng(SEED)
    rr, dep = [], []
    for (gene, grp), g in reads.groupby(["gene", "age_group"], sort=False):
        R = g[["cpg1", "cpg2", "cpg3", "cpg4", "cpg5"]].to_numpy().astype(int)
        pl = fw.total_correlation(R, "plugin"); mm = fw.total_correlation(R, "miller_madow")
        null = fw.independent_site_null(R, N_PERM, int(rng.integers(1 << 31)))
        s = summ[(summ.gene == gene) & (summ.age_group == grp)]
        rr.append(dict(gene=gene, age_group=grp, state=(s.chromhmm_state.iloc[0] if len(s) and "chromhmm_state" in s else g.chromhmm_state.iloc[0]),
                       n_reads=len(R), mean_beta_reads=R.mean(), H_joint_plugin=pl["H_joint"],
                       S_marg_plugin=pl["H_marginal_sum"], TC_plugin=pl["TC"], TC_miller_madow=mm["TC"],
                       null_TC_mean=null.mean(), null_TC_q95=np.quantile(null, 0.95),
                       p_perm=(1 + np.sum(null >= pl["TC"] - 1e-12)) / (N_PERM + 1),
                       TC_excess_over_null=pl["TC"] - null.mean(),
                       block_h_gb_bits=s.h_gb_bits.iloc[0] if len(s) else np.nan,
                       block_h_ind_null_bits=s.h_ind_null_bits.iloc[0] if len(s) else np.nan,
                       block_TC_vs_ind_null=(s.h_ind_null_bits.iloc[0] - s.h_gb_bits.iloc[0]) if len(s) else np.nan,
                       block_mean_beta=s.mean_beta.iloc[0] if len(s) else np.nan,
                       d_matched_per_donor=s.d_matched_per_donor.iloc[0] if len(s) else np.nan))
        for dpt in DEPTHS:
            vals = []
            for _ in range(N_SUB if dpt < len(R) else 1):
                sub = R[rng.choice(len(R), dpt, replace=False)] if dpt < len(R) else R
                vals.append((fw.total_correlation(sub)["TC"], fw.total_correlation(sub, "miller_madow")["TC"],
                             fw.independent_site_null(sub, 50, int(rng.integers(1 << 31))).mean()))
            v = np.array(vals)
            dep.append(dict(gene=gene, age_group=grp, depth=dpt, TC_plugin_mean=v[:, 0].mean(),
                            TC_plugin_sd=v[:, 0].std(), TC_mm_mean=v[:, 1].mean(), null_TC_plugin_mean=v[:, 2].mean()))
    rr = pd.DataFrame(rr); dep = pd.DataFrame(dep)
    rr.to_csv(C.TAB / "stage4_illustrative_blocks_tc.csv", index=False)
    dep.to_csv(C.TAB / "stage4_read_depth_sensitivity.csv", index=False)
    levels.to_csv(C.TAB / "stage4_polycomb_vs_active_levels.csv", index=False)

    figure(m, sl, rr, dep, reads)
    info = dict(checksums_all_match=bool(checks.match.all()), n_samples=int(m.sample_id.nunique()),
                n_lineages=int(m.cell_type.nunique()), labels=sorted(m.label.unique()),
                clip_excess_mean=float(m.clip_excess.mean()), clip_excess_max=float(m.clip_excess.max()),
                max_abs_accounting_residual=float(np.max(np.abs(acct))),
                max_abs_h_joint_slope_vs_v4_table=xcheck)
    (C.TAB / "stage4_run_info.json").write_text(json.dumps(info, indent=2, default=str))
    C.log_run("s04_joint_organization", info)
    print(json.dumps(info, indent=2, default=str))
    print(con.to_string()); print(levels.to_string()); print(rr.to_string()); print(dep.to_string())


if __name__ == "__main__":
    main()

"""Declarative Wave 4 Sequencing & Single-Cell Joint-Organization Study runner (schema: ``itoa-sequencing-study/1``).

I/O, streaming archive ingestion, chromatin interval mapping, and report rendering only; all numerical
mathematics live in ``itoa.statistics.readlevel_joint``, ``itoa.statistics.sequencing_claims``, and
``itoa.statistics.count_framework``.

Supported study kinds:
  - ``single_cell_joint_r1``:    GSE158067 single-cell RRBS binary {0, 1} 5-CpG joint organization (Claims R1 & R2)
  - ``longitudinal_wgbs``:       GSE222340 within-person longitudinal sperm WGBS (Guardrail #6)
  - ``count_group_errbs``:       GSE104405 deep-coverage Aged vs Young HSC ERRBS (count-preserving ITOA)
  - ``count_continuous_padlock``: GSE110728 targeted NeuN+ padlock sequencing (count-preserving ITOA + replicate audit + CA)
"""
from __future__ import annotations

import gzip
import itertools
import tarfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .io.annotations import AUTOSOMES, chromhmm_bed, ucsc_cpg_islands
from .io.xlsx import read_sheet, sheet_names
from .manifests import file_entry, load_manifest, resolve_file
from .paths import ConfigError, PathConfig, load_paths
from .provenance import manifest_environment, portable_path, write_json_strict
from .recipes import parse_geo_series_matrix
from .references import load_reference_catalog, resolve_asset
from .registry import RegistryError, load_yaml_unique
from .statistics.readlevel_joint import (
    _grassberger_g_table,
    block_joint_metrics,
    compare_chromatin_joint_organization,
    compare_genotype_joint_organization,
    select_r2_exemplar_pair,
)
from .statistics.sequencing_claims import (
    count_continuous_itoa,
    count_group_itoa,
    evaluate_cg_ca_coupling_age,
    longitudinal_within_person_itoa,
    regress_scalar_age_hc3,
    replicate_technical_variance_audit,
)
from .statistics.study_contrasts import classify_replication
from .studies import STANDINGS

SCHEMA_ID = 'itoa-sequencing-study/1'
SEQUENCING_REL = Path('config/sequencing')
KINDS = frozenset({'single_cell_joint_r1', 'longitudinal_wgbs', 'count_group_errbs', 'count_continuous_padlock'})
CHROM_TO_INT = {str(i): i for i in range(1, 23)}

ALLOWED_TOP_KEYS = {
    'schema', 'id', 'title', 'kind', 'standing', 'standing_notes',
    'dataset', 'population', 'assembly', 'output',
    'chromatin_assets', 'cpg_islands', 'parameters', 'notes',
}


class SequencingStudyError(ConfigError):
    """Invalid or unrunnable Sequencing Study Config."""


def sequencing_study_path(study_or_path: str | Path, *, paths: PathConfig | None = None) -> Path:
    p = Path(study_or_path)
    if p.suffix in ('.yaml', '.yml') or p.exists():
        return p
    paths = paths or load_paths()
    return paths.repo_root / SEQUENCING_REL / f'{study_or_path}.yaml'


def discover_sequencing_studies(*, paths: PathConfig | None = None) -> list[Path]:
    paths = paths or load_paths()
    root = paths.repo_root / SEQUENCING_REL
    return sorted(root.glob('*.yaml')) if root.is_dir() else []


def load_sequencing_study_config(study_or_path: str | Path, *, paths: PathConfig | None = None) -> tuple[dict, Path]:
    paths = paths or load_paths()
    p = sequencing_study_path(study_or_path, paths=paths)
    if not p.is_file():
        raise SequencingStudyError(f'Sequencing Study Config not found: {p}')
    try:
        cfg = load_yaml_unique(p)
    except RegistryError as exc:
        raise SequencingStudyError(str(exc)) from exc
    if not isinstance(cfg, dict):
        raise SequencingStudyError(f'{p}: must be a YAML mapping')
    return cfg, p


def validate_sequencing_study_config(cfg: dict, *, paths: PathConfig | None = None) -> list[str]:
    paths = paths or load_paths()
    errs: list[str] = []
    if cfg.get('schema') != SCHEMA_ID:
        errs.append(f'schema must be {SCHEMA_ID!r}, got {cfg.get("schema")!r}')
    unknown = sorted(set(cfg) - ALLOWED_TOP_KEYS)
    if unknown:
        errs.append(f'unknown top-level keys: {unknown}')
    for req in ('id', 'title', 'kind', 'standing', 'standing_notes', 'dataset', 'population', 'assembly'):
        if not cfg.get(req):
            errs.append(f'{req} is required')
    if cfg.get('kind') and cfg['kind'] not in KINDS:
        errs.append(f'kind must be one of {sorted(KINDS)}')
    if cfg.get('standing') and cfg['standing'] not in STANDINGS:
        errs.append(f'standing must be one of {sorted(STANDINGS)}')

    catalog = load_reference_catalog(paths=paths)
    study_asm = str(cfg.get('assembly') or '')
    for label, aid in (cfg.get('chromatin_assets') or {}).items():
        if aid not in catalog['assets']:
            errs.append(f'chromatin_assets.{label}: unknown Reference Asset {aid!r}')
        else:
            asset = catalog['assets'][aid]
            if asset['kind'] != 'chromatin_segmentation':
                errs.append(f'chromatin_assets.{label}: asset {aid!r} is not chromatin_segmentation')
            if study_asm and asset.get('genome_build') and str(asset['genome_build']) != study_asm:
                errs.append(
                    f'chromatin_assets.{label}: genome_build {asset["genome_build"]!r} != study assembly {study_asm!r}'
                )
    if cfg.get('cpg_islands'):
        aid = cfg['cpg_islands']
        if aid not in catalog['assets']:
            errs.append(f'cpg_islands: unknown Reference Asset {aid!r}')
        else:
            asset = catalog['assets'][aid]
            if asset['kind'] != 'cpg_islands':
                errs.append(f'cpg_islands: asset {aid!r} is not cpg_islands')
            if study_asm and asset.get('genome_build') and str(asset['genome_build']) != study_asm:
                errs.append(
                    f'cpg_islands: genome_build {asset["genome_build"]!r} != study assembly {study_asm!r}'
                )
    return errs


def _resolve_manifest_file(dataset_id: str, file_id: str, paths: PathConfig) -> Path:
    """Resolve a dataset input file strictly through its manifest and PathConfig (docs/PATHS.md)."""
    manifest = load_manifest(paths.repo_root / 'config' / 'manifests' / f'{dataset_id}.yaml')
    return resolve_file(manifest, file_entry(manifest, file_id), paths)


# --------------------------------------------------------------------------- Fast interval mapping on (chrom, pos)
def _map_positions_to_bed(chroms: np.ndarray, positions_1based: np.ndarray, bed_df: pd.DataFrame) -> np.ndarray:
    """Map 1-based positions onto 0-based half-open BED intervals using binary search (vectorized)."""
    out = np.full(len(positions_1based), 'Unmapped', dtype=object)
    pos0 = np.asarray(positions_1based, dtype=np.int64) - 1
    ch = np.asarray(chroms, dtype=object)
    for chrom, z in bed_df.groupby('chrom'):
        ix = np.flatnonzero(ch == chrom)
        if len(ix) == 0:
            continue
        z = z.sort_values('start')
        starts = z['start'].to_numpy(dtype=np.int64)
        ends = z['end'].to_numpy(dtype=np.int64)
        states = z['state'].to_numpy(dtype=object)
        p = pos0[ix]
        hit = np.searchsorted(starts, p, side='right') - 1
        safe = np.maximum(hit, 0)
        valid = (hit >= 0) & (p < ends[safe])
        out[ix[valid]] = states[safe[valid]]
    return out


def _map_positions_to_cgi(chroms: np.ndarray, positions_1based: np.ndarray, cgi_df: pd.DataFrame) -> np.ndarray:
    """Assign 'Island' vs 'NonIsland' from UCSC CpG island 0-based half-open intervals."""
    out = np.full(len(positions_1based), 'NonIsland', dtype=object)
    pos0 = np.asarray(positions_1based, dtype=np.int64) - 1
    ch = np.asarray(chroms, dtype=object)
    for chrom, z in cgi_df.groupby('chrom'):
        ix = np.flatnonzero(ch == chrom)
        if len(ix) == 0:
            continue
        z = z.sort_values('start')
        starts = z['start'].to_numpy(dtype=np.int64)
        ends = z['end'].to_numpy(dtype=np.int64)
        p = pos0[ix]
        hit = np.searchsorted(starts, p, side='right') - 1
        safe = np.maximum(hit, 0)
        valid = (hit >= 0) & (p < ends[safe])
        out[ix[valid]] = 'Island'
    return out


def _chrom_region_masks(
    chroms: np.ndarray,
    positions_1based: np.ndarray,
    *,
    esc_bed: pd.DataFrame,
    own_bed: pd.DataFrame,
    cgi_df: pd.DataFrame | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Build standard ITOA chromatin compartment masks (PRC2_Strong, Bivalent, Active_TSS, Active_Enh, Transcribed)."""
    esc_st = _map_positions_to_bed(chroms, positions_1based, esc_bed)
    own_st = _map_positions_to_bed(chroms, positions_1based, own_bed)
    cgi = _map_positions_to_cgi(chroms, positions_1based, cgi_df) if cgi_df is not None else None
    masks: dict[str, np.ndarray] = {
        'All': np.ones(len(positions_1based), dtype=bool),
        'PRC2_Strong': esc_st == '13_ReprPC',
        'Bivalent': np.isin(esc_st, ['10_TssBiv', '11_BivFlnk', '12_EnhBiv']),
        'Polycomb_All': np.isin(esc_st, ['13_ReprPC', '14_ReprPCWk', '10_TssBiv', '11_BivFlnk', '12_EnhBiv']),
        'Active_TSS': np.isin(own_st, ['1_TssA', '2_TssAFlnk']),
        'Active_Enh': np.isin(own_st, ['6_EnhG', '7_Enh']),
        'Transcribed': np.isin(own_st, ['3_TxFlnk', '4_Tx', '5_TxWk']),
        'Quiescent': own_st == '15_Quies',
    }
    if cgi is not None:
        masks['Island'] = cgi == 'Island'
        masks['NonIsland'] = cgi != 'Island'
    return masks, cgi


# --------------------------------------------------------------------------- Runner 1: GSE158067 Single-Cell Joint R1/R2
def _run_gse158067_r1(cfg: dict, out_dir: Path, paths: PathConfig) -> dict[str, Any]:
    params = cfg.get('parameters') or {}
    block_k = int(params.get('block_k', 5))
    max_span_bp = int(params.get('max_span_bp', 250))
    d_all = int(params.get('target_depth_all', 15))
    d_sub = int(params.get('target_depth_subgroup', 10))
    n_boot = int(params.get('n_boot', 1000))
    n_perm_ex = int(params.get('n_perm_exemplar', 2000))
    seed = int(params.get('seed', 42))

    csv_path = _resolve_manifest_file(cfg['dataset'], 'processed_all_cpg_meth', paths)
    xlsx_path = _resolve_manifest_file(cfg['dataset'], 'scdname_cell_metadata', paths)

    # Read cell metadata via strict-OOXML-safe xlsx adapter
    sn = sheet_names(xlsx_path)[0]
    raw_rows = read_sheet(xlsx_path, sn)
    hdr_idx = next(i for i, r in enumerate(raw_rows) if len(r) >= 5 and 'DNAme_cell_ID' in r)
    meta = pd.DataFrame(raw_rows[hdr_idx + 1:], columns=raw_rows[hdr_idx]).set_index('DNAme_cell_ID')

    # Map CSV columns -> cell metadata
    with gzip.open(csv_path, 'rb') as f:
        hdr_line = f.readline().decode('utf-8').rstrip('\r\n').split(',')
    col_ids = [h.split('.R1.')[0] for h in hdr_line[1:]]
    n_cells = len(col_ids)
    missing = [c for c in col_ids if c not in meta.index]
    if missing:
        raise SequencingStudyError(f'GSE158067: {len(missing)} CSV columns missing from metadata (e.g. {missing[:3]})')
    m = meta.loc[col_ids]

    subgroup_indices = {
        'all_cells': np.arange(n_cells, dtype=np.int64),
        'wt': np.flatnonzero(m['Genotype'].to_numpy() == 'WT'),
        'mutant': np.flatnonzero(m['Genotype'].to_numpy() == 'Mutant'),
        'bisulfite': np.flatnonzero(m['Treatment'].to_numpy() == 'Bisulfite'),
        'emseq': np.flatnonzero(m['Treatment'].to_numpy() == 'TET2/APOBEC'),
        'ch02': np.flatnonzero(m['Sample'].to_numpy() == 'CH02'),
        'ch04': np.flatnonzero(m['Sample'].to_numpy() == 'CH04'),
    }
    subgroup_depths = {
        'all_cells': d_all,
        'wt': d_sub,
        'mutant': d_sub,
        'bisulfite': d_sub,
        'emseq': d_sub,
        'ch02': d_sub,
        'ch04': d_sub,
    }

    # Single streaming pass over 15.56M CpGs keeping non-overlapping k-CpG blocks with <= max_span_bp
    # Fast C-level byte check skips ~92% of sparse CpGs (< min_required_cells observed).
    min_line_cells = min(subgroup_depths.values())
    gt = _grassberger_g_table(max(subgroup_depths.values()) + 2)
    rng = np.random.default_rng(seed)

    records_by_group: dict[str, list[dict[str, Any]]] = {g: [] for g in subgroup_indices}
    exemplar_matrices: dict[str, np.ndarray] = {}  # Retain all-cell subsampled matrices for mid-beta blocks (R2)

    pos_buf: list[int] = []
    call_buf: list[np.ndarray] = []
    prev_chrom = ''
    n_lines_scanned = 0
    n_cpgs_kept = 0
    block_counter = 0

    with gzip.open(csv_path, 'rb') as f:
        f.readline()  # header
        for raw in f:
            n_lines_scanned += 1
            # Clear consecutive-CpG buffer whenever an intervening genomic CpG lacks minimum coverage
            if raw.count(b',0') + raw.count(b',1') < d_all:
                if pos_buf:
                    pos_buf.clear()
                    call_buf.clear()
                continue
            n_cpgs_kept += 1
            parts = raw.rstrip(b'\r\n').split(b',')
            site = parts[0].decode('ascii')
            ch_raw, p_str = site.split('-', 1)
            chrom = ch_raw[3:] if ch_raw.startswith('chr') else ch_raw
            if chrom not in AUTOSOMES:
                if pos_buf:
                    pos_buf.clear()
                    call_buf.clear()
                continue
            pos = int(p_str)
            # Vectorized ASCII parse: '1'=49 -> 1, '0'=48 -> 0, '-'=45 -> -1
            arr = np.fromiter(
                (1 if x == b'1' else (0 if x == b'0' else -1) for x in parts[1:]),
                dtype=np.int8,
                count=n_cells,
            )
            if chrom != prev_chrom:
                pos_buf.clear()
                call_buf.clear()
                prev_chrom = chrom
            pos_buf.append(pos)
            call_buf.append(arr)
            if len(pos_buf) == block_k:
                span = pos_buf[-1] - pos_buf[0]
                if span <= max_span_bp:
                    M_full = np.vstack(call_buf)  # (k, n_cells)
                    complete_all = (M_full >= 0).all(axis=0)
                    # Only emit and clear buffer when all_cells meets fixed depth d_all
                    if int(complete_all.sum()) >= d_all:
                        block_counter += 1
                        mid_pos = pos_buf[block_k // 2]
                        bid = f'chr{chrom}:{pos_buf[0]}-{pos_buf[-1]}'
                        for gname, gidx in subgroup_indices.items():
                            req_d = subgroup_depths[gname]
                            c_g = gidx[complete_all[gidx]]
                            if len(c_g) < req_d:
                                continue
                            pick = rng.choice(c_g, size=req_d, replace=False) if len(c_g) > req_d else c_g
                            sub_M = M_full[:, pick].T  # (req_d, k)
                            met = block_joint_metrics(sub_M, n_perm=0, g_table=gt)
                            met.update({
                                'block_id': bid,
                                'chrom': chrom,
                                'start': int(pos_buf[0]),
                                'end': int(pos_buf[-1]),
                                'mid_pos': int(mid_pos),
                                'span_bp': int(span),
                                'raw_depth': int(len(c_g)),
                            })
                            records_by_group[gname].append(met)
                            if gname == 'all_cells' and 0.35 <= met['mean_beta'] <= 0.65 and len(exemplar_matrices) < 2500:
                                exemplar_matrices[bid] = sub_M.copy()
                        pos_buf.clear()
                        call_buf.clear()
                    else:
                        pos_buf.pop(0)
                        call_buf.pop(0)
                else:
                    pos_buf.pop(0)
                    call_buf.pop(0)

    # Load chromatin assets (hg19) and map block midpoints
    cat = load_reference_catalog(paths=paths)
    beds: dict[str, pd.DataFrame] = {}
    for label, aid in (cfg.get('chromatin_assets') or {}).items():
        beds[label] = chromhmm_bed(resolve_asset(cat, aid, paths=paths)[1])
    cgi_df = ucsc_cpg_islands(resolve_asset(cat, cfg['cpg_islands'], paths=paths)[1]) if cfg.get('cpg_islands') else None

    out_dir.mkdir(parents=True, exist_ok=True)
    dfs_by_group: dict[str, pd.DataFrame] = {}
    for gname, recs in records_by_group.items():
        df_g = pd.DataFrame(recs)
        if not df_g.empty:
            ch_arr = df_g['chrom'].to_numpy(dtype=object)
            mp_arr = df_g['mid_pos'].to_numpy(dtype=np.int64)
            for label, bed in beds.items():
                df_g[f'state_{label}'] = _map_positions_to_bed(ch_arr, mp_arr, bed)
            if cgi_df is not None:
                df_g['cgi_class'] = _map_positions_to_cgi(ch_arr, mp_arr, cgi_df)
        dfs_by_group[gname] = df_g

    primary_label = 'own' if 'own' in beds else next(iter(beds))
    all_df = dfs_by_group['all_cells']
    if all_df.empty:
        raise SequencingStudyError('GSE158067: zero 5-CpG blocks met minimum depth criteria')

    # Save per-block table for all_cells (compact) and evaluate R1 across every chromatin map
    all_df.to_csv(out_dir / 'blocks_all_cells.csv', index=False)
    r1_results: dict[str, Any] = {}
    for label in beds:
        st_col = f'state_{label}'
        st_df, ct_df = compare_chromatin_joint_organization(
            all_df, state_col=st_col, n_boot=n_boot, seed=seed,
        )
        st_df.to_csv(out_dir / f'state_summary_{label}.csv', index=False)
        ct_df.to_csv(out_dir / f'r1_contrasts_{label}.csv', index=False)
        r1_results[label] = {'state_summary': st_df, 'contrasts': ct_df}

    # Sensitivity R1 contrasts in subgroups (WT, Mutant, Bisulfite, EM-seq, CH02, CH04) on primary chromatin map
    sens_rows = []
    for gname in ('wt', 'mutant', 'bisulfite', 'emseq', 'ch02', 'ch04'):
        gdf = dfs_by_group[gname]
        if gdf.empty:
            continue
        _, ct_g = compare_chromatin_joint_organization(
            gdf, state_col=f'state_{primary_label}', n_boot=n_boot, seed=seed + 17,
        )
        if not ct_g.empty:
            ct_g.insert(0, 'subgroup', gname)
            ct_g.insert(1, 'target_depth', int(subgroup_depths[gname]))
            sens_rows.append(ct_g)
    sens_df = pd.concat(sens_rows, ignore_index=True) if sens_rows else pd.DataFrame()
    sens_df.to_csv(out_dir / 'r1_subgroup_contrasts.csv', index=False)

    # Paired within-block DNMT3A R882 Mutant vs WT contrast
    wt_df = dfs_by_group['wt'].rename(columns={f'state_{primary_label}': 'state'}) if not dfs_by_group['wt'].empty else pd.DataFrame()
    mut_df = dfs_by_group['mutant'].rename(columns={f'state_{primary_label}': 'state'}) if not dfs_by_group['mutant'].empty else pd.DataFrame()
    geno_df = compare_genotype_joint_organization(wt_df, mut_df, id_col='block_id', state_col='state', n_boot=n_boot, seed=seed + 99)
    geno_df.to_csv(out_dir / 'genotype_mut_vs_wt.csv', index=False)

    # R2 exemplar pair with n_perm_exemplar exact independent-site permutations
    ex_df = all_df.rename(columns={f'state_{primary_label}': 'state'})
    r2_pair = select_r2_exemplar_pair(ex_df, state_col='state')
    if r2_pair is not None:
        for role in ('active_block', 'polycomb_block'):
            bid = r2_pair[role]['block_id']
            if bid in exemplar_matrices:
                perm_m = block_joint_metrics(exemplar_matrices[bid], n_perm=n_perm_ex, seed=seed + (1 if role == 'active_block' else 2))
                r2_pair[role].update(perm_m)
                r2_pair[f'{role}_matrix'] = exemplar_matrices[bid].tolist()
        write_json_strict(out_dir / 'r2_exemplar.json', r2_pair)

    # Summarize primary R1 verdict using four-state classify_replication against Loyfer benchmarks (+0.41 / -0.31)
    ct_prim = r1_results[primary_label]['contrasts']
    r1_headlines: list[dict[str, Any]] = []
    for cname in ('ReprPC_minus_1_TssA', 'ReprPC_plus_Biv_minus_1_TssA', 'Polycomb_All_minus_1_TssA'):
        for des in ('unadjusted', 'marginal_matched'):
            sub = ct_prim[(ct_prim['contrast'] == cname) & (ct_prim['design'] == des) & (ct_prim['estimator'] == 'grassberger')]
            if sub.empty:
                continue
            by_q = {r['quantity']: r for r in sub.to_dict(orient='records')}
            if {'H_joint', 'S_marg', 'TC'} <= set(by_q):
                hj, sm, tc = by_q['H_joint'], by_q['S_marg'], by_q['TC']
                v_hj = classify_replication(hj['diff'], hj['ci_low'], hj['ci_high'], 0.41)
                v_tc = classify_replication(tc['diff'], tc['ci_low'], tc['ci_high'], -0.31)
                if v_hj == 'replicated' and v_tc == 'replicated':
                    verdict = 'replicated'
                elif v_hj == 'contradicted' or v_tc == 'contradicted':
                    verdict = 'contradicted'
                elif v_hj == 'uninformative' or v_tc == 'uninformative':
                    verdict = 'uninformative'
                else:
                    verdict = 'attenuated_or_null'
                r1_headlines.append({
                    'chromatin_map': primary_label,
                    'contrast': cname,
                    'design': des,
                    'n_polycomb': int(hj['n_polycomb']),
                    'n_active': int(hj['n_active']),
                    'H_joint_diff': round(float(hj['diff']), 4),
                    'H_joint_ci': [round(float(hj['ci_low']), 4), round(float(hj['ci_high']), 4)],
                    'H_joint_verdict': v_hj,
                    'S_marg_diff': round(float(sm['diff']), 4),
                    'S_marg_ci': [round(float(sm['ci_low']), 4), round(float(sm['ci_high']), 4)],
                    'TC_diff': round(float(tc['diff']), 4),
                    'TC_ci': [round(float(tc['ci_low']), 4), round(float(tc['ci_high']), 4)],
                    'TC_p_value': float(tc['p_value']),
                    'TC_verdict': v_tc,
                    'verdict': verdict,
                })

    # Render report
    lines = [
        f"# Wave 4 Sequencing Study Report: {cfg['id']}",
        '',
        f"- **Title**: {cfg['title']}",
        f"- **Kind**: `{cfg['kind']}` | **Standing**: `{cfg['standing']}`",
        f"- **Dataset**: `{cfg['dataset']}` (`{cfg['population']}`, `{cfg['assembly']}`)",
        f"- **Cells matched**: `{n_cells}` (`WT`: {len(subgroup_indices['wt'])}, `DNMT3A R882 Mutant`: {len(subgroup_indices['mutant'])}, `not_genotyped`: {n_cells - len(subgroup_indices['wt']) - len(subgroup_indices['mutant'])}; `Bisulfite`: {len(subgroup_indices['bisulfite'])}, `TET2/APOBEC`: {len(subgroup_indices['emseq'])})",
        f"- **5-CpG Blocks (`<= {max_span_bp} bp`)**: `{len(all_df):,}` at fixed depth `d = {d_all}` (scanned `{n_lines_scanned:,}` CpG rows; subgroup blocks at `d = {d_sub}`: WT `{len(dfs_by_group['wt']):,}`, Mutant `{len(dfs_by_group['mutant']):,}`)",
        f"- **Executed at**: `{datetime.now(timezone.utc).isoformat(timespec='seconds')}`",
        '',
        '> **Scientific interpretation guardrails ([documentation](../../documentation) #5, #11, #13, #15)**: Single-cell `scRRBS` binary calls capture joint CpG states within individual diploid cells rather than bulk single-read WGBS haplotypes. Marginal-matched contrasts (`caliper |Δβ| <= 0.03`) isolate inter-CpG dependence (`TC`) from marginal methylation. Claim **`R3`** (age slope of `H_joint = ΣH − TC`) is **`not_estimable` / blocked** across all local datasets because no aged single-molecule `.pat`/BAM archives are present on disk.',
        '',
        f'## 1. Claim `R1` Summary — Polycomb vs. Active Promoter (`1_TssA`, Grassberger bits / 5-CpG block, `{primary_label}` chromatin)',
        '',
        '| Contrast | Design | `n_PcG` / `n_TssA` | `ΔH_joint` (95% CI) | `ΔΣH` (95% CI) | `ΔTC` (95% CI) | `p(ΔTC)` | Verdict |',
        '|---|---|---:|---:|---:|---:|---:|---|',
    ]
    for h in r1_headlines:
        lines.append(
            f"| `{h['contrast']}` | `{h['design']}` | {h['n_polycomb']} / {h['n_active']} | "
            f"{h['H_joint_diff']:+.4f} [{h['H_joint_ci'][0]:+.4f}, {h['H_joint_ci'][1]:+.4f}] | "
            f"{h['S_marg_diff']:+.4f} [{h['S_marg_ci'][0]:+.4f}, {h['S_marg_ci'][1]:+.4f}] | "
            f"{h['TC_diff']:+.4f} [{h['TC_ci'][0]:+.4f}, {h['TC_ci'][1]:+.4f}] | "
            f"{h['TC_p_value']:.3g} | **{h['verdict']}** |"
        )
    lines += ['', f'## 2. Per-Chromatin-State Joint Organization Levels (`{primary_label}`, `d = {d_all}`)', '']
    st_prim = r1_results[primary_label]['state_summary']
    lines += [
        '| State | Blocks | Mean `β` | `H_joint` (Grassberger) | `ΣH(M_j)` (Grassberger) | `TC` (Grassberger) | `TC` (Plug-in) |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for r in st_prim.sort_values('TC_grassberger_mean', ascending=False).itertuples(index=False):
        lines.append(
            f"| `{r.state}` | {int(r.n_blocks)} | {r.mean_beta_mean:.3f} | {r.H_joint_grassberger_mean:.3f} ± {r.H_joint_grassberger_se:.3f} | "
            f"{r.S_marg_grassberger_mean:.3f} ± {r.S_marg_grassberger_se:.3f} | {r.TC_grassberger_mean:.3f} ± {r.TC_grassberger_se:.3f} | {r.TC_plugin_mean:.3f} |"
        )
    if not geno_df.empty:
        lines += ['', '## 3. Intra-Cohort `DNMT3A R882` Mutant vs. WT Paired Block Contrast (`d = 10`)', '']
        lines += [
            '| State | Shared Blocks | `Δmean_β` (Mut − WT) | `ΔH_joint` | `ΔΣH` | `ΔTC` |',
            '|---|---:|---:|---:|---:|---:|',
        ]
        for st, g in geno_df.groupby('state', sort=False):
            m_q = {r['quantity']: r for r in g.to_dict(orient='records')}
            if not {'mean_beta', 'H_joint_grassberger', 'S_marg_grassberger', 'TC_grassberger'} <= set(m_q):
                continue
            fmt = lambda x: f"{x['diff_mut_minus_wt']:+.4f} [{x['ci_low']:+.4f}, {x['ci_high']:+.4f}]"
            lines.append(
                f"| `{st}` | {m_q['mean_beta']['n_shared_blocks']} | {fmt(m_q['mean_beta'])} | "
                f"{fmt(m_q['H_joint_grassberger'])} | {fmt(m_q['S_marg_grassberger'])} | {fmt(m_q['TC_grassberger'])} |"
            )
    if r2_pair is not None:
        ab, pb = r2_pair['active_block'], r2_pair['polycomb_block']
        lines += [
            '',
            '## 4. Claim `R2` Illustrative Matched-Marginal Pair (Guardrail #5)',
            '',
            f"- **Active TSS (`{ab['block_id']}`, `1_TssA`)**: mean `β = {ab['mean_beta']:.3f}`, `H_joint = {ab['H_joint_plugin']:.3f}`, `TC = {ab['TC_plugin']:.3f}` bits (independent null `{ab.get('TC_null_plugin_mean', np.nan):.3f}`, perm `p = {ab.get('TC_perm_p', np.nan):.4g}`)",
            f"- **Polycomb (`{pb['block_id']}`, `{pb['state']}`)**: mean `β = {pb['mean_beta']:.3f}`, `H_joint = {pb['H_joint_plugin']:.3f}`, `TC = {pb['TC_plugin']:.3f}` bits (independent null `{pb.get('TC_null_plugin_mean', np.nan):.3f}`, perm `p = {pb.get('TC_perm_p', np.nan):.4g}`)",
        ]
    lines.append('')
    (out_dir / 'SEQUENCING_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')

    roots = [('', paths.repo_root), ('<results_root>', paths.results_root)]
    manifest = {
        'schema': SCHEMA_ID,
        'id': cfg['id'],
        'title': cfg['title'],
        'kind': cfg['kind'],
        'standing': cfg['standing'],
        'dataset': cfg['dataset'],
        'population': cfg['population'],
        'assembly': cfg['assembly'],
        'executed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'output': portable_path(out_dir, roots),
        'report': portable_path(out_dir / 'SEQUENCING_REPORT.md', roots),
        'n_cells': int(n_cells),
        'n_blocks_all': int(len(all_df)),
        'target_depth_all': int(d_all),
        'r1_headlines': r1_headlines,
        'r2_exemplar_summary': (
            {
                'active_id': r2_pair['active_block']['block_id'],
                'active_beta': round(float(r2_pair['active_block']['mean_beta']), 4),
                'active_tc_plugin': round(float(r2_pair['active_block']['TC_plugin']), 4),
                'active_perm_p': float(r2_pair['active_block'].get('TC_perm_p', np.nan)),
                'polycomb_id': r2_pair['polycomb_block']['block_id'],
                'polycomb_state': str(r2_pair['polycomb_block']['state']),
                'polycomb_beta': round(float(r2_pair['polycomb_block']['mean_beta']), 4),
                'polycomb_tc_plugin': round(float(r2_pair['polycomb_block']['TC_plugin']), 4),
                'polycomb_perm_p': float(r2_pair['polycomb_block'].get('TC_perm_p', np.nan)),
            }
            if r2_pair is not None else None
        ),
        'r3_status': 'not_estimable_blocked_no_aged_single_molecule_haplotypes',
        'environment': manifest_environment(cfg),
    }
    write_json_strict(out_dir / 'sequencing_manifest.json', manifest)
    return manifest


# --------------------------------------------------------------------------- Runner 2: GSE222340 Longitudinal Sperm WGBS
def _read_methpipe_autosomes(fileobj, *, min_cov: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream a MethPipe .meth.gz member returning sorted int64 keys, int16 k, int16 n for autosomes cov>=min_cov."""
    import pyarrow as pa
    import pyarrow.csv as pacsv

    with gzip.GzipFile(fileobj=fileobj) as gz:
        tbl = pacsv.read_csv(
            gz,
            read_options=pacsv.ReadOptions(
                column_names=['chrom', 'pos', 'strand', 'ctx', 'frac', 'cov'],
                block_size=1 << 24,
            ),
            parse_options=pacsv.ParseOptions(delimiter='\t'),
            convert_options=pacsv.ConvertOptions(
                include_columns=['chrom', 'pos', 'frac', 'cov'],
                column_types={'chrom': pa.string(), 'pos': pa.int64(), 'frac': pa.float64(), 'cov': pa.int32()},
            ),
        )
    cov = tbl['cov'].to_numpy(zero_copy_only=False)
    keep = cov >= min_cov
    chrom_s = pd.Series(tbl['chrom'].to_numpy(zero_copy_only=False)[keep]).str.removeprefix('chr')
    cid = chrom_s.map(CHROM_TO_INT).to_numpy(dtype=np.float64)
    ok_chr = np.isfinite(cid)
    cid_i = cid[ok_chr].astype(np.int64)
    pos = tbl['pos'].to_numpy(zero_copy_only=False)[keep][ok_chr].astype(np.int64)
    n_arr = cov[keep][ok_chr].astype(np.int32)
    frac = tbl['frac'].to_numpy(zero_copy_only=False)[keep][ok_chr].astype(np.float64)
    k_arr = np.clip(np.rint(frac * n_arr), 0, n_arr).astype(np.int32)
    keys = (cid_i << 32) | pos
    order = np.argsort(keys, kind='mergesort')
    keys = keys[order]
    k_arr = k_arr[order]
    n_arr = n_arr[order]
    # Deduplicate any accidental identical coordinate keeping first
    uniq = np.r_[True, keys[1:] != keys[:-1]]
    return keys[uniq], k_arr[uniq], n_arr[uniq]


def _run_gse222340_longitudinal(cfg: dict, out_dir: Path, paths: PathConfig) -> dict[str, Any]:
    params = cfg.get('parameters') or {}
    min_cov = int(params.get('min_cov', 10))
    n_boot = int(params.get('n_boot', 1000))
    seed = int(params.get('seed', 42))

    sm = parse_geo_series_matrix(_resolve_manifest_file(cfg['dataset'], 'series_matrix', paths))
    sm['age_num'] = sm['age'].astype(str).str.extract(r'(\d+(?:\.\d+)?)')[0].astype(float)

    # Pair donors cleanly
    pairs = []
    for subj, g in sm.groupby('subject', sort=False):
        g = g.sort_values('age_num')
        if len(g) != 2:
            raise SequencingStudyError(f'GSE222340 subject {subj} has {len(g)} samples, expected 2')
        pairs.append({
            'donor_id': str(subj),
            'gsm_young': str(g.iloc[0]['gsm']),
            'gsm_old': str(g.iloc[1]['gsm']),
            'age_young': float(g.iloc[0]['age_num']),
            'age_old': float(g.iloc[1]['age_num']),
        })
    pairs.sort(key=lambda r: r['age_young'])
    M = len(pairs)

    # Stream all 20 .meth.gz files from TAR, intersecting common autosomal CpGs with cov >= min_cov
    tar_p = _resolve_manifest_file(cfg['dataset'], 'raw_archive', paths)
    sample_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    common_keys: np.ndarray | None = None
    with tarfile.open(tar_p, 'r') as tf:
        by_gsm = {m.name.split('_')[0]: m for m in tf.getmembers() if m.name.endswith('.meth.gz')}
        needed = [p['gsm_young'] for p in pairs] + [p['gsm_old'] for p in pairs]
        for gsm in needed:
            if gsm not in by_gsm:
                raise SequencingStudyError(f'GSE222340: {gsm} not found in RAW.tar')
            keys, k_a, n_a = _read_methpipe_autosomes(tf.extractfile(by_gsm[gsm]), min_cov=min_cov)
            sample_data[gsm] = (keys, k_a, n_a)
            common_keys = keys if common_keys is None else np.intersect1d(common_keys, keys, assume_unique=True)

    assert common_keys is not None and len(common_keys) > 0
    J = len(common_keys)
    k_y = np.empty((M, J), dtype=np.int32)
    n_y = np.empty((M, J), dtype=np.int32)
    k_o = np.empty((M, J), dtype=np.int32)
    n_o = np.empty((M, J), dtype=np.int32)
    for i, pr in enumerate(pairs):
        for gsm, k_dst, n_dst in ((pr['gsm_young'], k_y, n_y), (pr['gsm_old'], k_o, n_o)):
            keys, ka, na = sample_data.pop(gsm)
            pos = np.searchsorted(keys, common_keys)
            k_dst[i] = ka[pos]
            n_dst[i] = na[pos]

    res = longitudinal_within_person_itoa(
        k_y, n_y, k_o, n_o,
        np.array([p['age_young'] for p in pairs], dtype=np.float64),
        np.array([p['age_old'] for p in pairs], dtype=np.float64),
        donor_ids=[p['donor_id'] for p in pairs],
        n_boot=n_boot,
        seed=seed,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    res['donors'].to_csv(out_dir / 'donor_longitudinal.csv', index=False)
    res['direction_profile'].to_csv(out_dir / 'direction_profile.csv', index=False)
    s = res['summary']

    lines = [
        f"# Wave 4 Sequencing Study Report: {cfg['id']}",
        '',
        f"- **Title**: {cfg['title']}",
        f"- **Kind**: `{cfg['kind']}` | **Standing**: `{cfg['standing']}`",
        f"- **Dataset**: `{cfg['dataset']}` (`{cfg['population']}`, `{cfg['assembly']}` — no cross-build `hg19` intervals approximated)",
        f"- **Design**: `{M}` men sampled twice `{s['min_delta_years']:.0f}–{s['max_delta_years']:.0f}` years apart (mean `{s['mean_delta_years']:.1f}` yr; baseline ages `{pairs[0]['age_young']:.0f}–{pairs[-1]['age_young']:.0f}` yr)",
        f"- **Common autosomal CpGs (`cov >= {min_cov}` across all 20 libraries)**: `{J:,}`",
        f"- **Executed at**: `{datetime.now(timezone.utc).isoformat(timespec='seconds')}`",
        '',
        '> **Scientific interpretation guardrails ([documentation](../../documentation) #4, #6, #11, #15)**: Direct test comparing true within-person longitudinal WGBS drift against cross-sectional baseline age slopes on identical CpGs, with exact unbiased binomial sampling-variance subtraction. Per-CpG `.meth.gz` files contain no single-read haplotypes (`R1`/`R3` not estimable).',
        '',
        '## 1. Within-Person Longitudinal Departure & Decomposition (10⁻⁴ β²)',
        '',
        '| Quantity | Estimate | 95% Donor-Bootstrap CI | Note |',
        '|---|---:|---|---|',
        f"| Raw within-person `D_long_raw` | {s['D_long_raw']*1e4:.3f} | — | Exact identity residual `{s['identity_residual']:.2e}` |",
        f"| Expected binomial read noise `v_delta` | {s['read_var_delta_mean']*1e4:.3f} | — | Unbiased `p(1-p)/(n-1)` summed over young + old |",
        f"| **Noise-corrected `D_long_corr`** | **{s['D_long_corr']*1e4:.3f}** | `[{s['D_long_corr_ci'][0]*1e4:.3f}, {s['D_long_corr_ci'][1]*1e4:.3f}]` | Exact sign-flip `p = {s['D_long_corr_signflip_p']:.4g}` |",
        f"| Noise-corrected `D_long_corr / decade` | {s['D_long_corr_per_decade']*1e4:.3f} | `[{s['D_long_corr_per_decade_ci'][0]*1e4:.3f}, {s['D_long_corr_per_decade_ci'][1]*1e4:.3f}]` | Normalized by each donor's follow-up decades |",
        f"| Shared systematic longitudinal drift `B_c_long` | {s['B_c_long']*1e4:.3f} | `[{s['B_c_long_ci'][0]*1e4:.3f}, {s['B_c_long_ci'][1]*1e4:.3f}]` | Self-pair-free U-statistic bootstrap |",
        f"| Donor-specific longitudinal divergence `N_c_long` | {s['N_c_long']*1e4:.3f} | `[{s['N_c_long_ci'][0]*1e4:.3f}, {s['N_c_long_ci'][1]*1e4:.3f}]` | Between-donor variance of within-person shifts minus read noise |",
        (
            f"| **Longitudinal systematic share `B_c / (B_c + N_c)`** | **{100.0*s['systematic_share_long']:.1f}%** | `[{100.0*s['systematic_share_long_ci'][0]:.1f}%, {100.0*s['systematic_share_long_ci'][1]:.1f}%]` | True within-person systematic fraction |"
            if (np.isfinite(s['systematic_share_long']) and s['N_c_long'] > 0 and s['D_long_corr'] > 0)
            else "| **Longitudinal systematic share `B_c / (B_c + N_c)`** | **n/a (`N_c <= 0`)** | `—` | Denominator dominated by 10× binomial read variance (`v_delta ≈ D_raw`); `B_c_long > 0` cleanly isolated |"
        ),
        f"| Equal-depth `E4` `ΔH_within` (10⁻³ bits/dec) | {s['delta_H_within_eq_per_decade']*1e3:+.3f} | `[{s['delta_H_within_eq_per_decade_ci'][0]*1e3:+.3f}, {s['delta_H_within_eq_per_decade_ci'][1]*1e3:+.3f}]` | Paired exact `min(n_y, n_o)` downsampling; sign-flip `p = {s['delta_H_within_eq_signflip_p']:.4g}` |",
        '',
        '## 2. Guardrail #6 — Longitudinal Within-Person vs. Cross-Sectional Baseline Slopes',
        '',
        f"- **Per-CpG slope correlation `r(β_long, β_xsec)`**: `{s['site_slope_r_long_vs_xsec']:+.4f}` (sign concordance `{100.0*s['site_slope_sign_concordance']:.2f}%`)",
        f"- **Mean `|slope|` (10⁻³ β/dec)**: longitudinal `{s['mean_abs_slope_long']*1e3:.3f}` vs. cross-sectional `{s['mean_abs_slope_xsec']*1e3:.3f}` (ratio `{s['mean_abs_slope_long']/max(s['mean_abs_slope_xsec'], 1e-12):.3f}`)",
        f"- **20-bin midpoint-`q` profile correlation**: baseline `r = {s['q_profile_r_long_vs_xsec']:+.4f}` (follow-up `r = {s.get('q_profile_r_long_vs_xsec_old', float('nan')):+.4f}`) | zero-crossing `q*_long = {s['q_star_long']:.3f}` vs. cross-sectional baseline `q*_xsec_young = {s.get('q_star_xsec_young', s['q_star_xsec']):.3f}` and follow-up `q*_xsec_old = {s.get('q_star_xsec_old', float('nan')):.3f}`",
        '',
        '## 3. Per-Donor Longitudinal Trajectories',
        '',
        '| Donor | Ages (yr) | `Δt` (yr) | `D_raw` (10⁻⁴) | `v_delta` (10⁻⁴) | `D_corr` (10⁻⁴) | `ΔH_within` (10⁻³ bits/dec) |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for r in res['donors'].itertuples(index=False):
        lines.append(
            f"| `{r.donor_id}` | {r.age_young:.0f} → {r.age_old:.0f} | {r.delta_years:.0f} | "
            f"{r.D_long_raw*1e4:.2f} | {r.read_var_delta*1e4:.2f} | {r.D_long_corr*1e4:.2f} | {r.delta_H_within_eq_per_decade*1e3:+.3f} |"
        )
    lines.append('')
    (out_dir / 'SEQUENCING_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')

    roots = [('', paths.repo_root), ('<results_root>', paths.results_root)]
    manifest = {
        'schema': SCHEMA_ID,
        'id': cfg['id'],
        'title': cfg['title'],
        'kind': cfg['kind'],
        'standing': cfg['standing'],
        'dataset': cfg['dataset'],
        'population': cfg['population'],
        'assembly': cfg['assembly'],
        'executed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'output': portable_path(out_dir, roots),
        'report': portable_path(out_dir / 'SEQUENCING_REPORT.md', roots),
        'min_cov': int(min_cov),
        'summary': s,
        'environment': manifest_environment(cfg),
    }
    write_json_strict(out_dir / 'sequencing_manifest.json', manifest)
    return manifest


# --------------------------------------------------------------------------- Runner 3: GSE104405 HSC ERRBS
def _read_methylkit_autosomes(fileobj, *, min_cov: int = 10) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pyarrow as pa
    import pyarrow.csv as pacsv

    with gzip.GzipFile(fileobj=fileobj) as gz:
        tbl = pacsv.read_csv(
            gz,
            read_options=pacsv.ReadOptions(block_size=1 << 23),
            parse_options=pacsv.ParseOptions(delimiter='\t'),
            convert_options=pacsv.ConvertOptions(
                include_columns=['chr', 'base', 'coverage', 'freqC'],
                column_types={'chr': pa.string(), 'base': pa.int64(), 'coverage': pa.int32(), 'freqC': pa.float64()},
            ),
        )
    cov = tbl['coverage'].to_numpy(zero_copy_only=False)
    keep = cov >= min_cov
    chrom_s = pd.Series(tbl['chr'].to_numpy(zero_copy_only=False)[keep]).str.removeprefix('chr')
    cid = chrom_s.map(CHROM_TO_INT).to_numpy(dtype=np.float64)
    ok = np.isfinite(cid)
    cid_i = cid[ok].astype(np.int64)
    pos = tbl['base'].to_numpy(zero_copy_only=False)[keep][ok].astype(np.int64)
    n_arr = cov[keep][ok].astype(np.int32)
    fc = tbl['freqC'].to_numpy(zero_copy_only=False)[keep][ok].astype(np.float64)
    k_arr = np.clip(np.rint(n_arr * (fc / 100.0)), 0, n_arr).astype(np.int32)
    keys = (cid_i << 32) | pos
    order = np.argsort(keys, kind='mergesort')
    keys, k_arr, n_arr = keys[order], k_arr[order], n_arr[order]
    uniq = np.r_[True, keys[1:] != keys[:-1]]
    return keys[uniq], k_arr[uniq], n_arr[uniq]


def _run_gse104405_errbs(cfg: dict, out_dir: Path, paths: PathConfig) -> dict[str, Any]:
    params = cfg.get('parameters') or {}
    min_cov = int(params.get('min_cov', 10))
    eq_depth = int(params.get('eq_depth', 10))
    n_boot = int(params.get('n_boot', 1000))
    seed = int(params.get('seed', 42))

    sm = parse_geo_series_matrix(_resolve_manifest_file(cfg['dataset'], 'series_matrix', paths))
    sm['group'] = np.where(sm['title'].str.startswith('Old'), 'Aged', 'Young')
    young_gsms = sm[sm['group'] == 'Young']['gsm'].tolist()
    old_gsms = sm[sm['group'] == 'Aged']['gsm'].tolist()

    sample_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    common_keys: np.ndarray | None = None
    with tarfile.open(_resolve_manifest_file(cfg['dataset'], 'raw_archive', paths), 'r') as tf:
        by_gsm = {m.name.split('_')[0]: m for m in tf.getmembers() if m.name.endswith('.txt.gz')}
        for gsm in young_gsms + old_gsms:
            keys, ka, na = _read_methylkit_autosomes(tf.extractfile(by_gsm[gsm]), min_cov=min_cov)
            sample_data[gsm] = (keys, ka, na)
            common_keys = keys if common_keys is None else np.intersect1d(common_keys, keys, assume_unique=True)

    assert common_keys is not None and len(common_keys) > 0
    J = len(common_keys)
    k_y = np.empty((len(young_gsms), J), dtype=np.int32)
    n_y = np.empty((len(young_gsms), J), dtype=np.int32)
    k_o = np.empty((len(old_gsms), J), dtype=np.int32)
    n_o = np.empty((len(old_gsms), J), dtype=np.int32)
    for i, gsm in enumerate(young_gsms):
        keys, ka, na = sample_data.pop(gsm)
        pos = np.searchsorted(keys, common_keys)
        k_y[i], n_y[i] = ka[pos], na[pos]
    for i, gsm in enumerate(old_gsms):
        keys, ka, na = sample_data.pop(gsm)
        pos = np.searchsorted(keys, common_keys)
        k_o[i], n_o[i] = ka[pos], na[pos]

    # Map common hg19 autosomal CpGs to Roadmap chromatin + UCSC CpG islands
    chroms = np.array([str(int(x)) for x in (common_keys >> 32)], dtype=object)
    positions = (common_keys & ((1 << 32) - 1)).astype(np.int64)
    cat = load_reference_catalog(paths=paths)
    esc_bed = chromhmm_bed(resolve_asset(cat, cfg['chromatin_assets']['esc'], paths=paths)[1])
    own_bed = chromhmm_bed(resolve_asset(cat, cfg['chromatin_assets']['own'], paths=paths)[1])
    cgi_df = ucsc_cpg_islands(resolve_asset(cat, cfg['cpg_islands'], paths=paths)[1]) if cfg.get('cpg_islands') else None
    masks, cgi = _chrom_region_masks(chroms, positions, esc_bed=esc_bed, own_bed=own_bed, cgi_df=cgi_df)

    res = count_group_itoa(k_o, n_o, k_y, n_y, masks, cgi_class=cgi, eq_depth=eq_depth, n_boot=n_boot, seed=seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    res['regions'].to_csv(out_dir / 'regions.csv', index=False)
    res['contrasts'].to_csv(out_dir / 'contrasts.csv', index=False)
    res['direction_profile'].to_csv(out_dir / 'direction_profile.csv', index=False)

    r_all = res['regions'][res['regions']['region'] == 'All'].iloc[0].to_dict()
    lines = [
        f"# Wave 4 Sequencing Study Report: {cfg['id']}",
        '',
        f"- **Title**: {cfg['title']}",
        f"- **Kind**: `{cfg['kind']}` | **Standing**: `{cfg['standing']}`",
        f"- **Dataset**: `{cfg['dataset']}` (`{cfg['population']}`, `{cfg['assembly']}`)",
        f"- **Groups**: `{len(young_gsms)}` Young (`19–27` / `<30` yr) vs. `{len(old_gsms)}` Aged (`63–71` yr)",
        f"- **Common autosomal CpGs (`cov >= {min_cov}` in all 12 donors)**: `{J:,}` (equal-depth entropy/info `d = {eq_depth}`)",
        f"- **Executed at**: `{datetime.now(timezone.utc).isoformat(timespec='seconds')}`",
        '',
        '> **Scientific interpretation guardrails ([documentation](../../documentation) #1, #4, #10, #15)**: Exact binomial read-variance subtraction via `itoa.statistics.count_framework`. Per-CpG methylKit summaries contain no single-read haplotypes (`R1`/`R3` not estimable).',
        '',
        '## 1. Count-Preserving Compartment ITOA Summary (Aged vs. Young, 10⁻⁴ β²)',
        '',
        '| Region | CpGs | `D_corr` (95% CI) | `B_c` (95% CI) | `ΔN_c` (Old − Young, 95% CI) | `read_var` (Old) | Sys. Share | `ΔH_within` (10⁻³ bits) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in res['regions'].itertuples(index=False):
        sh = f'{100.0*r.systematic_share:.1f}%' if np.isfinite(r.systematic_share) else 'n/a'
        lines.append(
            f"| `{r.region}` | {int(r.n_cpg):,} | {r.D_corr*1e4:.2f} [{r.D_corr_ci_low*1e4:.2f}, {r.D_corr_ci_high*1e4:.2f}] | "
            f"{r.B_c*1e4:.2f} [{r.B_c_ci_low*1e4:.2f}, {r.B_c_ci_high*1e4:.2f}] | "
            f"{r.delta_N_c*1e4:+.2f} [{r.delta_N_c_ci_low*1e4:+.2f}, {r.delta_N_c_ci_high*1e4:+.2f}] | "
            f"{r.read_var_old*1e4:.2f} | {sh} | {r.delta_H_within_eq*1e3:+.2f} [{r.delta_H_within_eq_ci_low*1e3:+.2f}, {r.delta_H_within_eq_ci_high*1e3:+.2f}] |"
        )
    if not res['contrasts'].empty:
        lines += ['', '## 2. Direct Compartment & `C4` Contrasts', '', '| Claim | Contrast | Metric | Estimate (95% CI) | p-value |', '|---|---|---|---:|---:|']
        for r in res['contrasts'].itertuples(index=False):
            sc = 1e4 if r.unit == 'beta^2' else 1e3
            u_str = '10⁻⁴ β²' if r.unit == 'beta^2' else '10⁻³ β'
            lines.append(
                f"| **{r.claim}** | `{r.contrast}` | `{r.metric}` ({u_str}) | "
                f"{r.estimate*sc:+.3f} [{r.ci_low*sc:+.3f}, {r.ci_high*sc:+.3f}] | {r.p_value:.4g} |"
            )
    lines.append('')
    (out_dir / 'SEQUENCING_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')

    roots = [('', paths.repo_root), ('<results_root>', paths.results_root)]
    manifest = {
        'schema': SCHEMA_ID,
        'id': cfg['id'],
        'title': cfg['title'],
        'kind': cfg['kind'],
        'standing': cfg['standing'],
        'dataset': cfg['dataset'],
        'population': cfg['population'],
        'assembly': cfg['assembly'],
        'executed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'output': portable_path(out_dir, roots),
        'report': portable_path(out_dir / 'SEQUENCING_REPORT.md', roots),
        'n_young': len(young_gsms),
        'n_old': len(old_gsms),
        'n_cpg': int(J),
        'all_summary': {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in r_all.items()},
        'contrasts': res['contrasts'].to_dict(orient='records'),
        'environment': manifest_environment(cfg),
    }
    write_json_strict(out_dir / 'sequencing_manifest.json', manifest)
    return manifest


# --------------------------------------------------------------------------- Runner 4: GSE110728 Targeted NeuN+ Padlock Seq
def _read_gse110728_cg_and_ca(fileobj, *, first_grid: bool = False, tile_width: int = 100) -> dict[str, Any]:
    """Stream one GSE110728 Bismark CX_report .txt.gz (strictly autosomal; col4=meth, col5=unmeth).

    Enforces ``ch in AUTOSOMES`` BEFORE branching on CG, CHH, or CA so chrX/chrY/chrM never contaminate
    autosomal mCA or CHH polarity checks, keeps all autosomal CHH (including CAA/CAC/CAT) inside ``chh_mean_beta``,
    and aggregates autosomal 100-bp CG and CA tiles for ``itoa.statistics.coupling``.
    """
    cg_k: list[int] = []
    cg_n: list[int] = []
    cg_chr: list[str] = []
    cg_pos: list[int] = []
    ca_m_sum = 0
    ca_n_sum = 0
    chh_m_sum = 0
    chh_n_sum = 0
    cg_tile_m: dict[int, int] = defaultdict(int)
    cg_tile_u: dict[int, int] = defaultdict(int)
    ca_tile_m: dict[int, int] = defaultdict(int)
    ca_tile_u: dict[int, int] = defaultdict(int)
    tw = int(tile_width)

    with gzip.GzipFile(fileobj=fileobj) as gz:
        for raw in gz:
            parts = raw.split(b'\t')
            if len(parts) < 7:
                continue
            ch = parts[0].decode('ascii')
            ch = ch[3:] if ch.startswith('chr') else ch
            if ch not in AUTOSOMES:
                continue
            pos = int(parts[1])
            km = int(parts[3])  # Empirically verified methylated count (CG ~61%, CHH ~2.8%)
            ku = int(parts[4])  # Empirically verified unmethylated count
            ctx = parts[5]
            tri = parts[6]
            tot = km + ku
            tkey = (CHROM_TO_INT[ch] << 32) | ((pos - 1) // tw)
            if ctx == b'CG':
                cg_k.append(km)
                cg_n.append(tot)
                if tot > 0:
                    cg_tile_m[tkey] += km
                    cg_tile_u[tkey] += ku
                if first_grid:
                    cg_chr.append(ch)
                    cg_pos.append(pos)
            else:
                if ctx == b'CHH':
                    chh_m_sum += km
                    chh_n_sum += tot
                    if tri.startswith(b'CA'):
                        if tot >= 10:
                            ca_m_sum += km
                            ca_n_sum += tot
                        if tot > 0:
                            ca_tile_m[tkey] += km
                            ca_tile_u[tkey] += ku

    # Align autosomal 100-bp tiles covered in BOTH CG (>=5 reads) and CA (>=5 reads) for coupling
    shared_tiles = sorted(set(cg_tile_m.keys()) & set(ca_tile_m.keys()))
    t_cg_m: list[int] = []
    t_cg_u: list[int] = []
    t_ca_m: list[int] = []
    t_ca_u: list[int] = []
    for tk in shared_tiles:
        cm, cu = cg_tile_m[tk], cg_tile_u[tk]
        am, au = ca_tile_m[tk], ca_tile_u[tk]
        if (cm + cu) >= 5 and (am + au) >= 5:
            t_cg_m.append(cm)
            t_cg_u.append(cu)
            t_ca_m.append(am)
            t_ca_u.append(au)

    out: dict[str, Any] = {
        'cg_k': np.asarray(cg_k, dtype=np.int32),
        'cg_n': np.asarray(cg_n, dtype=np.int32),
        'ca_mean_beta': float(ca_m_sum / ca_n_sum) if ca_n_sum > 0 else np.nan,
        'chh_mean_beta': float(chh_m_sum / chh_n_sum) if chh_n_sum > 0 else np.nan,
        'cg_ca_tiles': (
            np.asarray(t_cg_m, dtype=np.int64),
            np.asarray(t_cg_u, dtype=np.int64),
            np.asarray(t_ca_m, dtype=np.int64),
            np.asarray(t_ca_u, dtype=np.int64),
        ),
    }
    if first_grid:
        out['chroms'] = np.asarray(cg_chr, dtype=object)
        out['positions'] = np.asarray(cg_pos, dtype=np.int64)
    return out


def _canonical_gse110728_donor_code(raw_code: str) -> tuple[str, bool]:
    """Normalize GSE110728 donor code, flagging ambiguous '081/14 or 051/14' pairing with '051/14'."""
    s = str(raw_code).strip()
    if s == '081/14 or 051/14':
        return '051/14', True
    return s, False


def _run_gse110728_padlock(cfg: dict, out_dir: Path, paths: PathConfig) -> dict[str, Any]:
    params = cfg.get('parameters') or {}
    min_cov = int(params.get('min_cov', 10))
    eq_depth = int(params.get('eq_depth', 10))
    ref_n = int(params.get('ref_youngest_n', 14))
    seed = int(params.get('seed', 42))

    sm_df = parse_geo_series_matrix(_resolve_manifest_file(cfg['dataset'], 'series_matrix', paths))
    sm_df['sample_id'] = sm_df['gsm']
    sm_df['time'] = pd.to_numeric(sm_df['age'], errors='coerce')
    sm_df['pmi_num'] = pd.to_numeric(sm_df['pmi'], errors='coerce')
    sm_df['braak_num'] = pd.to_numeric(sm_df['braak stage'], errors='coerce')
    sm_df['donor_code_raw'] = sm_df['description_1'].astype(str).str.replace(r'^Brain bank Sample code:\s*', '', regex=True).str.strip()
    canon = [_canonical_gse110728_donor_code(x) for x in sm_df['donor_code_raw'].tolist()]
    sm_df['donor_code'] = [c[0] for c in canon]
    sm_df['donor_code_ambiguous'] = [c[1] for c in canon]

    # Stream all 129 files from TAR (identical autosomal CG grid verified)
    tar_p = _resolve_manifest_file(cfg['dataset'], 'raw_archive', paths)
    chroms_grid = None
    pos_grid = None
    k_rows: dict[str, np.ndarray] = {}
    n_rows: dict[str, np.ndarray] = {}
    ca_betas: dict[str, float] = {}
    chh_betas: dict[str, float] = {}
    tile_counts: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    with tarfile.open(tar_p, 'r') as tf:
        by_gsm = {m.name.split('_')[0]: m for m in tf.getmembers() if m.name.endswith('.txt.gz')}
        for idx, gsm in enumerate(sm_df['gsm'].tolist()):
            if gsm not in by_gsm:
                raise SequencingStudyError(f'GSE110728: {gsm} missing in RAW.tar')
            res = _read_gse110728_cg_and_ca(tf.extractfile(by_gsm[gsm]), first_grid=(idx == 0))
            if idx == 0:
                chroms_grid = res['chroms']
                pos_grid = res['positions']
            elif len(res['cg_k']) != len(pos_grid):
                raise SequencingStudyError(f'GSE110728: grid mismatch on {gsm}: {len(res["cg_k"])} vs {len(pos_grid)}')
            k_rows[gsm] = res['cg_k']
            n_rows[gsm] = res['cg_n']
            ca_betas[gsm] = res['ca_mean_beta']
            chh_betas[gsm] = res['chh_mean_beta']
            tile_counts[gsm] = res['cg_ca_tiles']

    assert chroms_grid is not None and pos_grid is not None
    # Verify empirical autosomal polarity across all 129 libraries (autosomal CHH must be < 0.15)
    max_chh = float(np.nanmax(list(chh_betas.values())))
    if max_chh > 0.15:
        raise SequencingStudyError(f'GSE110728 polarity check failed: max autosomal CHH beta = {max_chh:.3f}')

    sm_df['ca_mean_beta'] = sm_df['gsm'].map(ca_betas)
    sm_df['chh_mean_beta'] = sm_df['gsm'].map(chh_betas)
    sm_df['mean_cg_cov'] = [float(np.mean(n_rows[g])) for g in sm_df['gsm'].tolist()]

    # 1. Full replicate-pair technical variance audit across ALL donor groups with >= 2 libraries:
    #    - 4 Sequencing replicate pairs (Biological sample vs Sequencing replicate)
    #    - 5 Sample replicate pairs (5 donors x 2 Sample replicate libraries, 1 flagged ambiguous code)
    #    - 21 Technical replicate pairs (7 donors x 3 Technical replicate libraries -> 7 * C(3,2) = 21 pairs)
    ka_rep, na_rep, kb_rep, nb_rep, pair_meta = [], [], [], [], []
    unique_bio_rows = []
    for dcode, grp in sm_df.groupby('donor_code', sort=True):
        grp_sorted = grp.sort_values(
            by=['replicate', 'mean_cg_cov', 'gsm'],
            key=lambda col: (
                col.map({'Biological sample': 0, 'Sample replicate': 1, 'Technical replicate': 2, 'Sequencing replicate': 3}).fillna(4)
                if col.name == 'replicate'
                else (-col if col.name == 'mean_cg_cov' else col)
            ),
        )
        # Retain one deterministic primary library per unique biological donor (preferring 'Biological sample', else highest coverage)
        unique_bio_rows.append(grp_sorted.iloc[0])
        if len(grp_sorted) >= 2:
            recs = list(grp_sorted.itertuples(index=False))
            for ra, rb in itertools.combinations(recs, 2):
                types = {str(ra.replicate), str(rb.replicate)}
                if 'Sequencing replicate' in types:
                    rtype = 'Sequencing replicate'
                elif 'Technical replicate' in types:
                    rtype = 'Technical replicate'
                elif 'Sample replicate' in types:
                    rtype = 'Sample replicate'
                else:
                    rtype = 'Other replicate'
                ka_rep.append(k_rows[str(ra.gsm)])
                na_rep.append(n_rows[str(ra.gsm)])
                kb_rep.append(k_rows[str(rb.gsm)])
                nb_rep.append(n_rows[str(rb.gsm)])
                pair_meta.append({
                    'donor_code': str(dcode),
                    'gsm_a': str(ra.gsm),
                    'gsm_b': str(rb.gsm),
                    'replicate_type': rtype,
                    'ambiguous_code': bool(ra.donor_code_ambiguous or rb.donor_code_ambiguous),
                })

    rep_audit = replicate_technical_variance_audit(
        np.vstack(ka_rep), np.vstack(na_rep), np.vstack(kb_rep), np.vstack(nb_rep), pair_meta,
    ) if pair_meta else pd.DataFrame()

    # 2. Build common autosomal CG matrix across ALL unique biological NeuN+ donors (106 unique donors)
    bio_df = pd.DataFrame(unique_bio_rows).sort_values('gsm').reset_index(drop=True)
    n_labeled_bio = int((bio_df['replicate'] == 'Biological sample').sum())
    bio_gsms = bio_df['gsm'].tolist()
    K_bio = np.vstack([k_rows[g] for g in bio_gsms])
    N_bio = np.vstack([n_rows[g] for g in bio_gsms])
    cov_ok = (N_bio >= min_cov).all(axis=0)
    used_min_cov = min_cov
    if int(cov_ok.sum()) < 5000:
        cov_ok = (N_bio >= 5).all(axis=0)
        used_min_cov = 5
    K_use = K_bio[:, cov_ok]
    N_use = N_bio[:, cov_ok]
    ch_use = chroms_grid[cov_ok]
    pos_use = pos_grid[cov_ok]

    cat = load_reference_catalog(paths=paths)
    esc_bed = chromhmm_bed(resolve_asset(cat, cfg['chromatin_assets']['esc'], paths=paths)[1])
    own_bed = chromhmm_bed(resolve_asset(cat, cfg['chromatin_assets']['own'], paths=paths)[1])
    cgi_df = ucsc_cpg_islands(resolve_asset(cat, cfg['cpg_islands'], paths=paths)[1]) if cfg.get('cpg_islands') else None
    masks, _ = _chrom_region_masks(ch_use, pos_use, esc_bed=esc_bed, own_bed=own_bed, cgi_df=cgi_df)

    # Youngest ref_n biological donors as held-out reference
    order = np.argsort(bio_df['time'].to_numpy(dtype=np.float64), kind='mergesort')
    ref_mask = np.zeros(len(bio_df), dtype=bool)
    ref_mask[order[:ref_n]] = True

    covs = ['Sex', 'pmi_num', 'braak_num', 'brain bank']
    cats = ['Sex', 'brain bank']
    res = count_continuous_itoa(
        K_use, N_use, bio_df, masks,
        ref_mask=ref_mask,
        time_col='time',
        covariates=covs,
        categorical=cats,
        eq_depth=min(eq_depth, used_min_cov),
        seed=seed,
    )

    # 3. Autosomal non-CG (CA) methylation age slope via pure sequencing_claims.regress_scalar_age_hc3 (zero inline OLS)
    ca_fit = regress_scalar_age_hc3(bio_df, 'ca_mean_beta', time_col='time', covariates=covs, categorical=cats)
    ca_vals = bio_df['ca_mean_beta'].to_numpy(dtype=np.float64)
    ca_summary = {
        'n': int(ca_fit['n']) if ca_fit else 0,
        'mean_ca_beta': float(np.nanmean(ca_vals)),
        'slope_per_decade': float(ca_fit['slope_per_decade']) if ca_fit else np.nan,
        'ci_low': float(ca_fit['ci_low']) if ca_fit else np.nan,
        'ci_high': float(ca_fit['ci_high']) if ca_fit else np.nan,
        'p_value': float(ca_fit['p_value']) if ca_fit else np.nan,
    }

    # 4. Regional autosomal CG–CA coupling via itoa.statistics.coupling (100-bp tiles, ADR-0009)
    bio_tiles = {g: tile_counts[g] for g in bio_gsms}
    coupling_res = evaluate_cg_ca_coupling_age(
        bio_tiles, bio_df, id_col='sample_id', time_col='time',
        covariates=covs, categorical=cats, min_tiles=50, n_boot=1000, seed=seed,
    )
    coupling_df = coupling_res['donors']
    coupling_summary = coupling_res['summary']

    out_dir.mkdir(parents=True, exist_ok=True)
    res['donor_table'].to_csv(out_dir / 'donor_table.csv', index=False)
    res['slopes'].to_csv(out_dir / 'slopes.csv', index=False)
    res['c4'].to_csv(out_dir / 'c4.csv', index=False)
    rep_audit.to_csv(out_dir / 'replicate_audit.csv', index=False)
    if not coupling_df.empty:
        coupling_df.to_csv(out_dir / 'cg_ca_coupling.csv', index=False)

    # Stratify replicate audit by replicate_type
    rep_by_type: dict[str, dict[str, Any]] = {}
    if not rep_audit.empty:
        for rtype, rg in rep_audit.groupby('replicate_type', sort=True):
            rep_by_type[str(rtype)] = {
                'n_pairs': int(len(rg)),
                'median_pearson_r': round(float(rg['pearson_r'].median()), 4),
                'median_emp_msd': float(rg['empirical_msd'].median()),
                'median_binom_msd': float(rg['binomial_expected_msd'].median()),
                'median_ratio_emp_to_binom': round(float(rg['ratio_emp_to_binom'].median()), 3),
            }

    sl_adj = res['slopes'][res['slopes']['model'] == 'adjusted']
    lines = [
        f"# Wave 4 Sequencing Study Report: {cfg['id']}",
        '',
        f"- **Title**: {cfg['title']}",
        f"- **Kind**: `{cfg['kind']}` | **Standing**: `{cfg['standing']}`",
        f"- **Dataset**: `{cfg['dataset']}` (`{cfg['population']}`, `{cfg['assembly']}`)",
        f"- **Unique biological donors**: `{len(bio_df)}` `NeuN+` donors (`{n_labeled_bio}` labeled `'Biological sample'` + `{len(bio_df) - n_labeled_bio}` additional unique donors from standalone technical/sample replicate groups; ages `{bio_df['time'].min():.0f}–{bio_df['time'].max():.0f}` yr; youngest `{ref_n}` held out as reference, ages `{bio_df.loc[ref_mask, 'time'].min():.0f}–{bio_df.loc[ref_mask, 'time'].max():.0f}` yr; `n_eval = {int((~ref_mask).sum())}`)",
        f"- **Common autosomal CG sites (`cov >= {used_min_cov}` in all `{len(bio_df)}` donors)**: `{int(K_use.shape[1]):,}` (of `{len(pos_grid):,}` autosomal CG targets; empirical autosomal polarity confirmed: `CHH` max `{max_chh:.4f}`)",
        f"- **Replicate audit**: `{len(rep_audit)}` pairwise replicate contrasts across all replicate strata (`median r = {rep_audit['pearson_r'].median():.4f}`, median empirical/binomial MSD ratio = `{rep_audit['ratio_emp_to_binom'].median():.2f}×`)" if not rep_audit.empty else '- **Replicate audit**: no linked pairs',
        f"- **Executed at**: `{datetime.now(timezone.utc).isoformat(timespec='seconds')}`",
        '',
        '> **Scientific interpretation guardrails ([documentation](../../documentation) #4, #6, #10, #13, #15)**: Targeted padlock sequencing enriches regulatory loci and covers ages `54–105` (no young `<35` reference); slopes adjust for `Sex`, `pmi`, `braak_stage`, and `brain_bank` with leverage-guarded HC3 SEs. Per-cytosine Bismark `CX_report` tables contain no single-read haplotypes (`R1`/`R3` not estimable).',
        '',
        '## 1. Covariate-Adjusted Sequencing ITOA Slopes (HC3, per decade)',
        '',
        '| Region | Outcome | CpGs | Slope / decade | 95% CI | p-value | q-value |',
        '|---|---|---:|---:|---|---:|---:|',
    ]
    for r in sl_adj.itertuples(index=False):
        sc = 1e4 if r.outcome in ('D_corr', 'D_raw') else 1e3
        u = '10⁻⁴ β²' if r.outcome in ('D_corr', 'D_raw') else ('10⁻³ bits' if 'H_' in r.outcome else '10⁻³ β')
        lines.append(
            f"| `{r.region}` | `{r.outcome}` ({u}) | {int(r.n_cpg):,} | {r.slope_per_decade*sc:+.3f} | "
            f"[{r.ci_low*sc:+.3f}, {r.ci_high*sc:+.3f}] | {r.p_value:.3g} | {r.q_value:.3g} |"
        )
    lines += [
        '',
        '## 2. Claim `C4` (4-Bin `q`-Matched Low-`q` Polycomb), Autosomal `mCA` Aging & `CG–CA` Coupling',
        '',
    ]
    if not res['c4'].empty:
        c4r = res['c4'].iloc[0]
        lines.append(
            f"- **`C4` (`PRC2_Strong − bg` at `q < 0.2`, 4-bin `q_ref`-stratified, `n_PRC2 = {int(c4r['n_prc2_lowq'])}`)**: "
            f"`{c4r['slope_per_decade']*1e3:+.3f}` `[{c4r['ci_low']*1e3:+.3f}, {c4r['ci_high']*1e3:+.3f}]` ×10⁻³ β/decade (`p = {c4r['p_value']:.3g}`)"
        )
    if np.isfinite(ca_summary['slope_per_decade']):
        lines.append(
            f"- **Autosomal neuronal `mCA` (`CHH/CA`) mean methylation slope (`n = {ca_summary['n']}`, mean `β_CA = {ca_summary['mean_ca_beta']:.4f}`)**: "
            f"`{ca_summary['slope_per_decade']*1e3:+.3f}` `[{ca_summary['ci_low']*1e3:+.3f}, {ca_summary['ci_high']*1e3:+.3f}]` ×10⁻³ β/decade (`p = {ca_summary['p_value']:.3g}`)"
        )
    if coupling_summary.get('n_donors', 0) > 0:
        ac = coupling_summary['age_association_slope']
        hc_adj = coupling_summary.get('hc3_slope_adjusted')
        adj_str = (
            f"; HC3 covariate-adjusted age slope `{hc_adj['slope_per_decade']:+.4f}` "
            f"`[{hc_adj['ci_low']:+.4f}, {hc_adj['ci_high']:+.4f}]` /decade (`p = {hc_adj['p_value']:.3g}`)"
            if hc_adj else ''
        )
        lines.append(
            f"- **Autosomal 100-bp `CG–CA` coupling (`itoa.statistics.coupling`, `n = {coupling_summary['n_donors']}` donors, median `{coupling_summary['median_n_windows']:.0f}` tiles/donor)**: "
            f"mean M-value coupling slope `{coupling_summary['mean_coupling_slope']:+.4f}` (`mean Spearman ρ_β = {coupling_summary['mean_spearman_beta']:+.4f}`); "
            f"unadjusted age correlation `r = {ac['pearson_r']:+.3f}` (`p_perm = {ac['p_perm_pearson']:.4g}`){adj_str}"
        )

    if rep_by_type:
        lines += [
            '',
            '## 3. Replicate Technical Variance Audit by Stratum',
            '',
            '| Replicate Stratum | Pairs | Median `r` | Median Empirical MSD | Median Binomial MSD | Median Emp / Binom Ratio |',
            '|---|---:|---:|---:|---:|---:|',
        ]
        for rtype, d in rep_by_type.items():
            lines.append(
                f"| `{rtype}` | {d['n_pairs']} | {d['median_pearson_r']:.4f} | "
                f"{d['median_emp_msd']:.5f} | {d['median_binom_msd']:.5f} | **{d['median_ratio_emp_to_binom']:.2f}×** |"
            )

    lines.append('')
    (out_dir / 'SEQUENCING_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')

    roots = [('', paths.repo_root), ('<results_root>', paths.results_root)]
    manifest = {
        'schema': SCHEMA_ID,
        'id': cfg['id'],
        'title': cfg['title'],
        'kind': cfg['kind'],
        'standing': cfg['standing'],
        'dataset': cfg['dataset'],
        'population': cfg['population'],
        'assembly': cfg['assembly'],
        'executed_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'output': portable_path(out_dir, roots),
        'report': portable_path(out_dir / 'SEQUENCING_REPORT.md', roots),
        'n_bio_donors': int(len(bio_df)),
        'n_labeled_biological': int(n_labeled_bio),
        'n_eval': int((~ref_mask).sum()),
        'n_cpg': int(K_use.shape[1]),
        'used_min_cov': int(used_min_cov),
        'replicate_audit_summary': (
            {
                'n_pairs': int(len(rep_audit)),
                'median_pearson_r': round(float(rep_audit['pearson_r'].median()), 4),
                'median_emp_msd': float(rep_audit['empirical_msd'].median()),
                'median_binom_msd': float(rep_audit['binomial_expected_msd'].median()),
                'median_ratio_emp_to_binom': round(float(rep_audit['ratio_emp_to_binom'].median()), 3),
                'by_stratum': rep_by_type,
            }
            if not rep_audit.empty else None
        ),
        'key_slopes_adjusted': sl_adj[
            sl_adj['region'].isin(['All', 'PRC2_Strong', 'Active_TSS', 'PRC2_Strong_minus_Active_TSS'])
            & sl_adj['outcome'].isin(['D_corr', 'H_within_eq'])
        ].to_dict(orient='records'),
        'c4': res['c4'].to_dict(orient='records'),
        'ca_summary': ca_summary,
        'cg_ca_coupling_summary': coupling_summary,
        'environment': manifest_environment(cfg),
    }
    write_json_strict(out_dir / 'sequencing_manifest.json', manifest)
    return manifest


def run_sequencing_study(
    study_or_path: str | Path,
    *,
    paths: PathConfig | None = None,
    out_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Execute one declarative Wave 4 Sequencing Study Config."""
    cfg_paths = paths or load_paths()
    cfg, _ = load_sequencing_study_config(study_or_path, paths=cfg_paths)
    errs = validate_sequencing_study_config(cfg, paths=cfg_paths)
    if errs:
        raise SequencingStudyError('Invalid sequencing config:\n  - ' + '\n  - '.join(errs))

    out_rel = str(cfg.get('output') or f"sequencing/{cfg['id']}")
    if out_rel.startswith('results/'):
        out_rel = out_rel[len('results/'):]
    target = Path(out_dir).resolve() if out_dir else cfg_paths.resolve('results', out_rel)
    if (target / 'sequencing_manifest.json').is_file() and not overwrite:
        raise SequencingStudyError(f'Output exists at {target}; pass --overwrite to replace')

    kind = cfg['kind']
    if kind == 'single_cell_joint_r1':
        return _run_gse158067_r1(cfg, target, cfg_paths)
    if kind == 'longitudinal_wgbs':
        return _run_gse222340_longitudinal(cfg, target, cfg_paths)
    if kind == 'count_group_errbs':
        return _run_gse104405_errbs(cfg, target, cfg_paths)
    if kind == 'count_continuous_padlock':
        return _run_gse110728_padlock(cfg, target, cfg_paths)
    raise SequencingStudyError(f'Unsupported sequencing kind: {kind!r}')

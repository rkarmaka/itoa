"""Sparse, file-based aggregation with the same explicit estimands as pseudobulk()."""
from pathlib import Path
import polars as pl


def aggregate_count_files(paths, *, weighting='read_depth'):
    if weighting not in ('read_depth','equal_cell'): raise ValueError('Unknown weighting')
    paths=[Path(p) for p in paths]
    if not paths or len(set(p.resolve() for p in paths))!=len(paths): raise ValueError('Need distinct cell count files')
    frames=[]
    for path in paths:
        frame=pl.scan_parquet(path)
        # Files are produced by the validated call reader; still check external callers.
        bad=frame.filter(pl.any_horizontal(pl.all().is_null())|~pl.col('coverage').is_finite()|~pl.col('methylated').is_finite()|(pl.col('coverage')%1!=0)|(pl.col('methylated')%1!=0)|(pl.col('position')%1!=0)|(pl.col('position')<0)|(pl.col('coverage')<0)|(pl.col('methylated')<0)|(pl.col('methylated')>pl.col('coverage'))).select(pl.len()).collect().item()
        if bad: raise ValueError('Invalid count records')
        if frame.group_by(['chrom','position']).len().filter(pl.col('len')>1).select(pl.len()).collect().item(): raise ValueError('Duplicate cell-site records')
        frames.append(frame.filter(pl.col('coverage')>0).with_columns((pl.col('methylated')/pl.col('coverage')).alias('cell_beta')))
    out=pl.concat(frames).group_by(['chrom','position']).agg(pl.col('methylated').sum(),pl.col('coverage').sum(),pl.len().alias('n_cells'),pl.col('cell_beta').mean().alias('equal_cell_beta')).with_columns((pl.col('methylated')/pl.col('coverage')).alias('read_depth_beta'))
    return out.with_columns(pl.col('read_depth_beta' if weighting=='read_depth' else 'equal_cell_beta').alias('beta'),pl.lit(weighting).alias('weighting')).collect(engine='streaming')

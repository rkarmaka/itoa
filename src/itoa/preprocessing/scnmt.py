"""Fast, count-preserving author scNMT call reader (optional Polars dependency)."""
import gzip
import numpy as np
import polars as pl


def read_calls(file_object, chrom_sizes, *, assembly, reference_assembly, position_base=1):
    if assembly!=reference_assembly or position_base not in (0,1): raise ValueError('Assembly or coordinate convention invalid')
    with gzip.open(file_object,'rb') as handle:
        frame=pl.read_csv(handle.read(),separator='\t',schema_overrides={'chr':pl.String,'pos':pl.Int64,'met_reads':pl.Int64,'nonmet_reads':pl.Int64,'rate':pl.Float64})
    if frame.columns!=['chr','pos','met_reads','nonmet_reads','rate']: raise ValueError('Unexpected processed methylation schema')
    if any(frame.null_count().row(0)): raise ValueError('Missing values inside an observed count record')
    if frame.filter((pl.col('pos')<position_base)|(pl.col('met_reads')<0)|(pl.col('nonmet_reads')<0)|~pl.col('rate').is_in([0.,1.])).height:
        raise ValueError('Invalid processed counts, coordinates or rounded rate')
    frame=frame.with_columns(pl.col('chr').str.strip_prefix('chr').replace({'MT':'M'}).alias('chrom'),
                             (pl.col('pos')-position_base).alias('position'),pl.col('met_reads').alias('methylated'),
                             (pl.col('met_reads')+pl.col('nonmet_reads')).alias('coverage'))
    if frame.select(pl.struct(['chrom','position']).is_duplicated().any()).item(): raise ValueError('Duplicate cytosine records')
    frame=frame.with_columns(pl.col('chrom').replace_strict(chrom_sizes,default=None,return_dtype=pl.Int64).alias('chrom_size'))
    if frame.filter(pl.col('chrom_size').is_not_null()&(pl.col('position')>=pl.col('chrom_size'))).height:
        raise ValueError('Coordinate exceeds reference chromosome size')
    return frame

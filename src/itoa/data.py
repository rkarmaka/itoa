"""Explicit sample-by-feature contract with aligned, labeled metadata."""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


@dataclass
class Dataset:
    beta: np.ndarray
    samples: pd.DataFrame
    features: pd.DataFrame
    time_variable: str = 'time'
    assembly: str | None = None
    methylated: np.ndarray | None = None
    coverage: np.ndarray | None = None
    joint_observations: object | None = None
    provenance: dict = field(default_factory=dict)
    allow_missing: bool = False
    expected_times: tuple | None = None

    def __post_init__(self):
        self.beta = np.asarray(self.beta)
        if self.beta.ndim != 2 or self.beta.shape != (len(self.samples),len(self.features)) or not self.beta.size:
            raise ValueError('Explicit sample x feature dimensions do not match metadata')
        for table, label in [(self.samples,'sample'),(self.features,'feature')]:
            if table.index.has_duplicates or table.index.isna().any():
                raise ValueError(f'Duplicate or missing {label} identifiers')
        if 'replicate_id' not in self.samples or self.samples.replicate_id.isna().any():
            raise ValueError('Biological replicate identifiers required')
        if self.time_variable not in self.samples or self.samples[self.time_variable].isna().any():
            raise ValueError('Biological time/stage labels required')
        if self.expected_times is not None and not self.samples[self.time_variable].isin(self.expected_times).all():
            raise ValueError('Unexpected biological time or stage labels')
        if np.isinf(self.beta).any() or np.any((self.beta<0)|(self.beta>1)):
            raise ValueError('Invalid beta probabilities')
        if not self.allow_missing and np.isnan(self.beta).any():
            raise ValueError('Missing beta values: choose an explicit missingness policy')
        if 'assembly' in self.features:
            assemblies = self.features.assembly.dropna().unique()
            if len(assemblies) != 1 or (self.assembly is not None and assemblies[0] != self.assembly):
                raise ValueError('Mixed or inconsistent genome assemblies')
        if (self.methylated is None) != (self.coverage is None):
            raise ValueError('Preserve both methylated counts and coverage')
        if self.coverage is not None:
            m,n = np.asarray(self.methylated),np.asarray(self.coverage)
            if m.shape != self.beta.shape or n.shape != m.shape or not np.isfinite(m).all() or not np.isfinite(n).all() or np.any((m<0)|(n<0)|(m>n)|(m%1!=0)|(n%1!=0)):
                raise ValueError('Invalid read counts')
            expected = np.divide(m,n,out=np.full(m.shape,np.nan),where=n>0)
            if not np.allclose(expected,self.beta,equal_nan=True):
                raise ValueError('Beta does not agree with counts and coverage')

    @classmethod
    def from_config(cls, path):
        from .io.arrays import from_config
        return from_config(path)

    @classmethod
    def from_recipe(cls, dataset_or_path, population=None, *, paths=None, allow_draft=False, use_cache=None):
        from .recipes import load_from_recipe
        return load_from_recipe(dataset_or_path, population=population, paths=paths,
                                allow_draft=allow_draft, use_cache=use_cache)

    @classmethod
    def from_frame(cls, beta: pd.DataFrame, samples: pd.DataFrame, features: pd.DataFrame, **kwargs):
        if not beta.index.equals(samples.index) or not beta.columns.equals(features.index):
            raise ValueError('Matrix labels must exactly match metadata order; no implicit reordering')
        return cls(beta.to_numpy(),samples,features,**kwargs)

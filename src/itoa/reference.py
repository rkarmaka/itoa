"""Independent biological references and conservative ideal-state assignment."""
from dataclasses import dataclass
import numpy as np
from .core import probability


@dataclass
class Reference:
    q: np.ndarray
    feature_ids: np.ndarray
    sample_ids: np.ndarray
    evaluation_ids: np.ndarray
    ideal: np.ndarray
    sd: np.ndarray
    settings: dict

    @classmethod
    def fit(cls, data, strategy='independent_baseline', baseline=(45,49), binary_threshold=.05,
            sd_max=.05, seed=42, fraction=.5, sample_ids=None, assign_binary=True):
        if strategy not in {'independent_baseline','control','mature_lineage','explicit'}:
            raise ValueError('Use external() for atlas/user profiles; unknown reference strategy')
        if not 0 <= binary_threshold < .5 or sd_max < 0 or not 0 < fraction < 1:
            raise ValueError('Invalid reference thresholds or fraction')
        if data.samples.replicate_id.duplicated().any():
            raise ValueError('Aggregate repeated observations to biological replicates before reference fitting')
        if sample_ids is None:
            if strategy != 'independent_baseline':
                raise ValueError('Control/mature-lineage strategies require explicit biological sample IDs')
            time = data.samples[data.time_variable].to_numpy()
            eligible = np.flatnonzero((time>=baseline[0])&(time<=baseline[1]))
            n = int(np.floor(len(eligible)*fraction))
            if n < 2: raise ValueError('Reference requires at least two independent donors')
            ref = np.sort(np.random.default_rng(seed).choice(eligible,n,replace=False))
        else:
            if len(set(sample_ids)) != len(sample_ids): raise ValueError('Duplicate reference IDs')
            ref = data.samples.index.get_indexer(sample_ids)
            if np.any(ref<0): raise ValueError('Unknown reference sample IDs')
        ev = np.setdiff1d(np.arange(len(data.samples)),ref)
        if len(ref)<2 or not len(ev): raise ValueError('Need >=2 reference donors and disjoint evaluation donors')
        p = probability(data.beta[ref]); q=p.mean(0); sd=p.std(0,ddof=1)
        ideal = np.full(len(q),np.nan)
        if assign_binary:
            ideal[(q<=binary_threshold)&(sd<=sd_max)] = 0
            ideal[(q>=1-binary_threshold)&(sd<=sd_max)] = 1
        return cls(q,data.features.index.to_numpy(),data.samples.index.to_numpy()[ref],
                   data.samples.index.to_numpy()[ev],ideal,sd,
                   dict(strategy=strategy,baseline=list(baseline),binary_threshold=binary_threshold,
                        sd_max=sd_max,seed=seed,fraction=fraction,assign_binary=assign_binary,uncertainty='reference donor sample SD; ddof=1'))

    @classmethod
    def external(cls, data, profile, *, source, ideal=None):
        if not profile.index.equals(data.features.index): raise ValueError('External profile feature alignment differs')
        q=probability(profile.to_numpy())
        y=np.full(len(q),np.nan) if ideal is None else np.asarray(ideal,float)
        if y.shape!=q.shape or np.any(~np.isnan(y)&(y!=0)&(y!=1)):
            raise ValueError('Invalid external ideal states')
        return cls(q,data.features.index.to_numpy(),np.array([],dtype=str),data.samples.index.to_numpy(),
                   y,np.full(len(q),np.nan),dict(strategy='external',source=source,uncertainty='not supplied'))

import time, sys
t=time.time()
from itoa.recipes import load_from_recipe
from itoa.studies import load_study_config, apply_study_derived_covariates
ds_id, pop = sys.argv[1], sys.argv[2]
d=load_from_recipe(ds_id, pop)
print('loaded', d.beta.shape, d.beta.dtype, round(time.time()-t,1),'s')
print(d.samples.columns.tolist()); print(d.samples.head(3).to_string())
print(d.features.columns.tolist()); print(d.features.head(3).to_string())
print(d.samples['time'].describe())

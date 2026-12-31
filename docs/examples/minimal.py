"""Run: python docs/examples/minimal.py (after installing itoa). Synthetic data; writes results/example."""
import numpy as np
import pandas as pd
from itoa import Dataset, Reference, Analysis
from itoa.plotting import Plotter

rng=np.random.default_rng(42)
time=np.r_[np.repeat(45,10),np.repeat([55,65,75],10)]
y=np.tile([0,1],10)
e=.02+(time[:,None]-45)*.001+rng.uniform(-.005,.005,(40,20))
data=Dataset(np.where(y,1-e,e),
    pd.DataFrame({'time':time,'replicate_id':np.arange(40)},index=[f'd{i}' for i in range(40)]),
    pd.DataFrame({'region':['A']*10+['B']*10},index=[f'cg{i}' for i in range(20)]))
results=Analysis(data,Reference.fit(data)).run(group_by='region')
results.regression()
results.export('results/example')
Plotter(results).export_all()

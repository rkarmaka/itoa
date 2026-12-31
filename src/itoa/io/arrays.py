"""Configuration-driven labeled array loading."""
from pathlib import Path
import importlib
import numpy as np
import pandas as pd
import yaml
from scipy.special import expit
from ..data import Dataset


def from_config(path):
    path=Path(path).resolve(); c=yaml.safe_load(path.read_text())
    root=(path.parent/c.get('root','.')).resolve()
    data_root=None
    if any((root/m).exists() for m in ('pyproject.toml','itoa.local.yaml','.git')):
        from ..paths import ConfigError, load_paths
        try: data_root=load_paths(repo_root=root).data_root
        except ConfigError: data_root=None
    for key in ['matrix','metadata','annotation','intervals','samples','features']:
        if key in c.get('input',{}):
            raw=Path(c['input'][key])
            if not raw.is_absolute() and data_root is not None and raw.parts[:1]==('data',):
                resolved=(data_root/Path(*raw.parts[1:])).resolve()
            else:
                resolved=(root/raw).resolve()
            c['input'][key]=str(resolved)
    if 'recipe' in c and 'adapter' not in c:
        from ..paths import load_paths
        from ..recipes import load_from_recipe
        paths = load_paths(repo_root=root) if any((root/m).exists() for m in ('pyproject.toml','itoa.local.yaml','.git')) else None
        ds = load_from_recipe(c['recipe'], population=c.get('population'), paths=paths,
                              allow_draft=bool(c.get('allow_draft', False)),
                              use_cache=c.get('use_cache'))
        ds.provenance['config'] = c
        return ds
    if c['adapter']=='mesa':
        from .mesa import load
        return load(c)
    if c['adapter']!='arrays':
        module,function=c['adapter'].split(':')
        if module.endswith('.py'):    # adapter file relative to the configuration file, e.g. adapter.py:load
            import importlib.util
            spec=importlib.util.spec_from_file_location(f'itoa_adapter_{path.parent.name}',path.parent/module)
            loaded=importlib.util.module_from_spec(spec); spec.loader.exec_module(loaded)
            return getattr(loaded,function)(c)
        return getattr(importlib.import_module(module),function)(c)
    i=c['input']
    if i['orientation']!='sample_by_feature': raise ValueError('Generic arrays require explicit sample_by_feature orientation')
    p=pd.read_csv(i['matrix'],index_col=0); samples=pd.read_csv(i['samples'],index_col=0); features=pd.read_csv(i['features'],index_col=0)
    if i['scale']=='m': p=pd.DataFrame(expit(p.to_numpy()*np.log(2)),index=p.index,columns=p.columns)
    elif i['scale']!='beta': raise ValueError('Specify m or beta input scale')
    return Dataset.from_frame(p,samples,features,time_variable=c.get('time_variable','time'),assembly=i.get('assembly'),expected_times=c.get('expected_times'),provenance={'config':c})

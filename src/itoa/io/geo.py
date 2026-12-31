"""GEO and manifest readers adapted from the preserved MESA loader."""
import csv, gzip, re
import pandas as pd

def read_annotation_table(path, fields):
    """Find a CSV/TSV header after optional manifest metadata; stop at a new section.
    fields maps canonical column names to (requested name, aliases...).
    Read only needed fields, preserving quoted CSV values and checking row widths.
    """
    opener = gzip.open if str(path).lower().endswith('.gz') else open
    def norm(x): return x.strip().lstrip('\ufeff').casefold()
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as f:
        for line_no, line in enumerate(f, 1):
            for delimiter in (',', '\t'):
                header = next(csv.reader([line], delimiter=delimiter))
                names = [norm(x) for x in header]
                indices = {}
                for canonical, aliases in fields.items():
                    for alias in aliases:
                        if norm(alias) in names:
                            indices[canonical] = names.index(norm(alias)); break
                if len(indices) == len(fields): break
            else: continue
            break
        else:
            raise ValueError(f'No annotation header matching {fields} found in {path}')
        print(f'Annotation header at line {line_no}: ' + ', '.join(f'{k}={header[i]}' for k,i in indices.items()), flush=True)
        rows = []
        reader = csv.reader(f, delimiter=delimiter)
        for row in reader:
            if not row or not any(x.strip() for x in row): continue
            if row[0].strip().startswith('[') and row[0].strip().endswith(']'): break
            if row[0].strip().startswith('!platform_table_end'): break
            if len(row) != len(header):
                # Some manifests omit trailing empty fields; required fields must exist.
                if len(row) < len(header) and len(row) > max(indices.values()):
                    row += ['']*(len(header)-len(row))
                elif len(row)>len(header) and not any(x.strip() for x in row[len(header):]):
                    row = row[:len(header)]
                else:
                    raise ValueError(f'Malformed annotation record near line {line_no+reader.line_num}: expected {len(header)} fields, got {len(row)}')
            rows.append([row[i].strip() for i in indices.values()])
    if not rows: raise ValueError(f'No annotation records in {path}')
    return pd.DataFrame(rows, columns=list(indices))


def op(p):
    return gzip.open(p,'rt') if str(p).endswith('.gz') else open(p,encoding='utf-8')

def metadata(path):
    rows={}; chars=[]
    with op(path) as f:
        for line in f:
            if line.startswith('!series_matrix_table_begin'): break
            a=line.rstrip('\r\n').split('\t'); vals=[x.strip('"') for x in a[1:]]
            if a[0] in ('!Sample_title','!Sample_geo_accession'): rows[a[0]]=vals
            elif a[0]=='!Sample_characteristics_ch1': chars.append(vals)
    ids=rows['!Sample_geo_accession']; titles=rows['!Sample_title']
    if len(ids)!=len(titles) or any(len(c)!=len(ids) for c in chars): raise ValueError('Metadata row lengths differ')
    records=[]
    for i,(gsm,title) in enumerate(zip(ids,titles)):
        d={'GSM':gsm,'Title':title}
        for c in chars:
            if ':' in c[i]:
                k,v=c[i].split(':',1); d[k.strip().lower()]=v.strip()
        records.append(d)
    m=pd.DataFrame(records)
    agecols=[c for c in m if re.match(r'^age(?:$|\s|\()',c)]
    if len(agecols)!=1: raise ValueError(f'Expected one age field: {agecols}; fields={list(m)}')
    m['ExactAge']=pd.to_numeric(m[agecols[0]],errors='coerce')
    m['DonorID']=m.Title.str.extract(r'^(\d+)',expand=False)
    return m


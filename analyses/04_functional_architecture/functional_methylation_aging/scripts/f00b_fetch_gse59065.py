"""Stage f00b: stream the GSE59065 processed 450K matrix (Tserel et al. 2015; CD4+, CD8+ T cells and blood) and keep
only the CD4+ columns (I/O only; nothing is filtered or normalized here).

The 941 MB compressed matrix is streamed once from GEO; only CD4 beta values and their detection P values are written:
  data/GSE59065/derived/cd4_v1/{beta.npy (float32 probes x samples), detp.npy, probe_ids.npy, samples.npy}
The SHA-256 of the compressed stream and the byte count are recorded in data/GSE59065/derived/cd4_v1/fetch_log.json.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
import urllib.request
import zlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE59nnn/GSE59065/suppl/GSE59065_MatrixProcessed.csv.gz"
OUT = REPO / "data/GSE59065/derived/cd4_v1"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "beta.npy").exists():
        print("exists; delete to refetch"); return 0
    started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    h = hashlib.sha256(); nbytes = 0
    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = ""; header = None; cols = det = None
    probes, rows, drows = [], [], []
    with urllib.request.urlopen(URL, timeout=600) as r:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            h.update(chunk); nbytes += len(chunk)
            buf += dec.decompress(chunk).decode()
            lines = buf.split("\n"); buf = lines.pop()
            for ln in lines:
                if not ln:
                    continue
                f = ln.split(",")
                if header is None:
                    header = [x.strip('"') for x in f]
                    cols = [i for i, x in enumerate(header) if x.endswith("_CD4")]
                    det = [header.index(header[i] + "_DetectionPval") for i in cols]
                    continue
                probes.append(f[0].strip('"'))
                rows.append([float(f[i]) if f[i] not in ("", "NA") else np.nan for i in cols])
                drows.append([float(f[i]) if f[i] not in ("", "NA") else np.nan for i in det])
            if len(probes) % 100000 < 2000:
                print(f"{nbytes / 1e6:.0f} MB, {len(probes)} probes", flush=True)
    buf += dec.flush().decode()
    if buf.strip():
        raise SystemExit("unterminated final line")
    np.save(OUT / "beta.npy", np.asarray(rows, dtype=np.float32))
    np.save(OUT / "detp.npy", np.asarray(drows, dtype=np.float32))
    np.save(OUT / "probe_ids.npy", np.asarray(probes))
    np.save(OUT / "samples.npy", np.asarray([header[i] for i in cols]))
    log = dict(url=URL, started_utc=started, finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
               compressed_bytes=nbytes, sha256_compressed=h.hexdigest(), n_probes=len(probes), n_cd4=len(cols))
    (OUT / "fetch_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

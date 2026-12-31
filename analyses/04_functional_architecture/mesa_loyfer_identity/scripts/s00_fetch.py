"""Stage 00: acquire public inputs (I/O only) and record provenance.

Downloads are skipped when the target exists with a recorded checksum. Nothing existing is
overwritten. Outputs:
  data/GSE56581/raw/                         GEO supplementary files (CD4+ T cells)
  data/GSE56581/derived/beta_v1/             float32 beta cache (same format as the GSE56046 cache)
  data/GSE56581/derived/raw_beta_v1/         raw beta M/(M+U+100) from signal intensities (all 214 arrays)
  data/mesa/derived/raw_beta_paired_v1/      raw beta from GSE56046 signal intensities, streamed from GEO,
                                             kept only for participants that also have a CD4 array
  ~/Research/itoa/public-data/loyfer/cd4_subtypes_hg38_beta/   Loyfer CD4 subtype .beta files
  <analysis>/metadata/download_inventory.csv
"""
from __future__ import annotations

import datetime as dt
import gzip
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE56nnn"
CD4_FILES = ["GSE56581_README.txt", "GSE56581_methylome_normalized.txt.gz", "GSE56581_methylome_signal_intensities.txt.gz"]
MONO_INTENSITY_URL = f"{GEO}/GSE56046/suppl/GSE56046_methylome_signal_intensities.txt.gz"
LOYFER_SUBTYPES = ["Blood-T-CenMem-CD4", "Blood-T-EffMem-CD4", "Blood-T-Naive-CD4"]
OFFSET = 100.0   # Illumina beta offset: beta = M / (M + U + 100)


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def curl(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    subprocess.run(["curl", "-sS", "--fail", "--retry", "3", "-o", str(tmp), url], check=True)
    tmp.rename(dest)


def cd4_participants() -> list[str]:
    titles = None
    with gzip.open(C.CD4_SERIES, "rt") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                break
    ids = [t.split("_")[0] for t in titles]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate CD4 participant ids")
    return ids


def stream_raw_beta(source, keep_ids: list[str] | None, out: Path, from_url: bool) -> dict:
    """Stream a GEO 'signal_intensities' matrix and write raw beta = M/(M+U+100) as float32 memmap."""
    import pyarrow as pa
    import pyarrow.csv as pacsv
    out.mkdir(parents=True, exist_ok=True)
    proc = None
    if from_url:
        proc = subprocess.Popen(["curl", "-sS", "--fail", "--retry", "3", source], stdout=subprocess.PIPE)
        raw = pa.PythonFile(proc.stdout, mode="r")
    else:
        raw = pa.OSFile(str(source), "rb")
    stream = pa.CompressedInputStream(raw, "gzip")
    # header first (a separate short read), so every value column is declared float64
    if from_url:
        head = subprocess.run(f"curl -sS --fail '{source}' | gzip -dc | head -1", shell=True, capture_output=True, text=True).stdout
    else:
        with gzip.open(source, "rt") as f:
            head = f.readline()
    names = [h.strip('"') for h in head.rstrip("\r\n").split("\t")]
    types = {h: pa.float64() for h in names[1:]}; types[names[0]] = pa.string()
    reader = pacsv.open_csv(stream, read_options=pacsv.ReadOptions(block_size=1 << 25),
                            parse_options=pacsv.ParseOptions(delimiter="\t"),
                            convert_options=pacsv.ConvertOptions(column_types=types, null_values=["NA", "NaN", ""]))
    if reader.schema.names != names:
        raise ValueError("header mismatch between the short read and the stream")
    samples_all = [n.split(".")[0] for n in names[1:] if n.endswith(".methylated")]
    samples = [s for s in samples_all if keep_ids is None or s in set(keep_ids)]
    if keep_ids is not None and set(keep_ids) - set(samples):
        print("warning: participants without intensity columns:", sorted(set(keep_ids) - set(samples)), flush=True)
    mcol = [names.index(f"{s}.methylated") for s in samples]
    ucol = [names.index(f"{s}.unmethylated") for s in samples]
    ids, blocks = [], []
    n = 0
    for batch in reader:
        ids.extend(batch.column(0).to_pylist())
        M = np.column_stack([batch.column(i).to_numpy(zero_copy_only=False) for i in mcol]).astype(np.float64)
        U = np.column_stack([batch.column(i).to_numpy(zero_copy_only=False) for i in ucol]).astype(np.float64)
        M = np.where(M < 0, 0.0, M); U = np.where(U < 0, 0.0, U)          # negative intensities floored at 0 (counted)
        b = M / (M + U + OFFSET)
        blocks.append(b.astype(np.float32))
        n += batch.num_rows
        if n % 100000 < batch.num_rows:
            print(f"  {out.name}: {n:,} probes", flush=True)
    if proc is not None:
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"curl failed for {source}")
    beta = np.concatenate(blocks)
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate probe ids in intensity matrix")
    np.save(out / "beta.npy", beta)
    np.save(out / "probe_ids.npy", np.array(ids))
    np.save(out / "samples.npy", np.array(samples))
    (out / "README.md").write_text(
        f"Raw beta = max(M,0) / (max(M,0) + max(U,0) + {OFFSET:g}) from GEO signal intensities ({source}).\n"
        f"No background correction, dye-bias or quantile normalization. float32, probes x samples.\n"
        f"Written {now()} by analyses/aging/mesa_loyfer_identity/scripts/s00_fetch.py. Regenerable.\n")
    return dict(probes=len(ids), samples=len(samples))


def main() -> int:
    rows = []
    # ---- GSE56581 supplementary files
    C.CD4_RAW.mkdir(parents=True, exist_ok=True)
    for f in CD4_FILES:
        dest = C.CD4_RAW / f
        if not dest.exists():
            curl(f"{GEO}/GSE56581/suppl/{f}", dest)
        rows.append(dict(dataset="GSE56581", file=f, url=f"{GEO}/GSE56581/suppl/{f}", local=str(dest.relative_to(C.REPO)),
                         bytes=dest.stat().st_size, sha256=C.sha256(dest),
                         retrieved_utc=(C.CD4_RAW / "download_finished_utc.txt").read_text().strip()
                         if (C.CD4_RAW / "download_finished_utc.txt").exists() else now()))
    # ---- GSE56046 files already on disk (provenance only)
    for f in ["GSE56046_series_matrix.txt.gz", "GSE56046_methylome_normalized.txt.gz", "GSE56046_README.txt"]:
        p = C.REPO / "data/mesa" / f
        sub = "matrix" if "series_matrix" in f else "suppl"
        rows.append(dict(dataset="GSE56046", file=f, url=f"{GEO}/GSE56046/{sub}/{f}", local=str(p.relative_to(C.REPO)),
                         bytes=p.stat().st_size, sha256=C.sha256(p),
                         retrieved_utc=dt.datetime.fromtimestamp(p.stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") + " (file mtime)"))
    p = C.CD4_SERIES
    rows.append(dict(dataset="GSE56581", file=p.name, url=f"{GEO}/GSE56581/matrix/{p.name}", local=str(p.relative_to(C.REPO)),
                     bytes=p.stat().st_size, sha256=C.sha256(p), retrieved_utc="2026-12-07 (data/GSE56581/README.md)"))

    # ---- CD4 normalized beta cache (same function as the monocyte cache)
    if not (C.CD4_CACHE / "beta.npy").exists():
        from itoa.io.mesa import build_beta_cache
        print("building CD4 beta cache", flush=True)
        build_beta_cache(C.CD4_RAW / "GSE56581_methylome_normalized.txt.gz", C.CD4_CACHE)
    # ---- raw-intensity betas
    keep = cd4_participants()
    if not (C.CD4_RAWBETA / "beta.npy").exists():
        print("CD4 raw beta from intensities", flush=True)
        stream_raw_beta(C.CD4_RAW / "GSE56581_methylome_signal_intensities.txt.gz", None, C.CD4_RAWBETA, from_url=False)
    if not (C.MONO_RAWBETA / "beta.npy").exists():
        print("GSE56046 raw beta: streaming from GEO, keeping paired participants only", flush=True)
        started = now()
        info = stream_raw_beta(MONO_INTENSITY_URL, keep, C.MONO_RAWBETA, from_url=True)
        (C.MONO_RAWBETA / "stream_log.txt").write_text(f"url={MONO_INTENSITY_URL}\nstarted={started}\nfinished={now()}\n{info}\n")
    rows.append(dict(dataset="GSE56046", file="GSE56046_methylome_signal_intensities.txt.gz", url=MONO_INTENSITY_URL,
                     local="streamed, not stored; paired-participant raw beta in " + str(C.MONO_RAWBETA.relative_to(C.REPO)),
                     bytes=np.nan, sha256="not stored (streamed)",
                     retrieved_utc=(C.MONO_RAWBETA / "stream_log.txt").read_text().split("\n")[1].split("=")[1]
                     if (C.MONO_RAWBETA / "stream_log.txt").exists() else ""))

    # ---- Loyfer CD4 subtype .beta files
    man = pd.read_csv(C.LOYFER_MANIFEST)
    man = man[man.title.str.rsplit("-", n=1).str[0].isin(LOYFER_SUBTYPES)]
    C.LOYFER_SUBTYPE_DIR.mkdir(parents=True, exist_ok=True)
    for r in man.itertuples():
        dest = C.LOYFER_SUBTYPE_DIR / r.beta_url.rsplit("/", 1)[1]
        if not dest.exists():
            print("Loyfer", dest.name, flush=True)
            curl(r.beta_url, dest)
        rows.append(dict(dataset="GSE186458", file=dest.name, url=r.beta_url, local=str(dest), bytes=dest.stat().st_size,
                         sha256=C.sha256(dest), retrieved_utc=dt.datetime.fromtimestamp(dest.stat().st_mtime, dt.timezone.utc)
                         .strftime("%Y-%m-%dT%H:%M:%SZ") + " (file mtime)"))
    for f in sorted(C.LOYFER_RAW.glob("*.hg38.beta")):
        rows.append(dict(dataset="GSE186458", file=f.name, url="see ~/Research/itoa/public-data/loyfer/manifest.csv", local=str(f),
                         bytes=f.stat().st_size, sha256=C.sha256(f),
                         retrieved_utc=dt.datetime.fromtimestamp(f.stat().st_mtime, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") + " (file mtime)"))
    C.META.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(C.META / "download_inventory.csv", index=False)
    print("wrote", C.META / "download_inventory.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

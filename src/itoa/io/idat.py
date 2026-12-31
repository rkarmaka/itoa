"""Read Illumina IDAT (version 3) files and the Illumina EPIC manifest CSV. I/O only."""
from __future__ import annotations

import csv
import gzip
import struct
from pathlib import Path

import numpy as np

FIELD_COUNT = 1000
FIELD_ADDRESS = 102
FIELD_MEAN = 104
FIELD_NBEADS = 107


def read_idat_bytes(data: bytes, *, name: str = "<bytes>") -> dict[str, np.ndarray]:
    """Address, mean intensity and bead count arrays from uncompressed IDAT v3 bytes."""
    if data[:4] != b"IDAT":
        raise ValueError(f"{name} is not an IDAT file")
    version = struct.unpack_from("<q", data, 4)[0]
    if version != 3:
        raise ValueError(f"{name}: unsupported IDAT version {version}")
    n_fields = struct.unpack_from("<i", data, 12)[0]
    offsets = {}
    for i in range(n_fields):
        code, offset = struct.unpack_from("<Hq", data, 16 + 10 * i)
        offsets[code] = offset
    for code in (FIELD_COUNT, FIELD_ADDRESS, FIELD_MEAN, FIELD_NBEADS):
        if code not in offsets:
            raise ValueError(f"{name}: IDAT field {code} missing")
    n = struct.unpack_from("<i", data, offsets[FIELD_COUNT])[0]
    if n <= 0:
        raise ValueError(f"{name}: no probes")

    def field(code, dtype):
        start = offsets[code]
        if start + n * np.dtype(dtype).itemsize > len(data):
            raise ValueError(f"{name}: field {code} truncated")
        return np.frombuffer(data, dtype=dtype, count=n, offset=start).copy()

    address = field(FIELD_ADDRESS, "<i4").astype(np.int64)
    if np.unique(address).size != n:
        raise ValueError(f"{name}: duplicate addresses")
    return {"address": address, "mean": field(FIELD_MEAN, "<u2").astype(np.float64),
            "n_beads": field(FIELD_NBEADS, "u1").astype(np.int64)}


def read_idat(path) -> dict[str, np.ndarray]:
    """Address, mean intensity and bead count arrays from one IDAT (gzipped or plain)."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        data = stream.read()
    return read_idat_bytes(data, name=str(path))


def read_epic_manifest_stream(stream) -> dict:
    """Probe and control-probe tables from an open text stream of an Illumina manifest CSV."""
    probes = {k: [] for k in ("probe_id", "address_a", "address_b", "design", "color", "chrom")}
    controls = {"control_address": [], "control_type": []}
    reader = csv.reader(stream)
    for row in reader:
        if row and row[0] == "[Assay]":
            break
    header = next(reader)
    col = {name: header.index(name) for name in
           ("IlmnID", "AddressA_ID", "AddressB_ID", "Infinium_Design_Type", "Color_Channel", "CHR")}
    section = "assay"
    for row in reader:
        if not row or not row[0]:
            continue
        if row[0].startswith("["):
            section = row[0]
            continue
        if section == "assay":
            probes["probe_id"].append(row[col["IlmnID"]])
            probes["address_a"].append(int(row[col["AddressA_ID"]]))
            probes["address_b"].append(int(row[col["AddressB_ID"]]) if row[col["AddressB_ID"]] else -1)
            probes["design"].append(row[col["Infinium_Design_Type"]])
            probes["color"].append(row[col["Color_Channel"]])
            probes["chrom"].append(row[col["CHR"]])
        elif section == "[Controls]":
            controls["control_address"].append(int(row[0]))
            controls["control_type"].append(row[1])
    out = {k: np.asarray(v) for k, v in probes.items()}
    out["address_a"] = out["address_a"].astype(np.int64)
    out["address_b"] = out["address_b"].astype(np.int64)
    out.update({"control_address": np.asarray(controls["control_address"], dtype=np.int64),
                "control_type": np.asarray(controls["control_type"])})
    if np.unique(out["probe_id"]).size != out["probe_id"].size:
        raise ValueError("Duplicate probe ids in manifest")
    return out


def read_epic_manifest(path) -> dict:
    """Probe and control-probe tables from an Illumina manifest CSV ([Assay] and [Controls] blocks).

    Returns probe_id, address_a, address_b (-1 when absent), design ('I'/'II'), color ('Red'/'Grn'/''),
    chrom (str) for every [Assay] row, plus control_address and control_type for [Controls] rows.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        return read_epic_manifest_stream(stream)

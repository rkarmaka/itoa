"""Stage p00: obtain Loyfer et al. 2023 Supplementary Table 12 and extract it unchanged.

Source: the publisher's supplementary workbook (41586_2022_5580_MOESM4_ESM.xlsx, sheet 'Table S12') for
doi:10.1038/s41586-022-05580-6. If the repository copy is missing it is downloaded into a fresh folder. The
SHA-256 must equal the value recorded in pmcommon (publisher download on 2026-12-07); otherwise the stage stops.

Outputs
  reference/loyfer_table_s12_all.csv      all 936 published rows (every atlas group), columns as published
  reference/loyfer_table_s12_blood.csv    the Blood-* rows (target groups and context groups)
  reference/s12_provenance.json           URL, checksum, sheet title, row counts per group
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pmcommon as P  # noqa: E402

from itoa.io.xlsx import read_sheet, sheet_names  # noqa: E402


def ensure_workbook() -> tuple[Path, str]:
    if P.S12_FILE.exists():
        h = P.sha256(P.S12_FILE)
        if h != P.S12_SHA256:
            raise SystemExit(f"{P.S12_FILE} checksum {h} != recorded {P.S12_SHA256}")
        return P.S12_FILE, "repository copy (checksum equals the 2026-12-07 publisher download)"
    tmp = Path(tempfile.mkdtemp(prefix="loyfer_s12_"))
    dest = tmp / P.S12_FILE.name
    with urllib.request.urlopen(P.S12_URL, timeout=120) as r, dest.open("wb") as f:
        shutil.copyfileobj(r, f)
    h = P.sha256(dest)
    if h != P.S12_SHA256:
        raise SystemExit(f"downloaded checksum {h} != recorded {P.S12_SHA256}")
    P.S12_FILE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(dest, P.S12_FILE)
    return P.S12_FILE, f"downloaded {P.S12_URL}"


def main() -> int:
    P.REF.mkdir(parents=True, exist_ok=True)
    path, how = ensure_workbook()
    rows = read_sheet(path, P.S12_SHEET)
    title = rows[0][0]
    hdr_i = next(i for i, r in enumerate(rows) if r and r[0] == "Type")
    header = [h.strip() for h in rows[hdr_i]]
    body = [r + [""] * (len(header) - len(r)) for r in rows[hdr_i + 1:] if r and r[0]]
    df = pd.DataFrame([r[:len(header)] for r in body], columns=header)
    df = df.loc[:, [c for c in df.columns if c]]                    # drop unnamed spacer columns (empty in S12)
    df.insert(0, "s12_row", range(hdr_i + 2, hdr_i + 2 + len(df)))  # 1-based worksheet row of each marker
    df.to_csv(P.REF / "loyfer_table_s12_all.csv", index=False)
    blood = df[df.Type.str.startswith("Blood")]
    blood.to_csv(P.REF / "loyfer_table_s12_blood.csv", index=False)
    prov = dict(doi=P.DOI, url=P.S12_URL, file=str(path.relative_to(P.REPO)), sha256=P.S12_SHA256, how=how,
                sheet=P.S12_SHEET, sheet_title=title, sheets_in_workbook=sheet_names(path), n_rows=len(df),
                rows_per_group=df.Type.value_counts().sort_index().to_dict(), columns=list(df.columns),
                target_groups=P.TARGET_GROUPS,
                note=("Table S12 lists cell-type-specific UNMETHYLATED markers (top 25 per group) overlapping the 450K array, "
                      "hg19 coordinates. 'Blood-T' pools all T-cell samples of the atlas; no CD4-specific group exists."))
    (P.REF / "s12_provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps({k: v for k, v in prov.items() if k != "sheets_in_workbook"}, indent=2))
    P.log_run("p00_table_s12", dict(sha256=P.S12_SHA256, rows=len(df)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

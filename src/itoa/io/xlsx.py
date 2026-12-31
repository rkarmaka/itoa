"""Minimal read-only .xlsx worksheet reader (standard library only; I/O adapter).

Returns cell values as strings exactly as stored (shared strings resolved, numbers as their stored
text); formulas are not evaluated (the cached value is returned). Intended for publisher supplementary
tables whose checksum has been verified before reading.
"""
from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def _col(ref: str) -> int:
    n = 0
    for ch in re.match(r"([A-Z]+)", ref).group(1):
        n = n * 26 + ord(ch) - 64
    return n - 1


def _local(tag: str) -> str:
    return tag.split("}", 1)[-1]


def sheet_names(path) -> list[str]:
    with zipfile.ZipFile(Path(path)) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
    return [el.get("name") for el in wb.iter() if _local(el.tag) == "sheet" and el.get("name")]


def read_sheet(path, sheet: str) -> list[list[str]]:
    """Rows of one worksheet as lists of strings (missing cells are ''). Handles transitional and strict OOXML."""
    with zipfile.ZipFile(Path(path)) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = {
            r.get("Id"): r.get("Target")
            for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels")).iter()
            if _local(r.tag) == "Relationship" and r.get("Id")
        }
        targets = []
        for s in wb.iter():
            if _local(s.tag) == "sheet" and s.get("name") == sheet:
                rid = next((v for k, v in s.attrib.items() if _local(k) == "id"), None)
                if rid and rid in rels:
                    targets.append(rels[rid])
        if not targets:
            raise KeyError(f"sheet {sheet!r} not found")
        target = targets[0].lstrip("/")
        target = target if target.startswith("xl/") else "xl/" + target
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            ss = ET.fromstring(z.read("xl/sharedStrings.xml"))
            strings = [
                "".join(t.text or "" for t in si.iter() if _local(t.tag) == "t")
                for si in ss
                if _local(si.tag) == "si"
            ]
        root = ET.fromstring(z.read(target))
    rows = []
    for row in root.iter():
        if _local(row.tag) != "row":
            continue
        vals = {}
        for c in row:
            if _local(c.tag) != "c":
                continue
            v = next((el for el in c if _local(el.tag) == "v"), None)
            t = c.get("t")
            if v is None:
                inline = next((el for el in c if _local(el.tag) == "is"), None)
                val = "".join(x.text or "" for x in inline.iter() if _local(x.tag) == "t") if inline is not None else ""
            else:
                val = strings[int(v.text)] if t == "s" else (v.text or "")
            vals[_col(c.get("r"))] = val
        rows.append([vals.get(i, "") for i in range(max(vals) + 1)] if vals else [])
    return rows

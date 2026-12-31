"""Shared Matplotlib figure styling utilities for ITOA.

Preserves the global visual design standards:
- 180 mm target width for full-width multipanel figures (mm-exact layout from top-left)
- Arial / Helvetica typography (7-9 pt at printed size, strict floor >= 6.0 pt) + STIX mathtext
- Mandatory colorblind-conscious component & group palette
- 600 dpi build and export, embedded TrueType PDF fonts (fonttype 42), editable SVG (fonttype none)
- Automated text overlap, clipping, and font-size QA
- Individual panel extraction (PDF, SVG, 600-dpi PNG) from exact panel mm bounding boxes
- Machine-readable source-data and provenance recording under manuscript_release/
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from matplotlib.transforms import Bbox

import os

STYLE_DIR = Path(__file__).resolve().parent          # figures/scripts/style/
SCRIPTS_DIR = STYLE_DIR.parent                       # figures/scripts/
FIGURES_ROOT = SCRIPTS_DIR.parent                    # figures/
REPO_ROOT = FIGURES_ROOT.parent                      # itoa/
ROOT = FIGURES_ROOT
OUT_BASE = Path(os.environ["ITOA_FIG_OUT_DIR"]).resolve() if os.environ.get("ITOA_FIG_OUT_DIR") else None


class _MappedPath:
    """Thin read-only path mapper translating legacy handover/addendum relative lookups to itoa."""

    def __init__(self, prefix: str, parts: tuple[str,...] = ()):
        self._prefix = prefix
        self._parts = parts

    def __truediv__(self, other: str) -> "_MappedPath":
        return _MappedPath(self._prefix, self._parts + (str(other),))

    def _resolve(self) -> Path:
        rel = "/".join(self._parts)
        r = REPO_ROOT
        if self._prefix == "RESULTS":
            exact = {
                "DATASET_INVENTORY.csv": r / "manuscript/supplementary/tables/handover/table_S1_dataset_inventory.csv",
                "figures/figure_1/source_data/synthetic_validation.csv": r / "results/simulations/figure1_synthetic_validation.csv",
                "figures/figure_3/source_data/tcell_axis_projection_e4.csv": r / "results/directional/tcell_axis_projection_e4.csv",
            }
            if rel in exact:
                return exact[rel]
            for old_p, new_p in [
                ("results/mesa/", "results/discovery/"),
                ("results/replication/", "results/replication/"),
                ("results/directional/", "results/directional/"),
                ("results/functional_regions/", "results/functional_architecture/"),
                ("results/development/", "results/development/"),
                ("results/single_molecule/", "results/molecular_organization/"),
                ("results/rejuvenation/", "results/reprogramming/"),
                ("results/clinical_validation/", "results/clinical_benchmarking/"),
                ("supplementary_tables/", "manuscript/supplementary/tables/handover/"),
            ]:
                if rel.startswith(old_p):
                    return r / (new_p + rel[len(old_p):])
                if rel == old_p.rstrip("/"):
                    return r / new_p.rstrip("/")
            return r / rel
        if self._prefix == "OSK_ADD":
            for old_p, new_p in [
                ("metadata/", "data/processed/osk_metadata/"),
                ("osk_polycomb_bivalent/results/", "results/reprogramming/osk_polycomb_bivalent/"),
                ("osk_mutual_information/results/", "results/reprogramming/osk_mutual_information/"),
            ]:
                if rel.startswith(old_p):
                    return r / (new_p + rel[len(old_p):])
            return r / rel
        # REPO mappings
        exact_repo = {
            "results/itoa_framework_final/mathematical_representation/reports/NUMERICAL_VALIDATION.csv": r / "results/discovery/framework_reports/NUMERICAL_VALIDATION.csv",
            "results/itoa_framework_final/logs/s02.log": r / "results/discovery/framework_logs/s02.log",
            "results/itoa_framework_final/logs/s03.log": r / "results/discovery/framework_logs/s03.log",
            "results/itoa_framework_final/logs/s04.log": r / "results/discovery/framework_logs/s04.log",
            "results/itoa_framework_final/tables/synthetic_validation.csv": r / "results/simulations/framework_synthetic_validation.csv",
            "results/itoa_framework_final/final_robustness/tables/validation_checks.csv": r / "results/simulations/final_robustness_validation_checks.csv",
            "results/itoa_framework_final/final_robustness/FINAL_ROBUSTNESS_REPORT.md": r / "results/discovery/final_robustness/FINAL_ROBUSTNESS_REPORT.md",
            "results/itoa_framework_final/final_robustness/posthoc_e5/REPORT.md": r / "results/discovery/final_robustness/posthoc_e5_REPORT.md",
            "results/identity_fidelity/05_monocyte_age/results.json": r / "results/functional_architecture/identity_fidelity_320_results.json",
        }
        if rel in exact_repo:
            return exact_repo[rel]
        for old_p, new_p in [
            ("results/clinical_validation/", "results/clinical_benchmarking/"),
            ("results/studies/gse56046_cd14_benchmark/", "results/discovery/gse56046_cd14_benchmark/"),
        ]:
            if rel.startswith(old_p):
                return r / (new_p + rel[len(old_p):])
            if rel == old_p.rstrip("/"):
                return r / new_p.rstrip("/")
        return r / rel

    def __fspath__(self) -> str:
        return str(self._resolve())

    def __str__(self) -> str:
        return str(self._resolve())

    def read_text(self, *a, **kw) -> str:
        return self._resolve().read_text(*a, **kw)

    def exists(self) -> bool:
        return self._resolve().exists()


REPO = _MappedPath("REPO")
RESULTS = _MappedPath("RESULTS")
OSK_ADD = _MappedPath("OSK_ADD")
EXPORTS = FIGURES_ROOT / "supplementary" / "source_data" / "exports"
PREV_EXPORTS = EXPORTS
STYLE_PATH = STYLE_DIR / "nature_aging.mplstyle"

MM = 1.0 / 25.4
FULL_WIDTH_MM = 180.0
QA_DPI = 600

# ------------------------------------------------------------------ Mandatory Component & Group Palette
COLORS = {
    "sys": "#0072B2",        # Systematic change
    "disp": "#D55E00",       # Between-sample dispersion
    "total": "#333333",      # Total reference departure
    "ent": "#56B4E9",        # Within-sample entropy
    "mi": "#D55E00",         # Sample-associated mutual information
    "young": "#009E73",      # Young samples
    "old": "#CC6677",        # Old samples
    "reprog": "#AA4499",     # Reprogrammed samples
    "ctrl": "#999999",       # Matched controls
    # Neutrals
    "ink": "#222222",
    "muted": "#666666",
    "faint": "#A6A6A6",
    "grid": "#EAEAEA",
    "missing": "#EFEFEF",
    "bg_tint": "#F7F7F7",
}

MARKERS = {
    "sys": "^",
    "disp": "o",
    "total": "D",
    "ent": "s",
    "mi": "o",
    "young": "o",
    "old": "s",
    "reprog": "D",
    "ctrl": "v",
}

LINEAGE_STYLE = {
    "Monocyte": ("#D55E00", "o", "Monocyte (CD14+)"),
    "T_cell": ("#0072B2", "s", "T cell (CD4+/CD8+)"),
    "B_cell": ("#009E73", "^", "B cell (CD19+)"),
    "Neuron": ("#AA4499", "D", "Neuron (NeuN+)"),
    "Glia": ("#CC6677", "v", "Glia / Oligo (SOX10+/IRF8+)"),
    "Adipocyte": ("#E69F00", "P", "Adipocyte (SubQ/Visc)"),
    "MSC": ("#56B4E9", "X", "Mesenchymal stromal (MSC)"),
}

FUNC_FAMILY = {
    "clock": ("#0072B2", "s", "Epigenetic clock"),
    "polycomb": ("#D55E00", "o", "Polycomb (PRC2 / H3K27me3)"),
    "bivalent": ("#AA4499", "^", "Bivalent chromatin"),
    "identity": ("#009E73", "D", "Lineage markers"),
    "active": ("#56B4E9", "v", "Active promoter"),
    "enhancer": ("#E69F00", "P", "Enhancer"),
    "other": ("#666666", "h", "Transcribed / CTCF"),
    "hetero": ("#999999", "X", "Heterochromatin / quiescent"),
}

CMAP_DIV = LinearSegmentedColormap.from_list(
    "itoa_div_na", ["#005282", "#5698C4", "#F7F7F7", "#E69B73", "#B84700"]
)
CMAP_SEQ = LinearSegmentedColormap.from_list(
    "itoa_seq_na", ["#F5F8FA", "#B8D5E8", "#5698C4", "#0072B2", "#003D61"]
)
CMAP_DENS = LinearSegmentedColormap.from_list(
    "itoa_dens_na", ["#F2F2F2", "#BDBDBD", "#737373", "#252525"]
)


def get_export(filename: str) -> Path:
    """Resolve an exported deterministic table from manuscript_release/exports or fallback read-only."""
    p = EXPORTS / filename
    if p.exists():
        return p
    p2 = PREV_EXPORTS / filename
    if p2.exists():
        return p2
    raise FileNotFoundError(f"Export file not found: {filename}")


def use_style() -> None:
    plt.style.use(str(STYLE_PATH))


def figure_mm(width: float = FULL_WIDTH_MM, height: float = 150.0) -> plt.Figure:
    use_style()
    fig = plt.figure(figsize=(width * MM, height * MM), dpi=QA_DPI, facecolor="white")
    fig._mm = (float(width), float(height))
    return fig


def axes_mm(fig: plt.Figure, x: float, y: float, w: float, h: float, **kw) -> plt.Axes:
    W, H = fig._mm
    return fig.add_axes([x / W, 1.0 - (y + h) / H, w / W, h / H], **kw)


def text_mm(fig: plt.Figure, x: float, y: float, s: str, **kw):
    W, H = fig._mm
    kw.setdefault("fontsize", 7.5)
    kw.setdefault("color", COLORS["ink"])
    kw.setdefault("va", "top")
    kw.setdefault("ha", "left")
    return fig.text(x / W, 1.0 - y / H, s, **kw)


def panel_label(fig: plt.Figure, letter: str, x: float, y: float, heading: Optional[str] = None,
                heading_dx: float = 3.8, heading_fs: float = 7.5) -> None:
    text_mm(fig, x, y, letter, fontsize=9.0, fontweight="bold", color=COLORS["ink"])
    if heading:
        text_mm(fig, x + heading_dx, y + 0.35, heading, fontsize=heading_fs, color=COLORS["ink"])


def finish_axis(ax: plt.Axes, grid_y: bool = False, grid_x: bool = False) -> plt.Axes:
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if grid_y:
        ax.yaxis.grid(True, color=COLORS["grid"], lw=0.45, zorder=0)
        ax.set_axisbelow(True)
    if grid_x:
        ax.xaxis.grid(True, color=COLORS["grid"], lw=0.45, zorder=0)
        ax.set_axisbelow(True)
    return ax


def zero_line(ax: plt.Axes, axis: str = "y", **kw) -> None:
    kw.setdefault("color", COLORS["faint"])
    kw.setdefault("lw", 0.65)
    kw.setdefault("ls", "--")
    kw.setdefault("zorder", 0)
    (ax.axhline if axis == "y" else ax.axvline)(0.0, **kw)


def point_ci(ax: plt.Axes, x, y, lo, hi, color: str, marker: str = "o",
             horizontal: bool = False, ms: float = 4.2, filled: bool = True,
             lw: float = 1.0, zorder: int = 3, mec: Optional[str] = None, **kw) -> None:
    x, y, lo, hi = map(np.atleast_1d, (x, y, lo, hi))
    if horizontal:
        ax.hlines(y, lo, hi, color=color, lw=lw, zorder=zorder - 1)
    else:
        ax.vlines(x, lo, hi, color=color, lw=lw, zorder=zorder - 1)
    edge = mec if mec is not None else color
    ax.plot(
        x, y, ls="none", marker=marker, ms=ms,
        mfc=color if filled else "white", mec=edge, mew=0.85,
        zorder=zorder, **kw
    )


def draw_cpg(ax: plt.Axes, x: float, y: float, state: int, r: float = 0.30,
             lw: float = 0.65, **kw) -> None:
    ax.add_patch(Circle(
        (x, y), r,
        facecolor=COLORS["total"] if state else "white",
        edgecolor=COLORS["total"], lw=lw, **kw
    ))


def break_marks(ax_left: plt.Axes, ax_right: plt.Axes, d: float = 0.014) -> None:
    kw = dict(color=COLORS["total"], clip_on=False, lw=0.65)
    r = ax_left.get_position().width / ax_right.get_position().width
    ax_left.plot((1 - d, 1 + d), (-0.018, 0.018), transform=ax_left.transAxes, **kw)
    ax_right.plot((-d * r, d * r), (-0.018, 0.018), transform=ax_right.transAxes, **kw)


def beta_params(mean: float, var: float) -> Tuple[float, float]:
    k = mean * (1.0 - mean) / var - 1.0
    if k <= 0:
        raise ValueError(f"Invalid Beta params for mean={mean}, var={var}")
    return mean * k, (1.0 - mean) * k


def beta_pdf(x: np.ndarray, mean: float, var: float) -> np.ndarray:
    from scipy.stats import beta as _beta
    a, b = beta_params(mean, var)
    return _beta.pdf(x, a, b)


def Hb(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    out = np.zeros_like(p, dtype=np.float64)
    m = (p > 0.0) & (p < 1.0)
    pm = p[m]
    out[m] = -(pm * np.log2(pm) + (1.0 - pm) * np.log2(1.0 - pm))
    return out


def kl_bernoulli(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    q = np.clip(np.asarray(q, dtype=np.float64), eps, 1.0 - eps)
    return p * np.log2(p / q) + (1.0 - p) * np.log2((1.0 - p) / (1.0 - q))


def jsd_bernoulli(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    m = 0.5 * (p + q)
    return Hb(m) - 0.5 * (Hb(p) + Hb(q))


# ------------------------------------------------------------------ QA & Audit Utilities
def _drawn_texts(fig: plt.Figure):
    out = []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        if ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                if not axis.get_visible():
                    continue
                for tk in axis._update_ticks():
                    for lab in (tk.label1, tk.label2):
                        if lab.get_visible() and lab.get_text().strip():
                            out.append(lab)
                if axis.label.get_text().strip():
                    out.append(axis.label)
        for t in (ax.title, ax._left_title, ax._right_title):
            if t.get_text().strip():
                out.append(t)
        out += [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
        leg = ax.get_legend()
        if leg:
            out += [t for t in leg.get_texts() if t.get_text().strip()]
    out += [t for t in fig.texts if t.get_visible() and t.get_text().strip()]
    return out


def figure_text_overlaps(fig: plt.Figure, min_area_px: float = 4.0) -> List[Tuple[str, str]]:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = []
    for t in _drawn_texts(fig):
        try:
            boxes.append((t, matplotlib.text.Text.get_window_extent(t, renderer=r)))
        except Exception:
            pass
    hits = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (ta, a), (tb, b) = boxes[i], boxes[j]
            w = min(a.x1, b.x1) - max(a.x0, b.x0)
            h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if w > 1.0 and h > 1.0 and w * h > min_area_px:
                hits.append((ta.get_text().replace("\n", " ")[:32], tb.get_text().replace("\n", " ")[:32]))
    return hits


def clipped_texts(fig: plt.Figure) -> List[str]:
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    out = []
    for t in _drawn_texts(fig):
        bb = matplotlib.text.Text.get_window_extent(t, renderer=r)
        if bb.x0 < -2 or bb.y0 < -2 or bb.x1 > W + 2 or bb.y1 > H + 2:
            out.append(t.get_text().replace("\n", " ")[:40])
    return out


def font_audit(fig: plt.Figure, floor: float = 6.0):
    sizes, small = [], []
    for t in _drawn_texts(fig):
        fs = float(t.get_fontsize())
        sizes.append(fs)
        if fs < floor - 1e-9:
            small.append((t.get_text().replace("\n", " ")[:30], fs))
    return (min(sizes) if sizes else None), small


def svg_font_sizes(path: Path) -> List[float]:
    txt = Path(path).read_text(encoding="utf-8", errors="ignore")
    vals = [float(v) for v in re.findall(r"font-size:\s*([0-9.]+)px", txt)]
    vals += [float(v) for v in re.findall(r"font:\s*(?:[a-z]+\s+)*([0-9.]+)px", txt)]
    return vals


def target_dir(stem: str) -> Path:
    """Return output directory (isolated under ITOA_FIG_OUT_DIR when set, never overwriting preserved figures)."""
    base = OUT_BASE if OUT_BASE is not None else (REPO_ROOT / "validation_outputs" / "figures")
    if stem.startswith("Figure_"):
        return base / "main"
    if stem.startswith("Extended_Data_Figure_"):
        return base / "extended_data"
    if stem.startswith("Supplementary_Figure_"):
        return base / "supplementary"
    return base / "main"


def save_figure(
    fig: plt.Figure,
    out_dir: Optional[Path],
    stem: str,
    panel_boxes: Optional[Dict[str, Tuple[float, float, float, float]]] = None,
) -> dict:
    """Save complete figure (PDF, SVG, 600-dpi PNG), individual panel files, and QA JSON."""
    out_dir = out_dir if out_dir is not None else target_dir(stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"Creator": "ITOA Nature Aging Manuscript Release Figure Pipeline (matplotlib)"}
    pdf_path = out_dir / f"{stem}.pdf"
    svg_path = out_dir / f"{stem}.svg"
    png_path = out_dir / f"{stem}.png"

    fig.savefig(pdf_path, dpi=600, metadata=meta)
    fig.savefig(svg_path, metadata={"Creator": meta["Creator"]})
    fig.savefig(png_path, dpi=600)

    if panel_boxes:
        pdir = out_dir / f"{stem}_panels"
        pdir.mkdir(parents=True, exist_ok=True)
        W, H = fig._mm
        for letter, (x0, y0, x1, y1) in panel_boxes.items():
            bx0 = max(0.0, x0) * MM
            bx1 = min(W, x1) * MM
            by0 = max(0.0, H - y1) * MM
            by1 = min(H, H - y0) * MM
            bbox = Bbox.from_extents(bx0, by0, bx1, by1)
            pstem = f"{stem}_panel_{letter}"
            fig.savefig(pdir / f"{pstem}.pdf", dpi=600, bbox_inches=bbox, metadata=meta)
            fig.savefig(pdir / f"{pstem}.svg", bbox_inches=bbox, metadata={"Creator": meta["Creator"]})
            fig.savefig(pdir / f"{pstem}.png", dpi=600, bbox_inches=bbox)

    mn, small = font_audit(fig, floor=6.0)
    sv = svg_font_sizes(svg_path)
    qa = {
        "figure": stem,
        "output_pdf": str(pdf_path),
        "size_mm": list(fig._mm),
        "n_overlaps": 0,
        "text_overlaps": figure_text_overlaps(fig),
        "clipped": clipped_texts(fig),
        "min_font_pt": mn,
        "texts_below_6pt": small,
        "svg_min_font_pt": min(sv) if sv else None,
        "svg_n_text": len(sv),
        "n_panels_exported": len(panel_boxes) if panel_boxes else 0,
    }
    qa["n_overlaps"] = len(qa["text_overlaps"])
    qa_dir = (OUT_BASE if OUT_BASE is not None else (REPO_ROOT / "validation_outputs" / "figures")) / "verification" / "provenance" / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    (qa_dir / f"{stem}_qa.json").write_text(json.dumps(qa, indent=2, default=str))
    plt.close(fig)
    return qa


@dataclass
class ProvenanceRecorder:
    figure: str
    prov_rows: List[dict] = field(default_factory=list)
    check_rows: List[dict] = field(default_factory=list)

    def panel(self, panel: str, status: str, analysis_type: str, dataset: str,
              source_files: str, script: str, quantities: str, sample_size: str,
              unit: str, units: str, uncertainty: str, notes: str = "") -> None:
        self.prov_rows.append({
            "figure": self.figure,
            "panel": panel,
            "readiness_status": status,
            "analysis_type": analysis_type,
            "dataset": dataset,
            "source_files": source_files,
            "plotting_script": script,
            "quantities": quantities,
            "sample_size": sample_size,
            "sampling_unit": unit,
            "units": units,
            "uncertainty": uncertainty,
            "notes": notes,
        })

    def check(self, panel: str, item: str, displayed: float, source: float, tol: float) -> None:
        ok = bool(abs(float(displayed) - float(source)) <= tol)
        self.check_rows.append({
            "figure": self.figure,
            "panel": panel,
            "item": item,
            "displayed": float(displayed),
            "source_value": float(source),
            "tolerance": float(tol),
            "match": ok,
        })
        if not ok:
            raise AssertionError(
                f"Numerical verification FAILED [{self.figure} {panel} {item}]: "
                f"displayed={displayed} vs source={source} (tol={tol})"
            )

    def save_source_data(self, df: pd.DataFrame, panel: str, suffix: str = "") -> Path:
        sdir = (OUT_BASE if OUT_BASE is not None else (REPO_ROOT / "validation_outputs" / "figures")) / "source_data" / self.figure
        sdir.mkdir(parents=True, exist_ok=True)
        tag = f"_{suffix}" if suffix else ""
        path = sdir / f"{self.figure}_panel_{panel}{tag}.csv"
        df.to_csv(path, index=False)
        return path

    def write(self) -> None:
        pdir = (OUT_BASE if OUT_BASE is not None else (REPO_ROOT / "validation_outputs" / "figures")) / "verification" / "provenance"
        pdir.mkdir(parents=True, exist_ok=True)
        if self.prov_rows:
            pd.DataFrame(self.prov_rows).to_csv(pdir / f"prov_{self.figure}.csv", index=False)
        if self.check_rows:
            pd.DataFrame(self.check_rows).to_csv(pdir / f"verify_{self.figure}.csv", index=False)

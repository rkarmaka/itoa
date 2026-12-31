"""Run the functional methylation-aging pipeline (restartable; stages are skipped when their outputs exist).

  python run_functional_aging.py            # run missing stages
  python run_functional_aging.py --list     # stage status
  python run_functional_aging.py --force --only f06   # re-run one stage (never f04_lock)

Stages: f00 annotations · f00b GSE59065 CD4 extraction · f01 CpG features · f02 cohorts and held-out references ·
f03 categories and matching · f04 lock · f05 compute queue (primary B=2000; sensitivity B=500) · f06 tests ·
f08 replication · f09 synthetic validation · f10 figures · f11 summary · f12 review packet.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
S = ROOT / "scripts"
R = ROOT / "results"
STAGES = [
    ("f00", [S / "f00_fetch_annotations.py"], ROOT / "reference/annotation_inventory.csv"),
    ("f00b", [S / "f00b_fetch_gse59065.py"], ROOT.parents[2] / "data/GSE59065/derived/cd4_v1/beta.npy"),
    ("f01", [S / "f01_features.py"], ROOT / "reference/cpg_features.csv.gz"),
    ("f02", [S / "f02_cohorts.py"], ROOT / "reference/cohorts.csv"),
    ("f03", [S / "f03_panels.py"], ROOT / "reference/matched_controls.csv.gz"),
    ("f04", [S / "f04_lock.py"], ROOT / "reference/lock.json"),
    ("f05", ["zsh", S / "run_compute_queue.sh"], R / "monocyte_normalized_batch_chip/info.json"),
    ("f06", [S / "f06_tests.py"], R / "statistical_tests.csv"),
    ("f08", [S / "f08_replication.py"], R / "replication_gse59065/comparison_with_mesa.csv"),
    ("f09", [S / "f09_synthetic.py"], R / "synthetic_validation.csv"),
    ("f10", [S / "f10_figures.py"], ROOT / "figures/Figure5_interpretation_replication.pdf"),
    ("f11", [S / "f11_summary.py"], R / "key_numbers.json"),
    ("f12", [S / "f12_packet.py"], ROOT / "FUNCTIONAL_METHYLATION_AGING_REVIEW_PACKET.zip"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    for name, cmd, out in STAGES:
        done = out.exists()
        if a.list:
            print(f"{name:5s} {'done' if done else 'missing':8s} {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
            continue
        if a.only and name not in a.only:
            continue
        if done and not (a.force and a.only):
            continue
        if name == "f04" and done:
            raise SystemExit("refusing to rewrite the lock")
        args = [str(c) for c in cmd] if cmd[0] == "zsh" else [PY, *map(str, cmd)]
        print("running", name, flush=True)
        subprocess.run(args, check=True, cwd=ROOT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

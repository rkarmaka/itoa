"""Descriptive raw-count pooling split for private mouse OSK RRBS."""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mi import A, R, T, Y, YT, load_private_counts, mi_qk, qbins  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Descriptive raw-count pooling split for private mouse OSK RRBS.")
    ap.add_argument("--allow-private-osk", action="store_true", help="Explicit authorization required for private collaborator OSK data.")
    ap.add_argument("--private-osk-dir", type=Path, default=None, help="Directory containing rrbs_counts_min10_current.npz.")
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("ITOA_OUTPUT_DIR", "validation_outputs/osk_mi")))
    args = ap.parse_args()
    if not args.allow_private_osk and os.environ.get("ITOA_ALLOW_PRIVATE_OSK") != "1":
        raise SystemExit("BLOCKED: Pass --allow-private-osk and --private-osk-dir <PATH> to run private OSK pooling split.")
    osk_dir = args.private_osk_dir or (Path(os.environ["ITOA_PRIVATE_OSK_DIR"]) if os.environ.get("ITOA_PRIVATE_OSK_DIR") else None)
    if osk_dir is None:
        raise SystemExit("BLOCKED: --private-osk-dir or ITOA_PRIVATE_OSK_DIR is required.")

    K, N, _samples, ix = load_private_counts(osk_dir)
    pr = K[[ix[s] for s in R]] / N[[ix[s] for s in R]]
    q = pr.mean(axis=0)
    bins = qbins(q)

    def pooled(group):
        kk = K[[ix[s] for s in group]].sum(0)
        nn = N[[ix[s] for s in group]].sum(0)
        return mi_qk(kk, nn, bins, 10)[0]

    out = {"Y": pooled(Y)}
    subsA = list(itertools.combinations(range(4), 3))
    out["A_subsets"] = [pooled([A[i] for i in c]) for c in subsA]
    out["T_subsets"] = [pooled([T[i] for i in c]) for c in subsA]
    out["A"] = float(np.mean(out["A_subsets"]))
    out["T"] = float(np.mean(out["T_subsets"]))
    out["YT"] = pooled(YT)

    res_path = args.out_dir / "results.json"
    if not res_path.exists():
        res_path = Path(__file__).resolve().parents[3] / "results" / "reprogramming" / "osk_mutual_information" / "results.json"
    r = json.loads(res_path.read_text())["group_means"]["I10"]
    ind_loss = r["Y"] - r["A"]
    sh_loss = out["Y"] - out["A"]
    ind_gain = r["T"] - r["A"]
    sh_gain = out["T"] - out["A"]
    out.update(
        individual_loss=ind_loss,
        shared_loss=sh_loss,
        between_animal_loss=ind_loss - sh_loss,
        individual_osk_gain=ind_gain,
        shared_osk_gain=sh_gain,
        between_animal_osk_gain=ind_gain - sh_gain,
        shared_share_of_loss=sh_loss / ind_loss,
        shared_share_of_gain=sh_gain / ind_gain,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "split.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

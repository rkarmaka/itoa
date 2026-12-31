#!/usr/bin/env python3
"""Stage r07: manifest of inputs, outputs, parameters, seeds and software versions (MANIFEST.json).

Inputs are hashed (SHA-256); the two beta caches are hashed in full (streamed). Outputs are every file under
results/itoa_framework_final/final_robustness except _cache (listed with size only) and the manifest itself.
    .venv/bin/python -I analyses/aging/final_robustness/scripts/r07_manifest.py
"""
from __future__ import annotations

import datetime
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rcommon as R  # noqa: E402


def main() -> int:
    import matplotlib
    import numpy as np
    import pandas as pd
    import scipy
    lock = R.verify_lock()
    rel = lambda p: str(Path(p).resolve().relative_to(R.REPO))  # noqa: E731
    inputs = [R.MONO_CACHE / "beta.npy", R.MONO_CACHE / "probe_ids.npy", R.MONO_CACHE / "samples.npy",
              R.CD4_CACHE / "beta.npy", R.CD4_CACHE / "probe_ids.npy", R.CD4_CACHE / "samples.npy",
              R.REPO / "data/mesa/GSE56046_series_matrix.txt.gz", R.BASE_META, R.BASE_PAIRS,
              R.A2 / "reference/lock.json", R.A2 / "metadata/cohorts_with_ids.csv", R.A2 / "reference/categories.json",
              R.A2 / "reference/category_definitions.csv", R.A2 / "reference/matched_controls.csv.gz",
              R.A2 / "reference/cpg_features.csv.gz", R.A2 / "reference/baseline_features.csv.gz",
              R.FW_CACHE / "stage1_category_replicates_primary.npz", *sorted(R.FW_TAB.glob("stage1_*.csv")),
              R.FW_TAB / "stage2_kl_decomposition.csv", R.FW_DIR / "s01_compute_moments.py", R.FW_DIR / "common.py",
              R.REPO / "src/itoa/statistics/framework.py", R.REPO / "src/itoa/statistics/balancing.py",
              R.REPO / "src/itoa/statistics/category_aging.py", R.REPO / "src/itoa/core/metrics.py",
              R.REPO / "results/itoa_framework_final/manuscript_final/design/figure_utils.py",
              R.REPO / "results/itoa_framework_final/manuscript_final/design/itoa.mplstyle"]
    outs = []
    for p in sorted(R.OUT.rglob("*")):
        if p.is_dir() or p.name == "MANIFEST.json" or p.name.startswith("."):
            continue
        rec = dict(path=rel(p), bytes=p.stat().st_size)
        if "_cache" not in p.parts:
            rec["sha256"] = R.sha256(p)
        outs.append(rec)
    scripts = sorted(R.HERE.glob("r*.py")) + [R.ROOT / "run_all.sh", R.REPO / "tests/test_balancing.py"]
    man = dict(
        title="ITOA final targeted biological robustness analysis",
        generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        design_lock=dict(path=rel(R.LOCK_FILE), written_utc=lock["written_utc"], sha256=R.sha256(R.LOCK_FILE)),
        software=dict(python=sys.version.split()[0], platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__,
                      scipy=scipy.__version__, matplotlib=matplotlib.__version__),
        parameters=dict(specs=R.SPECS, final_spec=R.FINAL_SPEC, target=R.TARGET, pool_min=R.POOL_MIN, pool_groups=R.POOL_GROUPS,
                        lot_prefix_digits=R.LOT_PREFIX_DIGITS, contam=R.CONTAM, contam_moments=R.CONTAM_MOMENTS,
                        eb_tol=R.EB_TOL, eb_max_iter=R.EB_MAX_ITER,
                        stability=dict(min_ess_frac=R.STABLE_MIN_ESS_FRAC, max_weight_ratio=R.STABLE_MAX_WEIGHT_RATIO,
                                       max_fail_frac=R.STABLE_MAX_FAIL_FRAC),
                        smd_threshold=R.SMD_THRESHOLD, logit_eps=R.LOGIT_EPS, reg_covariates=R.REG_COVARIATES,
                        n_boot=R.N_BOOT, chunk=R.CHUNK, cd4_min_band_n=R.CD4_MIN_BAND_N, cd4_n_boot=R.CD4_N_BOOT),
        seeds=dict(monocyte_outcome=R.SEED_OUTCOME, monocyte_reference=R.SEED_REF, monocyte_block=R.SEED_BLOCK,
                   validation_cpgs=R.VALIDATION_SEED, cd4_outcome=R.CD4_SEED_OUTCOME, cd4_reference=R.CD4_SEED_REF,
                   cd4_block=R.CD4_SEED_BLOCK, note="monocyte seeds equal analyses/itoa_framework_final/common.py (s01)"),
        inputs=[dict(path=rel(p), bytes=p.stat().st_size, sha256=R.sha256(p)) for p in inputs],
        scripts=[dict(path=rel(p), sha256=R.sha256(p)) for p in scripts if p.exists()],
        outputs=outs,
        not_modified=["analyses/aging/functional_methylation_aging (A2, locked)", "analyses/itoa_framework_final",
                      "results/itoa_framework_final (all pre-existing files, incl. manuscript_final)", "data/"],
    )
    (R.OUT / "MANIFEST.json").write_text(json.dumps(man, indent=2))
    print(f"manifest: {len(man['inputs'])} inputs, {len(outs)} outputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

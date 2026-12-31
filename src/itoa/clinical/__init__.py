"""Clinical validation mathematics for ITOA vs. conventional epigenetic biomarkers.

Reusable, pure-float64 implementations (no dataset-specific I/O):
- clocks: published epigenetic clocks (Horvath1, Hannum, Horvath2 Skin&Blood, PhenoAge,
  GrimAgeV1, GrimAgeV2, DunedinPACE, DunedinPoAm38, DNAmTL, YingCausAge/DamAge/AdaptAge)
  plus Epigenetic Mutation Load (EML) and Epigenetic Instability Score (EIS).
- deconvolution: constrained simplex quadratic programming leukocyte deconvolution
  (Salas EPIC 6-cell, Reinius 450K 6-cell, Salas 12-cell) and artificial-mixture diagnostics.
- itoa_metrics: participant-level and cohort-level ITOA quadratic, KL/MI, entropy, and dB
  decompositions reusing src/itoa/core/metrics.py and src/itoa/statistics/framework.py.
- modeling: leakage-free participant-grouped cross-validation (M0-M3), Ridge & L2-Logistic
  models, ANCOVA, paired longitudinal contrasts, permutation controls, and discordance rules.
"""
from . import clocks, deconvolution, itoa_metrics, modeling

__all__ = ["clocks", "deconvolution", "itoa_metrics", "modeling"]

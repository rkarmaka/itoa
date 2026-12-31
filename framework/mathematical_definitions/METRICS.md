# Output Metric Dictionary

All means are equal-feature means within the selected genomic compartment. Unless stated otherwise, sample-level rows describe a donor's marginal methylation probabilities; `All` overlaps regional compartments.

| Column | Definition | Unit / Level |
|---|---|---|
| `mean_beta`, `reference_beta` | Mean observed $p$ or reference $q$ | Methylation fraction |
| `entropy`, `reference_entropy` | Mean $H(p)$, $H(q)$ | Bits/CpG (marginal uncertainty) |
| `forward_kl`, `reverse_kl` | Mean $D_{\mathrm{KL}}(q\|p)$, $D_{\mathrm{KL}}(p\|q)$ | Bits/CpG (exact; diverges at boundary) |
| `forward_kl_regularized`, `reverse_kl_regularized` | Boundary-regularized KL with explicit $\varepsilon$ | Bits/CpG |
| `jsd` | Mean Jensen–Shannon divergence $\mathrm{JSD}(p,q)$ | Bits/CpG, $[0, 1]$ |
| `mae` | Mean $|p - q|$ | Methylation fraction |
| `distortion` | Mean $(p - q)^2$ | Squared methylation fraction |
| `distortion_db` | $10\log_{10}(\text{distortion})$ | dB |
| `mean_mismatch` | Mean $|p - y|$ (binary reference $y \in \{0,1\}$) | Mismatch probability |
| `ideal_distortion` | Mean $(p - y)^2$ | Squared methylation fraction |
| `across_cpg_error_variance` | Population variance (`ddof=0`) of $|p - y|$ across sites | Squared fraction |
| `within_site_variance` | Mean $e(1 - e)$ | Bernoulli variance (marginal) |
| `ideal_entropy` | Mean $H(e)$ | Bits/CpG |
| `ideal_bce` | Mean $-\log_2(1 - e)$ | Bits/CpG |
| `total_distortion` | Mean over donors and sites of $(p - q)^2$ ($D$) | Squared fraction (cohort) |
| `drift` | Mean $(\bar{p} - q)^2$ ($B$) | Squared fraction (systematic shift) |
| `individual_dispersion` | Mean donor variance, `ddof=0` ($N$) | Squared fraction (between-donor) |
| `sample_dispersion` | Mean donor variance, `ddof=1` ($s^2$) | Squared fraction (unbiased) |
| `corrected_drift` | Finite-sample bias-corrected systematic shift ($B_c$) | Squared fraction |
| `pooled_entropy` | Mean $H(\bar{p})$ | Bits/CpG |
| `within_donor_entropy` | Mean over donors/sites of $H(p)$ | Bits/CpG |
| `information_heterogeneity` | $H(\bar{p}) - \overline{H(p)} = I(M; S)$ | Bits/CpG (between-donor MI) |
| `reverse_kl_total`, `reverse_kl_mean` | $\mathbb{E}[D_{\mathrm{KL}}(p\|q_\varepsilon)]$, $D_{\mathrm{KL}}(\bar{p}\|q_\varepsilon)$ | Bits/CpG |
| `slope` | OLS age/time slope | Outcome unit / time unit |
| `estimate`, `ci_low`, `ci_high` | Regression or contrast estimate and 95% CI | Outcome unit |
| `p_value`, `q_value` | Raw $P$-value and Benjamini–Hochberg $q$-value | Dimensionless |

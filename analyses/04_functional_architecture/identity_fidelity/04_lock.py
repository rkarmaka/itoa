"""Identity-fidelity study, stage 04: evaluate the prespecified gates and lock the analysis.

Reads only stage 01-03 outputs and reference-donor quantities (no evaluation-donor methylation,
no age effect). Writes results/identity_fidelity/04_lock/lock.json and decision.md. Stage 05
refuses to run unless the lock exists, records 'proceed', and every hashed file still matches.
Usage: .venv/bin/python -I analyses/identity_fidelity/04_lock.py [--overwrite]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HASHED = [C.PANEL / "identity_panel.csv", C.PANEL / "control_panel.csv", C.PANEL / "control_draws.csv",
          C.AUDIT / "mesa_donors.csv", C.AUDIT / "mesa_chip_support.csv", C.MESA_SPLIT,
          C.TRANSFER / "direction_by_site.csv", C.TRANSFER / "fingerprint_profiles.csv",
          Path(__file__).resolve().parent / "common.py"]


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--overwrite", action="store_true"); a = ap.parse_args()
    if (C.AGE / "results.json").exists():
        raise SystemExit("Age-effect results already exist; a lock written now would not precede them.")
    out = C.prepare(C.LOCK, a.overwrite)
    audit = json.loads((C.AUDIT / "audit_summary.json").read_text())
    panel = json.loads((C.PANEL / "panel_manifest.json").read_text())
    tr = json.loads((C.TRANSFER / "transfer_manifest.json").read_text())
    ident = pd.read_csv(C.PANEL / "identity_panel.csv", index_col=0)
    mm = audit["mesa_monocyte"]; G = C.GATE
    by_dir = panel["by_direction"]
    hypo_agree = next(r["agree_shared"] for r in tr["direction"] if r["panel"] == "hypo")
    gates = [
        ("stable panel", "matched identity sites >= MIN_MATCHED_TOTAL", panel["n_identity_locked"], C.MIN_MATCHED_TOTAL,
         panel["n_identity_locked"] >= C.MIN_MATCHED_TOTAL),
        ("stable panel", "leave-one-atlas-donor-out retention", panel["lodo_retention_monocyte"], G["lodo_retention_min"],
         panel["lodo_retention_monocyte"] >= G["lodo_retention_min"]),
        ("lineage mapping", "Roy sign agreement, hypo panel (shared comparators)", hypo_agree, G["roy_sign_agreement_min"],
         hypo_agree >= G["roy_sign_agreement_min"]),
        ("lineage mapping", "Roy monocyte profiles assigned to atlas monocyte", tr["fingerprint_monocyte_correct"],
         G["roy_fingerprint_min"], tr["fingerprint_monocyte_correct"] >= G["roy_fingerprint_min"]),
        ("lineage mapping", "MESA reference closer to atlas monocyte than comparators", panel["mesa_closer_to_atlas_monocyte"],
         G["mesa_closer_to_target_min"], panel["mesa_closer_to_atlas_monocyte"] >= G["mesa_closer_to_target_min"]),
        ("age overlap", "evaluation donors aged >= 70", mm["evaluation_age_ge70"], G["min_donors_age_ge70"],
         mm["evaluation_age_ge70"] >= G["min_donors_age_ge70"]),
        ("age overlap", "evaluation recorded-age span (years)", mm["evaluation_age_range"][1] - mm["evaluation_age_range"][0],
         G["min_age_span_years"], mm["evaluation_age_range"][1] - mm["evaluation_age_range"][0] >= G["min_age_span_years"]),
        ("age overlap", "chip adjusted R² for recorded age (max)", mm["chip_adj_r2_age"], G["max_chip_adj_r2_for_age"],
         mm["chip_adj_r2_age"] <= G["max_chip_adj_r2_for_age"]),
    ]
    gate_rows = [dict(gate=g, criterion=c, value=v, threshold=t, passed=bool(p)) for g, c, v, t, p in gates]
    proceed = all(r["passed"] for r in gate_rows)
    hyper_ok = by_dir.get("hyper", 0) >= C.MIN_MATCHED_DIRECTION
    hypo_ok = by_dir.get("hypo", 0) >= C.MIN_MATCHED_DIRECTION
    # meaningful effects from reference-donor quantities only
    n_ref = mm["n_reference"]
    d_ref_id = float(np.mean(ident.sd_ref.to_numpy() ** 2) * (1 + 1 / n_ref))
    delta_excess = C.MEANINGFUL_EXCESS_FRACTION * d_ref_id
    delta_signed = C.MEANINGFUL_SIGNED_FRACTION * float(np.mean(np.abs(ident.atlas_contrast)))
    cd4 = audit["mesa_cd4"]
    lock = dict(
        written_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        decision="proceed" if proceed else "stop",
        gates=gate_rows,
        constants=C.constants(), constants_sha256=C.constants_hash(),
        files={str(p.relative_to(C.REPO)): C.sha256(p) for p in HASHED},
        panel=dict(tau_used=panel["tau_used"], identity_sites=panel["n_identity_locked"], by_direction=by_dir,
                   hyper_panel_estimable=hyper_ok, hypo_panel_estimable=hypo_ok,
                   chromatin_matched_sites=panel["chromatin_matched"]["n_matched"]),
        reference=dict(source=str(C.MESA_SPLIT.relative_to(C.REPO)), rule="frozen 45-49 split (seed 42, fraction 0.5) of the earlier MESA analysis",
                       n_reference=n_ref, n_evaluation=mm["n_evaluation"], label="age-45–49 reference (recorded age)"),
        model=dict(
            outcome="E_i = D_id,i - D_control,i with D = mean over the panel of (beta_ij - q_j)^2, q = mean of the 94 reference donors",
            exposure="recorded age, continuous, per decade (age / 10)",
            covariates=["racegendersite (categorical; race, sex and site combined)"] + C.CONTAMINATION + ["chip (fixed effects)"],
            not_available=["smoking", "separate sex / ancestry / site variables"],
            inference=f"donor bootstrap, {C.N_BOOT} replicates, seed {C.BOOT_SEED}, percentile 95% CI, reference and panels fixed; HC3 SE alongside",
            secondary=["D_id and D_control slopes separately",
                       "signed atlas-contrast slope S_id = slope of mean_j s_j beta_ij (s_j = sign of atlas monocyte-minus-comparator contrast); negative = toward comparators",
                       "matched-control signed slope S_control (each control carries its identity partner's sign) and S_id - S_control",
                       "hypo panel separately" + ("" if hypo_ok else " (not estimable)") + "; hyper panel " + ("separately" if hyper_ok else f"not estimable ({by_dir.get('hyper', 0)} site)"),
                       "descriptive: exact mean-shift + dispersion decomposition of squared distance in 5-year recorded-age bands"],
            sensitivity=["unadjusted (age only)", "no chip fixed effects", f"chips with usable age coverage only ({mm['usable_chips']} chips, {mm['eval_in_usable_chips']} donors)",
                         "bootstrap that re-estimates the reference from resampled reference donors",
                         f"{C.N_CONTROL_DRAWS - 1} alternative matched control draws",
                         f"chromatin-matched controls ({panel['chromatin_matched']['n_matched']} identity sites)"],
            not_run=["genomic-block resampling (inference is restricted to the locked sites)",
                     "label-information analysis (see label_information below)"]),
        meaningful_effects=dict(
            reference_expected_identity_distance=d_ref_id,
            excess_per_decade=delta_excess, excess_rule=f"{C.MEANINGFUL_EXCESS_FRACTION:.0%} of mean_j s_j^2 (1 + 1/n_ref) over identity sites",
            signed_per_decade=delta_signed, signed_rule=f"{C.MEANINGFUL_SIGNED_FRACTION:.0%} of the mean absolute atlas contrast",
            resolution="an estimate resolves the effect when its 95% CI half-width is at most half the meaningful effect"),
        label_information=dict(
            run=False,
            reason=(f"GSE56581 CD4+ matrix not downloaded; all {cd4.get('n_paired_with_monocytes')} CD4 participants have monocyte arrays, "
                    f"but on different chips ({cd4.get('paired_same_chip')} shared), so lineage is confounded with processing batch; "
                    f"only {cd4.get('paired_age_ge70')} paired participants are aged >= 70. Roy has four lineages but its age overlap "
                    "is 2 younger and 2 older men within one experiment.")))
    (out / "lock.json").write_text(json.dumps(lock, indent=2, default=str))
    L = ["# Identity-fidelity study — stage 04 lock and decision", "",
         f"Written {lock['written_utc']} before any age-effect estimate. **Decision: {lock['decision'].upper()}** with the monocyte marker-fidelity test.", "",
         C.md_table(["gate", "criterion", "value", "threshold", "passed"],
                    [[r["gate"], r["criterion"], r["value"], r["threshold"], r["passed"]] for r in gate_rows]), "",
         f"- Panel: {panel['n_identity_locked']} identity sites ({by_dir}); hyper panel estimable: {hyper_ok}; hypo panel estimable: {hypo_ok}.",
         f"- Reference: {n_ref} frozen donors with recorded age 45–49; {mm['n_evaluation']} evaluation donors scored.",
         f"- Meaningful effects: excess squared mismatch {delta_excess:.3g} per decade ({lock['meaningful_effects']['excess_rule']}; "
         f"reference-level identity distance {d_ref_id:.3g}); signed atlas-contrast slope {delta_signed:.3g} β per decade "
         f"({lock['meaningful_effects']['signed_rule']}). An estimate resolves the effect when its 95% CI half-width is at most half the meaningful effect.",
         f"- Primary model: {lock['model']['outcome']}; {lock['model']['exposure']}; covariates {', '.join(lock['model']['covariates'])}; {lock['model']['inference']}.",
         "- Sensitivity analyses: " + "; ".join(lock["model"]["sensitivity"]) + ".",
         f"- Label information: not run. {lock['label_information']['reason']}",
         f"- Hashes of panels, donor tables and constants are in `lock.json` (constants {lock['constants_sha256'][:12]}…)."]
    (out / "decision.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())

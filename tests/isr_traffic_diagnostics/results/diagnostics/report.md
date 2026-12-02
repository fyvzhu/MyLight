# ISR traffic diagnostics

Frozen-state sensitivity and whole-episode probes; no training and no new simulation.

| Method | Checkpoint | KL/vector | μ/σ RMS | TV: remove μ, preserve noise | 15s incoming stopped RMSE (ISR / raw / persistence) |
|---|---|---:|---:|---:|---|
| baseline | final | 3.52e-05 | 0.0015 | 3.09e-06 | 0.19846 / 0.12664 / 0.19955 |
| baseline | best_att | 3.52e-05 | 0.0015 | 3.09e-06 | 0.19846 / 0.12664 / 0.19955 |
| isr_one_step | final | 3.45e-05 | 0.0015 | 2.86e-06 | 0.19669 / 0.12664 / 0.19955 |
| isr_one_step | best_att | 7.34e-05 | 0.00212 | 5.59e-06 | 0.19628 / 0.12664 / 0.19955 |
| isr_td | final | 3.75e-05 | 0.00155 | 2.57e-06 | 0.19801 / 0.12664 / 0.19955 |
| isr_td | best_att | 5.14e-05 | 0.00179 | 3.5e-06 | 0.19764 / 0.12664 / 0.19955 |

Read report.json for 15/30/60s per-movement metrics, raw+ISR incremental probes, event prevalence/Brier/AUC, all intervention modes and individual RNG seeds.

Labels are movement detector proxies; they are not AQL, unique queue counts, discharge or arrival rates.
The event is outgoing occupancy >=0.8, not confirmed spillback. No counterfactual action rankings are claimed.
Posterior proximity alone does not prove branch uselessness. Frozen-state interventions do not replace retraining.
Only two traffic episodes and one training seed: diagnostic evidence, not a final performance claim.

Production inputs unchanged: True. Wall seconds: 69.0.

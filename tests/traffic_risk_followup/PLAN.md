# Traffic propagation and risk diagnostics implementation plan

**Goal:** Execute the user-approved B information/lag diagnostic first, then the
two proposed risk mechanisms' zero-PPO feasibility checks. Never claim a new
policy's traffic improvement without training and held-out closed-loop results.

**Architecture:** Reuse immutable traffic_suite screen_v1 Unicorn best weights and
native SUMO/model code. All new code, simulation paths, fitted diagnostic probes
and evidence stay here. CPU single-thread, no Ray, no GPU, no external jobs touched.
The dedicated tests directory and existing immutable source snapshot provide
isolation; do not create a production worktree or change existing experiments.

**Spec:** Current user request and the preceding two proposed risk mechanisms.
No production edits, commits, long PPO runs or automatic final-test reuse.

- [x] Unit tests first: arrival/discharge event alignment, complete future windows,
  grouped probe split/scaling, shared-threshold counterfactual score and static
  trajectory-risk gradients. Verify RED before implementing each component.
- [x] `probe_common.py`: read-only frozen inputs, owned RunPaths, CPU policy replay,
  hashes and atomic evidence. Preserve original 15s control and phase masks.
- [x] `collect_b.py`: full 3600s frozen policy on six new development seeds above
  training randint range; true incoming-lane arrival/discharge events, matched
  edge-entry travel times, exact B features, original deterministic GRU states,
  current observations/phase information, per-second global demand counts.
- [x] `analyze_b.py`: whole-seed held-out ridge probes with TRAIN-only scaling;
  original observation/GRU vs added B vs physical receiving interaction; no
  teacher targets or future state in inputs. Lag error censoring explicit.
- [x] `risk_math.py`: actual shared-threshold joint action-tail attribution and
  accumulated-risk-state terminal utility; exact enumerated gradients. These
  are mechanism checks, not trained risk policies or paper convergence proofs.
- [x] `risk_branches.py`: CPU libsumo fork snapshots (not XML loadState), common
  policy noise across candidate phases, repeated no-intervention and parent
  continuation equality. Few development states only. Empirical tails from few
  repetitions are exploratory; learned counterfactual ranking remains unproven.
- [x] Run B collection/analysis before risk simulations. Keep weights unchanged,
  disclose any short supervised fitting and all physical/sampling limitations.
- [x] Read-only final review, regression tests, Chinese README and report with
  reproduction commands, evidence, stop/go recommendations and missing work.

Completed evidence: results/summary_v1/report.md. 28 synthetic tests passed; 6 full B trajectories, 12 exact branch checks, no PPO/risk policy fitting. The B supervised ridge probes are explicitly disclosed.

# B service reconstruction: approved implementation plan

User authorizes a new tests-only B reconstruction. Preserve original B code,
all old studies/checkpoints, and all unrelated persistent terminals. No DisPPO
work or long training. Native PPO/reward/15-second actions and validation,
best-ATT selection, probability-sampling evaluation remain unchanged.

Isolation: new tests/b_service_lab, archived immutable source copied from the
existing traffic_suite/screen_v1 experiment. Reuse that archived framework,
including original B, under explicit legacy module names; no old study writes.
This is the user's requested tests-directory isolation, not a production branch.

## Design and choices

- Keep old B as independent existing evidence; do not overwrite or warm-start
  its 1500-round checkpoint with an incompatible actor architecture.
- Use a causal service estimator, not another collection of lag windows.
  Incoming lane queues + arrival evidence, measured travel-time reliability,
  candidate effective green including yellow loss, unique receiving-lane space
  plus bounded recent/current-green drainage, and competing unserved demand.
- Reuse legacy B's sensors/ledger and calculate B6 for diagnostics. New Actor
  reads 12 normalized, candidate-specific service quantities through a shared
  bounded logit residual, zero initialized. Preserve UTR/GRU/ISR, Critic and PPO.
  No phase is hard-masked because of occupancy. No route/look-ahead oracle.
- Arrival reliability is a causal empirical proxy, not a calibrated confidence
  guarantee. Completed travel samples alone are biased; unresolved over-age
  vehicles also reduce confidence. Fixed physical constants are frozen in config.
- Prediction is a one-period service proxy, not exact counterfactual discharge.
  Shared incoming-lane capacity and outgoing-lane receiving space cannot be
  counted repeatedly for multiple movements. Predict all candidate phases;
  supervise only diagnostics for the actually executed phase.
- All observational online state resets with each simulation episode; native
  complete resume restores model, optimizers, root/Worker RNG and lifecycle.
- Snapshot original study native/framework hashes and training/eval protocol.
  Reuse existing Unicorn/old B results at matching training budgets; no new
  baseline training. Fail explicitly if current validation/eval differs.

## Tasks and interfaces

1. [x] service.py: physical allocation/arrival memory, failing unit cases first.
   Pure functions consumed by passive Traffic; seconds use poststep events only.
2. [x] features.py + methods.py: subclass archived B sensors/Method; a 12D
   Actor context generated identically in sampling/update/validation/evaluation.
   Save forecast/actual arrival/discharge, reliability/censoring, saturation,
   competitor demand, downstream release, legacy B6 and gradient/ratio metrics.
3. [x] common.py/run.py/evaluate.py/analyze.py: reuse archived lifecycle launcher;
   independent immutable study with budget/until, locks, progress and resume.
   Patch only context-path diagnostics in archived runtime for the new readout.
4. [x] check.py: unit + real SUMO 2-worker 150s sampling/PPO/validation/save,
   split1+1 vs uninterrupted2 exact model/optimizer/RNG/Worker state, private-Ray
   path correctness, nonzero completed-trip 600s inference and formal six-worker
   buffer-shape update check on CPU. No long PPO runs.
5. [x] Chinese README with training/continue/resume/evaluate/analyze commands;
   record all checks and limitations. Fresh review and final verification.

Pre-flight interfaces: context12 aligned [time,Worker×junction,candidate,12]
→ bounded Actor readout; passive summaries/arrays → archived runtime; complete
native checkpoints → unchanged export/resume; both evaluation paths use same
Traffic/Method; reference protocol → comparator only, never run old baseline.

Review focus: lane-change/teleport counting, censor bias, shared-lane double
counting, switch-time conventions, no future labels as inputs, bounded Actor
path and preserved RNG/init, six-worker shape, immutable resume/source protocol,
no accidental old output writes and no actions on user process groups.


Execution ledger: all five tasks completed in the user-requested tests directory;
no commits/production worktree, no long training. Fresh checks in check_v4.
Review ruling: preserve CUDA generators by seeding CPU default generator only.
Selection check ruling: numeric semantics identical; artifact checkpoint hashes
may differ due to per-study manifests. Root legacy regression failures listed
by name in CHECKS.md rather than silently treated as passing.

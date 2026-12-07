# Six traffic learning mechanisms: design and implementation plan

**Goal:** Independent test-only traffic adaptations of Sable, MAICC, MOSDT,
CGRPA, DoF and MAGPIE, with no Unicorn retraining or production edits.

**Architecture:** Reuse the frozen A–F native environment and metric protocol,
and the existing marl_transfer process-local SUMO adapter, worker lifecycle and
checkpoint utilities. New learners use a common complete-episode interface.
Sable retains retention plus autoregressive joint actions and online PPO;
MAICC retains centralized/decentralized embedding alignment and retrieval-based
offline policy learning; DoF retains offline factored diffusion and inverse
dynamics. MOSDT/CGRPA/MAGPIE retain native Unicorn actor/critic modules and add
teacher learning, true joint-action counterfactual credit, or preference reward
learning respectively. These are documented traffic adaptations, not exact
benchmark reproductions or proven improvements.

**Approved scope:** User requested these six implementations under tests,
baseline reuse, configurable targets, interruption recovery, progress and
expanded diagnostics. Existing formal source and running jobs are untouched.

## Interfaces

- `Learner(spec, config, device='cpu')`; `act(frame, memory=None,
  epsilon=0., evaluate=False) -> actions[N], memory, numeric_info`.
- `learn(episodes) -> finite scalar metrics`; `state_dict()` and
  `load_state_dict(state)` cover every trainable model, optimizer, counters,
  reward/embedding/diffusion states, and memory required for exact resume.
- Frames: `obs[N,M,8]`, `phase[N,A,M]`, `valid[N,A]`,
  `move_valid[N,M]`, `adj[N,N]`, `context[N,4]`, optional native
  `int_attr[N,A,K]`; episode has T+1 frames and T actions/rewards/infos/dt/
  terminated (time limits are truncations). No future traffic goes into act.
- Native online learners receive frozen native modules via `MARL_NATIVE_ROOT`;
  geometry comes from actual environment, not fabricated detector channels.
- Offline learners declare `offline=True`; the engine consumes a separately
  collected, immutable shared dataset. Offline rounds are optimizer budgets,
  never represented as six new SUMO episodes. Dataset collection costs logged.

## Plan

- [x] Write behavior tests before learner implementations (legal phases,
  causal conditioning, learning gradients, complete restore).
- [x] Implement Sable retention and autoregressive recurrent PPO.
- [x] Implement MAICC staged embeddings/retrieval and DoF diffusion/inverse
  dynamics with full checkpoints; no offline-to-PPO shortcut.
- [x] Implement native Unicorn MOSDT/CGRPA/MAGPIE learners and diagnostics.
- [x] Add shared dataset collection, immutable snapshots, launch 1–4 methods,
  1–4 process concurrency, full checkpoints, evaluation and baseline analysis.
- [x] Add progress per worker/round/stage; preserve per-seed traffic data,
  pending/unfinished demand, completion, teleports, service/switch proxies,
  policy/value/auxiliary/gradient metrics and source/dataset provenance.
- [x] Run isolated CPU numerical and real-SUMO sampling/update/validation/
  restore checks. Verify staged continuation matches continuous learner/RNG
  state; do not claim long-run performance from short checks.
- [x] Document formal commands, dataset cost, resume, analysis and limitations.

## Verification ledger

- New behavior suite: 44 tests passed, including CPU/CUDA state transfer.
- Real SUMO: `results/verification_v2/checks.json`, all six learners exact
  model/optimizer/private and global RNG/traffic RNG equality for 1+2 vs3.
  Sampling, fitting, validation, separate evaluation and analysis completed.
- SIGINT: `results/interrupt_v1/checks.json`, interrupted after round1, resumed
  to4, exact learner/RNG/selection history equality with continuous4.
- Reused marl_transfer regression: 39 tests, 1 explicit-SUMO test skipped.
- Review fixes: portable CPU sampling RNG; CPU-only initializer seeding;
  actual-engine/Worker mutation leases; off-cadence diagnostics excluded from
  best selection; effective evaluation device propagated to child environment.
- Source ruling: MAICC CEM Gaussian observation NLL is retained; source fields
  named KL are actually detached MSE alignment, not a latent-prior KL term.
- Scope ruling: work stays in the user-requested test directory in this checkout;
  no commits, production edits or user-terminal process control.

## Invariants and review focus

Formal validation preserves the baseline's 50-round interval, ten seeds,
3600s horizon and ATT selection. Final evaluation uses separate test seeds.
Baseline registration is read-only and refuses mismatched protocols. Snapshot
and dataset changes are rejected on resume. Checkpoints commit atomic complete
states; uncommitted logs roll back. No shared Ray cluster or global process
termination. Parallel methods receive independent output roots and RNG streams.
Dataset construction never uses validation/test seeds; dataset is not modified
by its consumers. Stale episodes are never used as on-policy PPO samples.

MAICC is initially a fixed-road traffic-pattern adaptation, not evidence of
cross-road zero-shot transfer. Native PPO adapters explicitly document any
update/recurrent batching differences. Mechanism-disabled controls and matched
information/compute budgets are required before attributing a future gain.

# Unicorn A–F screening framework implementation plan

> Implement the already approved A–F proposals in tests only. Use test-first checks,
> independent module work and a final integration/recovery review. Do not commit,
> edit production/previous frozen frameworks, run long training, or touch user terminals.

**Goal:** selectable Unicorn/A–F runs, terminal progress, immutable source/protocol,
native validation and complete recovery from atomic checkpoints.

**Architecture:** archive current native source and reuse disppo_lab's entry/lifecycle,
resource leases and traffic recorder. Test-only installers supply algorithm adapters.
Every method has its own source, simulator, optimizer/RNG checkpoint and output tree.

**Spec:** current conversation A–F; current config's six Workers, 50-update validation,
10 validation traffic seeds, ATT selection, original PPO except each declared mechanism.

## Tasks

- [x] Common snapshot/launcher/progress with 1–4 methods, --until, frozen --budget,
  restart by repeating command, interruption confined to launched children.
- [x] A: joint phase/duration policy on a 5-second execution clock; legal duration
  actions, minimum 10-second effective green, 5-second yellow, wall-time discount/reward.
- [x] B/C: actor inputs from causal real discharge history / service memory;
  no future-state prediction, no new attention. Same inputs during rollout/update/eval.
- [x] D: scalar Critic conditioning, finite group scales and bounded FairGrad-style
  aggregation; no quantile head or actor clipping change. Diagnostics + checkpoint state.
- [x] E: training-only real-SUMO branch labels in a private simulator, bounded query
  budget, real cost margin, no main-simulator rewind or teacher at evaluation.
- [x] F: bounded training-demand contexts with nominal retention, training-only
  feedback and checkpointable schedule. f_uniform uses the same fixed context pool.
- [x] Unit, native baseline equivalence, real CPU SUMO train/validation smoke for
  all methods, 1→2 recovery, parallel launcher progress and protocol mismatch checks.
- [x] README in Chinese with per-method differences, output descriptions, formal
  launch, interruption/resume/extension commands and honest verification limits.

## Module interfaces

`timing.install_env(env, cfg)` modifies only A's test env, expands candidate phases
and metadata consistently, and controls joint phase-duration execution.
`timing.context(env, obs, phase)` returns [N,P_joint,K] causal action timing features.

`critic_balance.Balancer` is an nn.Module attached to the scalar Critic. Its
`loss(values, targets, groups, parameters)` returns a scalar with native raw value
units preserved and `.stats` diagnostics; `.state_dict()` contains running scales.

`teacher_replay.ReplayTeacher(env, model, cfg, output)` exposes
`label(actions, hidden, seed, history) -> (labels[N], margins[N], diagnostics)`; -1 means
no valid label. Never touches main simulation evolution or global torch RNG.
`close()` shuts down only its own private SUMO connection.

## Review focus

No cross-case model paths; parameter/optimizer/RNG/Worker/schedule recovery;
no train/validation scenario leakage; actor context time/Worker alignment;
no hidden action-dependent timing in A; no primary simulator perturbation in E;
logs roll back to committed update and terminal progress differentiates computed
versus committed updates. Smoke results must never be presented as traffic efficacy.

## Rulings

- Work in the user-specified tests directory; no separate checkout or approval cycle.
- A uses an augmented fixed-clock MDP for asynchronous locked duration options,
  rather than pretending native fixed-step GAE is a variable-duration estimator.
- Reuse existing installed dependencies and frozen native lifecycle; no installers.
- Formal training remains manual. Short CPU integration updates are correctness checks.
- E XML snapshots omit adaptive routing state; use a fresh owned process for each
  branch and replay actual actions from episode start. Verify full prefix hashes,
  charge prefix simulation to the budget, and stop on any mismatch. The rejected
  XML approach remains diagnostic only. No language model is used.
- A static physical-phase Critic mask and joint sum/3 avoid duplicated-candidate
  value scaling; Critic timing is inferred through native history, not explicit input.
- C's measured discharge additionally tracks the incoming-edge crossing; describe
  this sensor requirement explicitly rather than calling it detector-only.
- E canonicalizes counter/full MT19937 representations after correcting startup
  counter offsets. Confirmed against the installed C++ engine and across native
  episode resets; no production SUMO/RNG implementation is modified.
- Teacher raw retry evidence is retained; committed training rows record query IDs
  in actual Worker identity order. Use those authoritative IDs for audit totals.

## Completion evidence

See CHECKS.md: own unit tests; all eight real CPU/SUMO cases split1+1 versus2;
native Runner/PPO exact equivalence; isolated Ray; CUDA A/C/D/E; real Ctrl+C and
same-command recovery; 600s frozen inference with valid ATT; full A CUDA tensor
shape (6 Workers,719 time steps,15 candidates). No formal300-update run.
Fresh read-only review found no remaining Critical/Important issues; startup
cleanup findings were verified RED→GREEN and retry audit IDs were added.
The legacy top-level tests have separate documented failures and were not claimed green.

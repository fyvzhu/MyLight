# Six-framework traffic transfer plan

Implement the six candidates already selected by the user, entirely in tests.
Keep production and running A–F experiments unchanged. No new Unicorn training.

## Design

Share an isolated native MATSC/SUMO adapter, episodic replay, immutable study
snapshot, validation/evaluation metrics and atomic complete checkpoints. Algorithms
have separate recurrent networks, targets, optimizers and learning objectives.
These are documented traffic adaptations, not claimed exact benchmark reproductions.
Keep synchronous 15-second control for DDFG/SPECTra/S2Q/DMCG/TRAMA; ACAC uses
asynchronous legal phase-duration options on a five-second simulation execution clock.
Reuse existing dependencies; never install into or modify the running environment.

## Tasks

- [x] Contract tests: padded/illegal actions, terminal/truncated bootstrap, complete
  checkpoint round-trip and deterministic next update including replay/RNG.
- [x] Shared movement/phase descriptor contract, safe masked action selection,
  recurrent full-history unroll, monotonic set mixer and complete replay.
- [x] DDFG: topology-constrained learned pair/triple joint-value factors and max-sum.
- [x] SPECTra: entity attention, candidate-phase Q, recurrent TD and set mixer.
- [x] S2Q: three ranked candidate systems, central unrestricted Q, coordinated
  candidate selection and positive bounded suppression for negative traffic returns.
- [x] DMCG: directional relation composition, signed pair payoffs and max-sum.
- [x] ACAC: local event histories, duration options, physical-time discounted rewards,
  asynchronous actor/central critic and identical action masks in PPO updates.
- [x] TRAMA: train-only global VQ/trajectory labels, causal local class predictor,
  conditional recurrent Q and nonmonotonic duplex mixer.
- [x] Launcher: selectable 1–4 methods, progress, frozen source/config, native six
  worker episodes per round, validation every50 on native10 seeds; resumable targets.
- [x] Read-only A–F baseline registration and protocol/budget compatibility report.
- [x] CPU synthetic checks, real SUMO short train/eval/resume for all six; report
  verification limits, exact commands, provenance and deployment information needs.

## Learner contract

Each module exposes `Learner(spec, config, device='cpu')`, with
`act(frame, memory=None, epsilon=0., evaluate=False) -> (actions, memory, info)`,
`learn(episodes) -> finite JSON metrics`, `state_dict()` / `load_state_dict(state)`.
The state must include all models/targets/optimizers/schedulers/counters/codebooks.
`spec`: n_agents, n_movements, n_actions, feature_dim=8, hidden_dim.
Frame numpy arrays: obs[N,M,8], phase[N,A,M], valid[N,A] bool (True=legal),
move_valid[N,M] bool, adj[N,N] directed upstream->downstream,
context[N,4] for ACAC = elapsedGreen/60, remainingOption/60, elapsedTime/3600, decision flag.
For synchronous methods the first three values are zero and decision flag is one,
preserving native observation information instead of silently adding time-of-day.
Each episode: frames list length T+1; actions[T,N]; rewards[T,N] native per-agent
negative queue rewards; terminated[T] bool (false for time-limit truncation);
dt[T] seconds; infos list length T, each from act; optional events[T,N].
ACAC actions are phase*3+durationIndex (10/15/20 seconds effective green), its
frame.valid is expanded consistently. Generic runner calls at five-second boundaries;
act repeats the previous macro action without changing local memory until it expires.
The environment manages remaining option time and records event flags/clocks.

## Scientific limits

No short check proves improved ATT. Additional runtime neighbor communication and
asynchronous action timing must be disclosed. Compare real SUMO seconds/worker
episodes, not merely optimizer steps. Reuse A–F baseline only after checking frozen
native source/config, training seed, validation/evaluation seeds and matched budget.
No region splitting, expert semantics or claimed causal graph are implied by names.

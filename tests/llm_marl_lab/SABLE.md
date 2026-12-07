# Traffic Sable adaptation

`Learner` in `sable.py` is an independent test-only PyTorch adaptation, not an
exact reproduction of Mava's benchmark or evidence of improved traffic control.
It imports no production Unicorn learner, SUMO, JAX, or Mava runtime.

Reference inspected: local `Mava-develop/mava/networks/retention.py`,
`sable_network.py`, `networks/utils/sable/decode.py`, and
`systems/sable/anakin/rec_sable.py` under the supplied reference repository.
The implementation follows their matrix-state multi-scale retention, one decay
per environment decision, causal autoregressive joint actions, shifted-action
conditioning principle, and recurrent online PPO. No GRU substitutes for
retention. The source decoder returns conditional categorical log probabilities;
its PPO clips each conditional ratio before averaging. That is the default here.
`clip_mode='joint'` explicitly enables a joint product-ratio control.

## Traffic representation and departures

- Eight detector features per real movement are embedded, then pooled using
  `move_valid`. Legal phase embeddings pool their active movements. The encoder
  uses the current joint observations, contexts, and normalized road adjacency;
  execution is centralized. `int_attr`, optional privileged labels, and future
  frames are unused. Phase indices do not become shared action semantics.
- One full-current-agent encoder retention state and one causal decoder
  retention state replace Mava's configurable block stack and separate decoder
  self/cross-retention states. Heads retain different fixed exponential decays.
  Agent order is the environment's stable row order; no source agent permutation,
  positional encoding, JAX chunk-parallel kernel, RMSNorm, or SwiGLU is claimed.
- The decoder reads earlier selected phase movement embeddings, scores the
  current agent's legal movement-defined phases, then writes the chosen movement
  embedding. Teacher forcing performs precisely the same operations. It retains
  all previous selected actions across time, including the last agent's action.
- A scalar team critic averages local value outputs. Team reward is the mean
  across agents. The same normalized team advantage broadcasts to conditional
  PPO terms; this is not the original source's per-agent critic objective.
  Conditional entropy is averaged for the entropy bonus. Summed conditional
  entropies are reported as a sampled-prefix joint entropy estimate, not an exact
  enumeration of the joint distribution's entropy.
- Epsilon is an exact legal categorical mixture during rollout and replay.
  Default evaluation samples the autoregressive distribution with epsilon zero,
  matching the native evaluation protocol. `deterministic_eval=True` opts into
  argmax. Public `generator` is always a CPU Torch generator, permitting worker-specific
  policy seeds and portable CPU/CUDA checkpoints. Sampling copies only each
  agent's small probability vector to CPU and returns the sampled index to the
  model device. No other learner's global RNG is changed during construction.

## Recurrent PPO, data, and restart

Episodes must contain T+1 frames, T actions/rewards/infos/dt/terminated entries,
start with `memory=None`, and preserve returned memory until the boundary.
Rollout info stores conditional and joint old log probability, old team value,
epsilon, policy version, and recurrent step number. It avoids per-step matrix
payloads. Missing rollout metadata, stale policy versions, illegal actions,
internal terminal boundaries, and incomplete episodes fail explicitly.

True termination cuts bootstrap and GAE. Time limits retain the final observation
bootstrap, computed with the pre-update recurrent memory. Discount is
`gamma ** (dt / reference_dt)` with `reference_dt=15` seconds by default;
`reference_dt=None` selects one gamma per decision. Lambda applies per decision.

`chunk_length=16` bounds each backward graph via explicit truncated BPTT.
Numerical retention memory carries through every chunk. Each epoch replays the
complete episode from zero with fixed parameters, backpropagates each chunk,
accumulates weighted gradients, clips once, then takes one optimizer step.
There is no recurrent reset at artificial chunk boundaries, minibatch memory
shuffle, or stale rollout reuse. Earlier-than-chunk gradients are intentionally
truncated. At most one chunk's autograd history is live, while saved episode
frames and old rollout scalars remain proportional to episode length.

Checkpoints include all model parameters/buffers, Adam state, config, optimizer
step and policy-version counters, act counter, local sampling RNG, and latest
exported retention memory. Loading rejects differing configurations. An external
collector resuming mid-episode must also save its episode prefix and feed back
`last_memory`; simulator state is not part of this learner. Evaluation callers
must snapshot/restore learner state to keep validation from advancing training
sampling state (the framework wrapper does so).

Configuration accepts the framework's `hidden_dim`, `lr`, `ppo_epochs`, `gamma`,
`gae_lambda`, `clip_ratio`, `entropy_coef`, `grad_clip`, and `chunk_length`.
`heads=4`, hidden 64 or 128, and conditional clipping are defaults. Explicit
`learning_rate`, `clip_eps`, `max_grad_norm`, and `value_coef`/`vf_coef` aliases
are also supported. Train diagnostics include conditional/joint log probability,
entropy, ratios and clip fractions, approximate joint KL, actor/value loss,
gradient norm, memory norm, team reward, update/version and sample counters.

## CPU verification and resources

Run from the project root:

```sh
.venv/bin/python -B -m unittest discover -s tests/llm_marl_lab -p test_sable.py
```

The tests were written before implementation and observed failing. They cover
legal exact-mixture replay, movement-prefix causality, temporal/action retention,
padding, truncation vs termination, source-aligned PPO reduction, stochastic and
deterministic evaluation, clipping configuration, variable-dt discount, gradient
updates in retention/decoder/value modules, stale-data rejection, and exact
model/optimizer/RNG continuation after checkpoint restore.

One synthetic CPU run with one Torch thread, T=240, N=25, M=12, A=8,
hidden=64, four heads, chunk=16 and one PPO epoch measured 5.249 seconds rollout,
11.117 seconds update, and 343.7 MiB process peak RSS including Torch. All metrics
were finite and the pre-update joint ratio was 0.99999976. This profile preceded
the conditional-clipping/evaluation default alignment, which preserves the
same retention graph shape; it is a resource estimate, not a SUMO result.
Six PPO epochs scale roughly with epoch count; workers and held episodes add
memory. Hidden 128 and accelerator behavior have not been measured here.
CPU↔CUDA checkpoint transfer, optimizer restoration, and action sampling are
also exercised when CUDA is available. No SUMO process or long training run was launched for this learner unit work.

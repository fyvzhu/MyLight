# Offline traffic adaptations: MAICC and DoF

These are independent test-only implementations, not imports of production
Unicorn or exact reproductions of the source benchmarks. Both expose
`Learner(spec, config, device)`, `act`, `learn`, `state_dict`,
`load_state_dict`, `ingest_dataset`, `diagnose`, and `reset_sampling_seed`.
Their `offline=True` flag tells the engine that optimizer rounds consume the
shared immutable training corpus rather than collect new SUMO episodes.

## MAICC chain

The reference is the local `MAICC-main/src/learners/ic_learner.py`,
`src/modules/agents/transformer_agent.py`, and the extracted paper
`/tmp/llm-mechanism-review/Multi-agent In-context Coordination via Decentralized Memory Retrieval.txt`.
The adaptation preserves three stages:

1. A centralized causal Transformer predicts each agent's next traffic
   observation, executed movement semantics, and reward. Its inputs retain each
   agent's local state, directed-neighborhood/team state, previous action
   semantics, and previously observed team reward. Different agents receive
   different teacher embeddings.
2. A local causal Transformer aligns with the corresponding centralized prefix embedding
   using MSE against a detached teacher. Only that agent's observation and past
   executed movement semantics enter its deployed query.
3. A causal Transformer sequence policy learns recorded actions conditioned on retrieved
   demonstration sequences. A random causal prefix endpoint supplies each
   training query; **only the action at that endpoint is supervised**. Retrieving
   once from a complete window and supervising earlier positions would leak
   future context, and is explicitly tested against.

The persistent training bank contains bounded trajectory windows with
per-agent centralized keys. A local query retrieves the most similar historical
agent window and encodes its traffic states, served movements, and historical
rewards into a sequence of demonstration tokens prepended to the policy query.
Every demonstration token is retained; retrieval is not compressed into one
context vector. Sinusoidal positions and triangular attention masks preserve
sequence order and causal query conditioning. Entire same-episode windows are excluded for
training queries by a content fingerprint. Bank keys are refreshed when teacher
parameters change; they are derived cache, not independent learned state.
Future return and next-state information are labels inside training historical
trajectories; neither is read from a deployment frame/query. The policy is not
conditioned on the query episode's future return. Deployment memory retains a
bounded own-agent causal history and the preceding served movement.

Compact two-layer causal Transformers replace the reference GPT-2 modules.
Central reconstruction uses Gaussian next-observation NLL with a learned
mean/variance head, plus executed movement-semantic and reward reconstruction.
The source variables named `KL_action_loss`, `KL_reward_loss`, and
`KL_obs_loss` in `ic_learner.py` actually receive the three detached embedding
MSE alignment losses returned by `transformer_agent.py`; there is no latent
VAE prior-KL or latent reparameterization to reproduce. This adaptation follows
the actual Gaussian reconstruction and stop-gradient alignment mechanisms.
`central_gaussian_nll` and `central_variance_grad_norm` expose the Gaussian head.
The original source defaults to `use_rtg=False`; this traffic policy likewise
does not require a future return token in its deployed query.

The demonstration Transformer and token-prefix policy are trained jointly in
the final stage. The offline bank stays frozen after learning begins: heldout
deployment trajectories do not silently become new retrieval examples. This
preserves the centralized embedding, local alignment, retrieval and causal
in-context sequence-policy chain, but does not reproduce MAICC's complete
benchmark-specific hybrid-memory update procedure.

## DoF chain

The references are local
`DoF-main/DoF_Trajectory/diffuser/models/diffusion/GaussianDiffuison.py`,
its independent/shared inverse-dynamics implementations, and
`/tmp/llm-mechanism-review/extra/dof.pdf.txt`, especially Section 4.3 and the
DoF-Trajectory definition in Section 4.4.

Each intersection has its own disjoint temporal denoising GRU. Independent
Gaussian noise and per-agent predicted noise are combined with **Concat**
(`f`), a noise factorization explicitly described in the paper. A cosine DDPM
schedule, randomized diffusion timesteps, noise-prediction objective, and an
iterative posterior reverse process are implemented directly. The observed
first traffic state is hard conditioned; unobserved future slots are noised
and generated. Return conditioning uses classifier-free dropout in training
and conditioned/unconditioned guidance in sampling.

A learned **WConcat** clean-data function (`h`) multiplies each agent's clean
factor by a positive, jointly normalized agent-specific scale. An additional
clean-data reconstruction objective trains these weights and the denoisers;
`data_factor_loss` and `data_factor_grad_norm` expose whether this path learns.
The scales couple the centralized clean-data objective while keeping execution
factored. This is a restricted source-style factorization, not a claim to model
arbitrary cross-agent covariance. No neighbor's future diffusion input enters
another agent's noise predictor.

The generated following state passes through a learned inverse-dynamics model.
Candidate phase scores use actual served-movement semantics, and illegal
phases are masked before categorical sampling. A separate learned forward
model predicts the realized following state for the selected action.
`planned_realizability_error` measures disagreement between this forward
prediction and the generated goal; `executed_prediction_error` compares the
previous forward prediction with the next observed state. Both are normalized
feature MSE diagnostics, not proof that a diffusion trajectory is executable.
The inverse and forward losses are trained on offline transitions, and actions
at deployment always depend on generated diffusion states.

The continuous-generation IGD results in the paper are not a theorem about
this traffic adapter. Partial observations, pooling, finite data, approximate
denoising, return guidance, discrete masked inverse decoding, and traffic
interactions prevent claiming either optimal joint control or exact IGD for
executed signal phases. No traffic improvement has been established by short
numerical or SUMO execution checks.

## Data, phases, and limits

Training receives complete `T+1`-frame episodes. Windows are drawn from the
whole corpus using deterministic evenly spaced strata when capacity is
exceeded; this avoids a bank containing only the beginning of a long dataset.
Each window has at most `sequence_length` transitions. State normalization and
the return scale are fit on the selected **training** bank and checkpointed.
Return labels are undiscounted sums computed before windowing. The default
generation goal is the empirical training return-to-go quantile divided by the
training return scale. This remains negative when traffic rewards are all
negative, unlike an unsupported hard-coded positive goal.

The local state consists of movement mean/max traffic channels and four native
context channels. Phase features pool traffic channels over served movements
and include coverage and two movement-position moments. Raw phase indices
never enter shared encoders; permuting phase IDs permutes the resulting actions
without changing served movements. Positional moments refer to this fixed
road's movement ordering. Directed adjacency conditions the centralized MAICC
teacher. These pooled features and single-road training **do not establish
cross-road generalization** or preserve every fine-grained detector distinction.

Dataset ingestion and learning reject explicitly tagged validation/test
episodes. The engine owns disjoint traffic seed manifests and immutable dataset
fingerprints; learners cannot infer an untagged episode's original split.
`diagnose(heldout_episodes)` is the deliberate read-only exception: it does not
ingest data, update parameters, fit statistics, or advance private RNG streams.
MAICC reports causal-prefix heldout action CE/accuracy and retrieval use/distance.
DoF reports denoising error and inverse-dynamics CE/accuracy on observed state
pairs. The latter is an inverse-model fit diagnostic, not deployed-policy
accuracy or a causal action prediction from observations alone.

## Configuration and resume

| Key | Default | Meaning |
|---|---:|---|
| `hidden_dim` (`hidden` alias) | 64 | Transformer/denoiser and feature width |
| `transformer_layers` | 2 | MAICC causal encoder/policy layers |
| `lr` | 0.0003 | Adam learning rate |
| `seed` | 0 | Independent private NumPy/Torch streams |
| `memory_capacity` | 512 | Maximum persistent trajectory windows |
| `sequence_length` | 16 | Maximum transitions per bank/training window |
| `batch_windows` | 4 | Maximum sampled windows per optimizer update |
| `embedding_updates` | 100 | MAICC central updates, then this many alignment updates |
| `diffusion_steps` | 8 | DoF forward/reverse noise levels, minimum 2 |
| `diffusion_horizon` | 4 | DoF observation planning horizon, minimum 2 |
| `return_dropout` | 0.15 | DoF classifier-free training dropout |
| `target_return` | null | Explicit normalized generation goal; null uses training quantile |
| `target_return_quantile` | 0.9 | Empirical training RTG goal quantile |
| `guidance_scale` | 1.2 | DoF classifier-free guidance strength |
| `forward_loss_weight` | 0.1 | DoF forward realizability model training weight |
| `data_factor_loss_weight` | 0.25 | DoF clean-data factorization reconstruction weight |
| `deterministic_eval` | false | Opt-in argmax action selection |
| `diagnostic_windows` | 16 | Maximum windows inspected by heldout diagnosis |

One `learn` call is one optimizer update. With `embedding_updates=1`, MAICC's
first call trains the centralized model (`stage=0`), the second trains alignment
(`stage=1`), and subsequent calls train the retrieval policy (`stage=2`).
DoF always trains diffusion, data factorization, inverse dynamics, and its
forward diagnostic together. Offline rounds and SUMO dataset collection costs
must be reported separately.

Evaluation samples categorical legal actions by default, matching the native
policy's selection convention. `reset_sampling_seed(seed)` seeds the private
NumPy and Torch generators once at evaluation entry. Subsequent calls advance
the streams normally; DoF does not reset its diffusion noise every action.
The engine must restore learner/RNG state after evaluation to leave training
continuation unchanged. Checkpoints contain all models, every Adam state,
normalization, empirical return goal, bounded bank and identities, stage/update
counter, own generators, and the latest rollout memory. Private Torch noise is always
sampled by a CPU generator then transferred to the learner device, so CUDA
training checkpoints also load for CPU evaluation and vice versa. Model
construction seeds only the CPU default generator inside a saved RNG scope;
it does not reseed global CUDA streams. External per-episode
memory returned by `act` remains the engine's responsibility if checkpointing
mid-episode.

Verification:

```bash
.venv/bin/python -B -m unittest discover -s tests/llm_marl_lab -p test_offline.py -v
```

Tests cover learning gradients in every MAICC stage, detached CEM alignment,
causal final-position policy supervision, per-agent teacher contexts, legal
phases, semantic phase permutation, corpus coverage, same-episode/heldout
exclusion, private-RNG exact next-update restoration, heldout diagnostic purity,
nontrivial multistep diffusion, factor independence, learned data-factor
gradients, negative-return goal calibration, actual CUDA-to-CPU/CPU-to-CUDA
checkpoint/action portability, causal Transformer attention, Gaussian variance
head gradients, retrieved-token policy conditioning, and realizability diagnostics.

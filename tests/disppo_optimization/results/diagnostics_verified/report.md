# Fixed-data Critic diagnosis

These results measure Critic fitting, not traffic-control improvement.

| Group | Initial held-out RMSE | Final held-out RMSE | Initial EV | Final EV | Clip fraction |
|---|---:|---:|---:|---:|---:|
| C0 | 1.7273 | 3.7365 | 0.8351 | 0.7421 | 95.83% |
| C1 | 1.7273 | 3.5197 | 0.8351 | 0.6841 | 91.67% |
| C2 | 1.7273 | 3.8538 | 0.8351 | 0.7315 | 66.67% |
| C3 | 1.7273 | 3.2228 | 0.8351 | 0.5650 | 0.00% |

## Interpretation limits

- One frozen baseline policy/critic from its 100-update checkpoint; warm-start diagnosis, not training from scratch.
- Two training SUMO seeds and two held-out SUMO seeds; one initialization and fixed data only.
- Reference targets are frozen, shared, and use a common endpoint bootstrap; they are not exact expected returns.
- Training uses 32-state contiguous windows with reset GRU state by default; evaluation uses full 239-transition sequences.
- The Actor is unchanged. No ATT, queue, completion-rate improvement can be inferred.
- Gradient probes use one full 239-transition worker trajectory; formal training uses six workers and sum-reduced VAE KL scales with batch size.
- C1/C3 optimize TD(lambda) targets; worse error against the common discounted-return reference alone does not establish an inferior policy.
- The optimized hybrid candidates have not received on-policy training in this stage.

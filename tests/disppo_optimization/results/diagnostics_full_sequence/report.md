# Fixed-data Critic diagnosis

These results measure Critic fitting, not traffic-control improvement.

| Group | Initial held-out RMSE | Final held-out RMSE | Initial EV | Final EV | Clip fraction |
|---|---:|---:|---:|---:|---:|
| C0 | 1.7273 | 1.7742 | 0.8351 | 0.8220 | 95.83% |
| C1 | 1.7273 | 1.7479 | 0.8351 | 0.8304 | 91.67% |
| C2 | 1.7273 | 1.8335 | 0.8351 | 0.8094 | 12.50% |
| C3 | 1.7273 | 1.7503 | 0.8351 | 0.8262 | 0.00% |

## Interpretation limits

- One frozen baseline policy/critic from its 100-update checkpoint; warm-start diagnosis, not training from scratch.
- Two training SUMO seeds and two held-out SUMO seeds; one initialization and fixed data only.
- Reference targets are frozen, shared, and use a common endpoint bootstrap; they are not exact expected returns.
- Training uses 239-state contiguous windows with reset GRU state; evaluation uses full 239-transition sequences. Shorter windows change recurrent context.
- The Actor is unchanged. No ATT, queue, completion-rate improvement can be inferred.
- Gradient probes use one full 239-transition worker trajectory; formal training uses six workers and sum-reduced VAE KL scales with batch size.
- C1/C3 optimize TD(lambda) targets; worse error against the common discounted-return reference alone does not establish an inferior policy.
- The optimized hybrid candidates have not received on-policy training in this stage.

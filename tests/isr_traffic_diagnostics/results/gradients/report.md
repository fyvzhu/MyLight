# Native loss gradient diagnosis

One 3600s on-policy rollout per model, first PPO epoch, no Adam steps. One-worker KL sum; original calibration used six workers.

| Method | PPO norm | Reconstruction norm | KL norm | Contrastive norm | Auxiliary / PPO |
|---|---:|---:|---:|---:|---:|
| baseline | 0.0002962 | 8.454e-08 | 0.0006699 | 0.0005641 | 0.000 |
| baseline | 0.0004725 | 8.089e-08 | 0.0007012 | 0.0005579 | 0.000 |
| isr_one_step | 0.0002789 | 8.235e-08 | 0.0006495 | 0.0005311 | 0.791 |
| isr_one_step | 0.0003349 | 7.937e-08 | 0.0007101 | 0.0005674 | 0.617 |
| isr_td | 0.0002377 | 7.365e-08 | 0.0008431 | 0.0005539 | 3.114 |
| isr_td | 0.0003111 | 7.149e-08 | 0.0007426 | 0.0005555 | 2.668 |

All norms above use linear_vae + linear_mean. Logvar norms and pairwise cosines are in report.json.
KL sum = valid sample count times mean verified with gradients. No performance or causal claims.

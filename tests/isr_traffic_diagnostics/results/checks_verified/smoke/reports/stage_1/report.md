# Traffic-grounded ISR screening

Budget: 1; correctness-only smoke: True.

| Arm | Seed | Best validation ATT | Best update | Dev ATT | Dev AWT | Dev AQL | Dev completed |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 313.841 | 1 | 264.857 | 141.304 | 5.971 | 56.000 |
| free_nats | 0 | 313.841 | 1 | 264.857 | 141.286 | 6.001 | 56.000 |
| traffic_td | 0 | 313.870 | 1 | 264.857 | 141.286 | 6.001 | 56.000 |
| combined | 0 | 313.841 | 1 | 264.857 | 141.286 | 6.001 | 56.000 |

Recommendation: no_supported_improved_candidate; candidates: [].

Actor-only 2x2 screen: Free Nats / traffic TD. Critic, PPO, observation, reward and signal execution remain native.
Read report.json for paired wins, worst-seed regression, per-epoch gradient cap logs and per-movement probes.
No claimed final benefit: require multiple independent training seeds, sufficient budget and untouched test data.

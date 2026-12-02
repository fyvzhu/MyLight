# Traffic-grounded ISR screening

Budget: 300; correctness-only smoke: False.

| Arm | Seed | Best validation ATT | Best update | Dev ATT | Dev AWT | Dev AQL | Dev completed |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 414.774 | 300 | 420.791 | 216.631 | 11.450 | 3602.067 |
| free_nats | 0 | 448.258 | 300 | 415.828 | 214.366 | 11.109 | 3644.333 |
| traffic_td | 0 | 424.577 | 250 | 435.153 | 230.682 | 11.566 | 3549.600 |
| combined | 0 | 473.671 | 250 | 496.171 | 260.841 | 14.186 | 3550.533 |

Recommendation: candidate_for_continuation; candidates: ['free_nats'].

Actor-only 2x2 screen: Free Nats / traffic TD. Critic, PPO, observation, reward and signal execution remain native.
Read report.json for paired wins, worst-seed regression, per-epoch gradient cap logs and per-movement probes.
No claimed final benefit: require multiple independent training seeds, sufficient budget and untouched test data.

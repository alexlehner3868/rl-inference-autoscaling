# Ray Serve held-out test results

Batch: `test_models_20261211` · Completed: 2026-12-11 · 8 saved checkpoints × 10 test workloads = 80 runs.

Source: `comparison.csv`, `overall.csv`, `manifest.json`, and the 80 per-run `summary.json` files in this directory. This report uses saved results; it does not rerun inference.

## Overall results

On-time percentages pool frames across all 10 workloads (109,570 arrivals per model). Higher reward is better; all rewards are negative.

| Rank | Model | On time | On-time frames | Worker-seconds | Total reward | Scaling changes | Workloads ≥97% |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | N-step DQN | 40.97% | 44,893 | 24,826 | -109,391 | 416 | 1/10 |
| 2 | Dueling N-step DQN | 40.58% | 44,465 | 25,082 | -110,931 | 416 | 2/10 |
| 3 | Two DQN | 40.28% | 44,140 | 25,407 | -112,228 | 404 | 2/10 |
| 4 | Dueling DQN | 40.10% | 43,943 | 24,458 | -111,901 | 528 | 1/10 |
| 5 | Quadratic DQN | 36.47% | 39,961 | 24,192 | -123,616 | 669 | 0/10 |
| 6 | PPO | 35.58% | 38,984 | 24,927 | -127,267 | 606 | 0/10 |
| 7 | DDPG | 31.78% | 34,820 | 22,932 | -137,880 | 1,074 | 0/10 |
| 8 | Vanilla DQN | 31.18% | 34,163 | 23,800 | -141,162 | 2,845 | 1/10 |

## By workload

Each cell is the percentage of frames completed within the 1-second deadline. Bold marks the highest rate for that workload.

| Workload | Load | Vanilla DQN | Dueling DQN | N-step DQN | Dueling N-step DQN | Two DQN | PPO | DDPG | Quadratic DQN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| flash_crowds_01 | standard | 1.67% | 94.82% | 95.12% | 97.94% | **100.00%** | 88.52% | 78.63% | 94.64% |
| flash_crowds_02 | stress | 5.75% | 6.07% | 6.53% | **6.67%** | 6.60% | 5.78% | 5.32% | 5.50% |
| mass_dropoff_01 | standard | **69.60%** | 65.86% | 68.12% | 63.80% | 62.93% | 56.50% | 58.37% | 52.16% |
| mass_dropoff_02 | stress | **26.40%** | 25.01% | 25.50% | 25.67% | 24.52% | 18.01% | 14.58% | 24.46% |
| mixed_churn_01 | standard | 11.87% | 37.72% | 39.18% | 39.70% | 37.25% | **50.25%** | 44.17% | 37.28% |
| mixed_churn_02 | stress | 18.44% | 20.10% | 19.95% | **20.11%** | 19.91% | 14.62% | 13.47% | 19.13% |
| multi_burst_01 | standard | 8.20% | 53.12% | 61.63% | 63.03% | 75.06% | **76.43%** | 46.38% | 49.58% |
| multi_burst_02 | stress | 51.12% | **51.29%** | 50.91% | 49.70% | 48.13% | 37.36% | 29.30% | 40.12% |
| ramp_with_spikes_01 | standard | 98.78% | 99.46% | 99.78% | **99.79%** | 98.88% | 82.47% | 78.35% | 90.35% |
| ramp_with_spikes_02 | stress | 39.14% | 38.58% | **39.82%** | 37.72% | 36.62% | 32.51% | 31.53% | 36.15% |

## Standard versus stress

These are frame-weighted rates across the five workloads in each load group.

| Model | Standard on time | Stress on time |
| --- | ---: | ---: |
| Vanilla DQN | 43.95% | 24.82% |
| Dueling DQN | 70.72% | 24.86% |
| N-step DQN | 72.61% | 25.22% |
| Dueling N-step DQN | 72.25% | 24.81% |
| Two DQN | 72.81% | 24.09% |
| PPO | 68.58% | 19.15% |
| DDPG | 61.98% | 16.74% |
| Quadratic DQN | 64.62% | 22.45% |

## Findings and limits

- N-step DQN has the highest aggregate on-time rate (40.97%) and highest total reward (-109,391).
- No model reached 97% on all 10 workloads; the best coverage was 2 of 10. The 97% threshold is a reference from the repository analysis, not an established test requirement.
- Across all 80 runs there were 0 failed HTTP requests and 0 unfinished frames. Low on-time rates mainly reflect missed deadlines and dropped frames, not HTTP failures.
- These 80 runs include saved RL checkpoints only. No fixed, queue, predictive, or native Ray autoscaling baseline was run on the held-out test workloads.
- All models saw the same scheduled arrivals for each workload. The batch used one initial replica, a maximum of 10, a 50-frame local queue, and a 1-second frame deadline.

## Checkpoints used

- Vanilla DQN: `results/models/updated_dqn/vanilla_seed1.zip`
- Dueling DQN: `results/models/updated_dqn/dueling_seed2.zip`
- N-step DQN: `results/models/updated_dqn/nstep_seed1.zip`
- Dueling N-step DQN: `results/models/updated_dqn/dueling_nstep_seed1.zip`
- Two DQN: `results/two_dqn_tuning/run_20261128_231426_206642/models/two_dqn_seed1.zip`
- PPO: `results/models/ppo_target10_cost2_seed1.zip`
- DDPG: `results/models/ddpg_cost1_seed1.zip`
- Quadratic DQN: `results/quadratic_dqn/20261207/best_model.zip`

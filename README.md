# RL inference autoscaling

The active workload dataset contains 60 five-minute traces labelled `regular`:
30 training, 20 validation and 10 test. Demand ranges from zero to six units at
8.133333 fps each, with a 48.8 fps peak based on measured six-worker throughput.
All new model trainers choose worker targets from **0 through 6**, starting with one ready worker.

Every model uses the same `service_curve`, startup distribution and worker limits
in [results/calibration/simulator_parameters.json](results/calibration/simulator_parameters.json).
The curve is measured once and shared; training does not remeasure FPS per model.
Training runs save a copy of that calibration and embed it in checkpoint metadata.
The shared simulator samples service duration according to estimated busy workers;
in-flight durations are not continuously rescaled as contention changes.

Previous checkpoints, result sets and original workloads are preserved under
[results/archive/old_workloads_20261211](results/archive/old_workloads_20261211) and [workloads/archive/old_workloads_20261211](workloads/archive/old_workloads_20261211). Their results use
the earlier workloads and should be kept separate from the new experiments.

Regenerate the current workloads, preserving archived shapes and rounding demand
levels to six units:

```sh
.venv/bin/python -m workloads.generate
```

All generation code is in `workloads/generate.py`. It reads peak throughput from
the shared calibration. It does not recreate stress/standard categories or a
10-fps-per-camera assumption. Add `--manifest` to also save a provenance manifest.

Train one model per command, choosing a new output directory for each run:

```sh
.venv/bin/python -m agent.train_capacity_models \
  --model ppo --seed 1 --steps 61440 --output results/capacity6/ppo_seed1
```

Supported models: `vanilla`, `nstep`, `dueling`, `dueling_nstep`,
`dueling_cooldown`, `two_dqn`, `quadratic`, `ppo`, and `ddpg`.
This command trains on the 30 training workloads and validates on the 20 validation
workloads. It never selects a checkpoint using the test set. Quadratic DQN retains
its memory features and reward scaling; quadratic and dueling-cooldown policies
use the same three-second cooldown in training and evaluation. Two-DQN splits the
requested interaction budget between its two networks.

With Ray Serve running locally, evaluate the saved checkpoint on all 10 test cases:

```sh
RAY_AUTH_MODE=disabled .venv/bin/python -m Rayserve.evaluate_capacity_models \
  --model results/capacity6/ppo_seed1/model.zip \
  --output results/rayserve_live/ppo_capacity6_seed1
```

The live evaluator restores PPO/DDPG/DQN, observation layout, worker targets and
cooldown from checkpoint metadata. It starts each adaptive workload with one ready worker and
reports frame-weighted on-time percentage and mean worker-seconds per workload.
Recorded old-workload results remain separate from these new experiments.

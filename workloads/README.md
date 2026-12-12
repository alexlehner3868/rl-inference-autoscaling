# Capacity-bounded workloads

The active `train`, `validation`, and `test` folders contain 30, 20, and 10
five-minute traces. All are labelled `regular`, with zero to six demand units
at 8.133333 fps each. Peak demand is 48.8 fps: the measured throughput of six
concurrently serving workers in the local Ray Serve sweep.

Original files are preserved in `archive/old_workloads_20261211/workloads` at
the repository root. Each original peak maps to six units, with intermediate
counts rounded to the nearest integer. Interval boundaries, pattern names,
filenames and split membership are preserved; small level changes can merge.

Regenerate from the archive and measured sweep:

```sh
.venv/bin/python -m workloads.rescale
```

`python -m workloads.generate` routes to the same regeneration. The capacity
manifest records source/output hashes and the measurement directory. Earlier
results refer to the archived workloads and are not directly comparable.

The current DQN experiment starts from zero workers and chooses targets 0–6.
It trains in the simulator with the measured contention-dependent service curve,
startup distribution and original reward; final tests run on Ray Serve.
Service is sampled at dispatch; in-flight work is not continuously rescaled as
contention changes, so this remains an approximate timing model.

```sh
.venv/bin/python -m agent.recalibrate_nstep \
  --profile results/rayserve_calibration/run_20261211_attached \
  --output results/recalibrated_vanilla/capacity6_20261211 \
  --variant vanilla --steps 61440 --seed 1 \
  --min-workers 0 --max-workers 6 --initial-workers 0

RAY_AUTH_MODE=disabled .venv/bin/python -m Rayserve.evaluate_capacity_dqn \
  --model results/recalibrated_vanilla/capacity6_20261211/vanilla_recalibrated.zip \
  --output results/rayserve_live/vanilla_capacity6_20261211
```

Choose new output folders for a new run; existing experiment folders are never
overwritten. The live command requires a running local Ray Serve instance.
The measured-timing trainer supports vanilla and 3-step DQN (`--variant nstep`).
Other model trainers still need adaptation to the shared 0–6 protocol before
rerunning them; their historical defaults retain their original settings.

# Archived experiments

`old_workloads_20261211/` preserves the experiment version before demand was
normalized to the measured throughput of six Ray Serve workers.

- `models/`: previously trained DQN, PPO and DDPG checkpoints.
- Other subfolders: all earlier tuning, validation, simulator and live-test outputs.
  Checkpoints stored inside individual experiment directories remain with those
  experiments, including Two-DQN, Quadratic DQN and cooldown variants.
- [Original workloads](../../workloads/archive/old_workloads_20261211/): the
  original 60 definitions and `generate_legacy.py`.
- `manifest.json`: original paths, new paths, file counts and byte counts checked
  during the move. `calibration/` is a preserved copy of the old calibration.

Historical JSON/CSV files retain their original recorded paths and settings.
Use the manifest to resolve those paths; they have not been rewritten as if the
old experiments used the new dataset.

Current runs stay under the repository's `results/` directory. The measured Ray
Serve sweep stays in `results/rayserve_calibration/`. The old constant calibration
is also retained under `results/calibration/` for legacy code; the current DQN
command explicitly loads the measured service curve instead.

Earlier live-batch scripts now resolve their old checkpoints through this archive.
Their worker limits and training protocols are historical. The current 0–6 worker
entry points are documented in [the workload guide](../../workloads/README.md).

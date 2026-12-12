# RL inference autoscaling

The active workload dataset contains 60 five-minute traces labelled `regular`:
30 training, 20 validation and 10 test. Demand ranges from zero to six units at
8.133333 fps each, with a 48.8 fps peak based on measured six-worker throughput.
The current vanilla DQN chooses worker targets from **0 through 6**.

See [workloads/README.md](workloads/README.md) for reproducible regeneration,
training and Ray Serve test commands. Training uses the measured service curve
and startup distribution in the simulator; the held-out test runs on Ray Serve.

Previous checkpoints, result sets and original workloads are preserved under
[results/archive/old_workloads_20261211](results/archive/old_workloads_20261211) and [workloads/archive/old_workloads_20261211](workloads/archive/old_workloads_20261211). Their results use
the earlier workloads and should be kept separate from the new experiments.

The current measured-timing training entry point supports vanilla and 3-step DQN.
Other model trainers still need to be adapted to the same 0–6 protocol before
rerunning them; the historical trainer defaults retain their original settings.

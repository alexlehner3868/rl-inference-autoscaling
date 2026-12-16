# Autoscaling video inference with reinforcement learning

In this project, we use YOLO11n to detect objects in traffic camera footage.
Each worker runs one copy of YOLO11n on a CPU. When several cameras turn on
at once, one worker can fall behind. If we leave six workers running when
only one camera is on, most of those workers may sit idle.

**Can we process frames within one second while using fewer workers?**
We train a controller to decide when to add or remove workers. We use the
same pretrained YOLO11n model for every method.

## What we compare

We train nine reinforcement learning (RL) controllers in a simulator. We then
test them alongside four other methods on Ray Serve.

| Group | Methods |
| --- | --- |
| Deep Q-Network (DQN) variants | Vanilla DQN, N-step DQN, Dueling DQN, Dueling N-step DQN, Dueling DQN with cooldown, Two-DQN and Quadratic DQN |
| Other RL methods | PPO and DDPG |
| Baselines | Fixed at six workers, queue threshold, predictive scaling and Ray Serve's built-in autoscaler |

Each adaptive method starts with **one ready worker** and can request **zero to six**.
Up to 50 frames can wait in the queue. Every second, the RL controller looks
at the queue length, how long the oldest frame has waited, the incoming frame
rate and how many workers are ready or starting. It then chooses how many
workers to run. Dueling DQN with cooldown and Quadratic DQN wait three seconds
between changes.

## Before you start

We used Python 3.12 and Bash. Run the commands from the `rl-inference-autoscaling`
folder, where this README is.

Both runs need the video at `TrafficCamData/Dataset_A/cam_1.mp4`. If it is
missing or opens as a short text file, install Git LFS and run this command.

```bash
git lfs pull --include="TrafficCamData/Dataset_A/cam_1.mp4"
```

- **[Quick demo](#quick-demo)** runs all 13 methods in about 10 minutes
  with the packages installed. Use it to check that the project works.
- **[Full experiment](#set-up-the-full-experiment)** gives you the results
  to compare the methods. Allow 10 hours and 50 minutes for the live
  schedules alone, plus time for training and starting workers.

## Quick demo

Run [demo.sh](demo.sh) from the folder containing this README. Leave
ports 8265 and 8000 free. The script starts and stops Ray for you.

```bash
bash demo.sh
```

The script uses your active virtual environment or the project's `.venv`.
If neither is available, it creates a temporary environment and installs
[requirements-rl.txt](requirements-rl.txt). It downloads `yolo11n.pt` if
the weights are missing. A first run can download several GB and take longer.

- Use `bash demo.sh --fresh` to start with a new environment and download the weights again.
- Use `bash demo.sh --check` to check the inputs and prepare a copy without starting the experiment.

The script profiles one to six workers and calibrates a copy of all 60
schedules. It trains each controller for 2,048 steps with seed 0 and
validates it on `flash_crowds_01`. Each of the 13 methods then runs on Ray
Serve for the first 10 seconds of `multi_burst_02`. Eight seconds in, the
number of active cameras jumps from one to six.

When the demo finishes, open **`results/demo/test_rayserve.csv`** to see all
13 methods. Open **`results/demo/validation_simulator.csv`** to see the nine
controllers in the simulator.

Each successful run replaces the [five CSV files](#csv-files) in
`results/demo/`. Save a copy first if you want to keep an earlier run.
The demo runs in a temporary copy of the project so that it does not affect the full experiment. The five CSV result files are saved in results/demo/ for you to review.

You can stop here after the demo. The steps below run the full experiment.

## Set up the full experiment

Use the same terminal throughout the experiment. Step 3 sets `$run` to the
results folder that steps 5 and 6 use.

### Activate a virtual environment

A virtual environment keeps the Python packages for this project together.
If you're setting up the project on a new computer, create an environment
inside the repository and activate it.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Next time you open a terminal, just run `source .venv/bin/activate` again.

### Install the Python packages

We use [requirements-rl.txt](requirements-rl.txt) for profiling, training,
testing on Ray Serve and comparing the results. With the virtual environment
active, run this once from the `rl-inference-autoscaling` folder.

```bash
python -m pip install -r requirements-rl.txt
```

### Download the YOLO weights

Profiling and live testing use the video from [Before you start](#before-you-start)
and the pretrained weights in `yolo11n.pt`. Git ignores `.pt` files.
Run this once in the repository folder to download the weights if needed.

```bash
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
```

## 1. Profile the computer and calibrate the simulator

Different computers can process different numbers of frames per second
(FPS). We measure how fast the workers process frames and how long they
take to start. The simulator uses these measurements during training.

Choose one of the following before you train any models.

- **Repeat the original experiment.** Keep the [saved simulator settings](results/calibration/simulator_parameters.json)
  and the 60 workload files that came with the repository. Skip to step 2.
- **Adjust the experiment to your computer.** Follow the instructions below
  once, then use the same settings for all 13 methods.

### Measure performance on your computer

**Work in a separate copy of the project if you want to keep the original
inputs.** The calibration command overwrites `results/calibration/simulator_parameters.json`
and all 60 workload JSON files in the current copy.

The profiler creates `results/rayserve_calibration/local_profile`. If that
folder already exists, rename it to keep the previous measurements. The
calibration script looks for the exact folder name `local_profile`.

[Start Ray locally](#start-ray-locally) using just the startup block in
step 5. Then run the following in the same terminal.

```bash
python -m profiling.profile_rayserve \
  --counts 1 2 3 4 5 6 7 8 9 10 --repeats 3 --seconds 10 \
  --output results/rayserve_calibration/local_profile
```

This runs three 10-second trials at each worker count. The profiler tests
up to ten workers so we can see how throughput changes. The autoscaling
experiment still uses at most six workers.

### Apply the measurements

After all 30 trials finish, stop the local Ray instance and run the
[calibration script](profiling/calibrate.py).

```bash
ray stop
python -m profiling.calibrate
```

The script reads `summary.json` and `measurements.json` from `local_profile`.
It updates the simulator's processing and startup times, then adjusts the
frame rate in the training, validation and test files. It prints the
six-worker throughput, the FPS per camera and `Calibration complete`.

Keep these settings through the end of testing. If you recalibrate, train
and select new checkpoints before running the live comparison.

<details>
<summary>Optional benchmark for a single YOLO worker</summary>

[profile_yolo.py](profiling/profile_yolo.py) measures one worker on the
videos in `TrafficCamData`. This is a separate benchmark. The calibration
script uses the Ray Serve measurements above.

```bash
git lfs pull
python -m profiling.profile_yolo
```

</details>

## 2. Understand the workloads

A workload is a five-minute schedule of when cameras turn on and off.
Calibration keeps the camera IDs, start and stop times, and random seeds
the same. It changes how many frames each active camera sends.

**FPS per camera = average FPS measured with six workers ÷ 6**

| Example | One active camera | Three active cameras | Six active cameras |
| --- | ---: | ---: | ---: |
| [Original measurements](results/rayserve_calibration/run_20261211_attached/summary.json) | 8.13 FPS | 24.4 FPS | 48.8 FPS |
| A computer that processes 36 FPS with six workers | 6 FPS | 18 FPS | 36 FPS |

In both examples, three cameras send half the measured six-worker capacity.
The total number of frames in a workload can differ between computers.
Startup times can also vary. On the original computer, a new worker took
5.44 seconds on average to become ready.

| Split | Workloads | Where we use them |
| --- | ---: | --- |
| [Training](workloads/train) | 30 | The simulator picks a schedule for each training episode. |
| [Validation](workloads/validation) | 20 | We compare the trained models in the simulator. |
| [Test](workloads/test) | 10 | We run the final comparison on Ray Serve. |

Each split includes repeated bursts, flash crowds, ramps with spikes, sudden
drops and cameras joining and leaving at different times.

**Skip `python -m workloads.generate` for this experiment.** It replaces
the saved version 3 schedules with version 4 schedules and resets the peak
rate to 48.8 FPS. Calibration already updates the existing files.

## 3. Train the nine controllers

We train each controller three times using seeds 0, 1 and 2. A seed sets
the starting point for the random choices made during training. This gives
us **27 training runs**, one at a time, with 61,440 steps each. Two-DQN
splits those steps equally between its two networks.

Run this block once from the repository folder. Save the folder name it
prints. We'll use the same `$run` folder for testing and analysis.

```bash
run="results/capacity6_$(date +%Y%m%d_%H%M%S)"
echo "$run"
(set -e
  mkdir "$run"
  for model in vanilla nstep dueling dueling_nstep dueling_cooldown two_dqn quadratic ppo ddpg
  do
    for seed in 0 1 2
    do
      python -m agent.train_capacity_models --model "$model" --seed "$seed" \
        --steps 61440 --output "$run/${model}_seed${seed}"
    done
  done
  python -m agent.select_capacity_models --folder "$run")
```

## 4. Choose one checkpoint per controller

The training commands above do this automatically. A checkpoint is a saved
copy of a trained model. We evaluate all 27 checkpoints on the same 20
validation workloads, giving us **540 simulator evaluations**.

One worker running for one second counts as one **worker-second**. We give
one point for each frame processed on time. We subtract two points for each
late, dropped or unfinished frame, one point per worker-second and 0.25
points per worker added or removed.

For each controller we pick the checkpoint with the highest total validation
reward. If two seeds tie, we pick the lower seed. We keep the test workloads
out of this decision.

- `$run/multiseed_runs.csv` lists the scores for all 27 runs.
- `$run/selected_models.json` lists the nine models to test and where to find them.

## 5. Test all 13 methods on Ray Serve

### Start Ray locally

Use a **dedicated local Ray instance** with ports 8265 and 8000 free.
The runner replaces Serve applications when it switches to Ray's built-in
autoscaler. Run this block from the repository folder before the live test.
If you're profiling your computer in step 1, use this same block to start
Ray for profiling.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export RAY_AUTH_MODE=token
export RAY_AUTH_TOKEN="$(python -c 'import secrets; print(secrets.token_hex(32))')"
ray start --head --num-cpus=6 --num-gpus=0 --include-dashboard=true \
  --dashboard-host=127.0.0.1 --dashboard-port=8265 --disable-usage-stats
```

### Run the comparison

Pass the selection file from this run. The default file in `results/capacity6`
belongs to an older experiment with five models.

```bash
python -m Rayserve.run_capacity6_comparison \
  --selection "$run/selected_models.json" \
  --output "$run/live"
```

We replay the first 24 frames of `cam_1.mp4` in a loop. Each schedule sets
the arrival times, and Ray Serve runs YOLO11n on the frames. We test the
nine selected checkpoints and four baselines **once each** on the same ten
workloads. The three seeds apply to training only.

That gives us **130 live runs**. The schedules alone take **10 hours and
50 minutes**, plus time to start workers and switch methods. Before each run,
we sample CPU use and available memory. During the run, we record frame
times, queue length and worker counts.

Check `$run/live/status.json` for 130 completed runs. If the batch stops early,
reuse the same folder and inputs and add `--resume` to the comparison command.
Use a new folder for an independent repeat. Stop the local Ray instance when
you're done.

```bash
ray stop
```

## 6. Compare the results

After all 130 live runs finish, use the same `$run` folder from step 3.
[capacity_tables.py](capacity_tables.py) reads the selected seeds from
`selected_models.json` and the scores from the two CSVs below. It creates
one table for simulator validation and one for Ray Serve testing.

```bash
python capacity_tables.py \
  --validation "$run/multiseed_runs.csv" \
  --test "$run/live/overall.csv" \
  --output "$run/tables"
```

### CSV files

The demo creates both tables automatically. Open the CSVs in a spreadsheet.
The row counts below exclude the header.

| What the file shows | Demo file | Full experiment file | Demo rows | Full rows |
| --- | --- | --- | ---: | ---: |
| Selected controllers in the simulator | `results/demo/validation_simulator.csv` | `$run/tables/validation_simulator.csv` | 9 | 9 |
| All methods on Ray Serve | `results/demo/test_rayserve.csv` | `$run/tables/test_rayserve.csv` | 13 | 13 |
| Validation scores for every training seed | `results/demo/multiseed_runs.csv` | `$run/multiseed_runs.csv` | 9 | 27 |
| Live totals and averages per method | `results/demo/overall.csv` | `$run/live/overall.csv` | 13 | 13 |
| One live result per method and workload | `results/demo/comparison.csv` | `$run/live/comparison.csv` | 13 | 130 |

In `overall.csv`, check that every method has `complete=True` and that
`completed` is 1 for the demo or 10 for the full experiment. The Ray Serve
table only includes methods with complete results. To compare methods on
one workload, filter `comparison.csv` by `workload`.

### How to read the tables

Both summary tables have three columns. **Method** names the controller or
baseline. The other two columns show how well it performed.

- **On time (%)** (`on_time_percentage`) is the number of frames processed within one second divided
  by all arriving frames, multiplied by 100. We count frames across all
  workloads before calculating the percentage.
- **Mean worker-seconds per workload** (`mean_worker_seconds`) measures how much capacity we used.
  For example, six workers running for 300 seconds use 1,800 worker-seconds.

For **total worker-seconds** per method, multiply `mean_worker_seconds` by
`completed` in `overall.csv`, or add up that method's `worker_seconds` in
`comparison.csv`. The `total_workload_seconds` column measures how long the
schedules ran. For example, ten 300-second workloads last 3,000 seconds.
Keeping six workers allocated throughout uses 18,000 worker-seconds.

We count allocated workers while they start and stop. When a method
changes its target quickly, these workers can overlap and the allocated count
can briefly go above six.

Compare methods within the same run. When reporting results, include the
computer you used, whether you recalibrated, and the FPS per camera.
If two methods finish about the same percentage of frames on time, we
prefer the one that uses fewer worker-seconds. To see why a method missed
deadlines, open a folder like `$run/live/queue/test/multi_burst_02/`.
In `history.csv`, compare the queue length with the number of ready workers
during a burst. `frames.csv` shows individual frame times and `summary.json`
gives the totals for that workload.

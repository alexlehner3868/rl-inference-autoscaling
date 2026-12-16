#!/usr/bin/env bash
# Run from the repository folder with bash demo.sh
# Only the five verified CSVs are copied to the project's results/demo/ folder.
# Calibration, checkpoints, Ray logs and detailed results stay in /tmp.
# Helped with the use of AI to create a short demo of the full experiment. The demo runs in about 10 minutes on a laptop.
set -euo pipefail

# Read the whole demo before starting so edits during training cannot shift later commands.
{
mode=${1:---run}
case "$mode" in
    --run|--fresh|--check|--prepare-only) ;;
    -h|--help)
        echo "bash demo.sh [--run | --fresh | --check]"
        echo "  --run    Run the short demo (default). Reuse an active or project .venv if available."
        echo "  --fresh  Install the requirements in an isolated Python 3.12 environment and download YOLO."
        echo "  --check  Check inputs and prepare a copy without downloads, training or Ray."
        echo "Each successful run updates the five CSVs in the project's results/demo/ folder."
        echo "Set REPO to the project folder or TEST_VENV to an existing virtual environment."
        exit 0 ;;
    *) echo 'Run bash demo.sh --help for usage.' >&2; exit 2 ;;
esac

# Find the project, even when this script is launched from a different directory.
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=${REPO:-}
if [[ -z "$repo" ]]; then
    for folder in "$here/rl-inference-autoscaling" "$here" "$PWD" "$PWD/rl-inference-autoscaling"; do
        if [[ -f "$folder/agent/train_capacity_models.py" ]]; then
            repo=$folder
            break
        fi
    done
fi
if [[ -z "$repo" || ! -d "$repo" ]]; then
    echo 'Set REPO=/path/to/rl-inference-autoscaling or run from the project folder.' >&2
    exit 1
fi
repo=$(cd -- "$repo" && pwd -P)
venv=${TEST_VENV:-${VIRTUAL_ENV:-"$repo/.venv"}}
if [[ -x "$venv/bin/python" ]]; then
    venv=$(cd -- "$venv" && pwd -P)
fi

echo "Project: $repo"
for file in requirements-rl.txt profiling/calibrate.py profiling/profile_rayserve.py capacity_tables.py \
            agent/train_capacity_models.py agent/select_capacity_models.py Rayserve/run_capacity6_comparison.py \
            results/calibration/simulator_parameters.json workloads/validation/flash_crowds_01.json \
            workloads/test/multi_burst_02.json; do
    [[ -f "$repo/$file" ]] || { echo "Missing project file: $file" >&2; exit 1; }
done

video=TrafficCamData/Dataset_A/cam_1.mp4
if [[ ! -f "$repo/$video" ]] || (( $(wc -c < "$repo/$video") < 100000 )); then
    echo "Get the full camera video first. In the project folder run:" >&2
    echo "git lfs pull --include=\"$video\"" >&2
    exit 1
fi

work=$(mktemp -d /tmp/rl-demo-XXXXXXXX)
echo "Demo directory: $work"
cd "$work"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$work" MPLCONFIGDIR="$work/.mpl" YOLO_CONFIG_DIR="$work/.yolo"
export RAY_USAGE_STATS_ENABLED=0
unset RAY_ADDRESS RAY_AUTH_TOKEN_PATH

# Copy only the project code and inputs. No old models or results are used.
python3.12 - "$repo" <<'PY'
import shutil, sys
from pathlib import Path

src = Path(sys.argv[1])
for folder in ("agent", "Simulator", "Rayserve", "profiling", "workloads/train",
               "workloads/validation", "workloads/test"):
    shutil.copytree(src / folder, folder, ignore=shutil.ignore_patterns("__pycache__"))
for name in ("requirements-rl.txt", "capacity_tables.py", "results/calibration/simulator_parameters.json",
             "TrafficCamData/Dataset_A/cam_1.mp4"):
    path = Path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src / path, path)

# The regular scripts hard-code three seeds, 20 validation cases and ten full live runs.
# Change these settings only in this disposable copy.
def replace_once(file, old, new):
    path = Path(file)
    code = path.read_text()
    if code.count(old) != 1:
        sys.exit(f"Demo setting changed in {file}. Expected {old!r}. Stopping before training.")
    path.write_text(code.replace(old, new))

replace_once("agent/select_capacity_models.py", "SEEDS = (0, 1, 2)", "SEEDS = (0,)")
replace_once("agent/select_capacity_models.py", "the 20 simulator validation workloads", "one demo validation workload")
replace_once("agent/train_capacity_models.py", "completed=index+1, total=20", "completed=index+1, total=1")
replace_once("agent/train_capacity_models.py", "Validation {index+1}/20", "Validation {index+1}/1")
replace_once("Rayserve/run_capacity6_comparison.py", 'SPLITS = {"test": 10}', 'SPLITS = {"test": 1}')
replace_once("Rayserve/run_capacity6_comparison.py", '"--duration", "0"', '"--duration", "10"')
PY

if [[ "$mode" == --check || "$mode" == --prepare-only ]]; then
    echo "Inputs and short-run settings checked. No experiment started."
    exit 0
fi

# Never install packages into the user's existing environment.
if [[ "$mode" == --fresh || ! -x "$venv/bin/python" ]]; then
    echo "Installing the requirements in a temporary environment. This can download several GB."
    venv="$work/.venv"
    python3.12 -m venv "$venv"
    "$venv/bin/python" -m pip install -r requirements-rl.txt
fi
export VIRTUAL_ENV="$venv" PATH="$venv/bin:$PATH"
echo "Python: $venv/bin/python"
python -m pip check

echo "[1/5] Checking the camera and YOLO11n"
if [[ "$mode" != --fresh && -s "$repo/yolo11n.pt" ]]; then
    cp -- "$repo/yolo11n.pt" .
else
    unset YOLO_OFFLINE
    python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
fi
export YOLO_OFFLINE=true
python - <<'PY'
from Rayserve.live_autoscale import load_frames, video_file
from Rayserve.serve_yolo import model_file
from ultralytics import YOLO
import cv2, numpy as np

frames = load_frames(video_file)
if len(frames) != 24 or not model_file.is_file():
    raise SystemExit("Check the camera video and yolo11n.pt.")
frame = cv2.imdecode(np.frombuffer(frames[0], np.uint8), cv2.IMREAD_COLOR)
prediction = YOLO(str(model_file)).predict(frame, device="cpu", verbose=False)[0]
print(f"Loaded 24 frames. YOLO detected {len(prediction.boxes)} objects in the first frame.")
PY

# Run each Ray stage on a dedicated cluster. Leave unrelated Ray instances alone.
run_with_ray() {
    python - "$@" <<'PY'
import os, secrets, socket, subprocess, sys
from pathlib import Path

for port in (8265, 8000):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            sys.exit(f"Port {port} is busy. Run the demo when ports 8265 and 8000 are free.")

os.environ["RAY_AUTH_MODE"] = "token"
os.environ["RAY_AUTH_TOKEN"] = secrets.token_hex(32)
import ray
try:
    ray.init(address="local", num_cpus=6, num_gpus=0, include_dashboard=True,
             dashboard_host="127.0.0.1", dashboard_port=8265, log_to_driver=False,
             object_store_memory=256 * 1024 * 1024, _temp_dir=str(Path.cwd() / "ray"))
    subprocess.run([sys.executable, "-m", *sys.argv[1:]], check=True)
finally:
    ray.shutdown()
PY
}

echo "[2/5] Profiling one to six workers and calibrating the copied schedules"
run_with_ray profiling.profile_rayserve --counts 1 2 3 4 5 6 --repeats 1 --seconds 2 \
    --output results/rayserve_calibration/local_profile
python -m profiling.calibrate

# Keep all training schedules. Use one validation case and one live case.
python - <<'PY'
from pathlib import Path
import json, shutil

profile = json.loads(Path("results/rayserve_calibration/local_profile/summary.json").read_text())
fps = next(row["throughput_fps"] for row in profile["service_curve"] if row["workers"] == 6) / 6
for split, count in (("train", 30), ("validation", 20), ("test", 10)):
    files = list(Path("workloads", split).glob("*.json"))
    if len(files) != count or any(json.loads(f.read_text())["camera_fps"] != fps for f in files):
        raise SystemExit(f"Check calibration for {split}.")
for split, keep in (("validation", "flash_crowds_01"), ("test", "multi_burst_02")):
    unused = Path("unused", split)
    unused.mkdir(parents=True)
    for file in Path("workloads", split).glob("*.json"):
        if file.stem != keep:
            shutil.move(file, unused / file.name)
PY

echo "[3/5] Training nine controllers with seed 0 and 2,048 steps each"
run=results/demo
mkdir "$run"
for model in vanilla nstep dueling dueling_nstep dueling_cooldown two_dqn quadratic ppo ddpg; do
    echo "Training $model"
    python -m agent.train_capacity_models --model "$model" --seed 0 --steps 2048 \
        --output "$run/${model}_seed0"
done
python -m agent.select_capacity_models --folder "$run"

echo "[4/5] Running 13 methods for ten seconds each, including the first burst"
run_with_ray Rayserve.run_capacity6_comparison --selection "$run/selected_models.json" --output "$run/live"

echo "[5/5] Building the tables and checking the results"
python capacity_tables.py --validation "$run/multiseed_runs.csv" \
    --test "$run/live/overall.csv" --output "$run/tables"

python - "$run" <<'PY'
from pathlib import Path
import csv, hashlib, json, sys

run = Path(sys.argv[1])
live = run / "live"

def read_csv(path, expected):
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != expected:
        sys.exit(f"{path}: expected {expected} rows, found {len(rows)}")
    return rows

selected = json.loads((run / "selected_models.json").read_text())["models"]
methods = {"fixed", "queue", "predictive", "ray_auto"}
for model in selected:
    path = Path(model["model_path"])
    if model["seed"] != 0 or hashlib.sha256(path.read_bytes()).hexdigest() != model["model_sha256"]:
        sys.exit(f"Check the selected checkpoint {path}.")
    methods.add(model["model"])

read_csv(run / "multiseed_runs.csv", 9)
read_csv(run / "tables/validation_simulator.csv", 9)
read_csv(run / "tables/test_rayserve.csv", 13)
overall = read_csv(live / "overall.csv", 13)
cases = read_csv(live / "comparison.csv", 13)
if len(selected) != 9 or len(methods) != 13 or any({r["method"] for r in rows} != methods for rows in (overall, cases)):
    sys.exit("Some models or baselines are missing.")
if any(r["complete"] != "True" or r["completed"] != "1" for r in overall):
    sys.exit("A live comparison did not finish.")

print(f"{'Method':<20} {'On time':>10} {'Worker-s':>10}")
for row in cases:
    name = row["method"]
    folder = live / name / "test" / "multi_burst_02"
    summary = json.loads((folder / "summary.json").read_text())
    counted = sum(summary[k] for k in ("on_time", "late", "dropped_full", "dropped_deadline", "failed", "unfinished_frames"))
    if summary["duration_seconds"] != 10 or counted != summary["arrived"] or counted != summary["scheduled_frames"]:
        sys.exit(f"Check the frame counts for {name}.")
    print(f"{name:<20} {float(row['on_time_percentage']):9.2f}% {float(row['worker_seconds']):10.2f}")
PY

# Save the latest verified reports together for review.
reports="$repo/results/demo"
mkdir -p -- "$reports"
cp -- "$run/tables/validation_simulator.csv" "$run/tables/test_rayserve.csv" \
      "$run/multiseed_runs.csv" "$run/live/overall.csv" "$run/live/comparison.csv" \
      "$reports/"

echo "Demo complete. Use the full experiment for performance comparisons."
echo "Five CSV reports: $reports"
echo "Detailed results: $work/$run"
}

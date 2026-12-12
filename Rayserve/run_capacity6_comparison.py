"""Run selected checkpoints and four baselines on test only, with resume."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import signal
import subprocess
import sys
import time

import requests
import yaml

from agent.protocol import CALIBRATION_FILE, ROOT, load_shared_calibration
from Rayserve.live_autoscale import dashboard_headers
from Rayserve.run_local_comparison import DASHBOARD, check_environment, checked_summary, deploy, write_json

SPLITS = {"test": 10}
SETTINGS = ["--duration", "0", "--workers", "6", "--min-workers", "0", "--max-workers", "6",
            "--queue-size", "50", "--deadline", "1", "--request-timeout", "4",
            "--add-threshold", "3", "--remove-threshold", "1", "--patience", "10",
            "--forecast-window", "5", "--predictive-down-steps", "5",
            "--calibration-file", str(CALIBRATION_FILE)]


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def methods_from_selection(selection):
    methods = []
    for row in selection["models"]:
        path = ROOT / row["model_path"]
        if fingerprint(path) != row["model_sha256"]:
            raise ValueError(f"Selected checkpoint changed: {path}")
        metadata = json.loads(path.with_suffix(".json").read_text())
        if metadata['seed'] != row['seed'] or metadata['variant'] != row['model']:
            raise ValueError(f"Selected model or seed labels differ: {path}")
        if metadata.get('algorithm', 'DQN').lower() not in ('dqn', 'ppo', 'ddpg'):
            raise ValueError(f"Unknown live algorithm: {path}")
        if (metadata["min_workers"], metadata["max_workers"], metadata["initial_workers"]) != (0, 6, 1):
            raise ValueError(f"Checkpoint does not use the shared worker settings: {path}")
        methods.append(dict(name=row["model"], controller=metadata.get("algorithm", "DQN").lower(),
                            seed=row["seed"], model_path=row["model_path"],
                            model_sha256=row["model_sha256"], initial_workers=1))
    methods.extend(dict(name=name, controller=name, seed=None, model_path=None, model_sha256=None,
                        initial_workers=6 if name == "fixed" else 1)
                   for name in ("fixed", "queue", "predictive", "ray_auto"))
    if len({m["name"] for m in methods}) != len(methods):
        raise ValueError("Duplicate method names")
    return methods


def validate_result(folder, method):
    row = checked_summary(folder)
    if row is None:
        return None
    expected = dict(max_workers=6, initial_replicas=method["initial_workers"],
                    queue_capacity_frames=50, frame_deadline_seconds=1.0, duration_seconds=300)
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"Wrong {key} in {folder}: {row[key]}, expected {value}")
    expected_reward = row["on_time"] - 2 * (row["arrived"] - row["on_time"]) - row["worker_seconds"] - .25 * row["scaling_changes"]
    if not math.isclose(row["total_reward"], expected_reward, rel_tol=0, abs_tol=1e-6):
        raise ValueError(f"Reward mismatch: {folder}")
    actions_path = folder / "scaling.csv"
    actions = list(csv.DictReader(actions_path.open())) if actions_path.exists() else []
    if row['scaling_changes'] and not actions:
        raise ValueError(f"Missing scaling records: {folder}")
    if any(not 0 <= int(float(r["target_after"])) <= 6 for r in actions):
        raise ValueError(f"A worker target exceeded 0–6: {folder}")
    if method["controller"] == "ray_auto":
        config = row["ray_autoscaling_config"]
        if config["min_replicas"] != 0 or config["max_replicas"] != 6 or config["initial_replicas"] != 1:
            raise ValueError(f"Native Ray settings differ: {folder}")
    return row


def fresh_native_deployment():
    response = requests.get(DASHBOARD + "/api/serve/applications/", headers=dashboard_headers(), timeout=10)
    response.raise_for_status()
    apps = set(response.json()["applications"])
    if apps - {"camera-app"}:
        raise RuntimeError("Another application is using this Ray cluster")
    if apps:
        response = requests.delete(DASHBOARD + "/api/serve/applications/", headers=dashboard_headers(), timeout=30)
        response.raise_for_status()
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            response = requests.get(DASHBOARD + "/api/serve/applications/", headers=dashboard_headers(), timeout=10)
            response.raise_for_status()
            if not response.json()["applications"]:
                break
            time.sleep(1)
        else:
            raise TimeoutError("Previous Serve application did not shut down")
    config = yaml.safe_load((ROOT / "Rayserve/serve_autoscaling_capacity6.yaml").read_text())
    deploy(True, config=config)


def save_reports(output, rows):
    columns = ("method", "seed", "split", "workload", "arrived", "on_time", "on_time_percentage",
               "worker_seconds", "total_reward", "scaling_changes", "late", "dropped_full",
               "dropped_deadline", "failed", "initial_replicas", "max_workers")
    with (output / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader(); writer.writerows({k: row[k] for k in columns} for row in rows)
    aggregate = []
    for name in dict.fromkeys(row["method"] for row in rows):
        for split, expected in SPLITS.items():
            group = [r for r in rows if r["method"] == name and r["split"] == split]
            if not group:
                continue
            arrived = sum(r["arrived"] for r in group)
            aggregate.append(dict(method=name, seed=group[0]["seed"], split=split,
                completed=len(group), expected=expected, complete=len(group) == expected,
                arrived=arrived, on_time=sum(r["on_time"] for r in group),
                on_time_percentage=100 * sum(r["on_time"] for r in group) / arrived,
                mean_worker_seconds=sum(r["worker_seconds"] for r in group) / len(group),
                mean_reward=sum(r["total_reward"] for r in group) / len(group)))
    if aggregate:
        with (output / "overall.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(aggregate[0]), lineterminator="\n")
            writer.writeheader(); writer.writerows(aggregate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=ROOT / "results/capacity6/selected_models.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    methods = methods_from_selection(selection)
    calibration = load_shared_calibration()
    if calibration.get("worker_limits") != dict(min=0, max=6, initial=1):
        raise ValueError("Expected shared one-ready-worker protocol")
    digest = hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest()
    if selection["calibration_sha256"] != digest:
        raise ValueError("Selected models use a different calibration")
    workloads = {}
    for split, expected in SPLITS.items():
        paths = sorted((ROOT / "workloads" / split).glob("*.json"))
        if len(paths) != expected:
            raise ValueError(f"Wrong number of {split} workloads")
        workloads[split] = paths
    inputs = [CALIBRATION_FILE, ROOT / "Rayserve/live_autoscale.py", ROOT / "Rayserve/serve_yolo.py",
              ROOT / "Rayserve/serve_config.yaml", ROOT / "Rayserve/serve_autoscaling_capacity6.yaml",
              ROOT / "TrafficCamData/Dataset_A/cam_1.mp4", ROOT / "yolo11n.pt"]
    inputs += [p for paths in workloads.values() for p in paths]
    inputs += [ROOT / m["model_path"] for m in methods if m["model_path"]]
    inputs += [(ROOT / m["model_path"]).with_suffix(".json") for m in methods if m["model_path"]]
    hashes = {str(p.relative_to(ROOT)): fingerprint(p) for p in inputs}
    plan = dict(methods=methods, settings=SETTINGS, input_sha256=hashes,
                selection=selection, expected_runs=len(methods) * sum(SPLITS.values()))
    output = args.output.resolve()
    if output.exists():
        if not args.resume or json.loads((output / "manifest.json").read_text())["plan"] != plan:
            raise ValueError("Output already exists or resume inputs differ")
    else:
        output.mkdir(parents=True)
        write_json(output / "manifest.json", dict(plan=plan, started_unix=time.time(),
                   note="One live pass per selected checkpoint. Seeds selected using simulator validation only."))
    (output / "logs").mkdir(exist_ok=True)
    rows = []
    current = None
    try:
        for method in methods:
            deployed = False
            for split, paths in workloads.items():
                for path in paths:
                    current = dict(method=method["name"], seed=method["seed"], split=split, workload=path.stem)
                    case = f"{method['name']}_{split}_{path.stem}"
                    folder = output / method["name"] / split / path.stem
                    row = validate_result(folder, method) if folder.exists() else None
                    if row is None:
                        if folder.exists():
                            raise RuntimeError(f"Incomplete old attempt must be inspected before resuming: {folder}")
                        for source in inputs:
                            if fingerprint(source) != hashes[str(source.relative_to(ROOT))]:
                                raise RuntimeError(f"An input changed during the live batch: {source}")
                        write_json(output / "status.json", dict(stage="running", completed=len(rows),
                                   total=plan["expected_runs"], **current))
                        print(f"Starting {len(rows)+1}/{plan['expected_runs']}: {case}", flush=True)
                        if method["controller"] == "ray_auto":
                            # A fresh native deployment applies initial_replicas=1 again.
                            fresh_native_deployment()
                        elif not deployed:
                            deploy(False)
                            deployed = True
                        write_json(output / "logs" / f"{case}_environment.json", check_environment())
                        command = [sys.executable, "-m", "Rayserve.live_autoscale", "--controller", method["controller"],
                                   "--workload", str(path), "--output", str(folder), *SETTINGS,
                                   "--initial-workers", str(method["initial_workers"])]
                        if method["model_path"]:
                            command.extend(["--model", str(ROOT / method["model_path"])])
                        with (output / "logs" / f"{case}.log").open("w") as log:
                            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                            try:
                                code = child.wait(timeout=600)
                                if code:
                                    raise subprocess.CalledProcessError(code, command)
                            except BaseException:
                                child.terminate()
                                try:
                                    child.wait(timeout=15)
                                except subprocess.TimeoutExpired:
                                    child.kill(); child.wait()
                                raise
                        row = validate_result(folder, method)
                        if row is None:
                            raise RuntimeError(f"Missing completed results: {folder}")
                    row.update(method=method["name"], seed=method["seed"], split=split,
                               model_path=method["model_path"], model_sha256=method["model_sha256"])
                    write_json(folder / "summary.json", row)
                    rows.append(row)
                    save_reports(output, rows)
                    print(f"Completed {len(rows)}/{plan['expected_runs']}: {case}: "
                          f"{row['on_time_percentage']:.2f}% on time", flush=True)
        write_json(output / "status.json", dict(stage="complete", completed=len(rows), total=plan["expected_runs"]))
    except BaseException as error:
        write_json(output / "status.json", dict(stage="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                   completed=len(rows), total=plan["expected_runs"], current=current, error=str(error)))
        raise


def interrupt(_signal, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    main()

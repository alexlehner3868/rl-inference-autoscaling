from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import requests
import yaml
from agent.protocol import CALIBRATION_FILE, ROOT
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
        metadata = json.loads(path.with_suffix(".json").read_text())
        methods.append(dict(name=row["model"], controller=metadata.get("algorithm", "DQN").lower(),
                            seed=row["seed"], model_path=row["model_path"],
                            model_sha256=row["model_sha256"], initial_workers=1))
    methods.extend(dict(name=name, controller=name, seed=None, model_path=None, model_sha256=None,
                        initial_workers=6 if name == "fixed" else 1)
                   for name in ("fixed", "queue", "predictive", "ray_auto"))
    return methods

def validate_result(folder, method):
    return checked_summary(folder)

def fresh_native_deployment():
    response = requests.get(DASHBOARD + "/api/serve/applications/", headers=dashboard_headers(), timeout=10)
    apps = set(response.json()["applications"])
    if apps:
        response = requests.delete(DASHBOARD + "/api/serve/applications/", headers=dashboard_headers(), timeout=30)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            response = requests.get(DASHBOARD + "/api/serve/applications/", headers=dashboard_headers(), timeout=10)
            if not response.json()["applications"]:
                break
            time.sleep(1)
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
                total_workload_seconds=sum(r["duration_seconds"] for r in group),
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
    workloads = {}
    for split, expected in SPLITS.items():
        paths = sorted((ROOT / "workloads" / split).glob("*.json"))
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
    if not output.exists():
        output.mkdir(parents=True)
        write_json(output / "manifest.json", dict(plan=plan, started_unix=time.time(),
                   note="One live pass per selected checkpoint. Seeds selected using simulator validation only."))
    (output / "logs").mkdir(exist_ok=True)
    rows = []
    current = None
    for method in methods:
        deployed = False
        for split, paths in workloads.items():
            for path in paths:
                current = dict(method=method["name"], seed=method["seed"], split=split, workload=path.stem)
                case = f"{method['name']}_{split}_{path.stem}"
                folder = output / method["name"] / split / path.stem
                row = validate_result(folder, method) if folder.exists() else None
                if row is None:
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
                        child.wait()
                    row = validate_result(folder, method)
                row.update(method=method["name"], seed=method["seed"], split=split,
                           model_path=method["model_path"], model_sha256=method["model_sha256"])
                write_json(folder / "summary.json", row)
                rows.append(row)
                save_reports(output, rows)
                print(f"Completed {len(rows)}/{plan['expected_runs']}: {case}: "
                      f"{row['on_time_percentage']:.2f}% on time", flush=True)
    write_json(output / "status.json", dict(stage="complete", completed=len(rows), total=plan["expected_runs"]))


if __name__ == "__main__":
    main()

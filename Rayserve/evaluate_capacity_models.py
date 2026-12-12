"""Evaluate any new capacity-bounded controller on every Ray Serve test workload."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from Rayserve.run_local_comparison import check_environment, checked_summary, deploy, write_json


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    metadata = json.loads(args.model.with_suffix(".json").read_text())
    if metadata["action_mode"] not in ("target_0_to_max", "continuous_target_0_to_max") or metadata["max_workers"] != 6:
        raise ValueError("Expected a checkpoint trained with targets 0–6")
    controller = metadata.get("algorithm", "DQN").lower()
    if controller not in ("dqn", "ppo", "ddpg"):
        controller = "dqn"
    variant = metadata.get("variant", controller)
    initial_workers = metadata.get("initial_workers", 1)
    workloads = sorted((ROOT / "workloads/test").glob("*.json"))
    if len(workloads) != 10 or any(json.loads(p.read_text())["load_level"] != "regular" for p in workloads):
        raise ValueError("Expected ten regular test workloads")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "logs").mkdir()
    write_json(args.output / "manifest.json", dict(model=str(args.model.resolve()),
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(), metadata=metadata,
        workload_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in workloads},
        settings=dict(min_workers=0, max_workers=6, initial_workers=initial_workers, queue_size=50, deadline=1),
        caution="Single training seed and one live pass. Earlier results use different workloads "
                "and cannot serve as a direct algorithm comparison."))
    rows = []
    try:
        write_json(args.output / "status.json", dict(stage="deploying", completed=0, total=10))
        deploy(False)
        for index, path in enumerate(workloads):
            write_json(args.output / "status.json", dict(stage="live_test", completed=len(rows),
                       total=len(workloads), workload=path.stem))
            write_json(args.output / "logs" / f"{path.stem}_environment.json", check_environment())
            folder = args.output / f"{variant}_{path.stem}"
            command = [sys.executable, "-m", "Rayserve.live_autoscale", "--controller", controller,
                "--model", str(args.model.resolve()), "--workload", str(path), "--output", str(folder),
                "--duration", "0", "--workers", "6", "--min-workers", "0", "--initial-workers", str(initial_workers),
                "--max-workers", "6", "--queue-size", "50", "--deadline", "1", "--request-timeout", "4"]
            print(f"Starting {index+1}/10: {path.stem}", flush=True)
            with (args.output / "logs" / f"{path.stem}.log").open("w") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600)
            summary = checked_summary(folder)
            if summary is None:
                raise ValueError("Live workload did not save a complete summary")
            with (folder / "scaling.csv").open() as file:
                actions = list(csv.DictReader(file))
            if any(not 0 <= int(float(row["target_after"])) <= 6 for row in actions):
                raise ValueError("Live worker target exceeded 0–6")
            columns = ("workload", "arrived", "on_time", "on_time_percentage", "worker_seconds",
                       "total_reward", "scaling_changes", "dropped_full", "dropped_deadline", "late", "failed")
            rows.append({k: summary[k] for k in columns})
            with (args.output / "comparison.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=columns)
                writer.writeheader(); writer.writerows(rows)
            write_json(args.output / "overall.json", dict(workloads=len(rows),
                arrived=sum(r["arrived"] for r in rows), on_time=sum(r["on_time"] for r in rows),
                on_time_percentage=100*sum(r["on_time"] for r in rows)/sum(r["arrived"] for r in rows),
                worker_seconds=sum(r["worker_seconds"] for r in rows),
                mean_worker_seconds=sum(r["worker_seconds"] for r in rows)/len(rows),
                mean_workload_on_time_percentage=sum(r["on_time_percentage"] for r in rows)/len(rows)))
            print(f"Completed {path.stem}: {summary['on_time_percentage']:.2f}% on time, "
                  f"{summary['worker_seconds']:.1f} worker-seconds", flush=True)
    except Exception as error:
        write_json(args.output / "status.json", dict(stage="failed", completed=len(rows), error=str(error)))
        raise
    write_json(args.output / "status.json", dict(stage="complete", completed=len(rows), total=10))


if __name__ == "__main__":
    main()

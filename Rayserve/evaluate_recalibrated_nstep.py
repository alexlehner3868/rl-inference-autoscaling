"""Evaluate a recalibrated checkpoint without changing the original test batch."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from Rayserve.run_local_comparison import check_environment, checked_summary, deploy, write_json


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    args.model = args.model.resolve()
    workloads = sorted((ROOT / "workloads/archive/old_workloads_20261211/test").glob("*.json"))
    if args.pilot:
        workloads = [p for p in workloads if p.stem in ("ramp_with_spikes_01", "ramp_with_spikes_02")]
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "logs").mkdir()
    write_json(args.output / "manifest.json", dict(model=str(args.model),
               model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
               source_metadata=json.loads(args.model.with_suffix(".json").read_text()),
               workloads={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in workloads},
               settings=dict(initial_workers=1, max_workers=10, queue_size=50,
                             deadline_seconds=1, request_timeout=4),
               comparison="Original 3-step DQN is from the saved historical batch, not a same-day rerun. "
                          "This single-seed recalibration experiment is exploratory."))
    historical = {r["workload"]: r for r in csv.DictReader(
        (ROOT / "results/archive/old_workloads_20261211/rayserve_live/test_comparison_20261210/comparison.csv").open())
                  if r["controller"] == "dqn_nstep"}
    rows = []
    deploy(False)
    try:
        for index, path in enumerate(workloads):
            write_json(args.output / "status.json", dict(stage="live_test", completed=len(rows),
                       total=len(workloads), workload=path.stem))
            write_json(args.output / "logs" / f"{path.stem}_environment.json", check_environment())
            folder = args.output / f"nstep_recalibrated_{path.stem}"
            command = [sys.executable, "-m", "Rayserve.live_autoscale", "--controller", "dqn",
                       "--model", str(args.model), "--workload", str(path), "--output", str(folder),
                       "--duration", "0", "--workers", "7", "--initial-workers", "1",
                       "--max-workers", "10", "--queue-size", "50", "--deadline", "1",
                       "--request-timeout", "4"]
            print(f"Starting live workload {index+1}/{len(workloads)}: {path.stem}", flush=True)
            with (args.output / "logs" / f"{path.stem}.log").open("w") as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=600)
            actual = checked_summary(folder)
            old = historical[path.stem]
            if actual["arrived"] != int(old["arrived"]):
                raise ValueError("Historical workload arrivals do not match")
            rows.append(dict(workload=path.stem,
                        load_level=json.loads(path.read_text())["load_level"],
                        arrived=actual["arrived"], on_time=actual["on_time"],
                        on_time_percentage=actual["on_time_percentage"],
                        worker_seconds=actual["worker_seconds"], total_reward=actual["total_reward"],
                        scaling_changes=actual["scaling_changes"],
                        historical_on_time=int(old["on_time"]),
                        historical_on_time_percentage=float(old["on_time_percentage"]),
                        historical_worker_seconds=float(old["worker_seconds"])))
            with (args.output / "comparison.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            write_json(args.output / "overall.json", dict(workloads=len(rows),
                       on_time_percentage=100*sum(r["on_time"] for r in rows)/sum(r["arrived"] for r in rows),
                       worker_seconds=sum(r["worker_seconds"] for r in rows),
                       historical_on_time_percentage=100*sum(r["historical_on_time"] for r in rows)/sum(r["arrived"] for r in rows),
                       historical_worker_seconds=sum(r["historical_worker_seconds"] for r in rows)))
            print(f"Completed {path.stem}: {actual['on_time_percentage']:.2f}% on time, "
                  f"{actual['worker_seconds']:.1f} worker-seconds", flush=True)
    except Exception as error:
        write_json(args.output / "status.json", dict(stage="failed", completed=len(rows), error=str(error)))
        raise
    write_json(args.output / "status.json", dict(stage="complete", completed=len(rows)))


if __name__ == "__main__":
    main()

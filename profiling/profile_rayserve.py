"""Measure deployed replica startup and closed-loop serving at fixed concurrency.

Uses the existing YOLO deployment unchanged. It records model execution and
HTTP response times separately, and never overwrites the original calibration.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import threading
import time

import psutil
import requests

from Rayserve.live_autoscale import dashboard_headers, get_workers, load_frames, set_workers
from Rayserve.run_local_comparison import deploy


ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = "http://127.0.0.1:8265"
URL = "http://127.0.0.1:8000/"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def describe(values):
    values = sorted(values)
    if not values:
        raise ValueError("No successful observations")
    return dict(count=len(values), mean=statistics.mean(values),
                std=statistics.stdev(values) if len(values) > 1 else 0.0,
                median=statistics.median(values),
                p95=values[round(.95 * (len(values) - 1))],
                minimum=values[0], maximum=values[-1])


def wait_workers(target, timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = get_workers(DASHBOARD)
        if state["ready"] == target and state["allocated"] == target and state["target"] == target:
            return state
        time.sleep(.1)
    raise TimeoutError(f"Workers did not settle at {target}")


def scale_and_measure(target):
    before = get_workers(DASHBOARD)
    initial_ready = before["ready"]
    started = time.monotonic()
    set_workers(target, DASHBOARD)
    deadline = started + 180
    observed_ready = initial_ready
    new_ready_seconds = []
    while time.monotonic() < deadline:
        state = get_workers(DASHBOARD)
        elapsed = time.monotonic() - started
        if state["ready"] > observed_ready:
            new_ready_seconds.extend([elapsed] * (state["ready"] - observed_ready))
            observed_ready = state["ready"]
        if state["ready"] == target and state["allocated"] == target and state["target"] == target:
            return dict(from_workers=initial_ready, to_workers=target,
                        settle_seconds=elapsed, replica_ready_seconds=new_ready_seconds)
        time.sleep(.1)
    raise TimeoutError(f"Scaling to {target} did not finish")


def measure(images, workers, seconds):
    gate = threading.Barrier(workers + 1)
    bounds = {}

    def client(index):
        rows = []
        with requests.Session() as session:
            gate.wait()
            iteration = index
            while time.monotonic() < bounds["end"]:
                started = time.monotonic()
                try:
                    response = session.post(URL, data=images[iteration % len(images)],
                                            headers={"Content-Type": "image/jpeg"}, timeout=15)
                    finished = time.monotonic()
                    response.raise_for_status()
                    payload = response.json()
                    rows.append(dict(http_seconds=finished - started,
                                     model_seconds=payload["model_ms"] / 1000,
                                     completed_in_window=finished <= bounds["end"],
                                     replica_pid=payload["replica_pid"], error=""))
                except Exception as error:
                    finished = time.monotonic()
                    rows.append(dict(http_seconds=finished - started, model_seconds=None,
                                     completed_in_window=finished <= bounds["end"],
                                     replica_pid=None, error=str(error)))
                iteration += workers
        return rows

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(client, i) for i in range(workers)]
        bounds["start"] = time.monotonic()
        bounds["end"] = bounds["start"] + seconds
        gate.wait()
        rows = [r for future in futures for r in future.result()]
    successful = [r for r in rows if not r["error"]]
    completed = [r for r in successful if r["completed_in_window"]]
    if not successful or len(successful) != len(rows):
        raise RuntimeError(f"Serving measurement failed: {[r for r in rows if r['error']][:3]}")
    fps = len(completed) / seconds
    return dict(workers=workers, seconds=seconds, throughput_fps=fps,
                effective_service_seconds=workers / fps,
                http_seconds=describe([r["http_seconds"] for r in successful]),
                model_seconds=describe([r["model_seconds"] for r in successful]),
                replica_count_seen=len({r["replica_pid"] for r in successful})), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--counts", nargs="+", type=int, default=list(range(1, 11)))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=10)
    args = parser.parse_args()
    if any(n < 1 or n > 10 for n in args.counts) or args.seconds <= 0 or args.repeats < 1:
        parser.error("Require 1–10 workers, positive duration, and at least one repeat")
    args.output.mkdir(parents=True, exist_ok=False)
    video = ROOT / "TrafficCamData/Dataset_A/cam_1.mp4"
    images = load_frames(video)
    manifest = dict(counts=args.counts, repeats=args.repeats, seconds=args.seconds,
                    host=platform.platform(), logical_cpus=psutil.cpu_count(),
                    baseline=json.loads((ROOT / "results/calibration/simulator_parameters.json").read_text()),
                    service_sha256=hashlib.sha256((ROOT / "Rayserve/serve_yolo.py").read_bytes()).hexdigest(),
                    method="One outstanding HTTP request per client; one client per ready replica. "
                           "No frame deadline header. Model and HTTP times are distinct. "
                           "Startup is scaling-request to observed RUNNING (after constructor warmup), 0.1 s polling.")
    write_json(args.output / "manifest.json", manifest)
    deploy(False)
    trials = []
    startups = []
    with (args.output / "requests.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["repeat", "workers", "http_seconds", "model_seconds",
                                                  "completed_in_window", "replica_pid", "error"])
        writer.writeheader()
        try:
            for repeat in range(args.repeats):
                counts = args.counts if repeat % 2 == 0 else list(reversed(args.counts))
                for workers in counts:
                    set_workers(1, DASHBOARD)
                    wait_workers(1)
                    startup = scale_and_measure(workers)
                    startups.append(dict(repeat=repeat, **startup))
                    measure(images, workers, 2)  # Exclude HTTP/thread warmup from measurements.
                    summary, rows = measure(images, workers, args.seconds)
                    summary["repeat"] = repeat
                    summary["cpu_percent_after"] = psutil.cpu_percent(interval=.2)
                    trials.append(summary)
                    writer.writerows(dict(repeat=repeat, workers=workers, **r) for r in rows)
                    file.flush()
                    write_json(args.output / "measurements.json", dict(trials=trials, startups=startups))
                    write_json(args.output / "status.json", dict(stage="profiling", completed=len(trials),
                               total=len(args.counts) * args.repeats, workers=workers))
                    print(f"repeat={repeat} workers={workers} fps={summary['throughput_fps']:.2f} "
                          f"model={summary['model_seconds']['mean']*1000:.1f}ms "
                          f"HTTP={summary['http_seconds']['mean']*1000:.1f}ms "
                          f"scale-ready={startup['settle_seconds']:.2f}s", flush=True)
        finally:
            set_workers(1, DASHBOARD)
            wait_workers(1)
    ready_delays = [v for row in startups for v in row["replica_ready_seconds"]]
    curve = []
    for workers in sorted(args.counts):
        group = [r for r in trials if r["workers"] == workers]
        fps = statistics.mean(r["throughput_fps"] for r in group)
        curve.append(dict(workers=workers, throughput_fps=fps,
                          throughput_std=statistics.stdev(r["throughput_fps"] for r in group) if len(group)>1 else 0,
                          effective_service_seconds=workers / fps,
                          model_seconds_mean=statistics.mean(r["model_seconds"]["mean"] for r in group),
                          http_seconds_mean=statistics.mean(r["http_seconds"]["mean"] for r in group),
                          http_seconds_std=math.sqrt(statistics.mean(r["http_seconds"]["std"]**2 for r in group))))
    write_json(args.output / "summary.json", dict(service_curve=curve,
               startup_seconds=describe(ready_delays), trials=len(trials),
               caution="Effective service includes serving overhead under closed-loop load; "
                       "it is not identical to pure model execution time."))
    write_json(args.output / "status.json", dict(stage="complete", completed=len(trials)))


if __name__ == "__main__":
    main()

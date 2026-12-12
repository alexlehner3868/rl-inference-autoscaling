"""Generate regular workloads from archived shapes and measured Ray Serve capacity.

Run ``python -m workloads.generate``. Reference throughput comes from the measured
six-worker sweep, rather than an assumed fixed FPS per worker.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

DEMAND_UNITS = 6
CAPACITY_REFERENCE_WORKERS = 6
WORKLOAD_COUNTS = {"train": 30, "validation": 20, "test": 10}
OUTPUT_DIR = Path(__file__).resolve().parent


def validate_schedule(schedule):
    decision, duration = schedule["decision_seconds"], schedule["duration_seconds"]
    if any(not math.isfinite(value) or value <= 0
           for value in (decision, duration, schedule["camera_fps"])):
        raise ValueError("Frame rate and times must be positive and finite")
    previous_end = 0
    maximum = schedule["generation_settings"]["max_cameras"]
    for interval in schedule["intervals"]:
        start, end = interval["start_seconds"], interval["end_seconds"]
        if start != previous_end or not start < end <= duration:
            raise ValueError("Intervals must connect without gaps or overlaps")
        ids = interval["camera_ids"]
        if len(ids) > maximum or len(set(ids)) != len(ids):
            raise ValueError("Invalid demand-unit count or duplicate IDs")
        for boundary in (start, end):
            if not math.isclose(boundary / decision, round(boundary / decision), rel_tol=0, abs_tol=1e-9):
                raise ValueError("Changes must occur on decision boundaries")
        previous_end = end
    if previous_end != duration:
        raise ValueError("Intervals must cover the full workload duration")


def demand_signature(schedule):
    points = []
    for interval in schedule["intervals"]:
        count = len(interval["camera_ids"])
        if not points or points[-1][1] != count:
            points.append((interval["start_seconds"], count))
    return json.dumps([schedule["duration_seconds"], schedule["camera_fps"], points])


def generate(output_dir=OUTPUT_DIR):
    from workloads.rescale import regenerate
    return regenerate(output=output_dir)


if __name__ == "__main__":
    from workloads.rescale import main
    main()

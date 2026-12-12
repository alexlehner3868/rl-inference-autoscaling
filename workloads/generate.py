from __future__ import annotations

import argparse
import hashlib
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



ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "archive/old_workloads_20261211"
DEFAULT_CALIBRATION = ROOT.parent / "results/calibration/simulator_parameters.json"


def scale_schedule(source, peak_fps, units=DEMAND_UNITS):
    source_peak = max(len(i["camera_ids"]) for i in source["intervals"])
    if source_peak <= 0 or not math.isfinite(peak_fps) or peak_fps <= 0:
        raise ValueError("Positive source peak and target rate required")
    result = json.loads(json.dumps(source))
    active, next_id, intervals = [], 0, []
    previous_source = set()
    for interval in source["intervals"]:
        original = set(interval["camera_ids"])
        count = math.floor(len(original) * units / source_peak + .5)
        # Retain active identities where possible; preserve complete camera replacements.
        if previous_source and original and not (previous_source & original):
            active = []
        active = active[:count]
        added = count - len(active)
        active.extend(range(next_id, next_id + added))
        next_id += added
        intervals.append(dict(start_seconds=interval["start_seconds"],
                              end_seconds=interval["end_seconds"], camera_ids=active.copy()))
        previous_source = original
    result.update(generator_version=3, load_level="regular", camera_fps=peak_fps / units,
                  generation_settings=dict(min_cameras=0, max_cameras=units,
                      demand_units=units, capacity_reference_workers=CAPACITY_REFERENCE_WORKERS,
                      peak_demand_fps=peak_fps),
                  peak_demand_fps=peak_fps, intervals=intervals,
                  demand_changes=sum(len(a["camera_ids"]) != len(b["camera_ids"])
                                     for a, b in zip(intervals, intervals[1:])),
                  camera_session_changes=sum(a["camera_ids"] != b["camera_ids"]
                                             for a, b in zip(intervals, intervals[1:])),
                  total_camera_sessions=next_id)
    validate_schedule(result)
    return result


def regenerate(source=DEFAULT_SOURCE, output=ROOT, calibration_path=DEFAULT_CALIBRATION, *, write_manifest=False):
    source, output, calibration_path = Path(source), Path(output), Path(calibration_path)
    calibration = json.loads(calibration_path.read_text())
    peak = next(r["measured_throughput_fps"] for r in calibration["service_curve"] if r["workers"] == CAPACITY_REFERENCE_WORKERS)
    records, signatures = [], set()
    prepared = []
    for split, expected in WORKLOAD_COUNTS.items():
        paths = sorted((source / split).glob("*.json"))
        if len(paths) != expected:
            raise ValueError(f"Expected {expected} {split} templates")
        for path in paths:
            original = json.loads(path.read_text())
            scaled = scale_schedule(original, peak)
            signature = json.dumps([(i["start_seconds"], i["end_seconds"], len(i["camera_ids"]))
                                    for i in scaled["intervals"]])
            if signature in signatures:
                raise ValueError("Scaling created duplicate demand timelines across splits")
            signatures.add(signature)
            relative = Path(split) / path.name
            content = json.dumps(scaled, indent=2, allow_nan=False) + "\n"
            prepared.append((output / relative, content))
            records.append(dict(path=str(relative), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                sha256=hashlib.sha256(content.encode()).hexdigest()))
    for path, content in prepared:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    manifest = dict(schema_version=1, source_directory=str(source.resolve().relative_to(ROOT.parent))
                    if source.resolve().is_relative_to(ROOT.parent) else str(source.resolve()),
                    calibration_file=str(calibration_path.resolve().relative_to(ROOT.parent))
                    if calibration_path.resolve().is_relative_to(ROOT.parent) else str(calibration_path.resolve()), capacity_reference_workers=CAPACITY_REFERENCE_WORKERS,
                    peak_demand_fps=peak, demand_units=DEMAND_UNITS, fps_per_unit=peak / DEMAND_UNITS,
                    counts=WORKLOAD_COUNTS, load_level="regular", files=records,
                    method="Each source peak maps to six units; counts use nearest-integer rounding. "
                           "Interval boundaries and split membership are preserved. "
                           "Original workloads remain archived. Some small level changes merge after rounding.")
    if write_manifest:
        (output / "capacity_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Regenerated {len(records)} regular workloads; peak {peak:.3f} fps", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--manifest", action="store_true", help="Also save a provenance manifest")
    args = parser.parse_args()
    regenerate(args.source, args.output, args.calibration, write_manifest=args.manifest)



def generate(output_dir=OUTPUT_DIR):
    return regenerate(output=output_dir)


if __name__ == "__main__":
    main()

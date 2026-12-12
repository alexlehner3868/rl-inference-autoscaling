"""Preserve archived workload timelines while normalizing peak demand to capacity."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from workloads.generate import CAPACITY_REFERENCE_WORKERS, DEMAND_UNITS, WORKLOAD_COUNTS, validate_schedule


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "archive/old_workloads_20261211"
DEFAULT_PROFILE = ROOT.parent / "results/rayserve_calibration/run_20261211_attached"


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


def regenerate(source=DEFAULT_SOURCE, output=ROOT, profile=DEFAULT_PROFILE):
    source, output, profile = Path(source), Path(output), Path(profile)
    summary = json.loads((profile / "summary.json").read_text())
    peak = next(r["throughput_fps"] for r in summary["service_curve"] if r["workers"] == CAPACITY_REFERENCE_WORKERS)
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
                    profile_directory=str(profile.resolve().relative_to(ROOT.parent))
                    if profile.resolve().is_relative_to(ROOT.parent) else str(profile.resolve()), capacity_reference_workers=CAPACITY_REFERENCE_WORKERS,
                    peak_demand_fps=peak, demand_units=DEMAND_UNITS, fps_per_unit=peak / DEMAND_UNITS,
                    counts=WORKLOAD_COUNTS, load_level="regular", files=records,
                    method="Each source peak maps to six units; counts use nearest-integer rounding. "
                           "Interval boundaries and split membership are preserved. "
                           "Original workloads remain archived. Some small level changes merge after rounding.")
    (output / "capacity_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Regenerated {len(records)} regular workloads; peak {peak:.3f} fps", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    args = parser.parse_args()
    regenerate(args.source, args.output, args.profile)


if __name__ == "__main__":
    main()

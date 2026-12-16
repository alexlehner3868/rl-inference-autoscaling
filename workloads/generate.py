import json
from pathlib import Path
import random

MAX_CAMERAS = 6
CAMERA_FPS = 48.8 / MAX_CAMERAS
DECISION_SECONDS = 1.0
DURATION_SECONDS = 300
WORKLOAD_COUNTS = {"train": 30, "validation": 20, "test": 10}
SPLIT_SEEDS = {"train": 1, "validation": 2, "test": 3}
OUTPUT_DIR = Path(__file__).resolve().parent

# Change the demand for a range of decision intervals
def adjust_demand(counts, start, end, cameras):
    for step in range(start, min(end, len(counts))):
        counts[step] = cameras

# Demand patterns are generated as a list of camera counts for each decision interval. 
def multi_burst(rng, steps):
    counts = [rng.randint(0, 1)] * steps
    start = rng.randint(5, 12)
    first = True

    while start < steps - 10:
        width = rng.randint(1, 8)
        height = MAX_CAMERAS if first else rng.randint(3, MAX_CAMERAS)
        adjust_demand(counts, start, start + width, height)
        first = False
        start += width + rng.randint(3, 15)

    return counts

# Flash crowds are periods of high demand that occur in bursts, with a few cameras active at other times.
def flash_crowds(rng, steps):
    counts = [rng.randint(0, 1)] * steps
    start = rng.randint(8, 15)

    while start < steps - 20:
        end = min(start + rng.randint(15, 35), steps - 8)
        adjust_demand(counts, start, end, rng.randint(3, MAX_CAMERAS - 1))
        spike = rng.randint(start + 2, end - 2)
        adjust_demand(counts, spike, min(spike + rng.randint(1, 5), end), MAX_CAMERAS)
        start = end + rng.randint(8, 20)

    return counts

# Ramp with spikes is a gradual increase and decrease in demand, with occasional spikes to maximum demand.
def ramp_with_spikes(rng, steps):
    counts = []
    cameras, direction = 0, 1

    while len(counts) < steps:
        counts.extend([cameras] * rng.randint(5, 12))

        if cameras == MAX_CAMERAS:
            direction = -1
        elif cameras == 0:
            direction = 1
        cameras += direction
    counts = counts[:steps]

    for _ in range(rng.randint(6, 12)):
        start = rng.randint(5, steps - 8)
        adjust_demand(counts, start, start + rng.randint(1, 4), MAX_CAMERAS)

    return counts

# Mass dropoff is a period of high demand followed by a sudden drop to low demand, with a gradual increase back to high demand.
def mass_dropoff(rng, steps):
    counts = []

    while len(counts) < steps:
        counts.extend([MAX_CAMERAS] * rng.randint(12, 25))
        low = rng.randint(0, 1)
        counts.extend([low] * rng.randint(8, 18))

        for cameras in range(low + 1, MAX_CAMERAS + 1):
            counts.extend([cameras] * rng.randint(3, 7))

    return counts[:steps]

# Mixed churn is a random walk of camera counts, with occasional sudden changes to maximum or minimum demand.
def mixed_churn(rng, steps):
    counts = []
    cameras = rng.randint(0, 2)

    while len(counts) < steps:
        event = rng.random()
        if event < 0.2:
            cameras = MAX_CAMERAS
        elif event < 0.4:
            cameras = 0
        else:
            cameras = max(0, min(MAX_CAMERAS, cameras + rng.randint(-3, 3)))
        counts.extend([cameras] * rng.randint(2, 10))

    counts = counts[:steps]
    start = rng.randint(steps // 3, 2 * steps // 3)
    adjust_demand(counts, start, start + rng.randint(2, 6), MAX_CAMERAS)

    return counts


PATTERNS = {"multi_burst": multi_burst, "flash_crowds": flash_crowds, "ramp_with_spikes": ramp_with_spikes, "mass_dropoff": mass_dropoff, "mixed_churn": mixed_churn}

# Generate a schedule of camera counts for each decision interval, with unique IDs for each camera session.
def make_schedule(pattern, seed):
    rng = random.Random(seed)
    counts = PATTERNS[pattern](rng, round(DURATION_SECONDS / DECISION_SECONDS))
    active, next_id, intervals = [], 0, []

    # Cameras that stay active retain their IDs - New sessions get new IDs
    for step, count in enumerate(counts):
        previous_count = len(active)

        if count < len(active):
            active = rng.sample(active, count)
        added = count - len(active)
        active.extend(range(next_id, next_id + added))
        next_id += added

        if pattern == "mixed_churn" and active and count == previous_count and rng.random() < .12:
            replacements = rng.randint(1, max(1, count // 2))
            active = rng.sample(active, count - replacements)
            active.extend(range(next_id, next_id + replacements))
            next_id += replacements
        active.sort()

        # Combine consecutive decisions that have the same active camera sessions.
        if not intervals or active != intervals[-1]["camera_ids"]:
            boundary = round(step * DECISION_SECONDS, 9)

            if intervals:
                intervals[-1]["end_seconds"] = boundary
            intervals.append(dict(start_seconds=boundary, end_seconds=DURATION_SECONDS, camera_ids=active.copy()))

    return dict(generator_version=4, pattern=pattern, seed=seed, load_level="regular",
        camera_fps=CAMERA_FPS, duration_seconds=DURATION_SECONDS, decision_seconds=DECISION_SECONDS,
        generation_settings=dict(min_cameras=0, max_cameras=MAX_CAMERAS),
        peak_demand_fps=max(counts) * CAMERA_FPS,
        demand_changes=sum(a != b for a, b in zip(counts, counts[1:])),
        camera_session_changes=len(intervals) - 1, total_camera_sessions=next_id, intervals=intervals)

# Used to compare demand patterns
def demand_signature(schedule):
    points = []

    for interval in schedule["intervals"]:
        count = len(interval["camera_ids"])

        if not points or points[-1][1] != count:
            points.append((interval["start_seconds"], count))

    return json.dumps([schedule["duration_seconds"], schedule["camera_fps"], points])


def generate(output_dir=OUTPUT_DIR):
    output_dir = Path(output_dir)
    schedules = {}

    for split, total in WORKLOAD_COUNTS.items():
        (output_dir / split).mkdir(parents=True, exist_ok=True)

        # Each split, pattern, and variation gets a repeatable random seed
        for pattern_index, pattern in enumerate(PATTERNS):
            for variation in range(total // len(PATTERNS)):
                seed = SPLIT_SEEDS[split] + pattern_index * 10_000 + variation * 1_000
                name = f"{pattern}_{variation + 1:02d}"
                schedule = make_schedule(pattern, seed)
                schedule.update(name=name, split=split)
                relative = f"{split}/{name}.json"
                (output_dir / relative).write_text(json.dumps(schedule, indent=2) + "\n")
                schedules[relative] = schedule
        print(f"{split}: {total} workloads")
    return schedules


if __name__ == "__main__":
    generate()

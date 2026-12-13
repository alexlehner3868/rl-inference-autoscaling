import json
from collections import Counter

import pytest

from workloads.generate import CAMERA_FPS, MAX_CAMERAS, WORKLOAD_COUNTS, generate, demand_signature


def test_direct_generation_is_reproducible_and_keeps_splits_separate(tmp_path):
    first = generate(tmp_path / "first")
    second = generate(tmp_path / "second")
    assert first == second
    assert len(first) == 60
    signatures = set()
    for split, total in WORKLOAD_COUNTS.items():
        files = sorted((tmp_path / "first" / split).glob("*.json"))
        assert len(files) == total
        patterns = Counter()
        for path in files:
            relative = path.relative_to(tmp_path / "first")
            assert path.read_bytes() == (tmp_path / "second" / relative).read_bytes()
            schedule = json.loads(path.read_text())
            assert schedule["split"] == split
            assert schedule["load_level"] == "regular"
            patterns[schedule["pattern"]] += 1
            signature = demand_signature(schedule)
            assert signature not in signatures
            signatures.add(signature)
        assert len(patterns) == 5
        assert set(patterns.values()) == {total // 5}


def test_generated_schedules_cover_time_and_preserve_camera_sessions(tmp_path):
    for schedule in generate(tmp_path).values():
        previous_end, previous_ids, ended_ids = 0, set(), set()
        for interval in schedule["intervals"]:
            start, end = interval["start_seconds"], interval["end_seconds"]
            assert start == previous_end
            assert start < end <= schedule["duration_seconds"]
            assert start % schedule["decision_seconds"] == 0
            assert end % schedule["decision_seconds"] == 0
            ids = set(interval["camera_ids"])
            assert len(ids) == len(interval["camera_ids"]) <= MAX_CAMERAS
            assert all(type(camera) is int and camera >= 0 for camera in ids)
            assert not ids & ended_ids
            ended_ids.update(previous_ids - ids)
            previous_end, previous_ids = end, ids
        assert previous_end == schedule["duration_seconds"]
        assert schedule["peak_demand_fps"] == pytest.approx(MAX_CAMERAS * CAMERA_FPS)

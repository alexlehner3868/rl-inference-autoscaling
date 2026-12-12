import json

import pytest

from workloads.rescale import DEFAULT_SOURCE, ROOT, scale_schedule


def test_rescaling_preserves_boundaries_and_bounds_each_source_shape():
    for path in DEFAULT_SOURCE.glob("*/*.json"):
        source = json.loads(path.read_text())
        scaled = scale_schedule(source, 48.8)
        assert scaled["load_level"] == "regular"
        assert scaled["camera_fps"] == pytest.approx(48.8 / 6)
        assert max(len(i["camera_ids"]) for i in scaled["intervals"]) == 6
        assert [(i["start_seconds"], i["end_seconds"]) for i in scaled["intervals"]] == [
            (i["start_seconds"], i["end_seconds"]) for i in source["intervals"]]
        peak = max(len(i["camera_ids"]) for i in source["intervals"])
        for old, new in zip(source["intervals"], scaled["intervals"]):
            assert abs(len(new["camera_ids"]) - len(old["camera_ids"]) * 6 / peak) <= .5
            if not old["camera_ids"]:
                assert not new["camera_ids"]


def test_active_workloads_match_the_capacity_manifest():
    import hashlib
    manifest = json.loads((ROOT / "capacity_manifest.json").read_text())
    assert manifest["counts"] == {"train": 30, "validation": 20, "test": 10}
    for record in manifest["files"]:
        path = ROOT / record["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
        schedule = json.loads(path.read_text())
        assert schedule["load_level"] == "regular"
        assert schedule["peak_demand_fps"] == pytest.approx(48.8)

import json
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent.parent
profile = root / "results/rayserve_calibration/local_profile"
calibration_file = root / "results/calibration/simulator_parameters.json"
# Load the measured performance of the computer
summary = json.loads((profile / "summary.json").read_text())
calibration = json.loads(calibration_file.read_text())
service_curve = []
# Get the measured service time for each worker count
for row in summary["service_curve"]:

    service_curve.append({"workers": row["workers"], "mean_seconds": row["effective_service_seconds"],
        "std_seconds": row["http_seconds_std"],
        "measured_throughput_fps": row["throughput_fps"]})

# Update the simulator with the new measurements
calibration["service_curve"] = service_curve
calibration["service_time_mean_seconds"] = service_curve[0]["mean_seconds"]
calibration["service_time_std_seconds"] = service_curve[0]["std_seconds"]
calibration["startup_mean_seconds"] = summary["startup_seconds"]["mean"]
calibration["startup_time_std_seconds"] = summary["startup_seconds"]["std"]
calibration["profile_directory"] = str(profile.relative_to(root))
calibration["measurement_sha256"] = hashlib.sha256((profile / "measurements.json").read_bytes()).hexdigest()

# Save the updated calibration
calibration_file.write_text(json.dumps(calibration, indent=2))
# Get the measured throughput with six workers
for row in service_curve:
    if row["workers"] == 6:
        peak_fps = row["measured_throughput_fps"]

# Divide the maximum throughput between six cameras
camera_fps = peak_fps / 6

# Update the workloads for the current computer
for split in ["train", "validation", "test"]:
    folder = root / "workloads" / split
    for file in folder.glob("*.json"):
        workload = json.loads(file.read_text())
        workload["camera_fps"] = camera_fps
        workload["generation_settings"]["peak_demand_fps"] = peak_fps
        max_cameras = max(len(interval["camera_ids"]) for interval in workload["intervals"])
        workload["peak_demand_fps"] = max_cameras * camera_fps
        file.write_text(json.dumps(workload, indent=2))

print("Maximum throughput:", peak_fps)
print("FPS per camera:", camera_fps)
print("Calibration complete")
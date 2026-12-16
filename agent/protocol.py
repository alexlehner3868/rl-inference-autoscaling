# a Shared calibration file is used to ensure that the same environment parameters are used across different runs and agents. 
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_FILE = ROOT / "results/calibration/simulator_parameters.json"

def load_shared_calibration(path=CALIBRATION_FILE):
    return json.loads(Path(path).read_text())

def environment_metadata(env):
    env = env.unwrapped
    calibration = env.calibration
    return dict(calibration=calibration,
                calibration_sha256=hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest(),
                protocol=calibration.get("protocol", "legacy"),
                min_workers=env.min_workers, max_workers=env.max_workers,
                initial_workers=env.initial_workers,
                action_mode=("target_0_to_max" if env.min_workers == 0 else "target_1_to_10")
                            if env.target_actions else "delta_3",
                normalized_observation=env.normalized_observation,
                service_noise_std_ms=env.service_time_std_seconds * 1000,
                startup_noise_std_seconds=env.startup_time_std_seconds)

# train quadratic dqn model and save it to the output path, along with metadata
import csv
import json
from agent.protocol import ROOT

# Compatibility exports for the historical reporting module.
RETAINED_RESULTS = ROOT / "results/archive/old_workloads_20261211/quadratic_dqn/20261207"
CASES = ("mass_dropoff_01", "mixed_churn_04")
METRICS = ("on_time_percentage", "worker_seconds", "total_reward", "scaling_changes")

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")

def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)

if __name__ == "__main__":
    from agent.train_capacity_models import main
    main(default_model="quadratic")

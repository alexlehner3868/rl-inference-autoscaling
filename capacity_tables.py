import argparse
import csv
import json
from pathlib import Path

METHODS = {"vanilla": "Vanilla DQN", "nstep": "N-step DQN",
    "dueling": "Dueling DQN", "dueling_nstep": "Dueling N-step DQN",
    "dueling_cooldown": "Dueling DQN with cooldown", "two_dqn": "Two-DQN",
    "quadratic": "Quadratic DQN", "ppo": "PPO", "ddpg": "DDPG",
    "fixed": "Fixed", "queue": "Queue threshold", "predictive": "Predictive",
    "ray_auto": "Ray Serve autoscaler"}

def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))

def write_table(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Method", "On time (%)", "Mean worker-seconds per workload"])
        for name, label in METHODS.items():
            if name in rows:
                row = rows[name]
                writer.writerow([label, f"{float(row['on_time_percentage']):.3f}", f"{float(row['mean_worker_seconds']):.2f}"])
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, help="Simulator multiseed_runs.csv")
    parser.add_argument("--test", type=Path, nargs="+", help="Ray Serve overall.csv file(s)")
    parser.add_argument("--output", type=Path, default=Path("results/tables"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    # Use the checkpoint already selected for each model.
    if args.validation:
        selected = json.loads(args.validation.with_name("selected_models.json").read_text())
        runs = {(r["model"], int(r["seed"])): r for r in read_csv(args.validation)}
        rows = {m["model"]: runs[m["model"], m["seed"]] for m in selected["models"]}
        write_table(args.output / "validation_simulator.csv", rows)

    # Ray Serve already combines frames and averages worker-seconds over workloads.
    if args.test:
        rows = {}
        for path in args.test:
            for row in read_csv(path):
                if row["split"] == "test" and row["complete"] == "True":
                    rows[row["method"]] = row
        write_table(args.output / "test_rayserve.csv", rows)


if __name__ == "__main__":
    main()

import argparse
import csv
import hashlib
import json
from pathlib import Path
from agent.protocol import ROOT, load_shared_calibration
from agent.train_capacity_models import MODELS
SEEDS = (0, 1, 2)



# Collect validation results for every model and training seed
def collect_runs(folder):
    results = []
    workloads = sorted(p.stem for p in (ROOT / "workloads/validation").glob("*.json"))
    for model in MODELS:
        for seed in SEEDS:
            path = folder / f"{model}_seed{seed}"
            # Read the 20 validation workloads
            with open(path / "validation.csv") as file:
                data = {row["workload"]: row for row in csv.DictReader(file)}
            rows = [data[name] for name in workloads]
            # Calculate the combined validation results
            arrived = sum(int(row["arrived"]) for row in rows)
            on_time = sum(int(row["on_time"]) for row in rows)
            reward = sum(float(row["total_reward"]) for row in rows)
            worker_seconds = sum(float(row["worker_seconds"]) for row in rows)

            results.append({"model": model,
                "seed": seed,
                "on_time_percentage": 100 * on_time / arrived,
                "mean_worker_seconds": worker_seconds / len(rows),
                "total_validation_reward": reward,
                "model_path": str((path / "model.zip").relative_to(ROOT))})

    # Save the results for all 27 training runs
    with open(folder / "multiseed_runs.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)


# best seed validation reward, ties broken by lower seed
def best_seed(rows):
    return max(rows, key=lambda r: (float(r["total_validation_reward"]), -int(r["seed"])))

def select(runs_path, output):
    rows = list(csv.DictReader(Path(runs_path).open()))
    calibration = load_shared_calibration()
    digest = hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest()
    selected = []
    for name in MODELS:
        group = [r for r in rows if r["model"] == name]
        best = best_seed(group)
        path = ROOT / best["model_path"]
        selected.append(dict(model=name, seed=int(best["seed"]), model_path=best["model_path"],
                             model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             simulator_validation_reward=float(best["total_validation_reward"]),
                             simulator_validation_on_time_percentage=float(best["on_time_percentage"])))
    result = dict(selection="Highest total reward over the 20 simulator validation workloads; "
                            "ties choose the lower training seed.", test_used_for_selection=False,
                  calibration_sha256=digest, models=selected)
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=ROOT / "results/capacity6/multiseed_runs.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/capacity6/selected_models.json")
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args()

    if args.folder is None:
        print(json.dumps(select(args.runs, args.output), indent=2))
        return
    folder = args.folder.resolve()
    # Collect validation results from all models
    collect_runs(folder)
    # Select the best checkpoint for each model
    results = select(folder / "multiseed_runs.csv", folder / "selected_models.json")
    # Display the selected checkpoints
    for row in results["models"]:
        print(f"{row['model']} - Seed {row['seed']} - Reward {row['simulator_validation_reward']:.2f}")

if __name__ == "__main__":
    main()

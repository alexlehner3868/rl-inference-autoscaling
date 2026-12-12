"""Select one training seed per model using simulator validation reward only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from agent.protocol import ROOT, load_shared_calibration

MODELS = ("vanilla", "nstep", "dueling_cooldown", "two_dqn", "quadratic")


def best_seed(rows):
    return max(rows, key=lambda r: (float(r["total_validation_reward"]), -int(r["seed"])))


def select(runs_path, output):
    rows = list(csv.DictReader(Path(runs_path).open()))
    calibration = load_shared_calibration()
    digest = hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest()
    selected = []
    for name in MODELS:
        group = [r for r in rows if r["model"] == name]
        if len(group) != 3 or sorted(int(r["seed"]) for r in group) != [0, 1, 2]:
            raise ValueError(f"Expected all three completed training seeds for {name}")
        for row in group:
            path = ROOT / row["model_path"]
            metadata = json.loads(path.with_suffix(".json").read_text())
            if metadata['seed'] != int(row['seed']) or metadata['variant'] != name:
                raise ValueError(f"Model or seed labels differ for {path}")
            if metadata["calibration_sha256"] != digest:
                raise ValueError(f"Calibration differs for {path}")
            if (metadata["min_workers"], metadata["max_workers"], metadata["initial_workers"]) != (0, 6, 1):
                raise ValueError(f"Worker settings differ for {path}")
            validation = list(csv.DictReader((path.parent / "validation.csv").open()))
            expected = {p.stem for p in (ROOT / 'workloads/validation').glob('*.json')}
            if len(validation) != 20 or {r['workload'] for r in validation} != expected or abs(sum(float(r["total_reward"]) for r in validation)
                                            - float(row["total_validation_reward"])) > 1e-6:
                raise ValueError(f"Validation reward does not match {path}")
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "results/capacity6/multiseed_runs.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/capacity6/selected_models.json")
    args = parser.parse_args()
    print(json.dumps(select(args.runs, args.output), indent=2))


if __name__ == "__main__":
    main()

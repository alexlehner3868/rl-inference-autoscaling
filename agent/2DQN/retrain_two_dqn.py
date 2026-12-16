from datetime import datetime
from contextlib import redirect_stdout
from importlib import import_module
import json
from statistics import mean, stdev
import matplotlib
import numpy as np
import torch
from stable_baselines3 import DQN
from Simulator.predictive_baseline import write_csv
from Simulator.Simulator_queue import SimulatorConfig
from agent.evaluate_dqn import evaluate_workload
from agent.train_dqn import ROOT, load_calibration, load_workloads
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SEEDS = (0, 1, 2)
TOTAL_STEPS = 61_440
REWARD = dict(on_time_reward=1.0, failed_frame_penalty=2.0, worker_cost=1.0, scaling_penalty=0.25)
NORMALIZE_OBSERVATION = True
TARGET_ACTIONS = True
SERVICE_NOISE_STD_MS = load_calibration()["service_time_std_seconds"] * 1000
train_two_dqn = import_module("agent.2DQN.train_two_dqn").train_two_dqn

# evaluate a trained model on the validation workloads and return a summary of the results
def evaluate(model, output=None, controller="two_dqn"):
    rows, latencies = [], []
    calibration = load_calibration()
    for workload in load_workloads("validation"):
        row = evaluate_workload(model, workload, calibration, output=output, controller=controller,
                                normalize_observation=NORMALIZE_OBSERVATION,
                                target_actions=TARGET_ACTIONS,
                                service_noise_std_ms=SERVICE_NOISE_STD_MS)
        latencies.extend(row.pop("latencies"))
        rows.append(row)

    arrived = sum(row["arrived"] for row in rows)
    worker_seconds = sum(row["worker_seconds"] for row in rows)
    duration = sum(row["duration_seconds"] for row in rows)
    on_time = sum(row["on_time"] for row in rows)
    summary = {
        "workloads": len(rows), "arrived": arrived, "on_time": on_time,
        "on_time_percentage": 100 * on_time / arrived if arrived else 0,
        "total_reward": sum(row["total_reward"] for row in rows),
        "worker_seconds": worker_seconds, "average_workers": worker_seconds / duration if duration else 0,
        "peak_workers": max(row["peak_workers"] for row in rows),
        "late": sum(row["late"] for row in rows),
        "dropped_frames": sum(row["dropped_deadline"] + row["dropped_full"] for row in rows),
        "unfinished_frames": sum(row["unfinished_frames"] for row in rows),
        "scaling_changes": sum(row["scaling_changes"] for row in rows),
        "p95_latency_seconds": float(np.percentile(latencies, 95)) if latencies else None}
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "comparison.csv", rows)
        (output / "overall.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary, rows

# Train a single model for one seed and evaluate it on the validation workloads.
def train_model(task):
    output, seed = task
    torch.set_num_threads(1)
    name = f"two_dqn_seed{seed}"
    model_path = output / "models" / f"{name}.zip"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with (output / f"{name}.log").open("w") as log, redirect_stdout(log):
        train_two_dqn(TOTAL_STEPS, seed, model_path, worker_cost=REWARD["worker_cost"],
                      normalize_observation=NORMALIZE_OBSERVATION, target_actions=TARGET_ACTIONS,
                      service_noise_std_ms=SERVICE_NOISE_STD_MS)

    model = DQN.load(model_path)
    actual_steps = model.num_timesteps * 2
    metadata_path = model_path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text())
    calibration = load_calibration()
    limits = calibration["worker_limits"]
    simulator_configuration = {**vars(SimulatorConfig()), "initial_workers": limits["initial"],
                               "min_serving_workers": limits["min"], "max_workers": limits["max"],
                               "service_seconds": calibration["service_time_mean_seconds"],
                               "service_time_std_seconds": SERVICE_NOISE_STD_MS / 1000,
                               "startup_seconds": calibration["startup_mean_seconds"],
                               "startup_time_std_seconds": calibration["startup_time_std_seconds"]}
    metadata.update(method="two_dqn", seed=seed, total_timesteps=actual_steps, reward=REWARD,
                    max_workers=limits["max"], simulator_configuration=simulator_configuration)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")

    summary, rows = evaluate(model)
    result = dict(method="two_dqn", seed=seed, model_path=str(model_path.relative_to(ROOT)), **summary)
    folder = output / "validation" / name
    folder.mkdir(parents=True)
    write_csv(folder / "comparison.csv", rows)
    (folder / "overall.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    output = ROOT / "results" / "two_dqn_tuning" / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    settings = {"seeds": SEEDS, "total_steps_per_seed": TOTAL_STEPS,
        "steps_per_network": TOTAL_STEPS // 2, "reward": REWARD,
        "simulator_configuration": vars(SimulatorConfig()), "calibration": load_calibration(),
        "normalized_observation": NORMALIZE_OBSERVATION, "target_actions": TARGET_ACTIONS,
        "service_noise_std_ms": SERVICE_NOISE_STD_MS,
        "training_split": "train", "selection_split": "validation"}
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Training seeds {SEEDS}. Results: {output}", flush=True)
    results = []
    # Train and evaluate one seed.
    for seed in SEEDS:
        result = train_model((output, seed))
        results.append(result)
        results.sort(key=lambda row: row["seed"])
        # save results to CSV and print summary for this seed
        write_csv(output / "comparison.csv", results)
        print(f"Seed {result['seed']}: {result['on_time_percentage']:.2f}% on time, "
              f"reward {result['total_reward']:,.2f}, peak workers {result['peak_workers']}", flush=True)
    aggregate = {"seeds": len(results)}
    # aggregate results across seeds and save summary JSON and best model
    for metric in ("total_reward", "on_time_percentage", "worker_seconds", "peak_workers"):
        values = [row[metric] for row in results]
        aggregate[metric + "_mean"] = mean(values)
        aggregate[metric + "_std"] = stdev(values)
    (output / "seed_summary.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    # save best model and evaluate it on the validation set
    best = max(results, key=lambda row: (row["total_reward"], -row["seed"]))
    (output / "best_model.json").write_text(json.dumps(best, indent=2) + "\n")

    model = DQN.load(ROOT / best["model_path"])
    evaluate(model, output=output / "selected", controller=f"two_dqn_seed{best['seed']}")
    # plot results across seeds
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, metric, title in zip(axes, ("total_reward", "on_time_percentage", "worker_seconds"),
                                 ("Validation reward", "Frames on time (%)", "Worker-seconds")):
        ax.bar([str(row["seed"]) for row in results], [row[metric] for row in results])
        ax.set(title=title, xlabel="Training seed")
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "seed_comparison.png", dpi=160)
    plt.close(fig)
    print(f"Best checkpoint: {best['model_path']}", flush=True)


if __name__ == "__main__":
    main()

"""Train three current 2DQN seeds and select a checkpoint by validation reward."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
from multiprocessing import get_context
from statistics import mean, stdev

import matplotlib
from stable_baselines3 import DQN

from Simulator.predictive_baseline import write_csv
from Simulator.Simulator_queue import SimulatorConfig
from agent.retrain_all import (
    NORMALIZE_OBSERVATION, REWARD, SERVICE_NOISE_STD_MS, TARGET_ACTIONS,
    TOTAL_STEPS, evaluate, train_model,
)
from agent.train_dqn import ROOT, load_calibration

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SEEDS = (0, 1, 2)


def main():
    output = ROOT / "results" / "two_dqn_tuning" / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    settings = {
        "seeds": SEEDS, "total_steps_per_seed": TOTAL_STEPS,
        "steps_per_network": TOTAL_STEPS // 2, "reward": REWARD,
        "simulator_configuration": vars(SimulatorConfig()), "calibration": load_calibration(),
        "normalized_observation": NORMALIZE_OBSERVATION, "target_actions": TARGET_ACTIONS,
        "service_noise_std_ms": SERVICE_NOISE_STD_MS,
        "training_split": "train", "selection_split": "validation",
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Training seeds {SEEDS}. Results: {output}", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        futures = [pool.submit(train_model, (output, "two_dqn", seed)) for seed in SEEDS]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            results.sort(key=lambda row: row["seed"])
            write_csv(output / "comparison.csv", results)
            print(f"Seed {result['seed']}: {result['on_time_percentage']:.2f}% on time, "
                  f"reward {result['total_reward']:,.2f}, peak workers {result['peak_workers']}", flush=True)
    aggregate = {"seeds": len(results)}
    for metric in ("total_reward", "on_time_percentage", "worker_seconds", "peak_workers"):
        values = [row[metric] for row in results]
        aggregate[metric + "_mean"] = mean(values)
        aggregate[metric + "_std"] = stdev(values)
    (output / "seed_summary.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    best = max(results, key=lambda row: (row["total_reward"], -row["seed"]))
    (output / "best_model.json").write_text(json.dumps(best, indent=2) + "\n")
    model = DQN.load(ROOT / best["model_path"])
    evaluate(model, output=output / "selected", controller=f"two_dqn_seed{best['seed']}")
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

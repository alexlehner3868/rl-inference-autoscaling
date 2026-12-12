"""Train a DQN variant with a separately saved, measured Ray Serve timing model."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
import torch

from Simulator.Simulator_queue import Simulator
from agent.dqn_env import InferenceScalingEnv
from agent.evaluate_dqn import evaluate_workload
from agent.train_dqn import load_workloads


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def measured_calibration(profile):
    measurements = json.loads((profile / "measurements.json").read_text())
    manifest = json.loads((profile / "manifest.json").read_text())
    trials = measurements["trials"]
    if len(trials) != len(manifest["counts"]) * manifest["repeats"]:
        raise ValueError("Timing sweep is incomplete")
    curve = []
    for n in sorted(manifest["counts"]):
        group = [r for r in trials if r["workers"] == n]
        if len(group) != manifest["repeats"]:
            raise ValueError(f"Missing repeat for {n} workers")
        fps = statistics.mean(r["throughput_fps"] for r in group)
        curve.append(dict(workers=n, mean_seconds=n / fps,
                          std_seconds=math.sqrt(statistics.mean(r["http_seconds"]["std"]**2 for r in group)),
                          measured_throughput_fps=fps))
    if [r["workers"] for r in curve] != list(range(1, 11)):
        raise ValueError("Training requires a complete 1–10 worker timing sweep")
    starts = [v for r in measurements["startups"] for v in r["replica_ready_seconds"]]
    return dict(schema_version=3, service_time_mean_seconds=curve[0]["mean_seconds"],
                service_time_std_seconds=curve[0]["std_seconds"],
                startup_mean_seconds=statistics.mean(starts),
                startup_time_std_seconds=statistics.stdev(starts),
                service_curve=curve, profile_directory=str(profile.resolve()),
                measurement_sha256=hashlib.sha256((profile / "measurements.json").read_bytes()).hexdigest(),
                timing_model="Service is sampled at dispatch using the estimated concurrent busy count. "
                             "HTTP effective service includes deployed serving overhead. Startup is pooled "
                             "scale-request-to-ready latency; it is not just model loading. "
                             "In-flight frame durations are not rescaled when contention changes.")


class MeasuredSimulator(Simulator):
    def __init__(self, config, seed, service_curve):
        self.service_curve = {int(r["workers"]): r for r in service_curve}
        super().__init__(config, seed=seed)

    def _sample_service_ticks(self):
        # Arrival records reserve a placeholder; actual service is sampled at dispatch.
        return 1

    def _service_ticks_for_dispatch(self, frame):
        ready = sum(w["ready_at"] <= self.tick for w in self.workers)
        assigned = sum(w["frame"] is not None for w in self.workers)
        concurrency = max(1, min(ready, assigned + len(self.queue), 10))
        settings = self.service_curve[concurrency]
        seconds = self.random.gauss(settings["mean_seconds"], settings["std_seconds"])
        return max(1, round(seconds / self.config.tick_seconds))


class MeasuredScalingEnv(InferenceScalingEnv):
    def __init__(self, workloads, calibration, **kwargs):
        kwargs["service_time_std_seconds"] = calibration["service_time_std_seconds"]
        kwargs["startup_time_std_seconds"] = calibration["startup_time_std_seconds"]
        super().__init__(workloads, calibration, **kwargs)

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        original = self.simulator
        self.simulator = MeasuredSimulator(original.config, original.seed, self.calibration["service_curve"])
        return self._get_observation(), info


class Progress(BaseCallback):
    def __init__(self, output):
        super().__init__()
        self.output = output

    def _on_step(self):
        if self.num_timesteps % 2048 == 0:
            write_json(self.output / "status.json", dict(stage="training", steps=self.num_timesteps,
                       total=self.model._total_timesteps))
            print(f"Training {self.num_timesteps}/{self.model._total_timesteps}", flush=True)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=61440)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--variant", choices=("vanilla", "nstep"), default="nstep")
    parser.add_argument("--min-workers", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=10)
    parser.add_argument("--initial-workers", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    calibration = measured_calibration(args.profile)
    write_json(args.output / "simulator_parameters.json", calibration)
    env = MeasuredScalingEnv(load_workloads("train"), calibration,
                             normalized_observation=True, target_actions=True,
                             min_workers=args.min_workers, max_workers=args.max_workers,
                             initial_workers=args.initial_workers)
    source_checkpoint = f"archive/old_workloads_20261211/results/models/updated_dqn/{args.variant}_seed1.zip"
    original = DQN.load(ROOT / source_checkpoint, device="cpu")
    # Start fresh with the original optimizer/network hyperparameters. Workloads,
    # timings and the requested action range are recorded as experimental changes.
    parameters = {k: getattr(original, k) for k in (
        "learning_rate", "batch_size", "gamma", "learning_starts", "buffer_size",
        "target_update_interval", "gradient_steps", "exploration_fraction", "exploration_final_eps")}
    parameters["train_freq"] = original.train_freq.frequency
    parameters["policy_kwargs"] = original.policy_kwargs
    n_steps = 1 if args.variant == "vanilla" else 3
    model = DQN("MlpPolicy", env, n_steps=n_steps, seed=args.seed, verbose=0, device="cpu", **parameters)
    if model.n_steps != n_steps or (n_steps > 1 and model.replay_buffer.n_steps != n_steps):
        raise ValueError("Replay return length differs from requested variant")
    workload_hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for split in ("train", "validation")
                       for path in sorted((ROOT / "workloads" / split).glob("*.json"))}
    write_json(args.output / "experiment.json", dict(algorithm="Vanilla DQN" if n_steps == 1 else "3-step DQN", n_steps=n_steps,
               seed=args.seed, timesteps=args.steps, parameters=parameters,
               source_checkpoint=source_checkpoint, workload_sha256=workload_hashes,
               min_workers=args.min_workers, max_workers=args.max_workers,
               initial_workers=args.initial_workers,
               training_split="train", validation_split="validation",
               calibration=calibration, test_used_for_selection=False,
               scope="Single-seed experiment; not a claim of general algorithm superiority."))
    model.learn(args.steps, callback=Progress(args.output))
    model_path = args.output / f"{args.variant}_recalibrated.zip"
    model.save(model_path)
    write_json(model_path.with_suffix(".json"), dict(variant=f"{args.variant}_recalibrated", n_steps=n_steps,
               timesteps=model.num_timesteps, seed=args.seed, max_workers=args.max_workers,
               min_workers=args.min_workers, initial_workers=args.initial_workers,
               action_mode="target_0_to_max" if args.min_workers == 0 else "target_1_to_10", normalized_observation=True,
               on_time_reward=1, failed_frame_penalty=2, worker_cost=1, scaling_penalty=.25,
               service_noise_std_ms=calibration["service_time_std_seconds"] * 1000,
               startup_noise_std_seconds=calibration["startup_time_std_seconds"],
               calibration_file=str((args.output / "simulator_parameters.json").resolve().relative_to(ROOT))
                    if args.output.resolve().is_relative_to(ROOT) else str((args.output / "simulator_parameters.json").resolve()),
               simulator_class="agent.recalibrate_nstep.MeasuredScalingEnv"))
    rows = []
    for index, workload in enumerate(load_workloads("validation")):
        result = evaluate_workload(model, workload, calibration, controller="nstep_recalibrated",
                                   normalize_observation=True, target_actions=True,
                                   initial_workers=args.initial_workers, min_workers=args.min_workers,
                                   max_workers=args.max_workers,
                                   evaluation_seed=10000 + index, env_class=MeasuredScalingEnv)
        result.pop("latencies")
        rows.append(result)
        print(f"Validation {index+1}/20: {workload['name']} {result['on_time_percentage']:.2f}%", flush=True)
        write_json(args.output / "status.json", dict(stage="validation", completed=len(rows), total=20))
    with (args.output / "validation.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    write_json(args.output / "validation_summary.json", dict(workloads=len(rows),
               on_time_percentage=100 * sum(r["on_time"] for r in rows) / sum(r["arrived"] for r in rows),
               worker_seconds=sum(r["worker_seconds"] for r in rows)))
    env.close()
    write_json(args.output / "status.json", dict(stage="complete", model=str(model_path)))
    print(f"Model ready: {model_path}", flush=True)


if __name__ == "__main__":
    main()

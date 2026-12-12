"""Train any controller against the same measured calibration and 0–6 protocol."""
from __future__ import annotations

import argparse
import csv
import hashlib
from importlib import import_module
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import DDPG, DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise
import torch

from agent.dqn_env import InferenceScalingEnv
from agent.double_dqn import DoubleDQN
from agent.dueling_dqn import DuelingDQNPolicy
from agent.protocol import CALIBRATION_FILE, ROOT, environment_metadata, load_shared_calibration
from agent.quadratic_dqn import QuadraticDQNPolicy
from agent.scaling_memory_env import ScalingMemoryEnv
from agent.train_ddpg import ContinuousTargetEnv
from agent.train_dqn import load_workloads

MODELS = ("vanilla", "nstep", "dueling", "dueling_nstep", "dueling_cooldown",
          "two_dqn", "quadratic", "ppo", "ddpg")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def make_capacity_env(name, workloads, calibration):
    settings = dict(workloads=workloads, calibration=calibration,
                    normalized_observation=True, target_actions=True,
                    scaling_cooldown_seconds=3 if name in ("quadratic", "dueling_cooldown") else 0)
    cls = ScalingMemoryEnv if name == "quadratic" else InferenceScalingEnv
    if name == "quadratic":
        settings["training_reward_scale"] = .02
    env = cls(**settings)
    return ContinuousTargetEnv(env) if name == "ddpg" else env


def build_model(name, env, seed, *, learning_starts=1000, rollout_steps=1024):
    if name == "ppo":
        return PPO("MlpPolicy", env, learning_rate=.0003, n_steps=rollout_steps, batch_size=min(64, rollout_steps),
                   n_epochs=10, gamma=.99, gae_lambda=.95, clip_range=.2, seed=seed,
                   verbose=0, device="cpu")
    if name == "ddpg":
        return DDPG("MlpPolicy", env, learning_rate=.001, buffer_size=50000,
                    learning_starts=learning_starts, batch_size=256, tau=.005, gamma=.99,
                    train_freq=1, gradient_steps=1,
                    action_noise=NormalActionNoise(np.zeros(1), np.full(1, .2)),
                    seed=seed, verbose=0, device="cpu")
    if name == "two_dqn":
        raise ValueError("Two-DQN uses the paired-network training loop")
    settings = dict(learning_rate=.0001, buffer_size=50000, learning_starts=learning_starts,
                    batch_size=64, gamma=.99, target_update_interval=10000,
                    exploration_fraction=.1, exploration_final_eps=.05,
                    n_steps=3 if name in ("nstep", "dueling_nstep") else 1)
    policy = DuelingDQNPolicy if name.startswith("dueling") else "MlpPolicy"
    algorithm = DQN
    if name == "quadratic":
        policy, algorithm = QuadraticDQNPolicy, DoubleDQN
        settings.update(learning_rate=.0003, gamma=.97, n_steps=5, batch_size=128,
                        target_update_interval=250, exploration_fraction=.5,
                        exploration_final_eps=.1, policy_kwargs=dict(net_arch=[128, 128],
                        worker_target_min=env.unwrapped.min_workers))
    return algorithm(policy, env, seed=seed, verbose=0, device="cpu", **settings)


class Progress(BaseCallback):
    def __init__(self, output):
        super().__init__()
        self.output = output

    def _on_step(self):
        if self.num_timesteps % 2048 == 0:
            write_json(self.output / "status.json", dict(stage="training", steps=self.num_timesteps,
                       target=self.model._total_timesteps))
            print(f"Training {self.num_timesteps}/{self.model._total_timesteps}", flush=True)
        return True


def train(name, output, *, steps=61440, seed=1):
    torch.set_num_threads(1)
    calibration = load_shared_calibration()
    if calibration.get("worker_limits") != dict(min=0, max=6, initial=1):
        raise ValueError("Shared capacity protocol must specify one initially ready worker and targets 0–6")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "simulator_parameters.json", calibration)
    train_workloads = load_workloads("train")
    env = make_capacity_env(name, train_workloads, calibration)
    metadata = environment_metadata(env)
    write_json(output / "experiment.json", dict(model=name, seed=seed, steps=steps,
               calibration_file=str(CALIBRATION_FILE.relative_to(ROOT)), **metadata,
               training_workloads={w["name"]: hashlib.sha256(json.dumps(w, sort_keys=True).encode()).hexdigest()
                                   for w in train_workloads}, test_used_for_selection=False))
    path = output / "model.zip"
    try:
        if name == "two_dqn":
            paired_train = import_module("agent.2DQN.train_two_dqn").train_two_dqn
            paired_train(steps, seed, path, normalize_observation=True, target_actions=True)
            model = DQN.load(path, device="cpu")
        else:
            model = build_model(name, env, seed)
            model.learn(steps, callback=Progress(output))
            model.save(path)
        metadata.update(variant=name, algorithm="DDPG" if name == "ddpg" else "PPO" if name == "ppo" else "DQN",
                        timesteps=model.num_timesteps * (2 if name == "two_dqn" else 1), seed=seed,
                        n_steps=getattr(model, "n_steps", 1),
                        scaling_cooldown_seconds=env.unwrapped.scaling_cooldown_seconds,
                        training_reward_scale=.02 if name == "quadratic" else 1,
                        on_time_reward=1, failed_frame_penalty=2, worker_cost=1, scaling_penalty=.25)
        if name == "quadratic":
            metadata["observation"] = "scaling_memory_8_v1"
        if name == "ddpg":
            metadata["action_mode"] = "continuous_target_0_to_max"
        write_json(path.with_suffix(".json"), metadata)
    finally:
        env.close()
    rows = []
    for index, workload in enumerate(load_workloads("validation")):
        validation_env = make_capacity_env(name, [workload], calibration)
        obs, _ = validation_env.reset(seed=10000 + index)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = validation_env.step(action)
            done = terminated or truncated
        base = validation_env.unwrapped
        sim = base.simulator
        rows.append(dict(workload=workload["name"], load_level="regular", arrived=sim.arrived,
                         on_time=sim.on_time, on_time_percentage=100 * sim.on_time / sim.arrived,
                         worker_seconds=sim.worker_seconds, total_reward=base.total_reward,
                         scaling_changes=sim.action_counts["add"] + sim.action_counts["remove"]))
        validation_env.close()
        write_json(output / "status.json", dict(stage="validation", completed=index+1, total=20))
        print(f"Validation {index+1}/20: {workload['name']} {rows[-1]['on_time_percentage']:.2f}%", flush=True)
    with (output / "validation.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    write_json(output / "validation_summary.json", dict(workloads=len(rows),
               on_time_percentage=100 * sum(r["on_time"] for r in rows) / sum(r["arrived"] for r in rows),
               mean_worker_seconds=sum(r["worker_seconds"] for r in rows) / len(rows)))
    write_json(output / "status.json", dict(stage="complete", model=str(path)))
    return path


def main(default_model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=default_model is None, default=default_model)
    parser.add_argument("--steps", "--timesteps", type=int, default=61440)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("Training steps must be positive")
    print("Saved:", train(args.model, args.output, steps=args.steps, seed=args.seed), flush=True)


if __name__ == "__main__":
    main()

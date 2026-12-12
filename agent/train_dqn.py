from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.protocol import environment_metadata

from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env

from agent.dqn_env import InferenceScalingEnv


ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL_PATH = (
    ROOT / "results" / "models" / "dqn_autoscaler"
)


def load_workloads(split: str) -> list[dict]:
    folder = ROOT / "workloads" / split
    files = sorted(folder.glob("*.json"))

    if not files:
        raise ValueError(f"No workloads found in {folder}")

    return [
        json.loads(path.read_text())
        for path in files
    ]


def load_calibration() -> dict:
    from agent.protocol import load_shared_calibration
    return load_shared_calibration()


def make_env(
    split: str = "train",
    on_time_reward: float = 1.0,
    failed_frame_penalty: float = 2.0,
    worker_cost: float = 1.0,
    scaling_penalty: float = 0.25,
    normalize_observation: bool = False,
    target_actions: bool = True,
    service_noise_std_ms: float | None = None) -> InferenceScalingEnv:
    return InferenceScalingEnv(
        workloads=load_workloads(split),
        calibration=load_calibration(),
        on_time_reward=on_time_reward,
        failed_frame_penalty=failed_frame_penalty,
        worker_cost=worker_cost,
        scaling_penalty=scaling_penalty,
        normalized_observation=normalize_observation or target_actions,
        target_actions=target_actions,
        service_time_std_seconds=service_noise_std_ms / 1000 if service_noise_std_ms is not None else None)


def create_dqn(
    env: InferenceScalingEnv,
    seed: int = 0,
    *,
    algorithm: type[DQN] = DQN,
    policy="MlpPolicy",
    **kwargs,
) -> DQN:
    parameters = {
        "learning_starts": 1000,
        "buffer_size": 50000,
        "seed": seed,
        "verbose": 1,
    }

    parameters.update(kwargs)

    return algorithm(
        policy,
        env,
        **parameters,
    )


def train_dqn(
    total_timesteps: int = 30000,
    seed: int = 0,
    save_path: str | Path = DEFAULT_MODEL_PATH,
    normalize_observation: bool = False,
    target_actions: bool = True,
    service_noise_std_ms: float | None = None,
) -> DQN:
    env = make_env("train", normalize_observation=normalize_observation,
                   target_actions=target_actions, service_noise_std_ms=service_noise_std_ms)

    check_env(
        env,
        warn=True,
    )

    model = create_dqn(
        env,
        seed=seed,
    )

    model.learn(
        total_timesteps=total_timesteps,
    )

    save_path = Path(save_path)

    save_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save(
        str(save_path),
    )
    save_path.with_suffix('.json').write_text(json.dumps({
        'action_mode': 'target_1_to_10' if target_actions else 'delta_3',
        'normalized_observation': normalize_observation or target_actions,
        'service_noise_std_ms': env.service_time_std_seconds * 1000,
        'startup_noise_std_seconds': env.startup_time_std_seconds,
        'max_workers': env.max_workers,
        'seed': seed,
        'timesteps': total_timesteps,
        **environment_metadata(env),
    }, indent=2) + '\n')

    env.close()

    return model


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--timesteps",
        type=int,
        default=30000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
    )
    parser.add_argument('--normalize-observation', action='store_true')
    parser.add_argument('--target-actions', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--service-noise-std-ms', type=float, default=None)

    args = parser.parse_args()

    train_dqn(
        total_timesteps=args.timesteps,
        seed=args.seed,
        save_path=args.output,
        normalize_observation=args.normalize_observation,
        target_actions=args.target_actions,
        service_noise_std_ms=args.service_noise_std_ms,
    )

    print(
        f"Saved DQN model to {args.output}.zip"
    )


if __name__ == "__main__":
    main()

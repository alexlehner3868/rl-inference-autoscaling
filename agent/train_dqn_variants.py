from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.protocol import environment_metadata

from stable_baselines3.common.env_checker import check_env

from agent.dueling_dqn import DuelingDQNPolicy
from agent.train_dqn import (
    ROOT,
    create_dqn,
    make_env,
)


VARIANTS = {
    "vanilla": {
        "policy": "MlpPolicy",
        "n_steps": 1,
    },
    "nstep": {
        "policy": "MlpPolicy",
        "n_steps": 3,
    },
    "dueling": {
        "policy": DuelingDQNPolicy,
        "n_steps": 1,
    },
    "dueling_nstep": {
        "policy": DuelingDQNPolicy,
        "n_steps": 3,
    },
}


def train_variant(
    variant: str,
    total_timesteps: int,
    seed: int,
    on_time_reward: float,
    failed_frame_penalty: float,
    worker_cost: float,
    scaling_penalty: float,
    output: Path,
    *,
    normalize_observation: bool = False,
    target_actions: bool = True,
    service_noise_std_ms: float | None = None,
):
    config = VARIANTS[variant]

    env = make_env(
        "train",
        on_time_reward=on_time_reward,
        failed_frame_penalty=failed_frame_penalty,
        worker_cost=worker_cost,
        scaling_penalty=scaling_penalty,
        normalize_observation=normalize_observation,
        target_actions=target_actions,
        service_noise_std_ms=service_noise_std_ms,
    )

    check_env(
        env,
        warn=True,
    )

    model = create_dqn(
        env,
        seed=seed,
        policy=config["policy"],
        n_steps=config["n_steps"],
        batch_size=64,
    )

    model.learn(
        total_timesteps=total_timesteps,
    )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save(
        str(output)
    )

    metadata = {
        "model": output.name,
        "variant": variant,
        "timesteps": total_timesteps,
        "seed": seed,
        "n_steps": config["n_steps"],
        "on_time_reward": on_time_reward,
        "failed_frame_penalty": failed_frame_penalty,
        "worker_cost": worker_cost,
        "scaling_penalty": scaling_penalty,
        "batch_size": 64,
        "buffer_size": 50000,
        "learning_starts": 1000,
        "action_mode": "target_1_to_10" if target_actions else "delta_3",
        "normalized_observation": normalize_observation or target_actions,
        "service_noise_std_ms": env.service_time_std_seconds * 1000,
        "startup_noise_std_seconds": env.startup_time_std_seconds,
        "max_workers": env.max_workers,
        **environment_metadata(env),
    }

    metadata_path = output.with_suffix(
        ".json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
        )
    )

    env.close()

    print()
    print(
        f"Variant: {variant}"
    )

    print(
        f"Model: {output if output.suffix == '.zip' else str(output) + '.zip'}"
    )

    print(
        f"Config: {metadata_path}"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--variant",
        choices=VARIANTS,
        required=True,
    )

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
        "--on-time-reward",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--failed-frame-penalty",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--worker-cost",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--scaling-penalty",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument('--normalize-observation', action='store_true')
    parser.add_argument('--target-actions', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--service-noise-std-ms', type=float, default=None)

    args = parser.parse_args()

    if args.output is None:
        output = (
            ROOT
            / "results"
            / "models"
            / f"{args.variant}_seed{args.seed}_{args.timesteps // 1000}k"
        )
    else:
        output = args.output

    train_variant(
        variant=args.variant,
        total_timesteps=args.timesteps,
        seed=args.seed,
        on_time_reward=args.on_time_reward,
        failed_frame_penalty=args.failed_frame_penalty,
        worker_cost=args.worker_cost,
        scaling_penalty=args.scaling_penalty,
        output=output,
        normalize_observation=args.normalize_observation,
        target_actions=args.target_actions,
        service_noise_std_ms=args.service_noise_std_ms,
    )


if __name__ == "__main__":
    main()

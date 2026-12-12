import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN
from Simulator.Simulator_queue import SimulatorConfig

from agent.dqn_env import InferenceScalingEnv
from agent.train_dqn import load_calibration, load_workloads
from agent.dueling_dqn import DuelingDQNPolicy


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "results" / "models" / "dqn_autoscaler_30k.zip"


def evaluate_workload(model, workload, calibration, output=None, controller="dqn", *,
                      action_selector=None, initial_workers=None, normalize_observation=False,
                      target_actions=False, service_noise_std_ms=None,
                      evaluation_seed=0,
                      scaling_cooldown_seconds=0.0, env_class=InferenceScalingEnv,
                      min_workers=None, max_workers=SimulatorConfig.max_workers):
    # Use the checkpoint's environment so inference gets the same features as training.
    env = env_class(
        workloads=[workload],
        calibration=calibration,
        initial_workers=initial_workers,
        min_workers=min_workers,
        max_workers=max_workers,
        normalized_observation=normalize_observation or target_actions,
        target_actions=target_actions,
        scaling_cooldown_seconds=scaling_cooldown_seconds,
        service_time_std_seconds=service_noise_std_ms / 1000 if service_noise_std_ms is not None else None,
    )

    # A fixed seed makes simulator service/startup noise repeatable for this evaluation.
    observation, _ = env.reset(seed=evaluation_seed)
    terminated = False
    zero_demand_additions = 0

    while not terminated:
        if action_selector is None:
            # Evaluation uses the highest-scoring action without random exploration.
            action, _ = model.predict(observation, deterministic=True)
        else:
            name = action_selector(env.simulator, env._current_camera_ids())
            action = next(index for index, value in env.ACTIONS.items() if value == name)

        no_demand = not env._current_camera_ids()
        adds_before = env.simulator.action_counts['add']
        observation, _, terminated, _, _ = env.step(
            int(action)
        )
        if no_demand:
            zero_demand_additions += env.simulator.action_counts['add'] - adds_before

    sim = env.simulator
    final = sim.history[-1]
    if output is not None:
        sim.save_results(output / workload["name"], controller=controller, workload=workload["name"])
    # Report the raw shared reward, even if training used a scaled version of it.
    total_reward = env.total_reward
    env.close()

    latencies = sim.latencies_seconds

    return {
        "total_reward": total_reward,
        "service_noise_seed": sim.seed,
        "peak_workers": max(row["workers"] for row in sim.history),
        "zero_demand_additions": zero_demand_additions,
        "workload": workload["name"],
        "pattern": workload["pattern"],
        "load_level": workload["load_level"],
        "arrived": sim.arrived,
        "on_time": sim.on_time,
        "on_time_percentage": (
            100 * sim.on_time / sim.arrived
            if sim.arrived
            else 0
        ),
        "late": sim.late,
        "dropped_deadline": sim.dropped_deadline,
        "dropped_full": sim.dropped_full,
        "unfinished_frames": (
            final["waiting"] + final["processing"]
        ),
        "worker_seconds": sim.worker_seconds,
        "average_workers": (
            sim.worker_seconds / final["time_seconds"]
        ),
        "p95_latency_seconds": (
            float(np.percentile(latencies, 95))
            if latencies
            else None
        ),
        "max_queue_length": sim.max_queue_length,
        "scaling_changes": (
            sim.action_counts["add"]
            + sim.action_counts["remove"]
        ),
        "blocked_actions": sim.action_counts["blocked"],
        "duration_seconds": final["time_seconds"],
        "latencies": latencies,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    model = DQN.load(args.model)
    metadata_path = args.model.with_suffix('.json')
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    target_actions = metadata.get('action_mode') in ('target_1_to_10', 'target_0_to_max')
    normalized_observation = metadata.get('normalized_observation', False)
    service_noise_std_ms = metadata.get('service_noise_std_ms', SimulatorConfig.service_time_std_seconds * 1000)
    env_class = InferenceScalingEnv
    if metadata.get('simulator_class') == 'agent.recalibrate_nstep.MeasuredScalingEnv':
        from agent.recalibrate_nstep import MeasuredScalingEnv
        env_class = MeasuredScalingEnv
    if metadata.get('observation') == 'scaling_memory_8_v1':
        # Quadratic checkpoints require demand memory and cooldown as three extra features.
        from agent.scaling_memory_env import ScalingMemoryEnv
        env_class = ScalingMemoryEnv
    min_workers = metadata.get('min_workers', 1)
    max_workers = metadata.get('max_workers', SimulatorConfig.max_workers)
    expected_actions = max_workers - min_workers + 1 if target_actions else 3
    if model.action_space.n != expected_actions:
        raise ValueError(f'Model has {model.action_space.n} actions but metadata expects {expected_actions}')

    workloads = load_workloads("validation")
    calibration = metadata.get('calibration')
    if calibration is None:
        calibration = (json.loads((ROOT / Path(metadata['calibration_file'])).read_text())
                       if metadata.get('calibration_file') else load_calibration())
    output = ROOT / "results" / "dqn_validation" / f"{args.model.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    output.mkdir(parents=True)

    results = []
    all_latencies = []

    for workload in workloads:
        result = evaluate_workload(
            model,
            workload,
            calibration,
            output=output,
            controller=args.model.stem,
            normalize_observation=normalized_observation,
            target_actions=target_actions,
            service_noise_std_ms=service_noise_std_ms,
            scaling_cooldown_seconds=metadata.get('scaling_cooldown_seconds', 0),
            env_class=env_class,
            initial_workers=metadata.get('initial_workers', 1),
            min_workers=min_workers, max_workers=max_workers,
        )

        all_latencies.extend(result.pop("latencies"))
        results.append(result)

        print(
            f"{result['workload']}: "
            f"{result['on_time_percentage']:.2f}% on time, "
            f"{result['late']} late, "
            f"{result['dropped_deadline'] + result['dropped_full']} dropped, "
            f"{result['worker_seconds']:.1f} worker-seconds, reward {result['total_reward']:.2f}"
        )

    total_arrived = sum(
        result["arrived"]
        for result in results
    )

    total_on_time = sum(
        result["on_time"]
        for result in results
    )

    total_duration = sum(
        result["duration_seconds"]
        for result in results
    )

    total_worker_seconds = sum(
        result["worker_seconds"]
        for result in results
    )

    overall = {
        "model": args.model.name,
        "action_mode": metadata.get('action_mode', 'delta_3'),
        "normalized_observation": normalized_observation,
        "service_noise_std_ms": service_noise_std_ms,
        "max_workers": SimulatorConfig.max_workers,
        "reward_settings": {"on_time_reward": 1.0, "failed_frame_penalty": 2.0,
                            "worker_cost": 1.0, "scaling_penalty": 0.25},
        "total_reward": sum(result["total_reward"] for result in results),
        "workloads": len(results),
        "arrived": total_arrived,
        "on_time": total_on_time,
        "on_time_percentage": (
            100 * total_on_time / total_arrived
            if total_arrived
            else 0
        ),
        "late": sum(
            result["late"]
            for result in results
        ),
        "dropped_deadline": sum(
            result["dropped_deadline"]
            for result in results
        ),
        "dropped_full": sum(
            result["dropped_full"]
            for result in results
        ),
        "unfinished_frames": sum(
            result["unfinished_frames"]
            for result in results
        ),
        "worker_seconds": total_worker_seconds,
        "average_workers": (
            total_worker_seconds / total_duration
        ),
        "p95_latency_seconds": (
            float(np.percentile(all_latencies, 95))
            if all_latencies
            else None
        ),
        "scaling_changes": sum(
            result["scaling_changes"]
            for result in results
        ),
        "blocked_actions": sum(
            result["blocked_actions"]
            for result in results
        ),
    }

    with open(
        output / "comparison.csv",
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys(),
        )

        writer.writeheader()
        writer.writerows(results)

    with open(
        output / "overall.json",
        "w",
    ) as f:
        json.dump(
            overall,
            f,
            indent=2,
        )

    print()
    print(f"DQN VALIDATION RESULTS - {args.model.stem}")
    print(f"Total reward: {overall['total_reward']:.2f}")
    print(
        f"On-time: "
        f"{overall['on_time_percentage']:.2f}%"
    )
    print(
        f"Late frames: {overall['late']}"
    )
    print(
        f"Dropped frames: "
        f"{overall['dropped_deadline'] + overall['dropped_full']}"
    )
    print(
        f"Worker-seconds: "
        f"{overall['worker_seconds']:.1f}"
    )
    print(
        f"Average workers: "
        f"{overall['average_workers']:.2f}"
    )
    print(
        f"P95 latency: "
        f"{overall['p95_latency_seconds']:.3f} s"
    )
    print(
        f"Scaling changes: "
        f"{overall['scaling_changes']}"
    )
    print(
        f"Blocked actions: "
        f"{overall['blocked_actions']}"
    )

    print()
    print(f"Saved results to {output}")


if __name__ == "__main__":
    main()

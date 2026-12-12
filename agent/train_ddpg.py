"""Train and validate DDPG with a continuous worker-target action."""

import argparse
import csv
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3 import DDPG
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.noise import NormalActionNoise

from agent.dqn_env import InferenceScalingEnv
from agent.train_dqn import ROOT, load_workloads
from agent.protocol import environment_metadata


def continuous_to_target(action, max_workers, min_workers=1):
    value = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])
    if not np.isfinite(value):
        raise ValueError('DDPG action must be finite')
    value = float(np.clip(value, -1.0, 1.0))
    # The epsilon keeps values such as float32(-0.8) on their intended bin edge.
    bins = max_workers - min_workers + 1
    return min(max_workers, min_workers + int(np.floor((value + 1.0) * bins / 2.0 + 1e-6)))


class ContinuousTargetEnv(gym.ActionWrapper):
    def __init__(self, env):
        if not env.target_actions:
            raise ValueError('ContinuousTargetEnv requires target actions')
        super().__init__(env)
        self.max_workers = env.max_workers
        self.min_workers = env.min_workers
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(1,), dtype=np.float32
        )

    def action(self, action):
        return continuous_to_target(action, self.max_workers, self.min_workers) - self.min_workers


def make_ddpg_env(split, worker_cost, max_workers, calibration_dir,
                  service_noise_std_ms=None, startup_noise_std_seconds=None):
    calibration = json.loads((Path(calibration_dir) / 'simulator_parameters.json').read_text())
    if calibration.get('worker_limits') and max_workers != calibration['worker_limits']['max']:
        raise ValueError('DDPG worker limit must match the shared calibration')
    if service_noise_std_ms is None and 'service_time_std_seconds' in calibration:
        service_noise_std_ms = calibration['service_time_std_seconds'] * 1000
    if startup_noise_std_seconds is None:
        startup_noise_std_seconds = calibration.get('startup_time_std_seconds')

    env = InferenceScalingEnv(
        workloads=load_workloads(split),
        calibration=calibration,
        worker_cost=worker_cost,
        max_workers=max_workers,
        normalized_observation=True,
        target_actions=True,
        service_time_std_seconds=(service_noise_std_ms / 1000
                                  if service_noise_std_ms is not None else None),
        startup_time_std_seconds=startup_noise_std_seconds,
    )
    return ContinuousTargetEnv(env)


def model_base(output):
    path = Path(output)
    return path.with_suffix('') if path.suffix == '.zip' else path


def train_ddpg(args):
    env = make_ddpg_env('train', args.worker_cost, args.max_workers,
                        args.calibration_dir, args.service_noise_std_ms,
                        args.startup_noise_std_seconds)
    check_env(env, warn=True)

    noise = NormalActionNoise(
        mean=np.zeros(1, dtype=np.float32),
        sigma=np.full(1, args.action_noise_std, dtype=np.float32),
    )
    model = DDPG(
        'MlpPolicy', env,
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        action_noise=noise,
        seed=args.seed,
        verbose=1,
    )
    model.learn(total_timesteps=args.timesteps)

    base = model_base(args.output)
    base.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(base) + '.zip')

    sim = env.unwrapped
    settings = {
        'algorithm': 'DDPG',
        'action_mode': 'continuous_target_0_to_max' if sim.min_workers == 0 else 'continuous_target_1_to_max',
        'action_mapping': 'target = min(max, min + floor((clip(action,-1,1)+1)*(max-min+1)/2+1e-6))',
        'normalized_observation': True,
        'max_workers': args.max_workers,
        'worker_cost': args.worker_cost,
        'seed': args.seed,
        'timesteps': args.timesteps,
        'actual_timesteps': model.num_timesteps,
        'learning_rate': args.learning_rate,
        'buffer_size': args.buffer_size,
        'learning_starts': args.learning_starts,
        'batch_size': args.batch_size,
        'action_noise_std': args.action_noise_std,
        'calibration_dir': str(Path(args.calibration_dir).resolve()),
        'service_mean_seconds': sim.calibration['service_time_mean_seconds'],
        'startup_mean_seconds': sim.calibration['startup_mean_seconds'],
        'service_noise_std_ms': sim.service_time_std_seconds * 1000,
        'startup_noise_std_seconds': sim.startup_time_std_seconds,
    }
    settings.update(environment_metadata(sim))
    settings['action_mode'] = 'continuous_target_0_to_max' if sim.min_workers == 0 else 'continuous_target_1_to_max'
    Path(str(base) + '.json').write_text(json.dumps(settings, indent=2) + '\n')
    env.close()
    print('Model saved:', str(base) + '.zip')
    return model


def validate_ddpg(model, args, validation_seeds):
    env = make_ddpg_env(args.eval_split, args.worker_cost, args.max_workers,
                        args.calibration_dir, args.service_noise_std_ms,
                        args.startup_noise_std_seconds)
    workload_files = sorted((ROOT / 'workloads' / args.eval_split).glob('*.json'))
    rows = []

    for i, file in enumerate(workload_files):
        for validation_seed in validation_seeds:
            obs, _ = env.reset(seed=validation_seed, options={'workload_index': i})
            targets = []
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                targets.append(continuous_to_target(action, args.max_workers, env.unwrapped.min_workers))
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated

            sim = env.unwrapped.simulator
            duration = env.unwrapped.workload['duration_seconds']
            rows.append({
                'workload': file.stem,
                'validation_seed': validation_seed,
                'arrived': sim.arrived,
                'on_time': sim.on_time,
                'late': sim.late,
                'dropped_full': sim.dropped_full,
                'dropped_deadline': sim.dropped_deadline,
                'on_time_percentage': 100 * sim.on_time / sim.arrived if sim.arrived else 0,
                'duration_seconds': duration,
                'worker_seconds': sim.worker_seconds,
                'average_workers': sim.worker_seconds / duration,
                'scaling_changes': sim.action_counts['add'] + sim.action_counts['remove'],
                'remove_actions': sim.action_counts['remove'],
                'first_target': targets[0],
                'minimum_target': min(targets),
                'maximum_target': max(targets),
                'unique_targets': len(set(targets)),
                'target_switches': sum(a != b for a, b in zip(targets, targets[1:])),
                'total_reward': env.unwrapped.total_reward,
            })
            print(file.stem, 'seed', validation_seed, '- on time:',
                  round(rows[-1]['on_time_percentage'], 2), '%',
                  '- avg workers:', round(rows[-1]['average_workers'], 2),
                  '- target switches:', rows[-1]['target_switches'])

    env.close()
    base = model_base(args.output)
    result_root = 'results/ddpg_validation' if args.eval_split == 'validation' else 'results/ddpg_test'
    folder = ROOT / result_root / base.name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    arrived = sum(row['arrived'] for row in rows)
    by_workload = {
        name: 100 * sum(row['on_time'] for row in rows if row['workload'] == name)
        / sum(row['arrived'] for row in rows if row['workload'] == name)
        for name in sorted({row['workload'] for row in rows})
    }
    summary = {
        'workloads': len(workload_files),
        'validation_seeds': validation_seeds,
        'on_time_percentage': 100 * sum(row['on_time'] for row in rows) / arrived,
        'worst_workload': min(by_workload, key=by_workload.get),
        'worst_workload_percentage': min(by_workload.values()),
        'average_workers': sum(row['worker_seconds'] for row in rows)
                           / sum(row['duration_seconds'] for row in rows),
        'worker_seconds_per_split': sum(row['worker_seconds'] for row in rows)
                                    / len(validation_seeds),
        'workloads_at_least_99_percent': sum(value >= 99 for value in by_workload.values()),
        'runs_with_target_switches': sum(row['target_switches'] > 0 for row in rows),
    }
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Validation summary:', json.dumps(summary, indent=2))
    print('Results saved in:', folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=30720)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--worker-cost', type=float, default=1.0)
    parser.add_argument('--max-workers', type=int, default=6)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--buffer-size', type=int, default=50000)
    parser.add_argument('--learning-starts', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--action-noise-std', type=float, default=0.2)
    parser.add_argument('--calibration-dir', type=Path, default=ROOT / 'results/calibration')
    parser.add_argument('--service-noise-std-ms', type=float, default=None)
    parser.add_argument('--startup-noise-std-seconds', type=float, default=None)
    parser.add_argument('--validation-seeds', default='0,1,2')
    parser.add_argument('--eval-split', choices=['validation', 'test'], default='validation')
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/models/ddpg_autoscaler')
    args = parser.parse_args()

    if args.eval_only:
        metadata = json.loads(Path(str(model_base(args.output)) + '.json').read_text())
        args.worker_cost = metadata['worker_cost']
        args.max_workers = metadata['max_workers']
        args.calibration_dir = Path(metadata['calibration_dir'])
        args.service_noise_std_ms = metadata['service_noise_std_ms']
        args.startup_noise_std_seconds = metadata['startup_noise_std_seconds']
    if args.max_workers < 2 or args.timesteps < 1:
        parser.error('--max-workers must be at least 2 and --timesteps must be positive')
    if args.learning_rate <= 0 or args.buffer_size < 1 or args.batch_size < 1:
        parser.error('Invalid DDPG learning settings')
    if args.learning_starts < 0 or args.action_noise_std < 0:
        parser.error('Learning starts and action noise must be nonnegative')
    try:
        validation_seeds = [int(value) for value in args.validation_seeds.split(',')]
    except ValueError:
        parser.error('--validation-seeds must be comma-separated integers')
    if not validation_seeds or len(set(validation_seeds)) != len(validation_seeds):
        parser.error('--validation-seeds must be distinct integers')

    if args.eval_only:
        model = DDPG.load(str(model_base(args.output)) + '.zip')
        if model.action_space.shape != (1,) or model.observation_space.shape != (5,):
            parser.error('Model action or observation shape does not match this environment')
    else:
        model = train_ddpg(args)
    validate_ddpg(model, args, validation_seeds)


if __name__ == '__main__':
    main()

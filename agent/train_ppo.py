
import argparse
import csv
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
import json
from agent.dqn_env import InferenceScalingEnv
from agent.ppo_observation import NormalizedPPOEnv, TargetPPOEnv, TargetPPOHistoryEnv
from agent.train_dqn import load_workloads, load_calibration
from agent.protocol import environment_metadata

root = Path(__file__).resolve().parent.parent
default_output = root / 'results/models/ppo_autoscaler'
validation_folder = root / 'results/ppo_validation'


def model_base(output):
    path = Path(output)
    return path.with_suffix('') if path.suffix == '.zip' else path


def make_ppo_env(split, worker_cost, normalized, target_actions=True, service_noise_std_ms=None,
                 calibration_dir=None, startup_noise_std_seconds=None, demand_history_steps=0,
                 calibration_override=None):
    if demand_history_steps < 0:
        raise ValueError('demand_history_steps must be nonnegative')
    if calibration_override is not None:
        calibration = calibration_override
    elif calibration_dir is None:
        calibration = load_calibration()
    else:
        folder = Path(calibration_dir)
        calibration = json.loads((folder / 'simulator_parameters.json').read_text())
        summary = json.loads((folder / 'summary.json').read_text()) if (folder / 'summary.json').exists() else {}
        if service_noise_std_ms is None:
            if 'service_time_std_seconds' in calibration:
                service_noise_std_ms = calibration['service_time_std_seconds'] * 1000
            else:
                service_noise_std_ms = summary['timings_ms']['service_ms']['std']
        if startup_noise_std_seconds is None:
            startup_noise_std_seconds = calibration.get('startup_time_std_seconds')
            if startup_noise_std_seconds is None:
                startup_noise_std_seconds = summary['startup_seconds']['std']
    settings = dict(workloads=load_workloads(split), calibration=calibration,
                    worker_cost=worker_cost,
                    service_time_std_seconds=service_noise_std_ms / 1000 if service_noise_std_ms is not None else None,
                    startup_time_std_seconds=startup_noise_std_seconds)
    if demand_history_steps:
        if not target_actions:
            raise ValueError('Demand history requires target actions')
        return TargetPPOHistoryEnv(**settings, demand_history_steps=demand_history_steps)
    if target_actions:
        return TargetPPOEnv(**settings)
    if normalized:
        return NormalizedPPOEnv(**settings)
    return InferenceScalingEnv(**settings)
# Train PPO
def train_ppo(timesteps=30000, seed=0, output=default_output, worker_cost=1, normalize_observation=False,
              target_actions=True, service_noise_std_ms=None, calibration_dir=None,
              startup_noise_std_seconds=None, learning_rate=0.0003, n_steps=1024,
              demand_history_steps=0):
    
    env = make_ppo_env('train', worker_cost, normalize_observation, target_actions, service_noise_std_ms,
                       calibration_dir, startup_noise_std_seconds, demand_history_steps)
    check_env(env, warn=True)

    model = PPO('MlpPolicy', env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        seed=seed,
        verbose=1)

    model.learn(total_timesteps=timesteps)
    base = model_base(output)
    base.parent.mkdir(parents=True, exist_ok=True)
    saved_path = Path(str(base) + '.zip')
    model.save(str(saved_path))
    settings = {'algorithm': 'PPO', 'worker_cost': worker_cost, 'timesteps': timesteps, 'seed': seed, 'max_workers': env.max_workers,
                'learning_rate': learning_rate, 'n_steps': n_steps, 'actual_timesteps': model.num_timesteps}
    settings['normalized_observation'] = normalize_observation or target_actions
    settings['action_mode'] = ('target_1_to_10' if target_actions else 'delta_3')
    settings['demand_history_steps'] = demand_history_steps
    settings['service_noise_std_ms'] = env.service_time_std_seconds * 1000
    settings['startup_noise_std_seconds'] = env.startup_time_std_seconds
    settings['calibration_dir'] = str(Path(calibration_dir).resolve()) if calibration_dir is not None else None
    settings['service_mean_seconds'] = env.calibration['service_time_mean_seconds']
    settings['startup_mean_seconds'] = env.calibration['startup_mean_seconds']
    settings.update(environment_metadata(env))
    with open(str(base) + '.json', 'w') as f:
        json.dump(settings, f, indent=2)
    env.close()
    print('Model saved:', saved_path)
    return model
# Test the trained PPO model on every validation workload
def validate_ppo(model, output, worker_cost=1, normalize_observation=False, target_actions=True,
                 service_noise_std_ms=None, calibration_dir=None, startup_noise_std_seconds=None,
                 validation_seeds=(0,), split='validation', demand_history_steps=0):
    sidecar = Path(str(model_base(output)) + '.json')
    calibration = json.loads(sidecar.read_text()).get('calibration') if sidecar.exists() else None
    env = make_ppo_env(split, worker_cost, normalize_observation, target_actions, service_noise_std_ms,
                       calibration_dir, startup_noise_std_seconds, demand_history_steps,
                       calibration_override=calibration)
    workload_files = sorted((root / 'workloads' / split).glob('*.json'))
    all_results = []
    for i, file in enumerate(workload_files):
        for validation_seed in validation_seeds:
            obs, info = env.reset(seed=validation_seed, options={'workload_index': i})
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            sim = env.simulator
            on_time_percentage = 100 * sim.on_time / sim.arrived if sim.arrived else 0
            average_workers = sim.worker_seconds / env.workload['duration_seconds']
            result = {
                'total_reward': env.total_reward,
                'validation_seed': validation_seed,
                'service_noise_seed': sim.seed,
                'workload': file.stem,
                'arrived': sim.arrived,
                'on_time': sim.on_time,
                'late': sim.late,
                'dropped_deadline': sim.dropped_deadline,
                'dropped_full': sim.dropped_full,
                'on_time_percentage': on_time_percentage,
                'worker_seconds': sim.worker_seconds,
                'average_workers': average_workers,
                'scaling_changes': sim.action_counts['add'] + sim.action_counts['remove'],
                'add_actions': sim.action_counts['add'],
                'remove_actions': sim.action_counts['remove']}
            all_results.append(result)
            print(file.stem, 'seed', validation_seed, '- on time:', round(on_time_percentage, 2),
                  '%', '- avg workers:', round(average_workers, 2), '- scaling changes:', result['scaling_changes'])
    env.close()

    # Calculate validation performance
    total_arrived = sum(row['arrived'] for row in all_results)
    total_on_time = sum(row['on_time'] for row in all_results)
    total_worker_seconds = sum(row['worker_seconds'] for row in all_results)
    total_scaling = sum(row['scaling_changes'] for row in all_results)
    total_duration = sum(300 for row in all_results)

    overall_on_time = 100 * total_on_time / total_arrived if total_arrived else 0
    average_workers = total_worker_seconds / total_duration
    average_scaling = total_scaling / len(all_results)

    print('\nValidation Summary')
    print('Overall on-time:', round(overall_on_time, 2), '%')
    print('Average workers:', round(average_workers, 2))
    print('Average scaling changes:', round(average_scaling, 2))
    print('Total frames:', total_arrived)
    print('Total reward:', sum(row['total_reward'] for row in all_results))
    print('On-time frames:', total_on_time)
    # Save the results
    result_root = 'results/ppo_validation' if split == 'validation' else 'results/ppo_test'
    validation_folder = root / result_root / model_base(output).name
    validation_folder.mkdir(parents=True, exist_ok=True)
    with open(validation_folder / 'comparison.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
        writer.writeheader()
        writer.writerows(all_results)
    print('Results saved in:', validation_folder / 'comparison.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=30000)
    parser.add_argument('--learning-rate', type=float, default=0.0003)
    parser.add_argument('--n-steps', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, default=default_output)
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--worker-cost', type=float, default=1.0)
    parser.add_argument('--normalize-observation', action='store_true')
    parser.add_argument('--target-actions', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--demand-history-steps', type=int, default=0)
    parser.add_argument('--service-noise-std-ms', type=float, default=None)
    parser.add_argument('--startup-noise-std-seconds', type=float, default=None)
    parser.add_argument('--calibration-dir', type=Path, default=None)
    parser.add_argument('--validation-seeds', default='0')
    parser.add_argument('--eval-split', choices=['validation', 'test'], default='validation')
    args = parser.parse_args()
    if args.learning_rate <= 0:
        parser.error('--learning-rate must be positive')
    if args.n_steps < 64 or args.n_steps % 64:
        parser.error('--n-steps must be at least 64 and divisible by the batch size (64)')
    if args.demand_history_steps < 0:
        parser.error('--demand-history-steps must be nonnegative')
    try:
        validation_seeds = [int(value) for value in args.validation_seeds.split(',')]
    except ValueError:
        parser.error('--validation-seeds must be comma-separated integers')
    if not validation_seeds or len(set(validation_seeds)) != len(validation_seeds):
        parser.error('--validation-seeds must be distinct integers')
    if args.eval_only:
        metadata_file = Path(str(model_base(args.output)) + '.json')
        if metadata_file.exists():
            settings = json.loads(metadata_file.read_text())
            args.target_actions = settings.get('action_mode') in ('target_1_to_10', 'target_0_to_max')
            args.normalize_observation = settings.get('normalized_observation', False)
            args.service_noise_std_ms = settings.get('service_noise_std_ms')
            args.startup_noise_std_seconds = settings.get('startup_noise_std_seconds')
            args.calibration_dir = settings.get('calibration_dir', args.calibration_dir)
            args.worker_cost = settings.get('worker_cost', args.worker_cost)
            args.demand_history_steps = settings.get('demand_history_steps', 0)
        model = PPO.load(str(model_base(args.output)) + '.zip')
        limits = load_calibration().get('worker_limits', dict(min=1, max=10))
        expected_actions = limits['max'] - limits['min'] + 1 if args.target_actions else 3
        if model.action_space.n != expected_actions:
            parser.error(f'Model has {model.action_space.n} actions; expected {expected_actions}')
    else:
        if args.demand_history_steps and not args.target_actions:
            parser.error('--demand-history-steps requires --target-actions')
        model = train_ppo(args.timesteps, args.seed, args.output, args.worker_cost, args.normalize_observation,
                          target_actions=args.target_actions, service_noise_std_ms=args.service_noise_std_ms,
                          calibration_dir=args.calibration_dir,
                          startup_noise_std_seconds=args.startup_noise_std_seconds,
                          learning_rate=args.learning_rate, n_steps=args.n_steps,
                          demand_history_steps=args.demand_history_steps)

    if args.demand_history_steps and not args.target_actions:
        parser.error('--demand-history-steps requires --target-actions')
    if args.demand_history_steps < 0:
        parser.error('--demand-history-steps must be nonnegative')
    expected_inputs = 5 + args.demand_history_steps
    if model.observation_space.shape != (expected_inputs,):
        parser.error(f'Model has observation shape {model.observation_space.shape}; expected ({expected_inputs},)')

    validate_ppo(model, args.output, args.worker_cost, args.normalize_observation,
                 target_actions=args.target_actions, service_noise_std_ms=args.service_noise_std_ms,
                 calibration_dir=args.calibration_dir,
                 startup_noise_std_seconds=args.startup_noise_std_seconds,
                 validation_seeds=validation_seeds, split=args.eval_split,
                 demand_history_steps=args.demand_history_steps)

import argparse
import csv
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from agent.dqn_env import InferenceScalingEnv
from agent.dueling_dqn import DuelingDQNPolicy
from agent.evaluate_dqn import evaluate_workload
from agent.train_dqn import ROOT, create_dqn, load_calibration, load_workloads

SEEDS = (0, 1, 2)
TRAINING_STEPS = 30_000
COOLDOWN_SECONDS = 3
REFERENCE = ROOT / 'results/archive/old_workloads_20261211/quadratic_dqn/20261207'


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


class Progress(BaseCallback):
    def __init__(self, output, seed):
        super().__init__()
        self.output, self.seed = output, seed

    def _on_step(self):
        if self.num_timesteps % 5000 == 0:
            write_json(self.output / 'status.json', dict(stage='training', seed=self.seed,
                steps=self.num_timesteps, target=TRAINING_STEPS))
            print(f'Seed {self.seed}: {self.num_timesteps}/{TRAINING_STEPS}', flush=True)
        return True


def summarize(rows):
    summaries = []
    for seed in SEEDS:
        for initial in (1, 9):
            for level in ('all', 'standard', 'stress'):
                group = [r for r in rows if r['seed'] == seed and r['initial_workers'] == initial
                         and (level == 'all' or r['load_level'] == level)]
                if not group:
                    continue
                summaries.append(dict(seed=seed, initial_workers=initial, load_level=level,
                    workloads=len(group),
                    on_time_percentage=100 * sum(r['on_time'] for r in group) / sum(r['arrived'] for r in group),
                    **{k: sum(r[k] for r in group) for k in ('worker_seconds', 'total_reward', 'scaling_changes')}))
    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path,
        default=ROOT / 'results/dueling_cooldown' / datetime.now().strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    torch.set_num_threads(1)

    # Recreate the earlier 30k-step duelling checkpoints, without the removed experiments.
    train, validation = load_workloads('train'), load_workloads('validation')
    calibration = load_calibration()
    protocol = json.loads((REFERENCE / 'protocol.json').read_text())
    assert calibration == protocol['calibration'], 'Calibration differs from the earlier experiment'
    for name, digest in protocol['workload_hashes'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    with (REFERENCE / 'reference_runs.csv').open() as file:
        reference = list(csv.DictReader(file))

    output = args.output.resolve()
    (output / 'models').mkdir(parents=True, exist_ok=False)
    write_json(output / 'manifest.json', dict(seeds=SEEDS, training_steps=TRAINING_STEPS,
        calibration=calibration, reward=protocol['reward'],
        workload_hashes=protocol['workload_hashes'], max_workers=10,
        training_initial_workers=1, training_cooldown_seconds=0,
        evaluation_cooldown_seconds=COOLDOWN_SECONDS,
        observation='normalized_base_5', action_mode='target_1_to_10',
        evaluation_seed_formula='10000 + training_seed * 100 + workload_index',
        reconstruction='Original checkpoint files were deleted. Recreated from recovered training settings; verify against saved per-workload results.',
        selection='Highest total validation reward with nine initially ready workers.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        test_workloads_used=False))

    rows, comparisons = [], []
    for seed in SEEDS:
        # Historically, training had no cooldown. The three-second gate was added for evaluation.
        env = InferenceScalingEnv(train, calibration, normalized_observation=True,
                                  target_actions=True, **protocol['reward'])
        model = create_dqn(env, seed=seed, policy=DuelingDQNPolicy,
                           n_steps=1, batch_size=64, verbose=0, device='cpu')
        model.learn(TRAINING_STEPS, callback=Progress(output, seed))
        path = output / 'models' / f'dueling_cooldown_seed{seed}.zip'
        model.save(path)
        # Both simulator evaluation and Ray Serve read this same cooldown setting.
        write_json(path.with_suffix('.json'), dict(algorithm='DQN', variant='dueling_cooldown',
            seed=seed, timesteps=TRAINING_STEPS, n_steps=1,
            action_mode='target_1_to_10', normalized_observation=True, max_workers=10,
            observation_size=5, scaling_cooldown_seconds=COOLDOWN_SECONDS,
            training_cooldown_seconds=0, reward_cutoff_policy='unfinished_are_failed_at_cutoff_v1',
            service_noise_std_ms=env.service_time_std_seconds * 1000,
            startup_noise_std_seconds=env.startup_time_std_seconds, **protocol['reward']))
        env.close()

        # Check both starting conditions against the saved historical workload results.
        for initial in (1, 9):
            condition = 'adaptive_cold1' if initial == 1 else 'adaptive_warm9'
            for index, workload in enumerate(validation):
                result = evaluate_workload(model, workload, calibration, initial_workers=initial,
                    normalize_observation=True, target_actions=True,
                    scaling_cooldown_seconds=COOLDOWN_SECONDS,
                    evaluation_seed=10000 + seed * 100 + index)
                result.pop('latencies')
                old = next(r for r in reference if r['condition'] == condition
                           and int(r['seed']) == seed and r['workload'] == workload['name'])
                checks = {key: bool(np.isclose(result[key], float(old[key]), atol=1e-6, rtol=0))
                          for key in ('arrived', 'on_time', 'worker_seconds', 'total_reward',
                                      'scaling_changes', 'service_noise_seed')}
                comparisons.append(dict(seed=seed, initial_workers=initial,
                    workload=workload['name'], historical_match=all(checks.values()), **checks))
                rows.append(dict(seed=seed, initial_workers=initial, **result))
            write_csv(output / 'validation.csv', rows)
            write_csv(output / 'historical_checks.csv', comparisons)
            write_csv(output / 'seed_summary.csv', summarize(rows))
            print(f'Validated seed {seed}, initial workers {initial}', flush=True)

    matched = all(r['historical_match'] for r in comparisons)
    write_json(output / 'verification.json', dict(historical_results_matched=matched,
        checked_workload_runs=len(comparisons), test_workloads_used=False))
    if not matched:
        write_json(output / 'status.json', dict(stage='historical_mismatch',
            note='Recreated models are saved but have not been promoted as the historical model.'))
        raise RuntimeError('Historical results differ; inspect historical_checks.csv before using this restoration')

    # Promote only a verified checkpoint; preserve all three seeds for reproducibility.
    eligible = [r for r in summarize(rows) if r['initial_workers'] == 9 and r['load_level'] == 'all']
    best = max(eligible, key=lambda r: r['total_reward'])
    source = output / 'models' / f'dueling_cooldown_seed{best["seed"]}.zip'
    shutil.copy2(source, output / 'best_model.zip')
    metadata = json.loads(source.with_suffix('.json').read_text())
    metadata.update(source_path=str(source), historical_results_matched=True,
                    validation_summary=best, selection='Highest warm-start validation reward across three seeds')
    write_json(output / 'best_model.json', metadata)
    write_json(output / 'status.json', dict(stage='complete', historical_results_matched=True,
        selected_seed=best['seed'], selected_model=str(output / 'best_model.zip')))
    print('COMPLETE: ' + str(output / 'best_model.zip'), flush=True)


if __name__ == '__main__':
    main()

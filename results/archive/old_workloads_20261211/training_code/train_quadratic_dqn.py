import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from agent.double_dqn import DoubleDQN
from agent.quadratic_dqn import QuadraticDQNPolicy
from agent.evaluate_dqn import evaluate_workload
from agent.scaling_memory_env import ScalingMemoryEnv
from agent.train_dqn import ROOT, create_dqn, load_calibration, load_workloads

RETAINED_RESULTS = ROOT / 'results/archive/old_workloads_20261211/quadratic_dqn/20261207'

CHECKPOINTS = (0, 10_000, 30_000) # Save checkpoints 

CASES = ('mass_dropoff_01', 'mixed_churn_04')
METRICS = ('on_time_percentage', 'worker_seconds', 'total_reward', 'scaling_changes')

SETTINGS = dict(gamma=.97, learning_rate=.0003, n_steps=5, batch_size=128,
    target_update_interval=250, exploration_fraction=.5, exploration_final_eps=.1,
    policy_kwargs=dict(net_arch=[128,128]))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


class Progress(BaseCallback):
    def __init__(self, folder, seed):
        super().__init__(); self.folder, self.seed = folder, seed
        self.episodes = []; self.actions = Counter()

    def _on_step(self):
        self.actions.update(int(a) + 1 for a in self.locals['actions'])
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            if done:
                self.episodes.append(dict(steps=self.num_timesteps, workload=info['workload'],
                    total_reward=info['total_reward'], on_time_percentage=info['on_time_percentage'],
                    worker_seconds=info['worker_seconds']))
        if self.num_timesteps % 5000 == 0: # Save periodically
            write_json(self.folder / 'status.json', dict(stage='training', seed=self.seed,
                steps=self.num_timesteps, target=self.model._total_timesteps))
            write_csv(self.folder / f'training_seed{self.seed}.csv', self.episodes)
            print(f'{self.folder.name} seed {self.seed}: {self.num_timesteps}/{self.model._total_timesteps}', flush=True)
        return True

def report(folder, rows):
    write_csv(folder / 'validation.csv', rows)
    summaries = []
    for seed in sorted({r['seed'] for r in rows}):
        for steps in sorted({r['training_steps'] for r in rows}):
            for initial in (1, 9):
                for level in ('all', 'standard', 'stress'):
                    group = [r for r in rows if r['seed'] == seed and r['training_steps'] == steps
                             and r['initial_workers'] == initial and (level == 'all' or r['load_level'] == level)]
                    if not group: continue
                    summaries.append(dict(seed=seed, training_steps=steps, initial_workers=initial,
                        load_level=level, workloads=len(group),

                        on_time_percentage=100 * sum(r['on_time'] for r in group) / sum(r['arrived'] for r in group),
                        **{k:sum(r[k] for r in group) for k in METRICS[1:]},
                        unique_worker_targets=len(set().union(*(set(r['worker_targets']) for r in group)))))
    write_csv(folder / 'seed_summary.csv', summaries)

    aggregate = []
    for steps in sorted({r['training_steps'] for r in rows}):
        for initial in (1, 9):
            for level in ('all', 'standard', 'stress'):
                group = [r for r in summaries if r['training_steps'] == steps
                         and r['initial_workers'] == initial and r['load_level'] == level]
                if not group: continue
                aggregate.append(dict(training_steps=steps, initial_workers=initial, load_level=level,
                    seeds=len(group), workloads_per_seed=group[0]['workloads'],
                    **{k + '_mean':float(np.mean([r[k] for r in group])) for k in METRICS},
                    **{k + '_std':float(np.std([r[k] for r in group],ddof=1)) if len(group)>1 else 0.0 for k in METRICS}))
    write_csv(folder / 'overall.csv', aggregate)
    return summaries, aggregate

class ActionRecorder:
    def __init__(self, model):
        self.model = model; self.targets = Counter()

    def predict(self, obs, deterministic=True):
        action, state = self.model.predict(obs, deterministic=deterministic)
        # Get targets counts
        self.targets[int(action) + 1] += 1
        return action, state

class HorizonDoubleDQN(DoubleDQN):
    def _on_step(self):
        super()._on_step()
     
        self.exploration_rate = .1 + .9 * max(0.0, 1 - self.num_timesteps / 30_000)
        self.logger.record('rollout/exploration_rate', self.exploration_rate)

def run_seed(name, seed, folder, rows):
    spec = SETTINGS.copy(); algorithm = 'double_dqn'
   
    env = ScalingMemoryEnv(load_workloads('train'), load_calibration(), normalized_observation=True,
        target_actions=True, scaling_cooldown_seconds=3, random_initial_workers=True,
        training_reward_scale=.02)
    model = create_dqn(env, seed=seed, algorithm=HorizonDoubleDQN,
                       policy=QuadraticDQNPolicy, verbose=0, device='cpu', **spec)
    callback = Progress(folder, seed)
    validation = load_workloads('validation')

    monitor = {w['name'] for w in validation if w['name'].endswith(('_01', '_04'))}
    for target in CHECKPOINTS:
        if target:
            model.learn(target - model.num_timesteps, reset_num_timesteps=model.num_timesteps == 0, callback=callback)
            assert model.num_timesteps == target
        
        path = folder / 'models' / f'seed{seed}_{target}.zip'
        model.save(path)

        write_json(path.with_suffix('.json'), dict(candidate=name, algorithm=algorithm, seed=seed,
            timesteps=target, observation='scaling_memory_8_v1', normalized_observation=True,
            action_mode='target_1_to_10', max_workers=10, scaling_cooldown_seconds=3,
            evaluation_env='agent.scaling_memory_env.ScalingMemoryEnv'))

        for initial in ((1, 9) if target >= 30_000 else (9,)):
            for index, workload in enumerate(validation):
                if target < 30_000 and workload['name'] not in monitor: continue
                recorder = ActionRecorder(model)

                result = evaluate_workload(recorder, workload, load_calibration(), initial_workers=initial,
                    normalize_observation=True, target_actions=True, evaluation_seed=10000 + seed * 100 + index,
                    scaling_cooldown_seconds=3, env_class=ScalingMemoryEnv,
                    output=folder / 'cases' / f'seed{seed}_{target}' if initial == 9 and workload['name'] in CASES else None,
                    controller=name)
                result.pop('latencies')

                rows.append(dict(candidate=name, seed=seed, training_steps=target, initial_workers=initial,
                    worker_targets=sorted(recorder.targets), **result))
        summaries, aggregate = report(folder, rows)
        summary = next(r for r in summaries if r['seed'] == seed and r['training_steps'] == target and r['initial_workers'] == 9 and r['load_level'] == 'all')
        print('CHECKPOINT: ' + json.dumps(summary), flush=True)
    env.close()
    return rows

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/quadratic_dqn'/datetime.now().strftime('%Y%m%d_%H%M%S'))
    args = parser.parse_args(); torch.set_num_threads(1)
    output = args.output.resolve()

    (output/'models').mkdir(parents=True, exist_ok=False)
    files = [p for split in ('train','validation') for p in (ROOT/'workloads'/split).glob('*.json')]
    protocol = json.loads((RETAINED_RESULTS/'protocol.json').read_text())

    protocol.update(calibration=load_calibration(),
        workload_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    write_json(output/'protocol.json',protocol)
    shutil.copy2(RETAINED_RESULTS/'reference_runs.csv',output/'reference_runs.csv')
    write_json(output/'manifest.json',dict(spec=SETTINGS, seeds=[0,1,2], checkpoints=CHECKPOINTS,
        source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            map(Path,('agent/train_quadratic_dqn.py','agent/quadratic_dqn.py','agent/double_dqn.py','agent/scaling_memory_env.py'))}))
    rows=[]

    for seed in (0,1,2): rows=run_seed('quadratic_dqn',seed,output,rows)
    from agent.report_quadratic_dqn import main as summarize
    summarize(output)
    print('COMPLETE: '+str(output),flush=True)


if __name__ == '__main__': main()

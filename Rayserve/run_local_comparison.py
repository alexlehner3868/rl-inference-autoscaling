import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
import psutil
import yaml

from Rayserve.compare_live import compare_batch
from Rayserve.live_autoscale import dashboard_headers


ROOT = Path(__file__).resolve().parent.parent
DASHBOARD = 'http://127.0.0.1:8265'
METHODS = {
    'ray_auto': ('ray_auto', None),
    'fixed': ('fixed', None),
    'queue': ('queue', None),
    'predictive': ('predictive', None),
    'dqn_vanilla': ('dqn', 'results/archive/old_workloads_20261211/models/updated_dqn/vanilla_seed1.zip'),
    'dqn_dueling': ('dqn', 'results/archive/old_workloads_20261211/models/updated_dqn/dueling_seed2.zip'),
    'dqn_nstep': ('dqn', 'results/archive/old_workloads_20261211/models/updated_dqn/nstep_seed1.zip'),
    'dqn_dueling_nstep': ('dqn', 'results/archive/old_workloads_20261211/models/updated_dqn/dueling_nstep_seed1.zip'),
    'two_dqn': ('dqn', 'results/archive/old_workloads_20261211/two_dqn_tuning/run_20261128_231426_206642/models/two_dqn_seed1.zip'),
    'ppo': ('ppo', 'results/archive/old_workloads_20261211/models/ppo_target10_cost2_seed1.zip'),
    'ddpg': ('ddpg', 'results/archive/old_workloads_20261211/models/ddpg_cost1_seed1.zip'),
    'dqn_dueling_cooldown': ('dqn', 'results/archive/old_workloads_20261211/dueling_cooldown/20261210_restored/best_model.zip'),
    'quadratic_dqn': ('dqn', 'results/archive/old_workloads_20261211/quadratic_dqn/20261207/best_model.zip')}
MODEL_METHODS = {name: method for name, method in METHODS.items() if method[1] is not None}
BASELINE_METHODS = {name: METHODS[name] for name in ('fixed', 'queue', 'predictive')}
DUELING_COOLDOWN_METHOD = {'dqn_dueling_cooldown': METHODS['dqn_dueling_cooldown']}
RAY_AUTO_METHOD = {'ray_auto': METHODS['ray_auto']}
SETTINGS = ['--duration', '0', '--workers', '7', '--max-workers', '10',
            '--queue-size', '50', '--deadline', '1', '--request-timeout', '4',
            '--add-threshold', '3', '--remove-threshold', '1', '--patience', '10',
            '--forecast-window', '5', '--predictive-down-steps', '5']


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_environment():
    # Start measuring CPU usage.
    list(psutil.process_iter(['cpu_percent']))
    cpu = psutil.cpu_percent(interval=3)

    # Only collect information from processes that are still running.
    fields = ['pid', 'name', 'cpu_percent']
    busiest = [p.info for p in psutil.process_iter(fields, ad_value=0.0)]

    return {'cpu_percent': cpu,
        'available_memory_bytes': psutil.virtual_memory().available,
        'busiest_processes': sorted(busiest, key=lambda p: p['cpu_percent'], reverse=True)[:5]}


def deploy(native, config=None):
    filename = 'serve_autoscaling_config.yaml' if native else 'serve_config.yaml'
    config = (json.loads(json.dumps(config)) if config is not None else
              yaml.safe_load((ROOT / 'Rayserve' / filename).read_text()))
    # A new runtime environment avoids reusing a builder process that has an
    # older local Python module cached. Use the actual worker source version.
    for app in config['applications']:
        if app['name'] == 'camera-app':
            env = app.setdefault('runtime_env', {}).setdefault('env_vars', {})
            env['YOLO_SERVICE_VERSION'] = fingerprint(ROOT / 'Rayserve/serve_yolo.py')
    config['http_options'] = {'host': '127.0.0.1', 'port': 8000}
    response = requests.put(DASHBOARD + '/api/serve/applications/', json=config,
                            headers=dashboard_headers(), timeout=60)
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        response = requests.get(DASHBOARD + '/api/serve/applications/',
                                headers=dashboard_headers(), timeout=10)
        app = response.json()['applications'].get('camera-app', {})
        if app.get('status') == 'RUNNING' and app.get('external_scaler_enabled') == (not native):
            return
        time.sleep(2)


def checked_summary(folder):
    path = folder / 'summary.json'
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    return row


def reports(output, workloads, methods):
    rows = [checked_summary(p.parent) for p in sorted(output.glob('*/summary.json'))]
    columns = ['controller', 'workload', 'on_time_percentage', 'total_reward',
               'arrived', 'on_time', 'late', 'dropped_full', 'dropped_deadline',
               'failed', 'unfinished_frames', 'worker_seconds', 'scaling_changes']
    with (output / 'partial_comparison.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)
    overall = []
    for name in methods:
        selected = [r for r in rows if r['controller'] == name]
        if not selected:
            continue
        arrivals = sum(r['arrived'] for r in selected)
        overall.append({
            'controller': name, 'completed_workloads': len(selected),
            'complete': len(selected) == len(workloads),
            'initial_workers': selected[0]['initial_replicas'],
            'on_time_percentage': 100 * sum(r['on_time'] for r in selected) / arrivals,
            'total_reward': sum(r['total_reward'] for r in selected),
            'worker_seconds': sum(r['worker_seconds'] for r in selected),
            'ready_worker_seconds': sum(r['ready_worker_seconds'] for r in selected),
            'unfinished_frames': sum(r['unfinished_frames'] for r in selected),
            'dropped_frames': sum(r['dropped_full'] + r['dropped_deadline'] for r in selected),
            'failed_requests': sum(r['failed'] for r in selected),
            'late_frames': sum(r['late'] for r in selected),
            'scaling_changes': sum(r['scaling_changes'] for r in selected),
        })
    if overall:
        with (output / 'overall.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=overall[0])
            writer.writeheader()
            writer.writerows(overall)
        # Report standard and stress separately, without tuning on either test group.
        levels = {p.stem: json.loads(p.read_text())['load_level'] for p in workloads}
        breakdown = []
        for total in overall:
            for level in ('standard', 'stress'):
                group = [r for r in rows if r['controller'] == total['controller']
                         and levels[r['workload']] == level]
                if not group:
                    continue
                breakdown.append(dict(controller=total['controller'], load_level=level,
                    completed_workloads=len(group), expected_workloads=sum(v == level for v in levels.values()),
                    on_time_percentage=100 * sum(r['on_time'] for r in group) / sum(r['arrived'] for r in group),
                    **{k: sum(r[k] for r in group) for k in ('worker_seconds', 'ready_worker_seconds',
                        'total_reward', 'scaling_changes', 'failed', 'unfinished_frames')}))
        with (output / 'breakdown.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(breakdown[0]), lineterminator='\n')
            writer.writeheader(); writer.writerows(breakdown)
    return rows, overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    method_group = parser.add_mutually_exclusive_group()
    method_group.add_argument('--methods', nargs='+', choices=METHODS)
    method_group.add_argument('--models-only', action='store_true')
    method_group.add_argument('--baselines-only', action='store_true')
    method_group.add_argument('--dueling-cooldown-only', action='store_true')
    method_group.add_argument('--ray-auto-only', action='store_true')
    parser.add_argument('--initial-workers', type=int, default=None)
    args = parser.parse_args()
    if args.methods is not None:
        methods = {name: METHODS[name] for name in args.methods}
    elif args.models_only:
        methods = MODEL_METHODS
    elif args.baselines_only:
        methods = BASELINE_METHODS
    elif args.dueling_cooldown_only:
        methods = DUELING_COOLDOWN_METHOD
    elif args.ray_auto_only:
        methods = RAY_AUTO_METHOD
    else:
        methods = METHODS
    # Fixed keeps its selected seven workers; adaptive controllers normally start at one.
    # Native Ray uses the minimum in its separately tuned autoscaling configuration.
    initial_workers = {name: (7 if controller == 'fixed' else args.initial_workers or 1)
                       for name, (controller, _) in methods.items() if controller != 'ray_auto'}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'logs').mkdir(exist_ok=True)
    workloads = sorted((ROOT / 'workloads' / args.split).glob('*.json'))
    models = {}
    for name, (controller, model) in methods.items():
        if model:
            path = ROOT / model
            models[name] = {'path': model, 'sha256': fingerprint(path),
                            'metadata': json.loads(path.with_suffix('.json').read_text())}
    plan = {'methods': methods, 'models': models, 'settings': SETTINGS,
            'split': args.split, 'initial_workers': initial_workers,
            'workloads': {p.name: fingerprint(p) for p in workloads},
            'video_sha256': fingerprint(ROOT / 'TrafficCamData/Dataset_A/cam_1.mp4'),
            'weights_sha256': fingerprint(ROOT / 'yolo11n.pt'),
            'live_runner_sha256': fingerprint(ROOT / 'Rayserve/live_autoscale.py'),
            'service_sha256': fingerprint(ROOT / 'Rayserve/serve_yolo.py'),
            'batch_runner_sha256': fingerprint(Path(__file__)),
            'service_config_sha256': fingerprint(ROOT / 'Rayserve/serve_config.yaml'),
            'autoscaler_config_sha256': fingerprint(ROOT / 'Rayserve/serve_autoscaling_config.yaml'),
            'reward': 'on_time - 2*failed_frames - worker_seconds - 0.25*scaling_changes'}
    # JSON conversion also makes tuple/list comparisons consistent on resume.
    plan = json.loads(json.dumps(plan))
    manifest_file = output / 'manifest.json'
    if not manifest_file.exists():
        import importlib.metadata
        write_json(manifest_file, {'plan': plan, 'started': datetime.now().isoformat(),
                                  'machine': platform.platform(), 'logical_cpus': os.cpu_count(),
                                  'versions': {p: importlib.metadata.version(p) for p in
                                               ('ray', 'torch', 'ultralytics', 'stable-baselines3')},
                                  'ppo_note': 'Selected existing 10-worker PPO trained with cost 2; live evaluation uses cost 1.'})
    state = {'pid': os.getpid(), 'total_runs': len(methods) * len(workloads), 'split': args.split}

    def progress(status, current):
        state.update(status=status, current=current, updated=datetime.now().isoformat(),
                     completed_runs=len(list(output.glob('*/summary.json'))))
        write_json(output / 'status.json', state)

    for name, (controller, model) in methods.items():
        remaining = [p for p in workloads if checked_summary(output / f'{name}_{p.stem}') is None]
        if not remaining:
            continue
        progress('deploying', name)
        write_json(output / 'logs' / f'{name}_environment.json', check_environment())
        deploy(controller == 'ray_auto')
        for workload in remaining:
            case = f'{name}_{workload.stem}'
            folder = output / case
            for attempt in range(2):
                progress('running', case)
                command = [sys.executable, '-m', 'Rayserve.live_autoscale',
                           '--controller', controller, '--workload', str(workload),
                           '--output', str(folder), *SETTINGS]
                if controller != 'ray_auto':
                    command += ['--initial-workers', str(initial_workers[name])]
                if model:
                    command += ['--model', str(ROOT / model)]
                print(f'Starting {case} (attempt {attempt + 1})', flush=True)
                with (output / 'logs' / f'{case}_attempt{attempt + 1}_{time.time_ns()}.log').open('w') as log:
                    process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    process.wait()
                    row = checked_summary(folder)
                row.update(controller_type=controller, controller=name,
                           model_path=model, model_sha256=models.get(name, {}).get('sha256'))
                write_json(folder / 'summary.json', row)
                reports(output, workloads, methods)
                progress('running', case)
                print(f'Completed {case}: {row["on_time_percentage"]:.2f}% on time, '
                      f'reward {row["total_reward"]:.2f}', flush=True)
                break
        _, overall = reports(output, workloads, methods)
        result = next(r for r in overall if r['controller'] == name)
        print('METHOD COMPLETE: ' + json.dumps(result), flush=True)
    compare_batch(output, controllers=list(methods), split=args.split)
    progress('complete', None)
    # Release YOLO replicas after all runs; preserve any unrelated apps.
    response = requests.get(DASHBOARD + '/api/serve/applications/',
                            headers=dashboard_headers(), timeout=10)
    if set(response.json()['applications']) == {'camera-app'}:
        response = requests.delete(DASHBOARD + '/api/serve/applications/',
                                   headers=dashboard_headers(), timeout=30)


if __name__ == '__main__':
    main()

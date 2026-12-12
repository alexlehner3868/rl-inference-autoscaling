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
    'dqn_vanilla': ('dqn', 'archive/old_workloads_20261211/results/models/updated_dqn/vanilla_seed1.zip'),
    'dqn_dueling': ('dqn', 'archive/old_workloads_20261211/results/models/updated_dqn/dueling_seed2.zip'),
    'dqn_nstep': ('dqn', 'archive/old_workloads_20261211/results/models/updated_dqn/nstep_seed1.zip'),
    'dqn_dueling_nstep': ('dqn', 'archive/old_workloads_20261211/results/models/updated_dqn/dueling_nstep_seed1.zip'),
    'two_dqn': ('dqn', 'archive/old_workloads_20261211/results/two_dqn_tuning/run_20261128_231426_206642/models/two_dqn_seed1.zip'),
    'ppo': ('ppo', 'archive/old_workloads_20261211/results/models/ppo_target10_cost2_seed1.zip'),
    'ddpg': ('ddpg', 'archive/old_workloads_20261211/results/models/ddpg_cost1_seed1.zip'),
    'dqn_dueling_cooldown': ('dqn', 'archive/old_workloads_20261211/results/dueling_cooldown/20261210_restored/best_model.zip'),
    'quadratic_dqn': ('dqn', 'archive/old_workloads_20261211/results/quadratic_dqn/20261207/best_model.zip'),
}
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
    """Record idle load and catch another runaway crash-reporting helper."""
    processes = []
    for process in psutil.process_iter(['name']):
        try:
            process.cpu_percent()
            processes.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    cpu = psutil.cpu_percent(interval=3)
    busiest = []
    for process in processes:
        try:
            usage = process.cpu_percent()
            name = process.name()
            busiest.append({'pid': process.pid, 'name': name, 'cpu_percent': usage})
            if 'crashpad_handler' in name and usage > 100:
                raise RuntimeError(f'Background crash helper PID {process.pid} is using {usage}% CPU')
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return {'cpu_percent': cpu, 'available_memory_bytes': psutil.virtual_memory().available,
            'busiest_processes': sorted(busiest, key=lambda p: p['cpu_percent'], reverse=True)[:5]}


def deploy(native, config=None):
    response = requests.get(DASHBOARD + '/api/serve/applications/',
                            headers=dashboard_headers(), timeout=10)
    response.raise_for_status()
    other_apps = set(response.json()['applications']) - {'camera-app'}
    if other_apps:
        raise RuntimeError(f'Another application is using this Ray instance: {other_apps}')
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
    response.raise_for_status()
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        response = requests.get(DASHBOARD + '/api/serve/applications/',
                                headers=dashboard_headers(), timeout=10)
        response.raise_for_status()
        app = response.json()['applications'].get('camera-app', {})
        if app.get('status') == 'DEPLOY_FAILED':
            raise RuntimeError(f'YOLO deployment failed: {app.get("message")}')
        if app.get('status') == 'RUNNING' and app.get('external_scaler_enabled') == (not native):
            return
        time.sleep(2)
    raise TimeoutError('YOLO deployment did not become ready within three minutes')


def checked_summary(folder):
    path = folder / 'summary.json'
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    accounted = sum(row[k] for k in ('on_time', 'late', 'dropped_full',
                                    'dropped_deadline', 'failed', 'unfinished_frames'))
    if row['arrived'] != row['scheduled_frames'] or accounted != row['arrived']:
        raise ValueError(f'Incomplete frame accounting: {path}')
    if not (folder / 'live_timeline.png').exists():
        raise ValueError(f'Run did not finish saving its graph: {folder}')
    return row


def reports(output, workloads):
    rows = [checked_summary(p.parent) for p in sorted(output.glob('*/summary.json'))]
    columns = ['controller', 'workload', 'on_time_percentage', 'total_reward',
               'arrived', 'on_time', 'late', 'dropped_full', 'dropped_deadline',
               'failed', 'unfinished_frames', 'worker_seconds', 'scaling_changes']
    with (output / 'partial_comparison.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)
    overall = []
    for name in METHODS:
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
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--initial-workers', type=int, default=None)
    args = parser.parse_args()
    if len(set(args.methods)) != len(args.methods):
        parser.error('List each method only once')
    if args.initial_workers is not None and not 1 <= args.initial_workers <= 10:
        parser.error('Initial workers must be between one and ten')
    methods = {name: METHODS[name] for name in args.methods}
    # Fixed keeps its selected seven workers; adaptive controllers normally start at one.
    # Native Ray uses the minimum in its separately tuned autoscaling configuration.
    initial_workers = {name: (7 if controller == 'fixed' else args.initial_workers or 1)
                       for name, (controller, _) in methods.items() if controller != 'ray_auto'}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'logs').mkdir(exist_ok=True)
    status_file = output / 'status.json'
    if status_file.exists() and json.loads(status_file.read_text()).get('reuse_completed_runs_for_final_comparison') is False:
        raise ValueError('This batch was invalidated by an environment change; use a new output directory')
    workloads = sorted((ROOT / 'workloads' / args.split).glob('*.json'))
    expected_count = 20 if args.split == 'validation' else 10
    if len(workloads) != expected_count:
        raise ValueError(f'Expected exactly {expected_count} {args.split} workloads')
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
    if manifest_file.exists():
        if json.loads(manifest_file.read_text())['plan'] != plan:
            raise ValueError('Inputs changed since this batch started; use a new output directory')
    else:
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

    try:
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
                        deadline = time.monotonic() + 720
                        try:
                            while process.poll() is None:
                                try:
                                    process.wait(timeout=15)
                                except subprocess.TimeoutExpired:
                                    progress('running', case)
                                    if time.monotonic() > deadline:
                                        raise TimeoutError(f'{case} exceeded 12 minutes')
                            if process.returncode:
                                raise RuntimeError(f'{case} exited {process.returncode}; see its log')
                            row = checked_summary(folder)
                            if row is None:
                                raise RuntimeError(f'{case} did not save results')
                            if controller != 'ray_auto' and row['initial_replicas'] != initial_workers[name]:
                                raise ValueError(f'{case} started with the wrong worker count')
                        except BaseException as error:
                            process.terminate()
                            try:
                                process.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                process.kill()
                                process.wait()
                            if folder.exists():
                                failed = output / 'failed_attempts'
                                failed.mkdir(exist_ok=True)
                                folder.rename(failed / f'{case}_{time.time_ns()}')
                            if attempt == 1 or not isinstance(error, (RuntimeError, TimeoutError, ValueError)):
                                raise
                            deploy(controller == 'ray_auto')
                            continue
                    row.update(controller_type=controller, controller=name,
                               model_path=model, model_sha256=models.get(name, {}).get('sha256'))
                    write_json(folder / 'summary.json', row)
                    reports(output, workloads)
                    progress('running', case)
                    print(f'Completed {case}: {row["on_time_percentage"]:.2f}% on time, '
                          f'reward {row["total_reward"]:.2f}', flush=True)
                    break
            _, overall = reports(output, workloads)
            result = next(r for r in overall if r['controller'] == name)
            print('METHOD COMPLETE: ' + json.dumps(result), flush=True)
        compare_batch(output, controllers=list(methods), split=args.split)
        progress('complete', None)
        # Release YOLO replicas after all runs; preserve any unrelated apps.
        response = requests.get(DASHBOARD + '/api/serve/applications/',
                                headers=dashboard_headers(), timeout=10)
        response.raise_for_status()
        if set(response.json()['applications']) == {'camera-app'}:
            response = requests.delete(DASHBOARD + '/api/serve/applications/',
                                       headers=dashboard_headers(), timeout=30)
            response.raise_for_status()
    except BaseException as error:
        state['error'] = str(error)
        progress('interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', state.get('current'))
        raise


if __name__ == '__main__':
    main()

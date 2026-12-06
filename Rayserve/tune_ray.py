import argparse
import csv
import json
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

from Rayserve.run_local_comparison import (
    ROOT, SETTINGS, check_environment, checked_summary, deploy, fingerprint, write_json,
)

MINIMUMS = (1, 3, 5, 7)
WORKLOADS = ('flash_crowds_01', 'mass_dropoff_01', 'multi_burst_04', 'mixed_churn_04')
REPEATS = 1
CONFIG_PATH = ROOT / 'Rayserve/serve_autoscaling_config.yaml'


def candidate_config(base, minimum):
    config = json.loads(json.dumps(base))
    scaling = config['applications'][0]['deployments'][0]['autoscaling_config']
    scaling.update(min_replicas=minimum, initial_replicas=minimum, max_replicas=10)
    return config


def cases():
    # Reverse candidate order and rotate workloads to reduce order effects.
    for repeat in range(REPEATS):
        workloads = WORKLOADS[repeat:] + WORKLOADS[:repeat]
        minimums = MINIMUMS if repeat == 0 else tuple(reversed(MINIMUMS))
        for workload in workloads:
            for minimum in minimums:
                yield repeat, workload, minimum, f'repeat{repeat + 1}_min{minimum}_{workload}'


def collect(tuning):
    rows = []
    for repeat, workload, minimum, name in cases():
        if not (tuning / name / 'live_timeline.png').exists():
            continue
        row = checked_summary(tuning / name)
        if row is not None:
            if row.get('deadline_policy') != 'arrival_budget_v1':
                raise ValueError(f'Wrong deadline policy in {name}')
            rows.append(dict(row, minimum_workers=minimum, repeat=repeat + 1))
    for path in sorted(tuning.glob('confirmation_min*/summary.json')):
        if not (path.parent / 'live_timeline.png').exists():
            continue
        row = checked_summary(path.parent)
        if row.get('deadline_policy') != 'arrival_budget_v1':
            raise ValueError(f'Wrong deadline policy in {path}')
        minimum = row['ray_autoscaling_config']['min_replicas']
        rows.append(dict(row, minimum_workers=minimum, repeat=2))
    return rows


def report(tuning):
    rows = collect(tuning)
    columns = ['minimum_workers', 'repeat', 'workload', 'arrived', 'on_time',
               'on_time_percentage', 'worker_seconds', 'total_reward',
               'dropped_full', 'dropped_deadline', 'late', 'failed',
               'unfinished_frames', 'scaling_changes']
    with (tuning / 'runs.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)
    ranking = []
    for minimum in MINIMUMS:
        selected = [r for r in rows if r['minimum_workers'] == minimum]
        if {r['workload'] for r in selected} != set(WORKLOADS):
            continue
        def split_total(key):
            # Average repeated cases first, preserving equal workload weights.
            return sum(sum(r[key] for r in selected if r['workload'] == workload) /
                       sum(r['workload'] == workload for r in selected) for workload in WORKLOADS)
        ranking.append({
            'minimum_workers': minimum,
            'runs': len(selected),
            'on_time_percentage': 100 * split_total('on_time') / split_total('arrived'),
            'mean_split_reward': split_total('total_reward'),
            'mean_split_worker_seconds': split_total('worker_seconds'),
            'mean_split_dropped_frames': split_total('dropped_full') + split_total('dropped_deadline'),
            'mean_split_scaling_changes': split_total('scaling_changes'),
        })
    ranking.sort(key=lambda r: (r['mean_split_reward'], r['on_time_percentage'],
                               -r['mean_split_worker_seconds'], -r['minimum_workers']), reverse=True)
    if ranking:
        with (tuning / 'ranking.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=ranking[0])
            writer.writeheader()
            writer.writerows(ranking)
    return rows, ranking


def plot_results(tuning, ranking):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(14, 4))
    ranking = sorted(ranking, key=lambda row: row['minimum_workers'])
    for axis, metric, label in zip(axes, ('on_time_percentage', 'mean_split_worker_seconds', 'mean_split_reward'),
                                   ('On-time frames (%)', 'Worker-seconds per four workloads',
                                    'Reward per four workloads')):
        axis.plot([r['minimum_workers'] for r in ranking], [r[metric] for r in ranking], marker='o')
        axis.set(xlabel='Minimum ready workers', ylabel=label, xticks=MINIMUMS)
        axis.grid(alpha=.25)
    figure.suptitle('Ray tuning: four workloads; two finalists repeated on one difficult workload')
    figure.tight_layout()
    figure.savefig(tuning / 'tuning.png', dpi=160)
    plt.close(figure)


def run_process(command, log, progress, timeout=720):
    with log.open('w') as file:
        process = subprocess.Popen(command, cwd=ROOT, stdout=file, stderr=subprocess.STDOUT)
        started = time.monotonic()
        try:
            while process.poll() is None:
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    progress()
                    if time.monotonic() - started > timeout:
                        raise TimeoutError(f'Run exceeded {timeout} seconds; see {log}')
            if process.returncode:
                raise RuntimeError(f'Run exited {process.returncode}; see {log}')
        except BaseException:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    tuning = output / 'tuning'
    tuning.mkdir(parents=True, exist_ok=True)
    (tuning / 'logs').mkdir(exist_ok=True)
    manifest_file = tuning / 'manifest.json'
    existing = json.loads(manifest_file.read_text()) if manifest_file.exists() else None
    base = existing['base_config'] if existing else yaml.safe_load(CONFIG_PATH.read_text())
    plan = {
        'base_config': base, 'minimums': list(MINIMUMS), 'repeats': REPEATS,
        'workloads': {name: fingerprint(ROOT / f'workloads/validation/{name}.json') for name in WORKLOADS},
        'live_runner_sha256': fingerprint(ROOT / 'Rayserve/live_autoscale.py'),
        'service_sha256': fingerprint(ROOT / 'Rayserve/serve_yolo.py'),
        'tuner_sha256': fingerprint(Path(__file__)),
        'deployment_runner_sha256': fingerprint(ROOT / 'Rayserve/run_local_comparison.py'),
        'weights_sha256': fingerprint(ROOT / 'yolo11n.pt'),
        'video_sha256': fingerprint(ROOT / 'TrafficCamData/Dataset_A/cam_1.mp4'),
        'settings': SETTINGS,
        'confirmation_runs': 2,
        'selection': 'Screen all four minima on four full workloads. Repeat the top two by reward on their hardest workload. Average repeats within each workload, then choose the finalist with highest split reward; ties prefer on-time rate, fewer worker-seconds, then lower minimum.',
        'measurement': 'Initial replicas are ready before the run, as for the fixed baseline. All allocated replicas during the workload are charged; scaling startup during the run is included.',
    }
    if existing and existing != plan:
        raise ValueError('Tuning inputs changed; use a new output directory')
    write_json(manifest_file, plan)
    state = {'stage': 'tuning', 'total_tuning_runs': len(list(cases())) + 2}
    announced = set()

    def progress():
        state.update(updated=datetime.now().isoformat(), completed_tuning_runs=len(collect(tuning)))
        if state['stage'] == 'comparison':
            path = output / 'full_comparison/status.json'
            if path.exists():
                state['comparison'] = json.loads(path.read_text())
            summary = output / 'full_comparison/overall.csv'
            if summary.exists():
                with summary.open() as file:
                    for row in csv.DictReader(file):
                        if row.get('complete') == 'True' and row['controller'] not in announced:
                            print('METHOD COMPLETE: ' + json.dumps(row), flush=True)
                            announced.add(row['controller'])
        write_json(output / 'status.json', state)

    try:
        for repeat, workload, minimum, name in cases():
            folder = tuning / name
            if (folder / 'live_timeline.png').exists() and checked_summary(folder) is not None:
                continue
            state['current'] = name
            progress()
            write_json(tuning / 'logs' / f'{name}_environment.json', check_environment())
            config = candidate_config(base, minimum)
            for attempt in range(2):
                # Preserve incomplete output if a previous process was interrupted.
                if folder.exists():
                    failed = tuning / 'failed_attempts'
                    failed.mkdir(exist_ok=True)
                    folder.rename(failed / f'{name}_{time.time_ns()}')
                deploy(True, config)
                command = [sys.executable, '-m', 'Rayserve.live_autoscale',
                           '--controller', 'ray_auto', '--workload', str(ROOT / f'workloads/validation/{workload}.json'),
                           '--output', str(folder), *SETTINGS]
                print(f'TUNING START: {name}', flush=True)
                try:
                    run_process(command, tuning / 'logs' / f'{name}_attempt{attempt + 1}_{time.time_ns()}.log', progress)
                    row = checked_summary(folder)
                    if row is None:
                        raise RuntimeError('Run did not save a summary')
                    break
                except (RuntimeError, TimeoutError, ValueError):
                    if attempt == 1:
                        raise
            rows, ranking = report(tuning)
            progress()
            print(f'TUNING COMPLETE: {name}: {row["on_time_percentage"]:.2f}% on time, reward {row["total_reward"]:.2f}', flush=True)
        rows, ranking = report(tuning)
        if len(ranking) != len(MINIMUMS):
            raise RuntimeError('Cannot select a configuration from incomplete tuning')
        confirmation_file = tuning / 'confirmation_plan.json'
        if confirmation_file.exists():
            confirmation = json.loads(confirmation_file.read_text())
        else:
            finalists = [row['minimum_workers'] for row in ranking[:2]]
            def on_time_for_workload(workload):
                selected_rows = [r for r in rows if r['minimum_workers'] in finalists and r['workload'] == workload]
                return sum(r['on_time'] for r in selected_rows) / sum(r['arrived'] for r in selected_rows)
            confirmation = {'finalists': finalists, 'workload': min(WORKLOADS, key=on_time_for_workload)}
            write_json(confirmation_file, confirmation)
        for minimum in confirmation['finalists']:
            workload = confirmation['workload']
            name = f'confirmation_min{minimum}_{workload}'
            folder = tuning / name
            if (folder / 'live_timeline.png').exists() and checked_summary(folder) is not None:
                continue
            state.update(stage='confirmation', current=name)
            progress()
            write_json(tuning / 'logs' / f'{name}_environment.json', check_environment())
            for attempt in range(2):
                if folder.exists():
                    failed = tuning / 'failed_attempts'
                    failed.mkdir(exist_ok=True)
                    folder.rename(failed / f'{name}_{time.time_ns()}')
                deploy(True, candidate_config(base, minimum))
                print('CONFIRMATION START: ' + name, flush=True)
                command = [sys.executable, '-m', 'Rayserve.live_autoscale', '--controller', 'ray_auto',
                           '--workload', str(ROOT / f'workloads/validation/{workload}.json'),
                           '--output', str(folder), *SETTINGS]
                try:
                    run_process(command, tuning / 'logs' / f'{name}_attempt{attempt + 1}_{time.time_ns()}.log', progress)
                    if checked_summary(folder) is None:
                        raise RuntimeError('Confirmation did not save results')
                    break
                except (RuntimeError, TimeoutError, ValueError):
                    if attempt == 1:
                        raise
            report(tuning)
            progress()
            print('CONFIRMATION COMPLETE: ' + name, flush=True)
        rows, ranking = report(tuning)
        plot_results(tuning, ranking)
        winner = next(row for row in ranking if row['minimum_workers'] in confirmation['finalists'])
        selected = candidate_config(base, winner['minimum_workers'])
        # Avoid overwriting a configuration edited by someone during the runs.
        current = yaml.safe_load(CONFIG_PATH.read_text())
        if current != base and current != selected:
            raise RuntimeError('Ray config was edited during tuning; results are saved, but freezing stopped')
        write_json(output / 'selected_ray_config.json', {
            'config': selected, 'winner': winner, 'ranking': ranking,
            'confirmation': confirmation,
            'selection_rule': plan['selection'], 'tuning_manifest_sha256': fingerprint(manifest_file),
        })
        temporary = CONFIG_PATH.with_suffix('.tmp')
        temporary.write_text(yaml.safe_dump(selected, sort_keys=False))
        temporary.replace(CONFIG_PATH)
        print('FROZEN RAY CONFIG: ' + json.dumps(winner), flush=True)
        state.update(stage='comparison', current=None)
        progress()
        # No overlap: every controller runs against the same local service alone.
        run_process([sys.executable, '-m', 'Rayserve.run_local_comparison',
                     '--output', str(output / 'full_comparison')],
                    output / f'comparison_{time.time_ns()}.log', progress, timeout=48 * 3600)
        progress()
        state.update(stage='complete', current=None)
        progress()
        print('FULL COMPARISON COMPLETE: ' + str(output / 'full_comparison/overall.csv'), flush=True)
    except BaseException as error:
        state.update(stage='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', error=str(error))
        progress()
        raise


if __name__ == '__main__':
    main()

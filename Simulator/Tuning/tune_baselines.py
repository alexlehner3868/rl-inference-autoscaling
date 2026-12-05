"""Tune predictive and queue controllers using the simulator only."""

import argparse
import csv
import json
from datetime import datetime
from itertools import product
from pathlib import Path

from Simulator.Simulator_queue import Simulator, SimulatorConfig
from Simulator.baseline_controllers import QueueThresholdController
from Simulator.predictive_baseline import PredictiveController


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CALIBRATION = ROOT / 'results' / 'benchmark_20261128_150601'


def load_calibration(folder):
    parameters = json.loads((folder / 'simulator_parameters.json').read_text())
    summary = json.loads((folder / 'summary.json').read_text())
    return {
        'service_seconds': parameters['service_time_mean_seconds'],
        'service_std_seconds': parameters.get('service_time_std_seconds',
                                              summary['timings_ms']['service_ms']['std'] / 1000),
        'startup_seconds': parameters['startup_mean_seconds'],
        'startup_std_seconds': parameters.get('startup_time_std_seconds',
                                              summary['startup_seconds']['std']),
    }


def settings_grid():
    settings = []
    for window, down_steps in product((3, 5, 10), (3, 5, 10)):
        settings.append({'controller': 'predictive', 'window': window, 'down_steps': down_steps})
    for add, remove, patience in product((3, 5, 10), (0, 1), (5, 10, 20)):
        settings.append({'controller': 'queue', 'add': add, 'remove': remove, 'patience': patience})
    return settings


def setting_name(settings):
    if settings['controller'] == 'predictive':
        return f"predictive_w{settings['window']}_d{settings['down_steps']}"
    return f"queue_a{settings['add']}_r{settings['remove']}_p{settings['patience']}"


def run_workload(workload, settings, calibration, seed):
    config = SimulatorConfig(
        camera_fps=workload['camera_fps'],
        decision_seconds=workload['decision_seconds'],
        service_seconds=calibration['service_seconds'],
        service_time_std_seconds=calibration['service_std_seconds'],
        startup_seconds=calibration['startup_seconds'],
        startup_time_std_seconds=calibration['startup_std_seconds'],
        deadline_seconds=1.0,
        queue_capacity_frames=50,
        initial_workers=1,
        max_workers=10,
    )
    sim = Simulator(config, seed=seed)
    if settings['controller'] == 'predictive':
        controller = PredictiveController(settings['window'], settings['down_steps'])
    else:
        controller = QueueThresholdController(settings['add'], settings['remove'], settings['patience'])

    for interval in workload['intervals']:
        now = sim.tick * config.tick_seconds
        steps = round((interval['end_seconds'] - now) / config.decision_seconds)
        if abs(now - interval['start_seconds']) > 1e-6 or steps < 0:
            raise ValueError('Invalid intervals in ' + workload['name'])
        for _ in range(steps):
            cameras = interval['camera_ids']
            action = (controller.choose_action(sim) if settings['controller'] == 'predictive'
                      else controller.choose_action(sim, cameras))
            sim.step(action, cameras)

    final = sim.history[-1]
    if abs(final['time_seconds'] - workload['duration_seconds']) > 1e-6:
        raise ValueError('Duration mismatch in ' + workload['name'])
    return {
        'workload': workload['name'], 'seed': seed,
        'arrived': sim.arrived, 'on_time': sim.on_time,
        'on_time_percentage': 100 * sim.on_time / sim.arrived if sim.arrived else 0,
        'late': sim.late, 'dropped_deadline': sim.dropped_deadline,
        'dropped_full': sim.dropped_full,
        'unfinished_frames': final['waiting'] + final['processing'],
        'worker_seconds': sim.worker_seconds,
        'scaling_changes': sim.action_counts['add'] + sim.action_counts['remove'],
    }


def summarize(settings, rows, workloads, seeds, minimum):
    complete = len(rows) == workloads * len(seeds)
    by_workload = {}
    for row in rows:
        by_workload.setdefault(row['workload'], []).append(row)
    rates = []
    for group in by_workload.values():
        arrived = sum(row['arrived'] for row in group)
        rates.append(100 * sum(row['on_time'] for row in group) / arrived if arrived else 0)
    arrived = sum(row['arrived'] for row in rows)
    return {
        **settings, 'name': setting_name(settings), 'runs': len(rows),
        'complete': complete,
        'meets_target': complete and min(rates, default=0) >= minimum,
        'on_time_percentage': 100 * sum(row['on_time'] for row in rows) / arrived if arrived else 0,
        'worst_workload_percentage': min(rates, default=0),
        'worker_seconds_per_seed': sum(row['worker_seconds'] for row in rows) / len(seeds),
        'late_per_seed': sum(row['late'] for row in rows) / len(seeds),
        'dropped_per_seed': sum(row['dropped_deadline'] + row['dropped_full'] for row in rows) / len(seeds),
        'scaling_changes_per_seed': sum(row['scaling_changes'] for row in rows) / len(seeds),
    }


def rank(rows):
    return sorted((row for row in rows if row['complete']),
                  key=lambda row: (0, row['worker_seconds_per_seed'], -row['worst_workload_percentage'])
                  if row['meets_target'] else
                  (1, -row['worst_workload_percentage'], row['worker_seconds_per_seed']))


def write_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(settings, files, calibration, seeds):
    rows = []
    for file in files:
        workload = json.loads(file.read_text())
        for seed in seeds:
            rows.append(run_workload(workload, settings, calibration, seed))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument('--min-on-time', type=float, default=99.0)
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    if not 0 < args.min_on_time <= 100:
        parser.error('Minimum on-time percentage must be between 0 and 100')
    try:
        seeds = [int(value) for value in args.seeds.split(',')]
    except ValueError:
        parser.error('Use comma-separated integer seeds')
    if not seeds or len(set(seeds)) != len(seeds):
        parser.error('Use distinct comma-separated seeds')
    calibration_folder = args.calibration.resolve()
    calibration = load_calibration(calibration_folder)
    train_files = sorted((ROOT / 'workloads' / 'train').glob('*.json'))
    validation_files = sorted((ROOT / 'workloads' / 'validation').glob('*.json'))
    if not train_files or not validation_files:
        parser.error('Training and validation workloads are required')
    output = args.output or ROOT / 'results' / 'baseline_tuning' / datetime.now().strftime('run_%Y%m%d_%H%M%S')
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    experiment = {'calibration_folder': str(calibration_folder), 'calibration': calibration,
                  'train_workloads': len(train_files), 'validation_workloads': len(validation_files),
                  'seeds': seeds, 'min_on_time': args.min_on_time, 'settings': settings_grid()}
    experiment_file = output / 'experiment.json'
    if experiment_file.exists() and json.loads(experiment_file.read_text()) != experiment:
        parser.error('This output folder belongs to a different tuning configuration')
    experiment_file.write_text(json.dumps(experiment, indent=2) + '\n')
    print('Results:', output, flush=True)

    train_summary = []
    for number, settings in enumerate(settings_grid(), start=1):
        name = setting_name(settings)
        result_file = output / (name + '_train.json')
        if result_file.exists():
            rows = json.loads(result_file.read_text())
        else:
            rows = evaluate(settings, train_files, calibration, seeds)
            result_file.write_text(json.dumps(rows, indent=2) + '\n')
        result = summarize(settings, rows, len(train_files), seeds, args.min_on_time)
        train_summary.append(result)
        write_csv(output / 'train_grid.csv', train_summary)
        print(f"{number}/{len(settings_grid())} {name}: "
              f"worst {result['worst_workload_percentage']:.2f}% on time, "
              f"{result['worker_seconds_per_seed']:.0f} worker-seconds per seed", flush=True)

    chosen = []
    for controller in ('queue', 'predictive'):
        top = rank([row for row in train_summary if row['controller'] == controller])
        chosen.append(next(settings for settings in settings_grid() if setting_name(settings) == top[0]['name']))
    (output / 'chosen_settings.json').write_text(json.dumps(chosen, indent=2) + '\n')

    validation_summary, validation_rows = [], []
    for settings in chosen:
        name = setting_name(settings)
        rows = evaluate(settings, validation_files, calibration, seeds)
        validation_rows.extend([{**settings, **row} for row in rows])
        validation_summary.append(summarize(settings, rows, len(validation_files), seeds, args.min_on_time))
        print(f"Validation {name}: {validation_summary[-1]['on_time_percentage']:.2f}% on time, "
              f"worst {validation_summary[-1]['worst_workload_percentage']:.2f}%, "
              f"{validation_summary[-1]['worker_seconds_per_seed']:.0f} worker-seconds per seed", flush=True)
    write_csv(output / 'validation_summary.csv', validation_summary)
    write_csv(output / 'validation_per_workload.csv', validation_rows)
    print('Saved results to:', output, flush=True)


if __name__ == '__main__':
    main()

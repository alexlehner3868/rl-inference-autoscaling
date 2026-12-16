import csv
import json
import shutil
import argparse
from pathlib import Path
import numpy as np
from agent.train_quadratic_dqn import RETAINED_RESULTS, METRICS, write_csv, write_json
OUTPUT = RETAINED_RESULTS
# read the CSV rows from a file, restoring numeric values and lists
def read_rows(path):
    with path.open() as file:
        rows = []
        for row in csv.DictReader(file):
            # CSV values are strings; restore target lists and numeric metrics for analysis.
            for key, value in row.items():
                if key == 'worker_targets': row[key] = json.loads(value)
                else:
                    try: row[key] = float(value)
                    except (ValueError, TypeError): pass
            rows.append(row)
    return rows


def metrics(rows):
    total_arrived = sum(row["arrived"] for row in rows)
    total_on_time = sum(row["on_time"] for row in rows)
    result = {"on_time_percentage": 100 * total_on_time / total_arrived}
    for name in METRICS[1:]:
        result[name] = sum(row[name] for row in rows)
    return result

# Select the best model from a set of candidate training runs
def select_model(comparisons, baseline_rows):
    summaries = read_rows(OUTPUT / 'seed_summary.csv')
    eligible = []
    for comparison in comparisons:
        if comparison['initial_workers'] != 9 or comparison['seeds'] != 3:
            continue
        seeds = [row for row in summaries if row['training_steps'] == comparison['training_steps']
                 and row['initial_workers'] == 9
                 and row['load_level'] == 'all'
                 and row['workloads'] == 20]
        if len(seeds) != 3 or any(row['on_time_percentage'] < 99 for row in seeds):
            continue
        # Each seed must beat its warm-start reference on reward and worker use.
        qualified = True
        for seed in seeds:
            reference_rows = [row for row in baseline_rows if row['condition'] == 'adaptive_warm9' and row['seed'] == seed['seed']]
            reference = metrics(reference_rows)
            if (seed['total_reward'] <= reference['total_reward'] or seed['worker_seconds'] >= reference['worker_seconds']):
                qualified = False
                break
        if qualified:
            eligible.append((comparison, seeds))

    if not eligible:
        return None

    # Choose the best checkpoint, then the seed with the best deadline result.
    comparison, seeds = max(eligible, key=lambda item: item[0]['total_reward_mean'])
    demo = max(seeds, key=lambda row: (row['on_time_percentage'], -row['scaling_changes']))
    steps = int(comparison['training_steps'])
    seed = int(demo['seed'])
    source = OUTPUT / 'models' / f'seed{seed}_{steps}.zip'
    best_model = OUTPUT / 'best_model.zip'
    shutil.copy2(source, best_model)

    protocol = json.loads((OUTPUT / 'protocol.json').read_text())
    metadata = json.loads(source.with_suffix('.json').read_text())
    metadata.update(source_path=str(source),
        calibration=protocol['calibration'],
        reward=protocol['reward'],
        required_observation_definitions=protocol['observation'],
        validation_only=True,
        selection_reason='Every training seed meets 99% on time, improves reward, and saves capacity versus paired warm-start control. Choose highest mean reward configuration; demonstration seed has highest deadline compliance.')
    write_json(OUTPUT / 'best_model.json', metadata)
    selected_path = OUTPUT / 'selected_models.json'
    selected = json.loads(selected_path.read_text()) if selected_path.exists() else {}
    selected.update(configuration=f'quadratic_dqn_{steps}',
        demo_path=str(best_model.resolve()),
        all_training_seed_paths=[str((OUTPUT / 'models' / f'seed{int(row["seed"])}_{steps}.zip').resolve()) for row in seeds],
        model_selection=metadata['selection_reason'],
        selected_comparison=comparison)
    write_json(selected_path, selected)
    write_json(OUTPUT / 'status.json', dict(stage='qualified_model_found',
        configuration=selected['configuration'],
        three_training_seeds_passed=True,
        test_workloads_used=False,
        selected_model=selected['demo_path']))
    return OUTPUT, seed, steps





def main(output=None):
    global OUTPUT
    if output is not None:
        OUTPUT = Path(output)
    rows = read_rows(OUTPUT / 'validation.csv')
    baseline_rows = read_rows(OUTPUT / 'reference_runs.csv')
    comparisons = []
    curves = []

    for row in rows:
        expected_reward = (3 * row['on_time'] - 2 * row['arrived'] - row['worker_seconds'] - 0.25 * row['scaling_changes'])
        assert np.isclose(row['total_reward'], expected_reward, atol=1e-6, rtol=0)
        assert row['arrived'] == sum(row[key] for key in('on_time', 'late', 'dropped_deadline', 'dropped_full', 'unfinished_frames'))
        assert row['peak_workers'] <= 10
        condition = 'adaptive_warm9' if row['initial_workers'] == 9 else 'adaptive_cold1'
        reference = next(item for item in baseline_rows
                         if item['condition'] == condition
                         and item['seed'] == row['seed']
                         and item['workload'] == row['workload'])
        assert row['service_noise_seed'] == reference['service_noise_seed']

    seeds = sorted({int(row['seed']) for row in rows})
    steps = sorted({int(row['training_steps']) for row in rows})
    for initial_workers in (1, 9):
        for training_steps in steps:
            groups = []
            for seed in seeds:
                runs = [row for row in rows if row['initial_workers'] == initial_workers
                        and row['training_steps'] == training_steps
                        and row['seed'] == seed]
                if len(runs) == 20:
                    groups.append(metrics(runs))
            if not groups:
                continue
            comparison = dict(candidate='quadratic_dqn', initial_workers=initial_workers, training_steps=training_steps, seeds=len(groups))
            for name in METRICS:
                values = [group[name] for group in groups]
                comparison[name + '_mean'] = float(np.mean(values))
            for name in METRICS:
                values = [group[name] for group in groups]
                comparison[name + '_std'] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            comparisons.append(comparison)

    # Use the same monitored workloads at every checkpoint for each seed.
    for seed in seeds:
        monitor = {row['workload'] for row in rows
                   if row['seed'] == seed and row['training_steps'] == 0}
        for training_steps in steps:
            runs = [row for row in rows if row['seed'] == seed and row['initial_workers'] == 9
                    and row['training_steps'] == training_steps
                    and row['workload'] in monitor]
            if len(runs) == len(monitor):
                curves.append(dict(candidate='quadratic_dqn', seed=seed,
                                   training_steps=training_steps, workloads=len(runs),
                                   **metrics(runs)))

    if not comparisons:
        return

    write_csv(OUTPUT / 'comparison.csv', comparisons)
    write_csv(OUTPUT / 'learning_curve_values.csv', curves)
    verification_path = OUTPUT / 'verification.json'
    verification = json.loads(verification_path.read_text()) if verification_path.exists() else {}
    verification.update(
        checks=[dict(candidate='quadratic_dqn', checked_evaluations=len(rows), reward=True, frame_accounting=True, paired_noise=True, worker_cap=True)],
        test_workloads_used=False,
        learning_curve_workloads_matched=True)
    write_json(verification_path, verification)
    select_model(comparisons, baseline_rows)
    print(json.dumps(comparisons, indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('results',nargs='?',type=Path,default=RETAINED_RESULTS)
    main(parser.parse_args().results)

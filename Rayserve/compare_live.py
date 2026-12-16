import argparse
import csv
import json
from pathlib import Path


DEFAULT_CONTROLLERS = ('fixed', 'queue', 'predictive')
COLUMNS = (
    'controller', 'workload', 'duration_seconds', 'initial_replicas', 'max_workers', 'frame_deadline_seconds',
    'request_timeout_seconds', 'arrived', 'on_time', 'late', 'dropped_full',
    'dropped_deadline', 'failed', 'unfinished_frames', 'not_on_time_frames',
    'on_time_percentage', 'http_concurrency_limit',
    'worker_seconds', 'ready_worker_seconds',
    'average_workers', 'average_ready_workers', 'p95_latency_seconds',
    'scaling_changes', 'total_reward')
def compare_batch(batch_dir, controllers=DEFAULT_CONTROLLERS, split='validation'):
    summary_paths = sorted(batch_dir.glob('*/summary.json'))
    rows = []
    for path in summary_paths:
        row = json.loads(path.read_text())
        rows.append(row)

    output_file = batch_dir / 'comparison.csv'
    with output_file.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (item['workload'], item['controller'])):
            result = {field: row[field] for field in COLUMNS if field != 'not_on_time_frames'}
            result['not_on_time_frames'] = row['arrived'] - row['on_time']
            writer.writerow(result)
    return output_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('batch_dir', type=Path, help='Directory containing all run folders')
    parser.add_argument('--controllers', nargs='+', default=DEFAULT_CONTROLLERS)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    args = parser.parse_args()
    output_file = compare_batch(args.batch_dir, args.controllers, args.split)
    print('Results saved in:', output_file)


if __name__ == '__main__':
    main()

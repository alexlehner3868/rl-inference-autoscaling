import hashlib
import json

import pytest

from agent.select_capacity_models import best_seed
from Rayserve import run_capacity6_comparison as batch


def test_seed_selection_uses_validation_reward_and_deterministic_ties():
    rows = [dict(seed=0, total_validation_reward=20, on_time_percentage=80),
            dict(seed=1, total_validation_reward=10, on_time_percentage=99),
            dict(seed=2, total_validation_reward=20, on_time_percentage=90)]
    assert best_seed(rows)['seed'] == 0


def test_plan_starts_adaptive_controllers_at_one_and_fixed_at_six(tmp_path, monkeypatch):
    monkeypatch.setattr(batch, 'ROOT', tmp_path)
    model = tmp_path / 'model.zip'
    model.write_bytes(b'test checkpoint')
    model.with_suffix('.json').write_text(json.dumps(dict(min_workers=0, max_workers=6,
                                                          initial_workers=1, algorithm='DQN', seed=1, variant='vanilla')))
    selection = dict(models=[dict(model='vanilla', seed=1, model_path='model.zip',
                     model_sha256=hashlib.sha256(model.read_bytes()).hexdigest())])
    methods = batch.methods_from_selection(selection)
    assert [(m['name'], m['initial_workers']) for m in methods] == [
        ('vanilla', 1), ('fixed', 6), ('queue', 1), ('predictive', 1), ('ray_auto', 1)]
    model.with_suffix('.json').write_text(json.dumps(dict(min_workers=0, max_workers=6,
                                                          initial_workers=0, algorithm='DQN', seed=1, variant='vanilla')))
    with pytest.raises(ValueError, match='worker settings'):
        batch.methods_from_selection(selection)


def test_completed_run_rejects_an_incorrect_initial_worker_count(tmp_path):
    row = dict(arrived=10, scheduled_frames=10, on_time=9, late=0, dropped_full=0,
               dropped_deadline=1, failed=0, unfinished_frames=0, worker_seconds=1200,
               scaling_changes=2, total_reward=9-2-1200-.5, max_workers=6, initial_replicas=1,
               queue_capacity_frames=50, frame_deadline_seconds=1, duration_seconds=300)
    (tmp_path / 'summary.json').write_text(json.dumps(row))
    (tmp_path / 'live_timeline.png').write_bytes(b'existence marker')
    (tmp_path / 'scaling.csv').write_text('target_after\n6\n')
    method = dict(controller='dqn', initial_workers=1)
    assert batch.validate_result(tmp_path, method)['initial_replicas'] == 1
    row['initial_replicas'] = 0
    (tmp_path / 'summary.json').write_text(json.dumps(row))
    with pytest.raises(ValueError, match='initial_replicas'):
        batch.validate_result(tmp_path, method)

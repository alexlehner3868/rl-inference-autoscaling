import pytest
from Rayserve.live_autoscale import initial_worker_count, capacity_for_workers, workers_for_demand


@pytest.mark.parametrize('controller', ('dqn', 'ppo', 'ddpg', 'queue', 'predictive'))
def test_zero_initial_workers_is_preserved_for_adaptive_controllers(controller):
    assert initial_worker_count(controller, 6, 0) == 0
    assert initial_worker_count(controller, 6, 1) == 1
    assert initial_worker_count(controller, 6, None) == 1


def test_fixed_baseline_starts_with_its_full_six_workers():
    assert initial_worker_count('fixed', 6, 0) == 6


def test_baseline_capacity_and_targets_use_the_measured_curve():
    curve = {1:12.13, 2:23.57, 3:32.2, 4:40.6, 5:44.9, 6:48.8}
    assert capacity_for_workers(0, curve, .0824) == 0
    assert capacity_for_workers(5, curve, .0824) == 44.9
    assert workers_for_demand(0, 0, 6, curve, .0824) == 0
    assert workers_for_demand(48.8, 0, 6, curve, .0824) == 6
    assert workers_for_demand(80, 0, 6, curve, .0824) == 6

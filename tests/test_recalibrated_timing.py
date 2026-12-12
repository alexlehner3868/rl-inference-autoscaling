from Simulator.Simulator_queue import Simulator, SimulatorConfig
from agent.recalibrate_nstep import MeasuredSimulator
from agent.recalibrate_nstep import MeasuredScalingEnv


def curve(value=None):
    return [dict(workers=n, mean_seconds=value if value is not None else n * .01,
                 std_seconds=0) for n in range(1, 11)]


def test_dispatch_uses_concurrent_work_instead_of_an_idle_replica_count():
    config = SimulatorConfig(initial_workers=3, max_workers=3, service_time_std_seconds=0,
                             startup_time_std_seconds=0)
    idle_spares = MeasuredSimulator(config, 0, curve())
    idle_spares._advance_tick([0])
    assert idle_spares.workers[0]["finish_at"] == 10
    full_load = MeasuredSimulator(config, 0, curve())
    full_load._advance_tick([0, 1, 2])
    assert [w["finish_at"] for w in full_load.workers] == [30, 30, 30]


def test_constant_measured_curve_preserves_the_original_simulator_accounting():
    config = SimulatorConfig(initial_workers=2, max_workers=3, service_seconds=.03,
                             service_time_std_seconds=0, startup_seconds=.1,
                             startup_time_std_seconds=0, decision_seconds=.1)
    original = Simulator(config, seed=17)
    measured = MeasuredSimulator(config, 17, curve(.03))
    for step in range(40):
        cameras = list(range(5 if step % 9 < 5 else 1))
        action = ("target", 3 if step % 6 < 3 else 1)
        expected = original.step(action, cameras)
        actual = measured.step(action, cameras)
        for key in ("arrived", "on_time", "late", "dropped_full", "dropped_deadline",
                    "worker_seconds", "waiting", "processing"):
            assert actual[key] == expected[key], (step, key)


def test_zero_to_six_targets_can_sleep_wake_and_return_to_zero():
    workload = dict(name="zero_six", camera_fps=8, decision_seconds=1, duration_seconds=5,
                    intervals=[dict(start_seconds=0, end_seconds=5, camera_ids=[])])
    calibration = dict(service_time_mean_seconds=.1, service_time_std_seconds=0,
                       startup_mean_seconds=.1, startup_time_std_seconds=0, service_curve=curve(.1))
    env = MeasuredScalingEnv([workload], calibration, initial_workers=0, min_workers=0,
                             max_workers=6, target_actions=True)
    env.reset(seed=1)
    assert env.action_space.n == 7
    assert env.ACTIONS == {i: ("target", i) for i in range(7)}
    env.step(0)
    assert not env.simulator.workers
    env.step(6)
    assert len(env.simulator.workers) == 6
    env.step(0)
    assert not env.simulator.workers
    assert env.simulator.arrived == 0

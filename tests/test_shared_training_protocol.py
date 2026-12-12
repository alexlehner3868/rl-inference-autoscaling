import numpy as np
import pytest
import torch
from stable_baselines3 import DDPG, DQN, PPO

from Simulator.measured_timing import MeasuredSimulator
from agent.protocol import CALIBRATION_FILE, environment_metadata, load_shared_calibration
from agent.train_capacity_models import MODELS, build_model, make_capacity_env
from agent.train_ddpg import continuous_to_target, make_ddpg_env
from agent.train_dqn import make_env
from agent.train_ppo import make_ppo_env

torch.set_num_threads(1)


@pytest.mark.parametrize("name", MODELS)
def test_every_model_uses_identical_measured_timings_and_zero_to_six(name):
    calibration = load_shared_calibration()
    workload = dict(name="smoke", camera_fps=8, decision_seconds=1, duration_seconds=4,
                    intervals=[dict(start_seconds=0, end_seconds=4, camera_ids=[0])])
    env = make_capacity_env(name, [workload], calibration)
    observation, _ = env.reset(seed=21)
    base = env.unwrapped
    assert isinstance(base.simulator, MeasuredSimulator)
    assert (base.min_workers, base.max_workers, base.initial_workers) == (0, 6, 0)
    assert base.simulator.service_curve[6]["measured_throughput_fps"] == pytest.approx(48.8)
    assert base.simulator.config.startup_seconds == calibration["startup_mean_seconds"]
    assert base.simulator.config.startup_time_std_seconds == calibration["startup_time_std_seconds"]
    assert base.action_space.n == 7
    assert base.ACTIONS == {i: ("target", i) for i in range(7)}
    if name != "two_dqn":
        model = build_model(name, env, seed=1, learning_starts=0)
        action, _ = model.predict(observation, deterministic=True)
        env.step(action)
        if name == "quadratic":
            assert model.q_net.worker_targets.tolist() == list(range(7))
        if name != "ddpg":
            assert model.action_space.n == 7
    assert environment_metadata(env)["calibration"] == calibration
    env.close()


def test_existing_training_entry_points_also_use_the_shared_curve():
    environments = [make_env(), make_ppo_env("train", 1, False),
                    make_ddpg_env("train", 1, 6, CALIBRATION_FILE.parent)]
    for env in environments:
        env.reset(seed=1)
        base = env.unwrapped
        assert isinstance(base.simulator, MeasuredSimulator)
        assert (base.min_workers, base.max_workers, base.initial_workers) == (0, 6, 0)
        assert base.action_space.n == 7
        env.close()


def test_ddpg_mapping_matches_the_zero_and_six_worker_targets():
    assert continuous_to_target([-1], 6, 0) == 0
    assert continuous_to_target([0], 6, 0) == 3
    assert continuous_to_target([1], 6, 0) == 6
    assert continuous_to_target([-1], 10) == 1  # Historical mapping stays readable.
    assert continuous_to_target([1], 10) == 10


@pytest.mark.parametrize("name", ("vanilla", "nstep", "dueling", "dueling_nstep", "dueling_cooldown", "quadratic", "ppo", "ddpg"))
def test_policy_can_be_saved_and_reloaded_with_the_same_actions(name, tmp_path):
    calibration = load_shared_calibration()
    workload = dict(name="smoke", camera_fps=8, decision_seconds=1, duration_seconds=4,
                    intervals=[dict(start_seconds=0, end_seconds=4, camera_ids=[0])])
    env = make_capacity_env(name, [workload], calibration)
    obs, _ = env.reset(seed=1)
    model = build_model(name, env, seed=1, learning_starts=0, rollout_steps=8)
    model.learn(8)
    path = tmp_path / "model.zip"
    model.save(path)
    cls = DDPG if name == "ddpg" else PPO if name == "ppo" else DQN
    restored = cls.load(path, device="cpu")
    assert np.array_equal(model.predict(obs, deterministic=True)[0], restored.predict(obs, deterministic=True)[0])
    if name == "quadratic":
        assert restored.q_net.worker_targets.tolist() == list(range(7))
    if getattr(model, "n_steps", 1) > 1 and name != "ppo":
        assert restored.replay_buffer.n_steps == model.replay_buffer.n_steps
    env.close()

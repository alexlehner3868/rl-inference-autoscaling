from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from agent.dqn_env import InferenceScalingEnv


class ScalingMemory:
    def __init__(self):
        self.recent_demand = deque(maxlen=30)
        self.episode_peak = 0.0
        self.last_observation = None

    def observe(self, base, decision_id, cooldown_remaining, cooldown_seconds):
        if decision_id != self.last_observation:
            self.recent_demand.append(float(base[2]))
            self.episode_peak = max(self.episode_peak, float(base[2]))
            self.last_observation = decision_id

        return np.concatenate((base, np.array([
            max(self.recent_demand), self.episode_peak,
            cooldown_remaining / cooldown_seconds if cooldown_seconds else 0.0], dtype=np.float32)))


class ScalingMemoryEnv(InferenceScalingEnv):
    def __init__(self, *args, random_initial_workers=False, training_reward_scale=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.normalized_observation:
            raise ValueError('Memory experiments use the normalized five base features')
        self.random_initial_workers = random_initial_workers
        self.training_reward_scale = training_reward_scale
        self.memory = ScalingMemory()

        self.observation_space = spaces.Box(0, np.inf, shape=(8,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self.memory = ScalingMemory()

        if self.random_initial_workers:
            gym.Env.reset(self, seed=seed)
            self.initial_workers = int(self.np_random.integers(self.min_workers, self.max_workers + 1))
            seed = None  
        return super().reset(seed=seed, options=options)

    def _get_observation(self):
        base = super()._get_observation()
        if self.simulator is None:
            return np.zeros(8, dtype=np.float32)
        now = self.simulator.tick * self.simulator.config.tick_seconds
        cooldown = self.scaling_cooldown_seconds

        remaining = max(0.0, cooldown - (now - self.last_scaling_seconds))
        return self.memory.observe(base, self.simulator.tick, remaining, cooldown)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        return obs, reward * self.training_reward_scale, terminated, truncated, info

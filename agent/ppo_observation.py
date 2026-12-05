from collections import deque

import numpy as np
from gymnasium import spaces

from agent.dqn_env import InferenceScalingEnv
from agent.observation import OBSERVATION_SCALE, normalize_observation

PPO_SCALE = OBSERVATION_SCALE

def normalize_ppo_observation(observation):
    return normalize_observation(observation)

class NormalizedPPOEnv(InferenceScalingEnv):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, normalized_observation=True, **kwargs)



class TargetPPOEnv(NormalizedPPOEnv):
    ACTIONS = {i: ("target", i + 1) for i in range(10)}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, target_actions=True, **kwargs)
        if self.max_workers != 10:
            raise ValueError("TargetPPOEnv requires max_workers=10")


def add_demand_history(observation, past_demand, steps):
    history = np.zeros(steps, dtype=np.float32)
    values = np.asarray(past_demand, dtype=np.float32)
    if len(values):
        history[-len(values):] = values / PPO_SCALE[2]
    return np.concatenate((observation, history)).astype(np.float32)


class TargetPPOHistoryEnv(TargetPPOEnv):
    def __init__(self, *args, demand_history_steps=3, **kwargs):
        if demand_history_steps < 1:
            raise ValueError('demand_history_steps must be at least 1')

        self.demand_history_steps = demand_history_steps
        self.past_demand = deque(maxlen=demand_history_steps)
        super().__init__(*args, **kwargs)
        self.observation_space = spaces.Box(
            low=np.zeros(5 + demand_history_steps, dtype=np.float32),
            high=np.full(5 + demand_history_steps, np.inf, dtype=np.float32),
            dtype=np.float32,
        )

    def reset(self, *, seed=None, options=None):
        self.past_demand.clear()
        return super().reset(seed=seed, options=options)

    def step(self, action):
        if self.simulator is not None:
            demand_fps = len(self._current_camera_ids()) * self.simulator.config.camera_fps
            self.past_demand.append(demand_fps)
        return super().step(action)

    def _get_observation(self):
        observation = super()._get_observation()
        return add_demand_history(observation, self.past_demand, self.demand_history_steps)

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

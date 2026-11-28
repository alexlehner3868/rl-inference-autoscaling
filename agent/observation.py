import numpy as np


OBSERVATION_SCALE = np.array([50.0, 1.0, 120.0, 10.0, 10.0], dtype=np.float32)


def normalize_observation(observation):
    return np.asarray(observation, dtype=np.float32) / OBSERVATION_SCALE

import random
import numpy as np


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def linear_epsilon(episode, eps_start=1.0, eps_end=0.05, decay_episodes=10000):
    if decay_episodes <= 0:
        return float(eps_end)
    frac = min(1.0, float(episode) / float(decay_episodes))
    return float(eps_start + frac * (eps_end - eps_start))

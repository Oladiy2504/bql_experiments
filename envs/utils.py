from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import BaseDiscreteMARLEnv


def greedy_joint_action_from_q(q_agents: Sequence[np.ndarray], state: int):
    """
    Greedy joint action induced by independent per-agent Q tables.

    Args:
        q_agents: sequence of arrays, each with shape [n_states, n_actions]
        state: discrete state index
    """
    return tuple(int(np.argmax(q[state])) for q in q_agents)


def validate_env(env: BaseDiscreteMARLEnv) -> None:
    """
    Lightweight environment consistency check.

    Checks:
    - transition probabilities sum to 1;
    - next states are valid;
    - rewards are finite;
    - reset/step works for each joint action.
    """
    if env.n_states <= 0:
        raise AssertionError("env.n_states must be positive")
    if env.n_joint_actions != env.n_actions ** env.n_agents:
        raise AssertionError("wrong number of joint actions")

    for state in range(env.n_states):
        for joint_action in env.joint_actions:
            transitions = env.transition_probs(state, joint_action)
            if len(transitions) == 0:
                raise AssertionError("transition list must be non-empty")

            total_prob = 0.0
            for p, next_state, reward, done in transitions:
                if p < -1e-12:
                    raise AssertionError("negative transition probability")
                total_prob += p
                if next_state < 0 or next_state >= env.n_states:
                    raise AssertionError(f"invalid next_state={next_state}")
                if not np.isfinite(reward):
                    raise AssertionError("non-finite reward")
                if not isinstance(done, bool):
                    raise AssertionError("done flag must be bool")

            if not np.isclose(total_prob, 1.0):
                raise AssertionError(f"transition probabilities sum to {total_prob}")

    for joint_action in env.joint_actions:
        env.reset(seed=123)
        next_state, reward, done, info = env.step(joint_action)
        if next_state < 0 or next_state >= env.n_states:
            raise AssertionError(f"invalid sampled next_state={next_state}")
        if not np.isfinite(reward):
            raise AssertionError("sampled reward is non-finite")
        if not isinstance(done, bool):
            raise AssertionError("sampled done flag must be bool")
        if not isinstance(info, dict):
            raise AssertionError("info must be dict")

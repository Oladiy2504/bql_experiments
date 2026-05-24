import numpy as np
from .base import BaseDiscreteMARLEnv


class StochasticMatrixGame(BaseDiscreteMARLEnv):
    """
    One-step stochastic cooperative matrix game.

    For two agents and three actions:
    (0, 0): high expected reward, but noisy
    (1, 1): stable suboptimal reward
    (2, 2): lower stable reward
    mismatch: penalty or zero reward

    This environment is intended as a fast sanity check for tabular algorithms.
    """

    def __init__(self, p_high=0.8, high_reward=10.0, stable_reward=7.0, low_reward=5.0,
                 mismatch_reward=-0.5, n_agents=2, n_actions=3, payoff_matrix=None, gamma=0.95, seed=None):

        super().__init__(n_agents=n_agents, n_actions=n_actions, gamma=gamma,
                         horizon=1, seed=seed)

        self.p_high = p_high
        self.high_reward = high_reward
        self.stable_reward = stable_reward
        self.low_reward = low_reward
        self.mismatch_reward = mismatch_reward

        if payoff_matrix is not None:
            payoff_matrix = np.asarray(payoff_matrix, dtype=np.float64)
            self.payoff_matrix = payoff_matrix
        else:
            self.payoff_matrix = None

    @property
    def n_states(self):
        return 1

    def reset(self, seed=None):
        if seed is not None:
            self.seed(seed)
        self.t = 0
        self.state = 0
        return self.state

    def expected_reward(self, joint_action):
        ja = self.validate_joint_action(joint_action)

        if self.payoff_matrix is not None:
            a0, a1 = ja
            return float(self.payoff_matrix[a0, a1])

        if ja == (0, 0):
            return self.p_high * self.high_reward
        if ja == (1, 1):
            return self.stable_reward
        if ja == (2, 2):
            return self.low_reward

        return self.mismatch_reward

    def sample_reward(self, joint_action):
        ja = self.validate_joint_action(joint_action)

        if self.payoff_matrix is not None:
            a0, a1 = ja
            return float(self.payoff_matrix[a0, a1])

        if ja == (0, 0):
            return self.high_reward if self.rng.random() < self.p_high else 0.0
        if ja == (1, 1):
            return self.stable_reward
        if ja == (2, 2):
            return self.low_reward

        return self.mismatch_reward

    def step(self, actions):
        if self.state is None:
            raise RuntimeError("call reset() before step()")

        reward = self.sample_reward(actions)

        self.t += 1
        done = True
        info = {}

        return 0, reward, done, info

    def transition_probs(self, state, joint_action):
        self.validate_state(state)
        ja = self.validate_joint_action(joint_action)

        if self.payoff_matrix is not None:
            reward = self.expected_reward(ja)
            return [(1.0, 0, reward, True)]

        if ja == (0, 0):
            return [
                (self.p_high, 0, self.high_reward, True),
                (1.0 - self.p_high, 0, 0.0, True),
            ]

        return [(1.0, 0, self.expected_reward(ja), True)]
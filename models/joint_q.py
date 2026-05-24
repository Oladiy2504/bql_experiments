import itertools
import numpy as np
from .base import BaseTabularAgent


class JointQAgent(BaseTabularAgent):
    """
    Centralized oracle baseline
    """

    def __init__(self, n_states, n_agents, n_actions, gamma=0.95, alpha=0.1, init_value=0.0, seed=None):
        super().__init__(n_states, n_agents, n_actions, gamma=gamma, seed=seed)
        self.alpha = float(alpha)
        self.joint_actions = list(itertools.product(range(self.n_actions), repeat=self.n_agents))
        self.joint_action_to_id = {a: i for i, a in enumerate(self.joint_actions)}
        self.id_to_joint_action = {i: a for a, i in self.joint_action_to_id.items()}
        self.n_joint_actions = len(self.joint_actions)
        self.q = np.full((self.n_states, self.n_joint_actions), float(init_value), dtype=np.float64)

    def act(self, state, epsilon=0.0, evaluate=False):
        state = self.check_state(state)

        if (not evaluate) and self.rng.random() < epsilon:
            ja_id = int(self.rng.integers(self.n_joint_actions))
        else:
            ja_id = int(np.argmax(self.q[state]))

        return self.id_to_joint_action[ja_id]

    def update(self, state, actions, reward, next_state, done):
        state = self.check_state(state)
        next_state = self.check_state(next_state)
        actions = self.check_actions(actions)
        reward = float(reward)

        ja_id = self.joint_action_to_id[actions]
        old_q = self.q[state, ja_id]
        bootstrap = 0.0 if done else self.gamma * np.max(self.q[next_state])
        target = reward + bootstrap
        self.q[state, ja_id] = old_q + self.alpha * (target - old_q)

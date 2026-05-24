import numpy as np
from .base import BaseTabularAgent


class IQLAgent(BaseTabularAgent):

    def __init__(self, n_states, n_agents, n_actions, gamma=0.95, alpha=0.1, init_value=0.0, seed=None):
        super().__init__(n_states, n_agents, n_actions, gamma=gamma, seed=seed)
        self.alpha = float(alpha)
        self.q_agents = [
            np.full((self.n_states, self.n_actions), float(init_value), dtype=np.float64)
            for _ in range(self.n_agents)
        ]

    def act(self, state, epsilon=0.0, evaluate=False):
        state = self.check_state(state)
        actions = []

        for i in range(self.n_agents):
            if (not evaluate) and self.rng.random() < epsilon:
                actions.append(self.random_action())
            else:
                actions.append(int(np.argmax(self.q_agents[i][state])))

        return tuple(actions)

    def update(self, state, actions, reward, next_state, done):
        state = self.check_state(state)
        next_state = self.check_state(next_state)
        actions = self.check_actions(actions)
        reward = float(reward)

        for i in range(self.n_agents):
            a_i = actions[i]
            old_q = self.q_agents[i][state, a_i]
            bootstrap = 0.0 if done else self.gamma * np.max(self.q_agents[i][next_state])
            target = reward + bootstrap
            self.q_agents[i][state, a_i] = old_q + self.alpha * (target - old_q)

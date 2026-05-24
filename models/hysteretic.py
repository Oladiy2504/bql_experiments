import numpy as np
from .base import BaseTabularAgent


class HystereticQLearningAgent(BaseTabularAgent):

    def __init__(self, n_states, n_agents, n_actions, gamma=0.95, alpha_pos=0.1,
                 alpha_neg=0.01, init_value=0.0, seed=None):
        super().__init__(n_states, n_agents, n_actions, gamma=gamma, seed=seed)
        self.alpha_pos = float(alpha_pos)
        self.alpha_neg = float(alpha_neg)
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
            td_error = target - old_q
            lr = self.alpha_pos if td_error >= 0.0 else self.alpha_neg
            self.q_agents[i][state, a_i] = old_q + lr * td_error

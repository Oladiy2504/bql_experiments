import numpy as np
from .base import BaseTabularAgent


class BQLAgent(BaseTabularAgent):
    """
    Online tabular BQL-style agent.

    This is the practical one-buffer tabular analogue of the simplified BQL
    update. For each agent i it maintains two tables:
        q_agents[i]  = Q_i(s, a_i)
        qe_agents[i] = Q^e_i(s, a_i)

    Q^e is updated by a TD target using Q, and Q is then moved toward Q^e with
    the weighted-max rule:
        weight = 1      if Q^e_i(s, a_i) > Q_i(s, a_i)
                 lambda otherwise

    If lambda_value=0, the Q update becomes monotone and only accepts upward
    moves, matching the max-style update used in the tabular simplified operator.
    For lambda_value in (0, 1), small downward corrections are allowed to reduce
    overestimation.
    """

    def __init__(self, n_states,
        n_agents,
        n_actions,
        gamma=0.95,
        alpha_q=0.1,
        alpha_qe=0.1,
        lambda_value=0.01,
        init_value=0.0,
        qe_init_value=0.0,
        seed=None,
    ):
        super().__init__(n_states, n_agents, n_actions, gamma=gamma, seed=seed)

        self.alpha_q = float(alpha_q)
        self.alpha_qe = float(alpha_qe)
        self.lambda_value = float(lambda_value)

        self.q_agents = [
            np.full((self.n_states, self.n_actions), float(init_value), dtype=np.float64)
            for _ in range(self.n_agents)
        ]
        self.qe_agents = [
            np.full((self.n_states, self.n_actions), float(qe_init_value), dtype=np.float64)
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

        for i in range(self.n_agents):
            a_i = actions[i]

            bootstrap = 0.0 if done else self.gamma * np.max(self.q_agents[i][next_state])
            qe_target = reward + bootstrap

            old_qe = self.qe_agents[i][state, a_i]
            new_qe = old_qe + self.alpha_qe * (qe_target - old_qe)
            self.qe_agents[i][state, a_i] = new_qe

            old_q = self.q_agents[i][state, a_i]
            delta = new_qe - old_q

            if self.lambda_value == 0.0:
                if delta > 0.0:
                    self.q_agents[i][state, a_i] = new_qe
            else:
                weight = 1.0 if delta > 0.0 else self.lambda_value
                self.q_agents[i][state, a_i] = old_q + self.alpha_q * weight * delta

    def get_qe_gap(self):
        gaps = []
        for q, qe in zip(self.q_agents, self.qe_agents):
            gaps.append(float(np.mean(np.abs(qe - q))))
        return float(np.mean(gaps))

from dataclasses import dataclass, field

import numpy as np


@dataclass
class AgentSpec:
    name: str
    cls: object
    kwargs: dict = field(default_factory=dict)


@dataclass
class NeuralAgentSpec:
    name: str
    cls: object
    kwargs: dict = field(default_factory=dict)


class BaseTabularAgent:
    def __init__(self, n_states, n_agents, n_actions, gamma=0.95, seed=None):
        self.n_states = n_states
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)

    def act(self, state, epsilon=0.0, evaluate=False):
        raise NotImplementedError

    def update(self, state, actions, reward, next_state, done):
        raise NotImplementedError

    def begin_episode(self, episode=None):
        return None

    def end_episode(self, episode=None):
        return None

    def greedy_actions_from_q_agents(self, q_agents, state):
        actions = []
        for q in q_agents:
            actions.append(int(np.argmax(q[int(state)])))
        return tuple(actions)

    def random_action(self):
        return int(self.rng.integers(self.n_actions))

    def check_state(self, state):
        state = int(state)
        if state < 0 or state >= self.n_states:
            raise ValueError(f"state={state} outside [0, {self.n_states})")
        return state

    def check_actions(self, actions):
        if len(actions) != self.n_agents:
            raise ValueError(f"actions length must be {self.n_agents}, got {len(actions)}")
        checked = tuple(int(a) for a in actions)
        for a in checked:
            if a < 0 or a >= self.n_actions:
                raise ValueError(f"action={a} outside [0, {self.n_actions})")
        return checked

    def get_greedy_joint_action(self, state=0):
        return self.act(state, epsilon=0.0, evaluate=True)

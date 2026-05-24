import itertools
from abc import ABC, abstractmethod
import numpy as np


class BaseDiscreteMARLEnv(ABC):
    def __init__(self, n_agents=2, n_actions=3, gamma=0.95, horizon=1, seed=None):
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.gamma = gamma
        self.horizon = horizon

        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.state = None

        self.joint_actions = list(itertools.product(range(self.n_actions), repeat=self.n_agents))
        self.joint_action_to_id = {a: i for i, a in enumerate(self.joint_actions)}
        self.id_to_joint_action = {i: a for a, i in self.joint_action_to_id.items()}
        self.n_joint_actions = len(self.joint_actions)

    @property
    @abstractmethod
    def n_states(self):
        raise NotImplementedError

    @abstractmethod
    def reset(self, seed=None):
        raise NotImplementedError

    @abstractmethod
    def step(self, actions):
        raise NotImplementedError

    @abstractmethod
    def transition_probs(self, state, joint_action):
        raise NotImplementedError

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def validate_state(self, state):
        if state < 0 or state >= self.n_states:
            raise ValueError(f"state={state} outside [0, {self.n_states})")

    def validate_joint_action(self, joint_action):
        if len(joint_action) != self.n_agents:
            raise ValueError(f"joint_action length must be {self.n_agents}, got {len(joint_action)}")

        joint_action_tuple = tuple(int(a) for a in joint_action)
        for a in joint_action_tuple:
            if a < 0 or a >= self.n_actions:
                raise ValueError(f"action={a} outside [0, {self.n_actions})")
        return joint_action_tuple

    def sample_transition(self, transitions):
        probs = np.asarray([x[0] for x in transitions], dtype=np.float64)

        total_prob = float(probs.sum())
        if not np.isclose(total_prob, 1.0):
            raise ValueError(f"transition probabilities must sum to 1, got {total_prob}")

        idx = int(self.rng.choice(len(transitions), p=probs))
        return transitions[idx]

    def optimal_value_iteration(self, tol=1e-10, max_iter=10000):
        """
        Centralized infinite-horizon value iteration over joint actions.
        This is an oracle solver and is not used by decentralized agents.
        """
        V = np.zeros(self.n_states, dtype=np.float64)
        Q = np.zeros((self.n_states, self.n_joint_actions), dtype=np.float64)

        for _ in range(max_iter):
            V_old = V.copy()

            for s in range(self.n_states):
                for ja_id, ja in enumerate(self.joint_actions):
                    q_value = 0.0
                    for p, next_state, reward, done in self.transition_probs(s, ja):
                        continuation = 0.0 if done else self.gamma * V_old[next_state]
                        q_value += p * (reward + continuation)
                    Q[s, ja_id] = q_value

                V[s] = float(np.max(Q[s]))

            if float(np.max(np.abs(V - V_old))) < tol:
                break

        pi = np.argmax(Q, axis=1).astype(int)
        return V, Q, pi

    def optimal_joint_action(self, state=0):
        self.validate_state(state)
        _, Q, pi = self.optimal_value_iteration()
        ja_id = int(pi[state])
        return self.id_to_joint_action[ja_id], float(Q[state, ja_id])


class CoordinationChain(BaseDiscreteMARLEnv):
    """
    Sparse-reward coordination chain.

    State is the current position in the chain from 0 to chain_length
    The final position is an absorbing goal state.

    For two agents and two actions:
    (1, 1): coordinated forward action
    (0, 0): safe non-progressing action with small reward
    mismatch: coordination failure, optionally resets progress
    """

    def __init__(self, chain_len=5, p_forward=0.8, safe_reward=0.02, goal_reward=1.0,
                 mismatch_reward=-0.05, reset_on_mismatch=True, n_agents=2, n_actions=2,
                 gamma=0.95, horizon=30, seed=None):

        super().__init__(n_agents=n_agents, n_actions=n_actions, gamma=gamma,
                         horizon=horizon, seed=seed)

        self.chain_len = chain_len
        self.p_forward = p_forward
        self.safe_reward = safe_reward
        self.goal_reward = goal_reward
        self.mismatch_reward = mismatch_reward
        self.reset_on_mismatch = reset_on_mismatch

    @property
    def n_states(self):
        return self.chain_len + 1

    @property
    def goal_state(self):
        return self.chain_len

    def reset(self, seed=None):
        if seed is not None:
            self.seed(seed)
        self.t = 0
        self.state = 0
        return self.state

    def step(self, actions):
        if self.state is None:
            raise RuntimeError("call reset() before step()")

        transitions = self.transition_probs(self.state, actions)
        _, next_state, reward, done = self.sample_transition(transitions)

        self.t += 1
        if self.t >= self.horizon:
            done = True

        self.state = next_state
        info = {"success": next_state == self.goal_state}
        return next_state, reward, done, info

    def transition_probs(self, state, joint_action):
        self.validate_state(state)
        ja = self.validate_joint_action(joint_action)

        if state == self.goal_state:
            return [(1.0, self.goal_state, self.goal_reward, False)]

        if ja == (1, 1):
            next_state = min(self.goal_state, state + 1)
            reward_if_forward = self.goal_reward if next_state == self.goal_state else 0.0
            return [(self.p_forward, next_state, reward_if_forward, False),
                    (1.0 - self.p_forward, state, 0.0, False)]

        if ja == (0, 0):
            return [(1.0, state, self.safe_reward, False)]

        next_state = 0 if self.reset_on_mismatch else state
        return [(1.0, next_state, self.mismatch_reward, False)]

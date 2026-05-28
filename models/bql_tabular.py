import numpy as np

from .base import BaseTabularAgent


class PerAgentReplayBuffer:

    def __init__(self, capacity=None, seed=None):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.data = []
        self.pos = 0

    def __len__(self):
        return len(self.data)

    def add(self, state, action, reward, next_state, done):
        item = (state, action, float(reward), next_state, done)
        if self.capacity is None or len(self.data) < self.capacity:
            self.data.append(item)
        else:
            self.data[self.pos] = item
            self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        if len(self.data) == 0:
            raise ValueError("Cannot sample from an empty buffer")
        size = min(int(batch_size), len(self.data))
        idx = self.rng.integers(0, len(self.data), size=size)
        batch = [self.data[i] for i in idx]
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.asarray(states, dtype=np.int64),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float64),
            np.asarray(next_states, dtype=np.int64),
            np.asarray(dones, dtype=bool),
        )


class BQLTabularAgent(BaseTabularAgent):
    """
    Faithful tabular BQL agent with a per-agent buffer series.

    This follows Algorithm 1 from Best Possible Q-Learning: during each
    collection epoch every agent uses a deterministic policy made of greedy
    actions outside an explored state subset and a randomly initialized action
    on explored states. After the epoch, each agent samples one historical
    buffer and applies the simplified best possible operator:

        Qe_i <- E[r + gamma max_a Q_i(s', a)]
        Q_i  <- max(Q_i, Qe_i)

    Setting lambda_value > 0 switches the second step to the weighted-max
    practical variant used to damp overestimation.
    """

    def __init__(self, n_states, n_agents, n_actions, gamma=0.95, alpha_qe=0.1, alpha_q=1.0,
                 lambda_value=0.0, batch_size=64, updates_per_epoch=200, collect_episodes_per_buffer=50,
                 buffer_capacity=None, explore_state_prob=0.8, greedy_collection=False,
                 q_init=0.0, qe_init=None, seed=None):

        super().__init__(n_states, n_agents, n_actions, gamma=gamma, seed=seed)

        self.alpha_qe = float(alpha_qe)
        self.alpha_q = float(alpha_q)
        self.lambda_value = float(lambda_value)
        self.batch_size = int(batch_size)
        self.updates_per_epoch = int(updates_per_epoch)
        self.collect_episodes_per_buffer = int(collect_episodes_per_buffer)
        self.buffer_capacity = buffer_capacity
        self.explore_state_prob = float(explore_state_prob)
        self.greedy_collection = bool(greedy_collection)

        if self.collect_episodes_per_buffer <= 0:
            raise ValueError("collect_episodes_per_buffer must be positive")
        if not 0.0 <= self.explore_state_prob <= 1.0:
            raise ValueError("explore_state_prob must be in [0, 1]")

        qe_init_value = q_init if qe_init is None else qe_init
        self.q_agents = [
            np.full((self.n_states, self.n_actions), q_init, dtype=np.float64)
            for _ in range(self.n_agents)
        ]
        self.qe_agents = [
            np.full((self.n_states, self.n_actions), qe_init_value, dtype=np.float64)
            for _ in range(self.n_agents)
        ]

        self.buffer_series = [[] for _ in range(self.n_agents)]
        self.current_buffers = None
        self.current_explore_states = None
        self.current_explore_actions = None
        self.episodes_in_current_buffer = 0
        self.num_buffers_created = 0
        self.num_offline_updates = 0

        self._start_new_buffer_epoch()

    def _start_new_buffer_epoch(self):
        self.current_buffers = [
            PerAgentReplayBuffer(capacity=self.buffer_capacity, seed=int(self.rng.integers(2 ** 31 - 1)))
            for _ in range(self.n_agents)
        ]

        self.current_explore_states = self.rng.random((self.n_agents, self.n_states)) < self.explore_state_prob
        self.current_explore_actions = self.rng.integers(0, self.n_actions, size=(self.n_agents, self.n_states))
        self.episodes_in_current_buffer = 0
        self.num_buffers_created += 1

    def act(self, state, epsilon=0.0, evaluate=False):
        state = self.check_state(state)
        actions = []

        for i in range(self.n_agents):
            if evaluate:
                actions.append(int(np.argmax(self.q_agents[i][state])))
                continue

            if self.greedy_collection and self.rng.random() < epsilon:
                actions.append(self.random_action())
                continue

            if self.current_explore_states[i, state]:
                actions.append(int(self.current_explore_actions[i, state]))
            else:
                actions.append(int(np.argmax(self.q_agents[i][state])))

        return tuple(actions)

    def update(self, state, actions, reward, next_state, done):
        state = self.check_state(state)
        next_state = self.check_state(next_state)
        actions = self.check_actions(actions)

        for i in range(self.n_agents):
            self.current_buffers[i].add(state, actions[i], reward, next_state, done)

    def end_episode(self, episode=None):
        self.episodes_in_current_buffer += 1

        if self.episodes_in_current_buffer >= self.collect_episodes_per_buffer:
            for i in range(self.n_agents):
                self.buffer_series[i].append(self.current_buffers[i])

            self.offline_train(self.updates_per_epoch)
            self._start_new_buffer_epoch()

    def _sample_random_buffer_for_agent(self, agent_id):
        buffers = self.buffer_series[agent_id]
        non_empty = [buf for buf in buffers if len(buf) > 0]
        if len(non_empty) == 0:
            return None
        idx = int(self.rng.integers(0, len(non_empty)))
        return non_empty[idx]

    def offline_train(self, n_updates=None):
        if n_updates is None:
            n_updates = self.updates_per_epoch

        for _ in range(int(n_updates)):
            for i in range(self.n_agents):
                buf = self._sample_random_buffer_for_agent(i)
                if buf is None:
                    continue

                states, actions, rewards, next_states, dones = buf.sample(self.batch_size)
                next_max = np.max(self.q_agents[i][next_states], axis=1)
                targets = rewards + self.gamma * next_max * (~dones)

                old_qe = self.qe_agents[i][states, actions]
                new_qe = old_qe + self.alpha_qe * (targets - old_qe)
                self.qe_agents[i][states, actions] = new_qe

                states_q, actions_q, _, _, _ = buf.sample(self.batch_size)
                qe_values = self.qe_agents[i][states_q, actions_q]
                old_q = self.q_agents[i][states_q, actions_q]
                delta = qe_values - old_q

                if self.lambda_value == 0.0:
                    updated = np.maximum(old_q, qe_values)
                else:
                    weights = np.where(delta > 0.0, 1.0, self.lambda_value)
                    updated = old_q + self.alpha_q * weights * delta

                self.q_agents[i][states_q, actions_q] = updated
                self.num_offline_updates += 1

    def get_qe_gap(self):
        gaps = []
        for q, qe in zip(self.q_agents, self.qe_agents):
            gaps.append(float(np.mean(np.abs(qe - q))))
        return float(np.mean(gaps))

    def get_buffer_stats(self):
        counts = [len(series) for series in self.buffer_series]
        sizes = []
        for series in self.buffer_series:
            sizes.append([len(buf) for buf in series])
        return {
            "buffers_per_agent": counts,
            "buffer_sizes_per_agent": sizes,
            "num_buffers_created": int(self.num_buffers_created),
            "num_offline_updates": int(self.num_offline_updates),
        }

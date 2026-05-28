from .base import BaseDiscreteMARLEnv


class StochasticCoordinationMDP(BaseDiscreteMARLEnv):
    """
    Small stochastic cooperative MDP.

    States:
        0 = START
        1 = GOOD absorbing state
        2 = BAD absorbing state

    At START:
        (1, 1): risky coordinated action, can eventually reach GOOD
        (0, 0): safe but suboptimal action
        (2, 2): weaker coordinated action
        mismatch: bad coordination

    This environment is intended as the main tabular benchmark.
    """

    def __init__(self, p_good=0.35, p_bad_on_mismatch=0.10, safe_reward=0.20, good_reward=1.0,
                 bad_reward=0.0, mismatch_reward=-0.05, n_agents=2, n_actions=3, gamma=0.95,
                 horizon=30, seed=None):

        super().__init__(n_agents=n_agents, n_actions=n_actions, gamma=gamma,
                         horizon=horizon, seed=seed)

        self.p_good = p_good
        self.p_bad_on_mismatch = p_bad_on_mismatch
        self.safe_reward = safe_reward
        self.good_reward = good_reward
        self.bad_reward = bad_reward
        self.mismatch_reward = mismatch_reward
        self.START = 0
        self.GOOD = 1
        self.BAD = 2

    @property
    def n_states(self):
        return 3

    def reset(self, seed=None):
        if seed is not None:
            self.seed(seed)
        self.t = 0
        self.state = self.START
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
        info = {"success": next_state == self.GOOD}
        return next_state, reward, done, info

    def transition_probs(self, state, joint_action):
        self.validate_state(state)
        ja = self.validate_joint_action(joint_action)

        if state == self.GOOD:
            return [(1.0, self.GOOD, self.good_reward, False)]

        if state == self.BAD:
            return [(1.0, self.BAD, self.bad_reward, False)]

        if state != self.START:
            raise ValueError(f"unknown state: {state}")

        if ja == (1, 1):
            return [(self.p_good, self.GOOD, 0.0, False),
                    (1.0 - self.p_good, self.START, 0.0, False)]

        if ja == (0, 0):
            return [(1.0, self.START, self.safe_reward, False)]

        if ja == (2, 2):
            return [(1.0, self.START, 0.10, False)]

        return [(self.p_bad_on_mismatch, self.BAD, self.mismatch_reward, False),
                (1.0 - self.p_bad_on_mismatch, self.START, self.mismatch_reward, False)]


class StochasticCoordinationWithDecoys(BaseDiscreteMARLEnv):
    """
    Harder fully observed stochastic coordination MDP with decoy actions.

    Base behavior:
        (0, 0): safe action with constant reward;
        (1, 1): risky optimal action, reaches GOOD with probability p_good;
        mismatch: coordination failure with negative reward and possible BAD state.

    Additional coordinated actions (2, 2), (3, 3), ... are decoys. Each decoy
    has an initial reward above the safe reward and a usage limit. Every use is
    encoded in the state and linearly lowers that decoy's reward to zero.
    """

    START_PHASE = 0
    GOOD_PHASE = 1
    BAD_PHASE = 2

    def __init__(self, p_good=0.10, p_bad_on_mismatch=0.45, safe_reward=0.35,
                 good_reward=1.0, bad_reward=0.0, mismatch_reward=-0.20,
                 decoy_rewards=None, decoy_limits=None, n_agents=2,
                 n_actions=None, gamma=0.99, horizon=50, seed=None):

        if decoy_rewards is None:
            decoy_rewards = [0.75, 0.60, 0.50]
        self.decoy_rewards = [float(x) for x in decoy_rewards]
        self.n_decoys = len(self.decoy_rewards)

        if decoy_limits is None:
            decoy_limits = [12] * self.n_decoys
        elif isinstance(decoy_limits, int):
            decoy_limits = [decoy_limits] * self.n_decoys
        self.decoy_limits = [int(x) for x in decoy_limits]

        if len(self.decoy_limits) != self.n_decoys:
            raise ValueError("decoy_limits must have the same length as decoy_rewards")
        if any(limit <= 0 for limit in self.decoy_limits):
            raise ValueError("all decoy_limits must be positive")

        min_actions = 2 + self.n_decoys
        if n_actions is None:
            n_actions = min_actions
        if n_actions < min_actions:
            raise ValueError(f"n_actions must be at least {min_actions}")

        super().__init__(n_agents=n_agents, n_actions=n_actions, gamma=gamma,
                         horizon=horizon, seed=seed)

        self.p_good = float(p_good)
        self.p_bad_on_mismatch = float(p_bad_on_mismatch)
        self.safe_reward = float(safe_reward)
        self.good_reward = float(good_reward)
        self.bad_reward = float(bad_reward)
        self.mismatch_reward = float(mismatch_reward)

        self._count_multipliers = []
        multiplier = 1
        for limit in self.decoy_limits:
            self._count_multipliers.append(multiplier)
            multiplier *= limit + 1
        self._count_space_size = multiplier

        self.START = self.encode_state(self.START_PHASE, [0] * self.n_decoys)
        self.GOOD = self.encode_state(self.GOOD_PHASE, [0] * self.n_decoys)
        self.BAD = self.encode_state(self.BAD_PHASE, [0] * self.n_decoys)

    @property
    def n_states(self):
        return 3 * self._count_space_size

    def encode_state(self, phase, counts):
        phase = int(phase)
        if phase < 0 or phase > 2:
            raise ValueError(f"unknown phase: {phase}")
        if len(counts) != self.n_decoys:
            raise ValueError(f"counts length must be {self.n_decoys}")

        count_id = 0
        for count, limit, multiplier in zip(counts, self.decoy_limits, self._count_multipliers):
            count = int(count)
            if count < 0 or count > limit:
                raise ValueError(f"count={count} outside [0, {limit}]")
            count_id += count * multiplier
        return phase * self._count_space_size + count_id

    def decode_state(self, state):
        self.validate_state(state)
        phase = int(state) // self._count_space_size
        count_id = int(state) % self._count_space_size
        counts = []
        for limit in self.decoy_limits:
            base = limit + 1
            counts.append(count_id % base)
            count_id //= base
        return phase, tuple(counts)

    def reset(self, seed=None):
        if seed is not None:
            self.seed(seed)
        self.t = 0
        self.state = self.START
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
        next_phase, _ = self.decode_state(next_state)
        info = {"success": next_phase == self.GOOD_PHASE}
        return next_state, reward, done, info

    def decoy_reward(self, decoy_id, count):
        limit = self.decoy_limits[decoy_id]
        if count >= limit:
            return 0.0
        remaining_fraction = float(limit - count) / float(limit)
        return self.decoy_rewards[decoy_id] * remaining_fraction

    def transition_probs(self, state, joint_action):
        self.validate_state(state)
        ja = self.validate_joint_action(joint_action)
        phase, counts = self.decode_state(state)

        if phase == self.GOOD_PHASE:
            return [(1.0, state, self.good_reward, False)]

        if phase == self.BAD_PHASE:
            return [(1.0, state, self.bad_reward, False)]

        if ja == (1, 1):
            good_state = self.encode_state(self.GOOD_PHASE, counts)
            start_state = self.encode_state(self.START_PHASE, counts)
            return [(self.p_good, good_state, 0.0, False),
                    (1.0 - self.p_good, start_state, 0.0, False)]

        if ja == (0, 0):
            return [(1.0, state, self.safe_reward, False)]

        for decoy_id in range(self.n_decoys):
            action = decoy_id + 2
            if ja == (action, action):
                next_counts = list(counts)
                reward = self.decoy_reward(decoy_id, next_counts[decoy_id])
                next_counts[decoy_id] = min(next_counts[decoy_id] + 1, self.decoy_limits[decoy_id])
                next_state = self.encode_state(self.START_PHASE, next_counts)
                return [(1.0, next_state, reward, False)]

        bad_state = self.encode_state(self.BAD_PHASE, counts)
        start_state = self.encode_state(self.START_PHASE, counts)
        return [(self.p_bad_on_mismatch, bad_state, self.mismatch_reward, False),
                (1.0 - self.p_bad_on_mismatch, start_state, self.mismatch_reward, False)]

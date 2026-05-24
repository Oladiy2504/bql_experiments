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

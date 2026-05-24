import numpy as np


def run_greedy_episode(env, agent, max_steps=None):
    state = env.reset()
    done = False
    total_reward = 0.0
    steps = 0
    success = False

    if max_steps is None:
        max_steps = env.horizon

    while not done and steps < max_steps:
        actions = agent.act(state, epsilon=0.0, evaluate=True)
        next_state, reward, done, info = env.step(actions)
        total_reward += float(reward)
        state = next_state
        steps += 1

        if info.get("success", False):
            success = True

    return total_reward, success, steps


def evaluate_agent(env_ctor, env_kwargs, agent, n_episodes=200):
    env = env_ctor(**env_kwargs)
    returns = []
    successes = []
    steps_list = []

    for _ in range(n_episodes):
        total_reward, success, steps = run_greedy_episode(env, agent)
        returns.append(total_reward)
        successes.append(float(success))
        steps_list.append(float(steps))

    return {
        "eval_return_mean": float(np.mean(returns)),
        "eval_return_std": float(np.std(returns)),
        "eval_success_rate": float(np.mean(successes)),
        "eval_steps_mean": float(np.mean(steps_list)),
    }


def greedy_policy_table(env, agent):
    rows = []
    for state in range(env.n_states):
        action = agent.act(state, epsilon=0.0, evaluate=True)
        rows.append({"state": state, "greedy_joint_action": tuple(action)})
    return rows

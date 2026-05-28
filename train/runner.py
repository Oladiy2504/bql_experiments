from dataclasses import dataclass
from collections import deque

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .evaluation import evaluate_agent
from .utils import linear_epsilon, set_global_seed


@dataclass
class ExperimentConfig:
    seed: int = 0
    num_seeds: int = 10
    episodes: int = 10000
    eval_every: int = 250
    eval_episodes: int = 200
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_episodes: int = 5000
    show_progress: bool = True


def train_tabular_agent(env_ctor, env_kwargs, agent_cls, agent_kwargs, cfg, algorithm_name, seed):
    set_global_seed(seed)

    env_kwargs_local = dict(env_kwargs)
    if "seed" in env_kwargs_local:
        env_kwargs_local["seed"] = seed
    env = env_ctor(**env_kwargs_local)

    agent_kwargs_local = dict(agent_kwargs)
    agent_kwargs_local.setdefault("seed", seed)
    agent = agent_cls(n_states=env.n_states, n_agents=env.n_agents, n_actions=env.n_actions,
                      gamma=cfg.gamma, **agent_kwargs_local)

    logs = []
    return_window = deque(maxlen=100)
    total_env_steps = 0
    iterator = range(cfg.episodes)
    if cfg.show_progress:
        iterator = tqdm(iterator, desc=f"{algorithm_name} seed={seed}", leave=False)

    for episode in iterator:
        epsilon = linear_epsilon(episode, eps_start=cfg.epsilon_start, eps_end=cfg.epsilon_end,
                                 decay_episodes=cfg.epsilon_decay_episodes)

        agent.begin_episode(episode)
        state = env.reset()
        done = False
        total_reward = 0.0
        steps = 0

        while not done:
            actions = agent.act(state, epsilon=epsilon, evaluate=False)
            next_state, reward, done, info = env.step(actions)
            agent.update(state, actions, reward, next_state, done)
            total_reward += float(reward)
            state = next_state
            steps += 1

        agent.end_episode(episode)
        return_window.append(total_reward)
        total_env_steps += steps

        if episode % cfg.eval_every == 0 or episode == cfg.episodes - 1:
            eval_kwargs = dict(env_kwargs)
            if "seed" in eval_kwargs:
                eval_kwargs["seed"] = seed + 10_000 + episode
            eval_stats = evaluate_agent(env_ctor, eval_kwargs, agent, n_episodes=cfg.eval_episodes)

            row = {
                "algorithm": algorithm_name,
                "seed": seed,
                "episode": episode,
                "epsilon": epsilon,
                "env_steps": int(total_env_steps),
                "train_return": float(total_reward),
                "train_return_ma100": float(np.mean(return_window)),
                "steps": int(steps),
            }
            row.update(eval_stats)

            if hasattr(agent, "get_qe_gap"):
                row["qe_gap"] = agent.get_qe_gap()

            logs.append(row)

    return pd.DataFrame(logs), agent


def run_tabular_experiment(env_ctor, env_kwargs, agent_specs, cfg):
    all_logs = []
    trained_agents = {}

    for spec in agent_specs:
        trained_agents[spec.name] = []
        for seed_offset in range(cfg.num_seeds):
            seed = cfg.seed + seed_offset
            logs, agent = train_tabular_agent(
                env_ctor=env_ctor,
                env_kwargs=env_kwargs,
                agent_cls=spec.cls,
                agent_kwargs=spec.kwargs,
                cfg=cfg,
                algorithm_name=spec.name,
                seed=seed,
            )
            all_logs.append(logs)
            trained_agents[spec.name].append(agent)

    return pd.concat(all_logs, ignore_index=True), trained_agents

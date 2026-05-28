from collections import deque
from dataclasses import dataclass
import copy

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from envs import LBFAdapter
from .utils import linear_epsilon, set_global_seed


@dataclass
class NeuralExperimentConfig:
    seed: int = 0
    num_seeds: int = 3
    episodes: int = 500
    eval_every: int = 25
    eval_episodes: int = 20
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_episodes: int = 300
    eval_seed_mode: str = "heldout"
    show_progress: bool = True


def _copy_env_kwargs_with_seed(env_kwargs, seed):
    copied = copy.deepcopy(env_kwargs)
    if seed is not None:
        copied["seed"] = int(seed)
    return copied


def _begin_episode(agent, episode=None):
    if hasattr(agent, "begin_episode"):
        agent.begin_episode(episode=episode)


def _end_episode(agent, team_return=0.0):
    if hasattr(agent, "end_episode"):
        agent.end_episode(team_return=team_return)


def _check_lbf_actions(env):
    if env.n_actions != 6:
        raise ValueError(f"LBF runner expects 6 actions with LOAD at index 5, got n_actions={env.n_actions}")


def _all_food_collected(raw_team_reward):
    # LBF normalized rewards sum to about 1.0 when all spawned food is collected.
    return float(raw_team_reward >= 1.0 - 1.0e-6)


def evaluate_neural_agent(env_kwargs, agent, n_episodes=20, reward_mode="team_sum", base_seed=None):
    returns = []
    successes = []
    all_food_successes = []
    timeout_rates = []
    completion_rates = []
    steps_list = []
    raw_team_returns = []
    load_rates = []
    positive_reward_step_rates = []
    successful_load_rates = []

    for eval_episode in range(int(n_episodes)):
        eval_kwargs = _copy_env_kwargs_with_seed(
            env_kwargs,
            None if base_seed is None else int(base_seed) + eval_episode,
        )
        env = LBFAdapter(eval_kwargs, reward_mode=reward_mode)
        _check_lbf_actions(env)
        obs, reset_info = env.reset()
        action_mask = reset_info.get("action_mask")
        ucb_features = reset_info.get("ucb_features")
        _begin_episode(agent, episode=eval_episode)
        done = False
        total_reward = 0.0
        raw_total_reward = 0.0
        steps = 0
        final_completion = 0.0
        action_counts = np.zeros(env.n_actions, dtype=np.int64)
        positive_reward_steps = 0
        positive_reward_load_actions = 0
        final_truncated = False

        while not done:
            actions = agent.act(
                obs,
                epsilon=0.0,
                evaluate=True,
                action_mask=action_mask,
                ucb_features=ucb_features,
            )
            action_counts += np.bincount(np.asarray(actions, dtype=np.int64), minlength=env.n_actions)
            obs, reward, done, info = env.step(actions)
            action_mask = info.get("action_mask")
            ucb_features = info.get("ucb_features")
            total_reward += env.scalar_reward(reward)
            team_reward = float(np.sum(np.asarray(info.get("rewards", reward), dtype=np.float32)))
            raw_total_reward += team_reward
            if team_reward > 0.0:
                positive_reward_steps += 1
                if env.n_actions > 5:
                    positive_reward_load_actions += int(np.sum(np.asarray(actions, dtype=np.int64) == 5))
            final_completion = float(np.mean(np.asarray(info.get("agent_dones", done), dtype=np.float32)))
            final_truncated = bool(np.any(np.asarray(info.get("truncated", False), dtype=bool)))
            steps += 1

        any_food_collected = float(raw_total_reward > 0.0)
        all_food_collected = _all_food_collected(raw_total_reward)
        num_load_actions = int(action_counts[5]) if env.n_actions > 5 else 0
        returns.append(total_reward)
        raw_team_returns.append(raw_total_reward)
        successes.append(any_food_collected)
        all_food_successes.append(all_food_collected)
        timeout_rates.append(float(final_truncated and not all_food_collected))
        completion_rates.append(final_completion)
        steps_list.append(float(steps))
        load_rates.append(float(num_load_actions / max(1, np.sum(action_counts))))
        positive_reward_step_rates.append(float(positive_reward_steps / max(1, steps)))
        successful_load_rates.append(float(positive_reward_load_actions / max(1, num_load_actions)))

    return {
        "eval_return_mean": float(np.mean(returns)),
        "eval_return_std": float(np.std(returns)),
        "eval_raw_team_return_mean": float(np.mean(raw_team_returns)),
        "eval_success_rate": float(np.mean(successes)),
        "eval_any_food_collected_rate": float(np.mean(successes)),
        "eval_all_food_collected_rate": float(np.mean(all_food_successes)),
        "eval_timeout_rate": float(np.mean(timeout_rates)),
        "eval_agent_success_rate": float(np.mean(successes)),
        "eval_completion_rate": float(np.mean(completion_rates)),
        "eval_steps_mean": float(np.mean(steps_list)),
        "eval_load_rate": float(np.mean(load_rates)),
        "eval_positive_reward_step_rate": float(np.mean(positive_reward_step_rates)),
        "eval_successful_load_rate": float(np.mean(successful_load_rates)),
    }


def train_neural_agent(env_kwargs, agent_cls, agent_kwargs, cfg, algorithm_name,
                       seed, reward_mode="team_sum"):
    set_global_seed(seed)
    env_kwargs_local = _copy_env_kwargs_with_seed(env_kwargs, seed)

    env = LBFAdapter(env_kwargs_local, reward_mode=reward_mode)
    _check_lbf_actions(env)
    obs, reset_info = env.reset()
    obs_shape = obs.shape[1:]

    agent_kwargs_local = dict(agent_kwargs)
    agent_kwargs_local.setdefault("seed", seed)
    agent = agent_cls(
        obs_shape=obs_shape,
        n_agents=env.num_agents,
        n_actions=env.n_actions,
        gamma=cfg.gamma,
        **agent_kwargs_local,
    )

    logs = []
    return_window = deque(maxlen=100)
    total_env_steps = 0
    iterator = range(cfg.episodes)
    if cfg.show_progress:
        iterator = tqdm(iterator, desc=f"{algorithm_name} seed={seed}", leave=False)

    for episode in iterator:
        epsilon = linear_epsilon(
            episode,
            eps_start=cfg.epsilon_start,
            eps_end=cfg.epsilon_end,
            decay_episodes=cfg.epsilon_decay_episodes,
        )
        obs, reset_info = env.reset(seed=seed + episode)
        action_mask = reset_info.get("action_mask")
        ucb_features = reset_info.get("ucb_features")
        _begin_episode(agent, episode=episode)
        done = False
        total_reward = 0.0
        raw_total_reward = 0.0
        steps = 0
        last_stats = {}
        action_counts = np.zeros(env.n_actions, dtype=np.int64)
        positive_reward_steps = 0
        positive_reward_load_actions = 0
        last_ucb_bonus_mean = 0.0

        while not done:
            actions = agent.act(
                obs,
                epsilon=epsilon,
                evaluate=False,
                action_mask=action_mask,
                ucb_features=ucb_features,
            )
            if hasattr(agent, "last_ucb_bonus_mean"):
                last_ucb_bonus_mean = float(agent.last_ucb_bonus_mean)
            action_counts += np.bincount(np.asarray(actions, dtype=np.int64), minlength=env.n_actions)
            next_obs, reward, done, info = env.step(actions)
            next_action_mask = info.get("action_mask")
            agent.observe(
                obs,
                actions,
                reward,
                next_obs,
                info.get("agent_dones", done),
                next_action_mask=next_action_mask,
            )
            stats = agent.train_step()
            if stats:
                last_stats = stats
            total_reward += env.scalar_reward(reward)
            team_reward = float(np.sum(np.asarray(info.get("rewards", reward), dtype=np.float32)))
            raw_total_reward += team_reward
            if team_reward > 0.0:
                positive_reward_steps += 1
                if env.n_actions > 5:
                    positive_reward_load_actions += int(np.sum(np.asarray(actions, dtype=np.int64) == 5))
            obs = next_obs
            action_mask = next_action_mask
            ucb_features = info.get("ucb_features")
            steps += 1

        _end_episode(agent, team_return=raw_total_reward)
        return_window.append(total_reward)
        total_env_steps += steps

        if episode % cfg.eval_every == 0 or episode == cfg.episodes - 1:
            if cfg.eval_seed_mode == "train":
                eval_base_seed = seed
            elif cfg.eval_seed_mode == "heldout":
                seed_offset = int(seed) - int(cfg.seed)
                eval_base_seed = cfg.seed + 10_000 + seed_offset * max(1, cfg.eval_episodes)
            elif cfg.eval_seed_mode in {"none", None}:
                eval_base_seed = None
            else:
                raise ValueError(f"unknown eval_seed_mode={cfg.eval_seed_mode!r}")
            eval_stats = evaluate_neural_agent(
                env_kwargs,
                agent,
                n_episodes=cfg.eval_episodes,
                reward_mode=reward_mode,
                base_seed=eval_base_seed,
            )
            row = {
                "algorithm": algorithm_name,
                "seed": seed,
                "episode": episode,
                "epsilon": epsilon,
                "env_steps": int(total_env_steps),
                "train_return": float(total_reward),
                "train_raw_team_return": float(raw_total_reward),
                "train_return_ma100": float(np.mean(return_window)),
                "train_success": float(raw_total_reward > 0.0),
                "train_any_food_collected": float(raw_total_reward > 0.0),
                "train_all_food_collected": _all_food_collected(raw_total_reward),
                "steps": int(steps),
                "train_load_rate": float(action_counts[5] / max(1, np.sum(action_counts))) if env.n_actions > 5 else 0.0,
                "train_positive_reward_step_rate": float(positive_reward_steps / max(1, steps)),
                "train_successful_load_rate": (
                    float(positive_reward_load_actions / max(1, int(action_counts[5])))
                    if env.n_actions > 5 else 0.0
                ),
                "ucb_bonus_mean": last_ucb_bonus_mean,
            }
            row.update(eval_stats)
            row.update({k: float(v) for k, v in last_stats.items()})
            if hasattr(agent, "num_updates"):
                row["num_updates"] = int(agent.num_updates)
            if hasattr(agent, "get_qe_gap"):
                row["qe_gap_eval_obs"] = agent.get_qe_gap(obs)
            logs.append(row)

    return pd.DataFrame(logs), agent


def run_neural_lbf_experiment(env_kwargs, agent_specs, cfg, reward_mode="team_sum"):
    all_logs = []
    trained_agents = {}

    for spec in agent_specs:
        trained_agents[spec.name] = []
        for seed_offset in range(cfg.num_seeds):
            seed = cfg.seed + seed_offset
            logs, agent = train_neural_agent(
                env_kwargs=env_kwargs,
                agent_cls=spec.cls,
                agent_kwargs=spec.kwargs,
                cfg=cfg,
                algorithm_name=spec.name,
                seed=seed,
                reward_mode=reward_mode,
            )
            all_logs.append(logs)
            trained_agents[spec.name].append(agent)

    return pd.concat(all_logs, ignore_index=True), trained_agents


def run_single_agent_lbf_sanity(agent_cls, agent_kwargs=None, episodes=100, seed=0):
    cfg = NeuralExperimentConfig(
        seed=seed,
        num_seeds=1,
        episodes=episodes,
        eval_every=max(1, episodes // 5),
        eval_episodes=20,
        gamma=0.95,
        epsilon_start=1.0,
        epsilon_end=0.10,
        epsilon_decay_episodes=max(1, episodes // 2),
        show_progress=False,
    )
    env_kwargs = {
        "players": 1,
        "min_player_level": 1,
        "max_player_level": 1,
        "min_food_level": 1,
        "max_food_level": 1,
        "field_size": (5, 5),
        "max_num_food": 1,
        "sight": 5,
        "max_episode_steps": 25,
        "force_coop": False,
        "seed": seed,
    }
    specs = [
        type("Spec", (), {
            "name": "single-agent-lbf-sanity",
            "cls": agent_cls,
            "kwargs": dict(agent_kwargs or {}),
        })()
    ]
    return run_neural_lbf_experiment(env_kwargs, specs, cfg, reward_mode="team_sum")

import copy
import inspect

import numpy as np


class LBFAdapter:
    """
    Adapter for Level-Based Foraging with a compact multi-agent API.

    The adapter intentionally accepts direct ForagingEnv kwargs instead of a
    registered Gym id so experiments can control the task difficulty in one
    config dictionary.

    LBF treats invalid actions, including LOAD away from adjacent food, as
    NONE internally. The adapter passes requested actions through unchanged.
    """

    ACTIONS = {
        0: "NONE",
        1: "NORTH",
        2: "SOUTH",
        3: "WEST",
        4: "EAST",
        5: "LOAD",
    }

    def __init__(self, env_kwargs, reward_mode="team_sum"):
        self.env_kwargs = copy.deepcopy(env_kwargs)
        self.reward_mode = reward_mode
        self.seed = self.env_kwargs.pop("seed", None)
        self.include_last_action = bool(self.env_kwargs.pop("include_last_action", False))

        try:
            from lbforaging.foraging import ForagingEnv
        except ImportError as exc:
            raise ImportError(
                "lbforaging is required for LBF experiments. Install it with "
                "`pip install lbforaging`."
            ) from exc

        self.env_kwargs = self._normalize_env_kwargs(ForagingEnv, self.env_kwargs)
        self.env = ForagingEnv(**self.env_kwargs)
        self.num_agents = self._infer_num_agents()
        self.n_actions = self._infer_n_actions()
        self.last_actions = np.zeros((self.num_agents,), dtype=np.int64)

    @staticmethod
    def _normalize_env_kwargs(env_cls, env_kwargs):
        params = inspect.signature(env_cls.__init__).parameters
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        normalized = dict(env_kwargs)

        aliases = {
            "nplayers": "players",
            "size": "field_size",
            "max_food": "max_num_food",
            "nfood": "max_num_food",
        }
        for old_name, new_name in aliases.items():
            if old_name in normalized and new_name not in normalized and new_name in params:
                normalized[new_name] = normalized[old_name]

        defaults = {
            "players": 1,
            "min_player_level": 1,
            "max_player_level": 2,
            "min_food_level": 1,
            "max_food_level": None,
            "max_num_food": 1,
            "field_size": (8, 8),
            "sight": 8,
            "max_episode_steps": 50,
            "force_coop": False,
        }
        for name, value in defaults.items():
            if name in params and name not in normalized:
                normalized[name] = value

        if "field_size" in normalized and isinstance(normalized["field_size"], int):
            size = int(normalized["field_size"])
            normalized["field_size"] = (size, size)

        if accepts_kwargs:
            return normalized
        return {name: value for name, value in normalized.items() if name in params}

    def _infer_num_agents(self):
        if "players" in self.env_kwargs:
            return int(self.env_kwargs["players"])
        if hasattr(self.env, "players"):
            return len(self.env.players)
        action_space = getattr(self.env, "action_space", None)
        nvec = getattr(action_space, "nvec", None)
        if nvec is not None:
            return int(len(nvec))
        return 1

    def _infer_n_actions(self):
        action_space = getattr(self.env, "action_space", None)
        nvec = getattr(action_space, "nvec", None)
        if nvec is not None and len(nvec) > 0:
            return int(nvec[0])
        n = getattr(action_space, "n", None)
        if n is not None:
            return int(n)
        return 6

    def reset(self, seed=None):
        reset_seed = self.seed if seed is None else seed
        if reset_seed is None:
            result = self.env.reset()
        else:
            try:
                result = self.env.reset(seed=int(reset_seed))
            except TypeError:
                if hasattr(self.env, "seed"):
                    self.env.seed(int(reset_seed))
                result = self.env.reset()
        if isinstance(result, tuple) and len(result) == 2:
            obs, info = result
        else:
            obs, info = result, {}
        self.last_actions = np.zeros((self.num_agents,), dtype=np.int64)
        info = dict(info or {})
        info["action_mask"] = self.action_mask()
        info["ucb_features"] = self.ucb_features()
        return self._format_obs(obs), info

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.int64)
        result = self.env.step(actions.tolist())
        self.last_actions = actions.copy()
        if len(result) == 5:
            obs, rewards, terminated, truncated, info = result
        elif len(result) == 4:
            obs, rewards, done, info = result
            terminated, truncated = done, False
        else:
            raise ValueError(f"Unexpected LBF step result length: {len(result)}")

        terminated_arr = self._as_agent_flags(terminated)
        truncated_arr = self._as_agent_flags(truncated)
        agent_dones = np.logical_or(terminated_arr, truncated_arr)
        done = bool(np.all(agent_dones))
        raw_rewards = np.asarray(rewards, dtype=np.float32)
        reward = self.format_reward(raw_rewards)

        return (
            self._format_obs(obs),
            reward,
            done,
            {
                "success": bool(done and np.sum(raw_rewards) > 0.0),
                "rewards": raw_rewards,
                "terminated": terminated_arr,
                "truncated": truncated_arr,
                "agent_dones": agent_dones.astype(bool),
                "action_mask": self.action_mask(),
                "ucb_features": self.ucb_features(),
                "info": info,
            },
        )

    def sample_actions(self):
        sample = self.env.action_space.sample()
        actions = np.asarray(sample, dtype=np.int64)
        if actions.ndim == 0:
            actions = np.full((self.num_agents,), int(actions), dtype=np.int64)
        return actions

    def action_mask(self):
        mask = np.ones((self.num_agents, self.n_actions), dtype=bool)
        valid_actions = getattr(self.env, "_valid_actions", None)
        players = getattr(self.env, "players", None)
        if valid_actions is None or players is None:
            return mask

        mask[:] = False
        for agent_id, player in enumerate(players):
            for action in valid_actions.get(player, []):
                value = getattr(action, "value", action)
                if 0 <= int(value) < self.n_actions:
                    mask[agent_id, int(value)] = True
            if not np.any(mask[agent_id]):
                mask[agent_id, 0] = True
        return mask

    def ucb_features(self):
        players = getattr(self.env, "players", None)
        if players is None:
            return np.zeros((self.num_agents, 5), dtype=np.float32)

        foods = [
            food for food in getattr(self.env, "foods", [])
            if not getattr(food, "picked", False)
        ]
        width, height = self._field_size()
        features = np.zeros((self.num_agents, 5), dtype=np.float32)
        for agent_id, player in enumerate(players):
            px, py = self._position(player)
            x_norm = self._normalize_coord(px, width)
            y_norm = self._normalize_coord(py, height)
            dx_norm = 0.0
            dy_norm = 0.0
            adjacent = 0.0

            if foods:
                food_positions = [self._position(food) for food in foods]
                fx, fy = min(food_positions, key=lambda pos: abs(pos[0] - px) + abs(pos[1] - py))
                dx = fx - px
                dy = fy - py
                dx_norm = float(np.clip(dx / max(1, width - 1), -1.0, 1.0))
                dy_norm = float(np.clip(dy / max(1, height - 1), -1.0, 1.0))
                adjacent = float(abs(dx) + abs(dy) == 1)

            features[agent_id] = [x_norm, y_norm, dx_norm, dy_norm, adjacent]
        return features

    def format_reward(self, rewards):
        rewards = np.asarray(rewards, dtype=np.float32)
        if self.reward_mode in {"team_sum", "sum", "team"}:
            return np.full((self.num_agents,), float(np.sum(rewards)), dtype=np.float32)
        if self.reward_mode in {"team_mean", "mean"}:
            return np.full((self.num_agents,), float(np.mean(rewards)), dtype=np.float32)
        if self.reward_mode == "individual":
            return rewards
        raise ValueError(f"unknown reward_mode={self.reward_mode!r}")

    @staticmethod
    def scalar_reward(reward):
        reward = np.asarray(reward, dtype=np.float32)
        return float(np.mean(reward))

    def _as_agent_flags(self, value):
        arr = np.asarray(value, dtype=bool)
        if arr.ndim == 0:
            return np.full((self.num_agents,), bool(arr), dtype=bool)
        return arr.astype(bool)

    @staticmethod
    def _as_obs_array(obs):
        return np.asarray(obs, dtype=np.float32)

    def _format_obs(self, obs):
        obs_array = self._as_obs_array(obs)
        if not self.include_last_action:
            return obs_array

        last_action_one_hot = np.eye(self.n_actions, dtype=np.float32)[self.last_actions]
        if obs_array.ndim == 2:
            return np.concatenate([obs_array, last_action_one_hot], axis=-1)

        flat_obs = obs_array.reshape((self.num_agents, -1))
        return np.concatenate([flat_obs, last_action_one_hot], axis=-1)

    def _field_size(self):
        field_size = self.env_kwargs.get("field_size", (1, 1))
        if isinstance(field_size, int):
            return int(field_size), int(field_size)
        return int(field_size[0]), int(field_size[1])

    @staticmethod
    def _position(entity):
        position = getattr(entity, "position", None)
        if position is None:
            position = getattr(entity, "pos", None)
        if position is None:
            position = (getattr(entity, "x", 0), getattr(entity, "y", 0))
        return int(position[0]), int(position[1])

    @staticmethod
    def _normalize_coord(value, size):
        if size <= 1:
            return 0.0
        return float(np.clip(2.0 * value / (size - 1) - 1.0, -1.0, 1.0))

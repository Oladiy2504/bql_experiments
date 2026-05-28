import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class TorchReplayBuffer:
    def __init__(self, capacity, obs_shape, hidden_dim=None, seed=None):
        self.capacity = int(capacity)
        self.obs = np.zeros((self.capacity, *obs_shape), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, *obs_shape), dtype=np.float32)
        self.agent_ids = np.zeros((self.capacity,), dtype=np.int64)
        self.actions = np.zeros((self.capacity,), dtype=np.int64)
        self.rewards = np.zeros((self.capacity,), dtype=np.float32)
        self.dones = np.zeros((self.capacity,), dtype=np.float32)
        self.next_action_masks = None
        self.hidden_dim = None if hidden_dim is None else int(hidden_dim)
        self.hidden = None
        self.next_hidden = None
        if self.hidden_dim is not None:
            self.hidden = np.zeros((self.capacity, self.hidden_dim), dtype=np.float32)
            self.next_hidden = np.zeros((self.capacity, self.hidden_dim), dtype=np.float32)
        self.pos = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.size

    def add(self, obs, agent_id, action, reward, next_obs, done, hidden=None,
            next_hidden=None, next_action_mask=None):
        self.obs[self.pos] = obs
        self.next_obs[self.pos] = next_obs
        self.agent_ids[self.pos] = int(agent_id)
        self.actions[self.pos] = int(action)
        self.rewards[self.pos] = float(reward)
        self.dones[self.pos] = float(done)
        if next_action_mask is not None:
            if self.next_action_masks is None:
                self.next_action_masks = np.ones((self.capacity, len(next_action_mask)), dtype=bool)
            self.next_action_masks[self.pos] = np.asarray(next_action_mask, dtype=bool)
        if self.hidden_dim is not None:
            if hidden is not None:
                self.hidden[self.pos] = hidden
            if next_hidden is not None:
                self.next_hidden[self.pos] = next_hidden
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        if self.size == 0:
            raise ValueError("Cannot sample from an empty replay buffer")
        idx = self.rng.integers(0, self.size, size=int(batch_size))
        batch = {
            "obs": torch.as_tensor(self.obs[idx], device=device),
            "agent_ids": torch.as_tensor(self.agent_ids[idx], device=device),
            "actions": torch.as_tensor(self.actions[idx], device=device),
            "rewards": torch.as_tensor(self.rewards[idx], device=device),
            "next_obs": torch.as_tensor(self.next_obs[idx], device=device),
            "dones": torch.as_tensor(self.dones[idx], device=device),
        }
        if self.hidden_dim is not None:
            batch["hidden"] = torch.as_tensor(self.hidden[idx], device=device)
            batch["next_hidden"] = torch.as_tensor(self.next_hidden[idx], device=device)
        if self.next_action_masks is not None:
            batch["next_action_masks"] = torch.as_tensor(self.next_action_masks[idx], device=device)
        return batch


def _concat_batches(batches):
    merged = {}
    keys = set().union(*(batch.keys() for batch in batches))
    for key in keys:
        values = [batch[key] for batch in batches if key in batch]
        if len(values) == len(batches):
            merged[key] = torch.cat(values, dim=0)
    return merged


def _add_transition(buffer, transition):
    buffer.add(
        transition["obs"],
        transition["agent_id"],
        transition["action"],
        transition["reward"],
        transition["next_obs"],
        transition["done"],
        hidden=transition.get("hidden"),
        next_hidden=transition.get("next_hidden"),
        next_action_mask=transition.get("next_action_mask"),
    )


def resolve_device(device="auto"):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _mask_q_values(q_values, action_mask):
    if action_mask is None:
        return q_values
    mask = torch.as_tensor(action_mask, dtype=torch.bool, device=q_values.device)
    return q_values.masked_fill(~mask, -1.0e9)


def _masked_argmax(q_values, action_mask):
    if action_mask is not None:
        q_values = np.where(np.asarray(action_mask, dtype=bool), q_values, -1.0e9)
    return np.argmax(q_values, axis=1).astype(np.int64)


def _sample_masked_actions(rng, action_mask, n_agents, n_actions):
    if action_mask is None:
        return rng.integers(0, n_actions, size=n_agents, dtype=np.int64)
    mask = np.asarray(action_mask, dtype=bool)
    actions = np.zeros((n_agents,), dtype=np.int64)
    for agent_id in range(n_agents):
        valid = np.flatnonzero(mask[agent_id])
        if len(valid) == 0:
            actions[agent_id] = 0
        else:
            actions[agent_id] = int(rng.choice(valid))
    return actions


def _ucb_key(features, precision):
    return tuple(np.round(np.asarray(features, dtype=np.float32), int(precision)).tolist())


def _ucb_bonus(counts, key, n_actions, beta):
    action_counts = counts.get(key)
    if action_counts is None:
        action_counts = np.zeros((n_actions,), dtype=np.int64)
        counts[key] = action_counts
    total = float(np.sum(action_counts))
    return float(beta) * np.sqrt(np.log(total + 2.0) / (action_counts.astype(np.float32) + 1.0))


def _ucb_bonus_matrix(counts, features, n_agents, n_actions, beta, precision):
    if features is None:
        return None
    features = np.asarray(features, dtype=np.float32)
    bonus = np.zeros((n_agents, n_actions), dtype=np.float32)
    for agent_id in range(n_agents):
        key = _ucb_key(features[agent_id], precision)
        bonus[agent_id] = _ucb_bonus(counts, key, n_actions, beta)
    return bonus


def _update_ucb_counts(counts, features, actions, precision, n_actions):
    if features is None:
        return
    features = np.asarray(features, dtype=np.float32)
    for agent_id, action in enumerate(np.asarray(actions, dtype=np.int64)):
        key = _ucb_key(features[agent_id], precision)
        action_counts = counts.get(key)
        if action_counts is None:
            action_counts = np.zeros((n_actions,), dtype=np.int64)
            counts[key] = action_counts
        action_counts[int(action)] += 1


class TorchQNetwork(nn.Module):
    def __init__(self, obs_shape, n_agents, n_actions, encoder_type="mlp_flatten", hidden_dim=128):
        super().__init__()
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.encoder_type = encoder_type
        self.hidden_dim = int(hidden_dim)
        self.obs_dim = int(np.prod(obs_shape))
        self.is_recurrent = encoder_type in {"mlp_gru", "linear_gru"}

        if encoder_type == "mlp_flatten":
            self.encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(self.obs_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            encoder_out = hidden_dim
        elif self.is_recurrent:
            self.encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(self.obs_dim, hidden_dim),
                nn.ReLU(),
            )
            self.gru = nn.GRUCell(hidden_dim, hidden_dim)
            encoder_out = hidden_dim
        else:
            raise ValueError(f"unknown encoder_type={encoder_type!r}")

        self.head = nn.Sequential(
            nn.Linear(encoder_out + self.n_agents, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.n_actions),
        )

    def initial_hidden(self, batch_size, device=None):
        if device is None:
            device = next(self.parameters()).device
        return torch.zeros(int(batch_size), self.hidden_dim, device=device)

    def forward(self, obs, agent_ids, hidden=None, return_hidden=False):
        encoded = self.encoder(obs.float())
        recurrent_hidden = None
        if self.is_recurrent:
            if hidden is None:
                hidden = self.initial_hidden(encoded.shape[0], device=encoded.device)
            hidden = self.gru(encoded, hidden.float())
            recurrent_hidden = hidden
        else:
            hidden = encoded
        agent_one_hot = F.one_hot(agent_ids.long(), num_classes=self.n_agents).float()
        q = self.head(torch.cat([hidden, agent_one_hot], dim=-1))
        if return_hidden:
            return q, hidden
        return q


class TorchBQLNetwork(nn.Module):
    def __init__(self, obs_shape, n_agents, n_actions, encoder_type="mlp_flatten", hidden_dim=128):
        super().__init__()
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.encoder_type = encoder_type
        self.hidden_dim = int(hidden_dim)
        self.obs_dim = int(np.prod(obs_shape))
        self.is_recurrent = encoder_type in {"mlp_gru", "linear_gru"}

        if encoder_type == "mlp_flatten":
            self.encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(self.obs_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            self.qe_encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(self.obs_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
        elif self.is_recurrent:
            self.encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(self.obs_dim, hidden_dim),
                nn.ReLU(),
            )
            self.gru = nn.GRUCell(hidden_dim, hidden_dim)
            self.qe_encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(self.obs_dim, hidden_dim),
                nn.ReLU(),
            )
            self.qe_gru = nn.GRUCell(hidden_dim, hidden_dim)
        else:
            raise ValueError(f"unknown encoder_type={encoder_type!r}")

        self.shared = nn.Sequential(
            nn.Linear(hidden_dim + self.n_agents, hidden_dim),
            nn.ReLU(),
        )
        self.qe_shared = nn.Sequential(
            nn.Linear(hidden_dim + self.n_agents, hidden_dim),
            nn.ReLU(),
        )
        self.q_head = nn.Linear(hidden_dim, self.n_actions)
        self.qe_head = nn.Linear(hidden_dim, self.n_actions)
        self._init_heads()

    def _init_heads(self):
        nn.init.uniform_(self.q_head.weight, -1.0e-3, 1.0e-3)
        nn.init.zeros_(self.q_head.bias)
        nn.init.uniform_(self.qe_head.weight, -1.0e-3, 1.0e-3)
        nn.init.zeros_(self.qe_head.bias)

    def initial_hidden(self, batch_size, device=None):
        if device is None:
            device = next(self.parameters()).device
        return torch.zeros(int(batch_size), self.hidden_dim, device=device)

    def forward(self, obs, agent_ids, hidden=None, return_hidden=False):
        encoded = self.encoder(obs.float())
        qe_encoded = self.qe_encoder(obs.float())
        recurrent_hidden = None
        if self.is_recurrent:
            if hidden is None:
                hidden = self.initial_hidden(encoded.shape[0], device=encoded.device)
            q_hidden = self.gru(encoded, hidden.float())
            qe_hidden = self.qe_gru(qe_encoded, hidden.float())
            recurrent_hidden = q_hidden
        else:
            q_hidden = encoded
            qe_hidden = qe_encoded
        agent_one_hot = F.one_hot(agent_ids.long(), num_classes=self.n_agents).float()
        q_shared_hidden = self.shared(torch.cat([q_hidden, agent_one_hot], dim=-1))
        qe_shared_hidden = self.qe_shared(torch.cat([qe_hidden, agent_one_hot], dim=-1))
        q, qe = self.q_head(q_shared_hidden), self.qe_head(qe_shared_hidden)
        if return_hidden:
            return q, qe, recurrent_hidden
        return q, qe

    def q_parameters(self):
        params = list(self.encoder.parameters())
        if self.is_recurrent:
            params += list(self.gru.parameters())
        params += list(self.shared.parameters()) + list(self.q_head.parameters())
        return params

    def qe_parameters(self):
        params = list(self.qe_encoder.parameters())
        if self.is_recurrent:
            params += list(self.qe_gru.parameters())
        params += list(self.qe_shared.parameters()) + list(self.qe_head.parameters())
        return params


class TorchNeuralIQLAgent:
    def __init__(self, obs_shape, n_agents, n_actions, gamma=0.99, lr=1e-3,
                 batch_size=128, buffer_capacity=100_000, min_buffer_size=1_000,
                 train_every=4, target_update_every=500, encoder_type="mlp_flatten",
                 hidden_dim=128, use_ucb_bonus=False, ucb_beta=0.5,
                 ucb_precision=2, use_success_replay=False,
                 success_sample_fraction=0.25, success_buffer_capacity=None,
                 device="auto", seed=None):
        self.obs_shape = tuple(obs_shape)
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.min_buffer_size = int(min_buffer_size)
        self.train_every = int(train_every)
        self.target_update_every = int(target_update_every)
        self.device = resolve_device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(0 if seed is None else int(seed))
        self.encoder_type = encoder_type
        self.hidden_dim = int(hidden_dim)
        self.is_recurrent = encoder_type in {"mlp_gru", "linear_gru"}
        self.use_success_replay = bool(use_success_replay)
        self.success_sample_fraction = float(success_sample_fraction)
        self.success_sample_fraction = min(1.0, max(0.0, self.success_sample_fraction))
        self.use_ucb_bonus = bool(use_ucb_bonus)
        self.ucb_beta = float(ucb_beta)
        self.ucb_precision = int(ucb_precision)
        self.ucb_counts = {}
        self.last_ucb_bonus_mean = 0.0

        self.buffer = TorchReplayBuffer(
            buffer_capacity,
            self.obs_shape,
            hidden_dim=self.hidden_dim if self.is_recurrent else None,
            seed=seed,
        )
        if success_buffer_capacity is None:
            success_buffer_capacity = buffer_capacity
        self.success_buffer = TorchReplayBuffer(
            success_buffer_capacity,
            self.obs_shape,
            hidden_dim=self.hidden_dim if self.is_recurrent else None,
            seed=None if seed is None else int(seed) + 17,
        ) if self.use_success_replay else None
        self.q = TorchQNetwork(self.obs_shape, self.n_agents, self.n_actions,
                               encoder_type=encoder_type, hidden_dim=hidden_dim).to(self.device)
        self.target_q = TorchQNetwork(self.obs_shape, self.n_agents, self.n_actions,
                                      encoder_type=encoder_type, hidden_dim=hidden_dim).to(self.device)
        self.target_q.load_state_dict(self.q.state_dict())
        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.update_step = 0
        self.num_updates = 0
        self.hidden = None
        self._last_hidden_in = None
        self._last_hidden_out = None
        self._episode_transitions = []

    def begin_episode(self, episode=None):
        self._episode_transitions = []
        if self.is_recurrent:
            self.hidden = np.zeros((self.n_agents, self.hidden_dim), dtype=np.float32)
            self._last_hidden_in = None
            self._last_hidden_out = None

    def end_episode(self, team_return=0.0, **kwargs):
        if not self.use_success_replay or self.success_buffer is None:
            self._episode_transitions = []
            return
        if float(team_return) > 0.0:
            for transition in self._episode_transitions:
                _add_transition(self.success_buffer, transition)
        self._episode_transitions = []

    def act(self, obs, epsilon=0.0, evaluate=False, action_mask=None, ucb_features=None):
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        ids_t = torch.arange(self.n_agents, device=self.device)
        hidden_t = None
        if self.is_recurrent:
            if self.hidden is None:
                self.begin_episode()
            hidden_t = torch.as_tensor(self.hidden, dtype=torch.float32, device=self.device)
            self._last_hidden_in = self.hidden.copy()
        with torch.no_grad():
            if self.is_recurrent:
                q_t, next_hidden_t = self.q(obs_t, ids_t, hidden=hidden_t, return_hidden=True)
                self.hidden = next_hidden_t.detach().cpu().numpy()
                self._last_hidden_out = self.hidden.copy()
                q_values = q_t.detach().cpu().numpy()
            else:
                q_values = self.q(obs_t, ids_t).detach().cpu().numpy()
        if self.use_ucb_bonus and (not evaluate):
            bonus = _ucb_bonus_matrix(
                self.ucb_counts,
                ucb_features,
                self.n_agents,
                self.n_actions,
                self.ucb_beta,
                self.ucb_precision,
            )
            if bonus is not None:
                q_values = q_values + bonus
                self.last_ucb_bonus_mean = float(np.mean(bonus))
        actions = _masked_argmax(q_values, action_mask)
        if (not evaluate) and epsilon > 0.0:
            mask = self.rng.random(self.n_agents) < epsilon
            random_actions = _sample_masked_actions(self.rng, action_mask, self.n_agents, self.n_actions)
            actions[mask] = random_actions[mask]
        if self.use_ucb_bonus and (not evaluate):
            _update_ucb_counts(self.ucb_counts, ucb_features, actions, self.ucb_precision, self.n_actions)
        return actions

    def observe(self, obs, actions, reward, next_obs, done, next_action_mask=None):
        rewards = np.asarray(reward, dtype=np.float32)
        if rewards.ndim == 0:
            rewards = np.full((self.n_agents,), float(rewards), dtype=np.float32)
        dones = np.asarray(done, dtype=np.float32)
        if dones.ndim == 0:
            dones = np.full((self.n_agents,), float(dones), dtype=np.float32)
        for agent_id in range(self.n_agents):
            hidden = None
            next_hidden = None
            if self.is_recurrent and self._last_hidden_in is not None and self._last_hidden_out is not None:
                hidden = self._last_hidden_in[agent_id]
                next_hidden = self._last_hidden_out[agent_id]
            transition = {
                "obs": obs[agent_id],
                "agent_id": agent_id,
                "action": actions[agent_id],
                "reward": rewards[agent_id],
                "next_obs": next_obs[agent_id],
                "done": dones[agent_id],
                "hidden": hidden,
                "next_hidden": next_hidden,
                "next_action_mask": None if next_action_mask is None else next_action_mask[agent_id],
            }
            _add_transition(self.buffer, transition)
            if self.use_success_replay:
                self._episode_transitions.append(transition)

    def train_step(self):
        if len(self.buffer) < self.min_buffer_size or self.update_step % self.train_every != 0:
            self.update_step += 1
            return {}

        batch, replay_stats = self._sample_train_batch()
        stats = self._update(batch)
        stats.update(replay_stats)
        self.update_step += 1
        if self.update_step % self.target_update_every == 0:
            self.target_q.load_state_dict(self.q.state_dict())
        return stats

    def _sample_train_batch(self):
        success_size = 0 if self.success_buffer is None else len(self.success_buffer)
        if (
            not self.use_success_replay
            or self.success_buffer is None
            or success_size == 0
            or self.success_sample_fraction <= 0.0
        ):
            return self.buffer.sample(self.batch_size, self.device), {
                "success_replay_size": float(success_size),
                "success_replay_batch_fraction": 0.0,
            }

        success_batch_size = int(round(self.batch_size * self.success_sample_fraction))
        success_batch_size = min(self.batch_size, max(1, success_batch_size))
        regular_batch_size = self.batch_size - success_batch_size
        batches = []
        if regular_batch_size > 0:
            batches.append(self.buffer.sample(regular_batch_size, self.device))
        batches.append(self.success_buffer.sample(success_batch_size, self.device))
        return _concat_batches(batches), {
            "success_replay_size": float(success_size),
            "success_replay_batch_fraction": float(success_batch_size / self.batch_size),
        }

    def _td_loss(self, batch):
        hidden = batch.get("hidden")
        next_hidden_batch = batch.get("next_hidden")
        q_values = self.q(batch["obs"], batch["agent_ids"], hidden=hidden)
        q_sa = q_values.gather(1, batch["actions"].unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_q(batch["next_obs"], batch["agent_ids"], hidden=next_hidden_batch)
            next_q = _mask_q_values(next_q, batch.get("next_action_masks"))
            target = batch["rewards"] + self.gamma * (1.0 - batch["dones"]) * next_q.max(dim=1).values
        td = target - q_sa
        return torch.mean(td.pow(2)), td

    def _update(self, batch):
        loss, td = self._td_loss(batch)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.num_updates += 1
        return {"loss": float(loss.detach().cpu()), "td_abs": float(td.abs().mean().detach().cpu())}


class TorchNeuralHystereticIQLAgent(TorchNeuralIQLAgent):
    def __init__(self, *args, alpha_neg_scale=0.1, **kwargs):
        self.alpha_neg_scale = float(alpha_neg_scale)
        super().__init__(*args, **kwargs)

    def _td_loss(self, batch):
        hidden = batch.get("hidden")
        next_hidden_batch = batch.get("next_hidden")
        q_values = self.q(batch["obs"], batch["agent_ids"], hidden=hidden)
        q_sa = q_values.gather(1, batch["actions"].unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_q(batch["next_obs"], batch["agent_ids"], hidden=next_hidden_batch)
            next_q = _mask_q_values(next_q, batch.get("next_action_masks"))
            target = batch["rewards"] + self.gamma * (1.0 - batch["dones"]) * next_q.max(dim=1).values
        td = target - q_sa
        weights = torch.where(td >= 0.0, torch.ones_like(td), torch.full_like(td, self.alpha_neg_scale))
        return torch.mean(weights * td.pow(2)), td


class TorchNeuralBQLAgent:
    def __init__(self, obs_shape, n_agents, n_actions, gamma=0.99, lr_q=1e-3,
                 lr_qe=1e-3, lambda_value=0.0, batch_size=128,
                 buffer_capacity=100_000, min_buffer_size=1_000, train_every=4,
                 target_update_every=500, encoder_type="mlp_flatten",
                 hidden_dim=128, target_clip=None, grad_clip_norm=10.0,
                 use_ucb_bonus=False, ucb_beta=0.5, ucb_precision=2,
                 use_success_replay=False, success_sample_fraction=0.25,
                 success_buffer_capacity=None,
                 device="auto", seed=None):
        self.obs_shape = tuple(obs_shape)
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.lambda_value = float(lambda_value)
        self.batch_size = int(batch_size)
        self.min_buffer_size = int(min_buffer_size)
        self.train_every = int(train_every)
        self.target_update_every = int(target_update_every)
        self.target_clip = target_clip
        if self.target_clip is None and self.gamma < 1.0:
            self.target_clip = 1.0 / max(1.0e-6, 1.0 - self.gamma)
        self.grad_clip_norm = None if grad_clip_norm is None else float(grad_clip_norm)
        self.use_success_replay = bool(use_success_replay)
        self.success_sample_fraction = float(success_sample_fraction)
        self.success_sample_fraction = min(1.0, max(0.0, self.success_sample_fraction))
        self.device = resolve_device(device)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(0 if seed is None else int(seed))
        self.encoder_type = encoder_type
        self.hidden_dim = int(hidden_dim)
        self.is_recurrent = encoder_type in {"mlp_gru", "linear_gru"}
        self.use_ucb_bonus = bool(use_ucb_bonus)
        self.ucb_beta = float(ucb_beta)
        self.ucb_precision = int(ucb_precision)
        self.ucb_counts = {}
        self.last_ucb_bonus_mean = 0.0

        self.buffer = TorchReplayBuffer(
            buffer_capacity,
            self.obs_shape,
            hidden_dim=self.hidden_dim if self.is_recurrent else None,
            seed=seed,
        )
        if success_buffer_capacity is None:
            success_buffer_capacity = buffer_capacity
        self.success_buffer = TorchReplayBuffer(
            success_buffer_capacity,
            self.obs_shape,
            hidden_dim=self.hidden_dim if self.is_recurrent else None,
            seed=None if seed is None else int(seed) + 17,
        ) if self.use_success_replay else None
        self.net = TorchBQLNetwork(self.obs_shape, self.n_agents, self.n_actions,
                                   encoder_type=encoder_type, hidden_dim=hidden_dim).to(self.device)
        self.target_net = TorchBQLNetwork(self.obs_shape, self.n_agents, self.n_actions,
                                          encoder_type=encoder_type, hidden_dim=hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.net.state_dict())
        self.optimizer = torch.optim.Adam([
            {"params": self.net.q_parameters(), "lr": lr_q},
            {"params": self.net.qe_parameters(), "lr": lr_qe},
        ])
        self.update_step = 0
        self.num_updates = 0
        self.hidden = None
        self._last_hidden_in = None
        self._last_hidden_out = None
        self._episode_transitions = []

    def begin_episode(self, episode=None):
        self._episode_transitions = []
        if self.is_recurrent:
            self.hidden = np.zeros((self.n_agents, self.hidden_dim), dtype=np.float32)
            self._last_hidden_in = None
            self._last_hidden_out = None

    def end_episode(self, team_return=0.0, **kwargs):
        if not self.use_success_replay or self.success_buffer is None:
            self._episode_transitions = []
            return
        if float(team_return) > 0.0:
            for transition in self._episode_transitions:
                _add_transition(self.success_buffer, transition)
        self._episode_transitions = []

    def act(self, obs, epsilon=0.0, evaluate=False, action_mask=None, ucb_features=None):
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        ids_t = torch.arange(self.n_agents, device=self.device)
        hidden_t = None
        if self.is_recurrent:
            if self.hidden is None:
                self.begin_episode()
            hidden_t = torch.as_tensor(self.hidden, dtype=torch.float32, device=self.device)
            self._last_hidden_in = self.hidden.copy()
        with torch.no_grad():
            if self.is_recurrent:
                q_values, _, next_hidden_t = self.net(obs_t, ids_t, hidden=hidden_t, return_hidden=True)
                self.hidden = next_hidden_t.detach().cpu().numpy()
                self._last_hidden_out = self.hidden.copy()
            else:
                q_values, _ = self.net(obs_t, ids_t)
            q_values = q_values.detach().cpu().numpy()
        if self.use_ucb_bonus and (not evaluate):
            bonus = _ucb_bonus_matrix(
                self.ucb_counts,
                ucb_features,
                self.n_agents,
                self.n_actions,
                self.ucb_beta,
                self.ucb_precision,
            )
            if bonus is not None:
                q_values = q_values + bonus
                self.last_ucb_bonus_mean = float(np.mean(bonus))

        greedy_actions = _masked_argmax(q_values, action_mask)
        if evaluate:
            return greedy_actions

        actions = greedy_actions.copy()
        if epsilon > 0.0:
            mask = self.rng.random(self.n_agents) < epsilon
            random_actions = _sample_masked_actions(self.rng, action_mask, self.n_agents, self.n_actions)
            actions[mask] = random_actions[mask]
        if self.use_ucb_bonus:
            _update_ucb_counts(self.ucb_counts, ucb_features, actions, self.ucb_precision, self.n_actions)
        return actions

    def observe(self, obs, actions, reward, next_obs, done, next_action_mask=None):
        rewards = np.asarray(reward, dtype=np.float32)
        if rewards.ndim == 0:
            rewards = np.full((self.n_agents,), float(rewards), dtype=np.float32)
        dones = np.asarray(done, dtype=np.float32)
        if dones.ndim == 0:
            dones = np.full((self.n_agents,), float(dones), dtype=np.float32)
        for agent_id in range(self.n_agents):
            hidden = None
            next_hidden = None
            if self.is_recurrent and self._last_hidden_in is not None and self._last_hidden_out is not None:
                hidden = self._last_hidden_in[agent_id]
                next_hidden = self._last_hidden_out[agent_id]
            transition = {
                "obs": obs[agent_id],
                "agent_id": agent_id,
                "action": actions[agent_id],
                "reward": rewards[agent_id],
                "next_obs": next_obs[agent_id],
                "done": dones[agent_id],
                "hidden": hidden,
                "next_hidden": next_hidden,
                "next_action_mask": None if next_action_mask is None else next_action_mask[agent_id],
            }
            _add_transition(self.buffer, transition)
            if self.use_success_replay:
                self._episode_transitions.append(transition)

    def train_step(self):
        if len(self.buffer) < self.min_buffer_size or self.update_step % self.train_every != 0:
            self.update_step += 1
            return {}

        batch, replay_stats = self._sample_train_batch()
        stats = self._update(batch)
        stats.update(replay_stats)
        self.update_step += 1
        if self.update_step % self.target_update_every == 0:
            self.target_net.load_state_dict(self.net.state_dict())
        return stats

    def _sample_train_batch(self):
        success_size = 0 if self.success_buffer is None else len(self.success_buffer)
        if (
            not self.use_success_replay
            or self.success_buffer is None
            or success_size == 0
            or self.success_sample_fraction <= 0.0
        ):
            return self.buffer.sample(self.batch_size, self.device), {
                "success_replay_size": float(success_size),
                "success_replay_batch_fraction": 0.0,
            }

        success_batch_size = int(round(self.batch_size * self.success_sample_fraction))
        success_batch_size = min(self.batch_size, max(1, success_batch_size))
        regular_batch_size = self.batch_size - success_batch_size
        batches = []
        if regular_batch_size > 0:
            batches.append(self.buffer.sample(regular_batch_size, self.device))
        batches.append(self.success_buffer.sample(success_batch_size, self.device))
        return _concat_batches(batches), {
            "success_replay_size": float(success_size),
            "success_replay_batch_fraction": float(success_batch_size / self.batch_size),
        }

    def _update(self, batch):
        hidden = batch.get("hidden")
        next_hidden_batch = batch.get("next_hidden")
        q, qe = self.net(batch["obs"], batch["agent_ids"], hidden=hidden)
        q_sa = q.gather(1, batch["actions"].unsqueeze(1)).squeeze(1)
        qe_sa = qe.gather(1, batch["actions"].unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q, _ = self.target_net(batch["next_obs"], batch["agent_ids"], hidden=next_hidden_batch)
            next_q = _mask_q_values(next_q, batch.get("next_action_masks"))
            qe_target = batch["rewards"] + self.gamma * (1.0 - batch["dones"]) * next_q.max(dim=1).values
            if self.target_clip is not None:
                qe_target = torch.clamp(qe_target, -float(self.target_clip), float(self.target_clip))

        qe_loss = F.smooth_l1_loss(qe_sa, qe_target)
        delta = qe_sa.detach() - q_sa
        weights = torch.where(delta > 0.0, torch.ones_like(delta), torch.full_like(delta, self.lambda_value))
        q_loss = torch.mean(weights * delta.pow(2))
        loss = qe_loss + q_loss
        stats = {
            "loss": float(loss.detach().cpu()) if torch.isfinite(loss) else float("nan"),
            "q_loss": float(q_loss.detach().cpu()) if torch.isfinite(q_loss) else float("nan"),
            "qe_loss": float(qe_loss.detach().cpu()) if torch.isfinite(qe_loss) else float("nan"),
            "qe_gap": float((qe - q).abs().mean().detach().cpu()),
            "q_mean": float(q_sa.mean().detach().cpu()),
            "q_min": float(q_sa.min().detach().cpu()),
            "q_max": float(q_sa.max().detach().cpu()),
            "qe_mean": float(qe_sa.mean().detach().cpu()),
            "qe_min": float(qe_sa.min().detach().cpu()),
            "qe_max": float(qe_sa.max().detach().cpu()),
            "qe_target_mean": float(qe_target.mean().detach().cpu()),
            "qe_target_min": float(qe_target.min().detach().cpu()),
            "qe_target_max": float(qe_target.max().detach().cpu()),
            "q_update_fraction": float((delta > 0.0).float().mean().detach().cpu()),
            "skipped_update": 0.0,
            "grad_norm": 0.0,
        }

        finite_tensors = bool(
            torch.isfinite(loss).item()
            and torch.isfinite(q).all().item()
            and torch.isfinite(qe).all().item()
            and torch.isfinite(qe_target).all().item()
        )
        if not finite_tensors:
            stats["skipped_update"] = 1.0
            return stats

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.grad_clip_norm is not None:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.grad_clip_norm)
            stats["grad_norm"] = float(grad_norm.detach().cpu())
        self.optimizer.step()
        self.num_updates += 1

        return stats

    def get_qe_gap(self, obs):
        obs_t = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)
        ids_t = torch.arange(self.n_agents, device=self.device)
        with torch.no_grad():
            hidden = None
            if self.is_recurrent:
                hidden = self.net.initial_hidden(self.n_agents, device=self.device)
            q, qe = self.net(obs_t, ids_t, hidden=hidden)
            return float((qe - q).abs().mean().detach().cpu())

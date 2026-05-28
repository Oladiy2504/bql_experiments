import numpy as np

import jax
import jax.numpy as jnp
from flax import linen as nn
import optax


class QNetwork(nn.Module):
    n_actions: int
    n_agents: int
    encoder_type: str = "mlp_flatten"
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, obs, agent_ids):
        x = obs.astype(jnp.float32)
        if self.encoder_type == "small_cnn":
            x = jnp.transpose(x, (0, 2, 3, 1))
            x = nn.relu(nn.Conv(features=16, kernel_size=(3, 3), padding="SAME")(x))
            x = nn.relu(nn.Conv(features=32, kernel_size=(3, 3), padding="SAME")(x))
            x = x.reshape((x.shape[0], -1))
            x = nn.relu(nn.Dense(self.hidden_dim)(x))
        elif self.encoder_type == "mlp_flatten":
            x = x.reshape((x.shape[0], -1))
            x = nn.relu(nn.Dense(self.hidden_dim)(x))
            x = nn.relu(nn.Dense(self.hidden_dim)(x))
        else:
            raise ValueError(f"unknown encoder_type={self.encoder_type!r}")

        agent_one_hot = jax.nn.one_hot(agent_ids, self.n_agents)
        x = jnp.concatenate([x, agent_one_hot], axis=-1)
        x = nn.relu(nn.Dense(self.hidden_dim)(x))
        return nn.Dense(self.n_actions)(x)


class BQLNetwork(nn.Module):
    n_actions: int
    n_agents: int
    encoder_type: str = "mlp_flatten"
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, obs, agent_ids):
        x = obs.astype(jnp.float32)
        if self.encoder_type == "small_cnn":
            x = jnp.transpose(x, (0, 2, 3, 1))
            x = nn.relu(nn.Conv(features=16, kernel_size=(3, 3), padding="SAME")(x))
            x = nn.relu(nn.Conv(features=32, kernel_size=(3, 3), padding="SAME")(x))
            x = x.reshape((x.shape[0], -1))
            x = nn.relu(nn.Dense(self.hidden_dim)(x))
        elif self.encoder_type == "mlp_flatten":
            x = x.reshape((x.shape[0], -1))
            x = nn.relu(nn.Dense(self.hidden_dim)(x))
            x = nn.relu(nn.Dense(self.hidden_dim)(x))
        else:
            raise ValueError(f"unknown encoder_type={self.encoder_type!r}")

        agent_one_hot = jax.nn.one_hot(agent_ids, self.n_agents)
        x = jnp.concatenate([x, agent_one_hot], axis=-1)
        x = nn.relu(nn.Dense(self.hidden_dim)(x))
        q = nn.Dense(self.n_actions, name="q_head")(x)
        qe = nn.Dense(self.n_actions, name="qe_head")(x)
        return q, qe


class NeuralIQLAgent:
    def __init__(self, obs_shape, n_agents, n_actions, gamma=0.99, lr=1e-3,
                 batch_size=128, buffer_capacity=100_000, min_buffer_size=1_000,
                 train_every=4, target_update_every=500, encoder_type="mlp_flatten",
                 hidden_dim=128, seed=None):
        self.obs_shape = tuple(obs_shape)
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.batch_size = int(batch_size)
        self.min_buffer_size = int(min_buffer_size)
        self.train_every = int(train_every)
        self.target_update_every = int(target_update_every)
        self.rng = np.random.default_rng(seed)
        self.buffer = ReplayBuffer(buffer_capacity, self.obs_shape, seed=seed)

        self.module = QNetwork(n_actions=self.n_actions, n_agents=self.n_agents,
                               encoder_type=encoder_type, hidden_dim=hidden_dim)
        key = jax.random.PRNGKey(0 if seed is None else seed)
        dummy_obs = jnp.zeros((1, *self.obs_shape), dtype=jnp.float32)
        dummy_ids = jnp.zeros((1,), dtype=jnp.int32)
        self.params = self.module.init(key, dummy_obs, dummy_ids)
        self.target_params = self.params
        self.optimizer = optax.adam(lr)
        self.opt_state = self.optimizer.init(self.params)
        self.update_step = 0
        self._jit_update = jax.jit(self._update_impl)

    def act(self, obs, epsilon=0.0, evaluate=False):
        obs = np.asarray(obs, dtype=np.float32)
        agent_ids = np.arange(self.n_agents, dtype=np.int32)
        q_values = np.asarray(self.module.apply(self.params, jnp.asarray(obs), jnp.asarray(agent_ids)))
        actions = np.argmax(q_values, axis=1).astype(np.int64)
        if (not evaluate) and epsilon > 0.0:
            mask = self.rng.random(self.n_agents) < epsilon
            actions[mask] = self.rng.integers(0, self.n_actions, size=int(np.sum(mask)))
        return actions

    def observe(self, obs, actions, reward, next_obs, done):
        rewards = np.asarray(reward, dtype=np.float32)
        if rewards.ndim == 0:
            rewards = np.full((self.n_agents,), float(rewards), dtype=np.float32)
        dones = np.asarray(done, dtype=np.float32)
        if dones.ndim == 0:
            dones = np.full((self.n_agents,), float(dones), dtype=np.float32)
        for agent_id in range(self.n_agents):
            self.buffer.add(obs[agent_id], agent_id, actions[agent_id], rewards[agent_id], next_obs[agent_id], dones[agent_id])

    def train_step(self):
        if len(self.buffer) < self.min_buffer_size or self.update_step % self.train_every != 0:
            self.update_step += 1
            return {}
        batch = self.buffer.sample(self.batch_size)
        self.params, self.opt_state, stats = self._jit_update(
            self.params, self.target_params, self.opt_state, batch
        )
        self.update_step += 1
        if self.update_step % self.target_update_every == 0:
            self.target_params = self.params
        return {k: float(v) for k, v in stats.items()}

    def _loss(self, params, target_params, batch):
        q = self.module.apply(params, batch["obs"], batch["agent_ids"])
        q_sa = jnp.take_along_axis(q, batch["actions"][:, None], axis=1).squeeze(1)
        next_q = self.module.apply(target_params, batch["next_obs"], batch["agent_ids"])
        target = batch["rewards"] + self.gamma * (1.0 - batch["dones"]) * jnp.max(next_q, axis=1)
        loss = jnp.mean((q_sa - jax.lax.stop_gradient(target)) ** 2)
        td_abs = jnp.mean(jnp.abs(target - q_sa))
        return loss, {"loss": loss, "td_abs": td_abs}

    def _update_impl(self, params, target_params, opt_state, batch):
        (loss, stats), grads = jax.value_and_grad(self._loss, has_aux=True)(params, target_params, batch)
        updates, opt_state = self.optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        stats = dict(stats)
        stats["loss"] = loss
        return params, opt_state, stats


class NeuralHystereticIQLAgent(NeuralIQLAgent):
    def __init__(self, *args, alpha_neg_scale=0.1, **kwargs):
        self.alpha_neg_scale = float(alpha_neg_scale)
        super().__init__(*args, **kwargs)

    def _loss(self, params, target_params, batch):
        q = self.module.apply(params, batch["obs"], batch["agent_ids"])
        q_sa = jnp.take_along_axis(q, batch["actions"][:, None], axis=1).squeeze(1)
        next_q = self.module.apply(target_params, batch["next_obs"], batch["agent_ids"])
        target = batch["rewards"] + self.gamma * (1.0 - batch["dones"]) * jnp.max(next_q, axis=1)
        td = jax.lax.stop_gradient(target) - q_sa
        weights = jnp.where(td >= 0.0, 1.0, self.alpha_neg_scale)
        loss = jnp.mean(weights * td ** 2)
        return loss, {"loss": loss, "td_abs": jnp.mean(jnp.abs(td))}


class NeuralBQLAgent:
    def __init__(self, obs_shape, n_agents, n_actions, gamma=0.99, lr_q=1e-3,
                 lr_qe=1e-3, lambda_value=0.0, batch_size=128,
                 buffer_capacity=100_000, min_buffer_size=1_000, train_every=4,
                 target_update_every=500, encoder_type="mlp_flatten",
                 hidden_dim=128, greedy_collection=False, collection_epsilon=0.90,
                 collection_greedy_prob=None, seed=None):
        self.obs_shape = tuple(obs_shape)
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.lambda_value = float(lambda_value)
        self.batch_size = int(batch_size)
        self.min_buffer_size = int(min_buffer_size)
        self.train_every = int(train_every)
        self.target_update_every = int(target_update_every)
        self.greedy_collection = bool(greedy_collection)
        if collection_greedy_prob is not None:
            collection_epsilon = 1.0 - float(collection_greedy_prob)
        self.collection_epsilon = float(collection_epsilon)
        self.rng = np.random.default_rng(seed)
        self.buffer = ReplayBuffer(buffer_capacity, self.obs_shape, seed=seed)

        self.module = BQLNetwork(n_actions=self.n_actions, n_agents=self.n_agents,
                                 encoder_type=encoder_type, hidden_dim=hidden_dim)
        key = jax.random.PRNGKey(0 if seed is None else seed)
        dummy_obs = jnp.zeros((1, *self.obs_shape), dtype=jnp.float32)
        dummy_ids = jnp.zeros((1,), dtype=jnp.int32)
        self.params = self.module.init(key, dummy_obs, dummy_ids)
        self.target_params = self.params
        self.optimizer = optax.chain(
            optax.multi_transform(
                {"q": optax.adam(lr_q), "qe": optax.adam(lr_qe)},
                self._label_params(self.params),
            )
        )
        self.opt_state = self.optimizer.init(self.params)
        self.update_step = 0
        self._jit_update = jax.jit(self._update_impl)

    def _label_params(self, params):
        flat = {}
        for collection, layers in params.items():
            flat[collection] = {}
            for name, value in layers.items():
                label = "qe" if "qe_head" in name else "q"
                flat[collection][name] = jax.tree.map(lambda _: label, value)
        return flat

    def act(self, obs, epsilon=0.0, evaluate=False):
        obs = np.asarray(obs, dtype=np.float32)
        agent_ids = np.arange(self.n_agents, dtype=np.int32)
        q_values, _ = self.module.apply(self.params, jnp.asarray(obs), jnp.asarray(agent_ids))
        q_values = np.asarray(q_values)
        greedy_actions = np.argmax(q_values, axis=1).astype(np.int64)
        if evaluate:
            return greedy_actions

        actions = self.rng.integers(0, self.n_actions, size=self.n_agents, dtype=np.int64)
        if self.greedy_collection:
            greedy_prob = max(0.0, min(1.0, 1.0 - self.collection_epsilon))
            mask = self.rng.random(self.n_agents) < greedy_prob
            actions[mask] = greedy_actions[mask]
        return actions

    def observe(self, obs, actions, reward, next_obs, done):
        rewards = np.asarray(reward, dtype=np.float32)
        if rewards.ndim == 0:
            rewards = np.full((self.n_agents,), float(rewards), dtype=np.float32)
        dones = np.asarray(done, dtype=np.float32)
        if dones.ndim == 0:
            dones = np.full((self.n_agents,), float(dones), dtype=np.float32)
        for agent_id in range(self.n_agents):
            self.buffer.add(obs[agent_id], agent_id, actions[agent_id], rewards[agent_id], next_obs[agent_id], dones[agent_id])

    def train_step(self):
        if len(self.buffer) < self.min_buffer_size or self.update_step % self.train_every != 0:
            self.update_step += 1
            return {}
        batch = self.buffer.sample(self.batch_size)
        self.params, self.opt_state, stats = self._jit_update(
            self.params, self.target_params, self.opt_state, batch
        )
        self.update_step += 1
        if self.update_step % self.target_update_every == 0:
            self.target_params = self.params
        return {k: float(v) for k, v in stats.items()}

    def get_qe_gap(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        agent_ids = np.arange(self.n_agents, dtype=np.int32)
        q, qe = self.module.apply(self.params, jnp.asarray(obs), jnp.asarray(agent_ids))
        return float(jnp.mean(jnp.abs(qe - q)))

    def _loss(self, params, target_params, batch):
        q, qe = self.module.apply(params, batch["obs"], batch["agent_ids"])
        q_sa = jnp.take_along_axis(q, batch["actions"][:, None], axis=1).squeeze(1)
        qe_sa = jnp.take_along_axis(qe, batch["actions"][:, None], axis=1).squeeze(1)
        next_q, _ = self.module.apply(target_params, batch["next_obs"], batch["agent_ids"])
        target_qe = batch["rewards"] + self.gamma * (1.0 - batch["dones"]) * jnp.max(next_q, axis=1)
        qe_loss = jnp.mean((qe_sa - jax.lax.stop_gradient(target_qe)) ** 2)

        delta = jax.lax.stop_gradient(qe_sa) - q_sa
        weights = jnp.where(delta > 0.0, 1.0, self.lambda_value)
        q_loss = jnp.mean(weights * delta ** 2)
        loss = q_loss + qe_loss
        return loss, {
            "loss": loss,
            "q_loss": q_loss,
            "qe_loss": qe_loss,
            "qe_gap": jnp.mean(jnp.abs(qe - q)),
        }

    def _update_impl(self, params, target_params, opt_state, batch):
        (loss, stats), grads = jax.value_and_grad(self._loss, has_aux=True)(params, target_params, batch)
        updates, opt_state = self.optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        stats = dict(stats)
        stats["loss"] = loss
        return params, opt_state, stats

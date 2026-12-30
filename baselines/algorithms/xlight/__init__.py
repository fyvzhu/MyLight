"""Round-based XLight DQN training and policy export for SUMO grid5 (GPL-3.0)."""

import os
from collections import deque

import numpy as np

from .features import context, features, rewards

DEFAULTS = {
    name: {
        "unit": "episodes",
        "budget": rounds,
        "workers": 1,
        "validation_interval": 5,
        "learning_rate": 0.001,
        "gamma": 0.8,
        "normal_factor": 20,
        "batch_size": 20,
        "epochs": 100,
        "patience": 10,
        "validation_split": 0.3,
        "sample_size": 3000,
        "max_memory_len": 12000,
        "target_lag": 5,
        "epsilon": 0.8,
        "epsilon_decay": 0.95,
        "min_epsilon": 0.2,
    }
    for name, rounds in (
        ("mplight", 100),
        ("advanced_mplight", 80),
        ("attendlight", 100),
        ("attentionlight", 80),
        ("colight", 100),
        ("efficient_colight", 100),
        ("advanced_colight", 100),
    )
}


class Agent:
    """One shared model. Each SUMO episode supplies one XLight training round."""

    def __init__(self, algorithm: str, config: dict, seed: int):
        self.name = algorithm
        self.config = config
        self.graph = algorithm.endswith("colight")
        self.rng = np.random.default_rng(seed)
        self.round = 0
        self.replay = deque(maxlen=self.config["max_memory_len"])
        self.history = deque(maxlen=self.config["target_lag"])
        smoke = self.config.get("smoke", False)

        # Listing the registry or running another framework does not import TF.
        os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
        os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
        from .networks import build, tf

        cuda = self.config.get("device", "cpu") == "cuda"
        if cuda and not tf.config.list_physical_devices("GPU"):
            raise RuntimeError(
                "XLight requires a GPU-enabled TensorFlow build for CUDA"
            )
        self.device = "/GPU:0" if cuda else "/CPU:0"
        self.tf = tf
        tf.keras.utils.set_random_seed(seed)
        with tf.device(self.device):
            self.online = build(algorithm)
            self.target = build(algorithm)
            self.target.set_weights(self.online.get_weights())
            optimizer = tf.keras.optimizers.Adam(
                learning_rate=self.config["learning_rate"],
                epsilon=1e-7 if self.graph else 1e-8,
            )
            self.online.compile(
                optimizer=optimizer, loss="mean_squared_error", run_eagerly=smoke
            )
            optimizer.build(self.online.trainable_variables)

    @property
    def updates(self):
        return int(self.online.optimizer.iterations.numpy())

    def reset(self):
        """All XLight policies are feed-forward. Replay spans episode boundaries."""

    def act(self, obs, training: bool):
        x, topology = features(self.name, obs), context(self.name, obs)
        if self.graph:
            x, topology = x[None], topology[None]
        with self.tf.device(self.device):
            values = self.online([x, topology], training=False).numpy()
        greedy = values.reshape(-1, 5).argmax(axis=-1)
        if not training:
            return greedy
        cfg = self.config
        epsilon = max(
            cfg["min_epsilon"], cfg["epsilon"] * cfg["epsilon_decay"] ** self.round
        )
        # Only AttendLight draws the explore/exploit switch independently per light.
        size = len(greedy) if self.name == "attendlight" else None
        explore = self.rng.random(size) < epsilon
        return np.where(explore, self.rng.integers(5, size=len(greedy)), greedy)

    def learn(self, obs, actions, next_obs, done: bool):
        reward = rewards(self.name, next_obs)
        self.replay.append(
            (
                features(self.name, obs),
                np.array(actions, dtype=np.int32),
                features(self.name, next_obs),
                reward,
            )
        )
        metrics = {"reward": float(reward.mean())}
        if done:
            with self.tf.device(self.device):
                metrics["loss"] = self._train_round(context(self.name, obs))
            # Native round r uses snapshot max(0, r-lag) for r >= 1.
            self.history.append(self.online.get_weights())
            self.target.set_weights(self.history[0])
            self.round += 1
        return metrics

    def _sample(self, topology):
        cfg = self.config
        size = min(cfg["sample_size"], len(self.replay))
        indices = self.rng.choice(len(self.replay), size, replace=False)
        # First sample synchronized steps from each intersection's replay.
        memory = list(self.replay)
        x, actions, y, reward = [
            np.stack(field) for field in zip(*(memory[i] for i in indices))
        ]
        if self.graph:
            # Graph attention needs the full city for each sampled time.
            masks = np.broadcast_to(topology, (size, *topology.shape))
        else:
            # Upstream concatenates in intersection-major order, truncates
            # the resulting pool again, then draws individual light samples.
            end = size * x.shape[1]
            start = max(0, end - cfg["max_memory_len"])
            sample = (
                self.rng.choice(
                    end - start, min(cfg["sample_size"], end - start), replace=False
                )
                + start
            )
            light, time = divmod(sample, size)
            x, actions, y, reward = (
                arr[time, light] for arr in (x, actions, y, reward)
            )
            masks = topology[light]
        return x, actions, y, reward, masks

    def _train_round(self, topology):
        cfg = self.config
        x, actions, y, reward, masks = self._sample(topology)
        targets = self.online([x, masks], training=False).numpy()
        future = self.target([y, masks], training=False).numpy().max(axis=-1)
        # The final decision is a time-limit truncation and still bootstraps.
        td = reward / cfg["normal_factor"] + cfg["gamma"] * future
        np.put_along_axis(targets, actions[..., None], td[..., None], axis=-1)
        split = cfg["validation_split"] if len(x) > 1 else 0.0
        early_stop = self.tf.keras.callbacks.EarlyStopping(
            monitor="val_loss" if split else "loss",
            patience=cfg["patience"],
            mode="min",
        )
        history = self.online.fit(
            [x, masks],
            targets,
            batch_size=min(cfg["batch_size"], len(x)),
            epochs=cfg["epochs"],
            shuffle=False,
            validation_split=split,
            callbacks=[early_stop],
            verbose=0,
        )
        return float(history.history["loss"][-1])

    def state_dict(self, training: bool = True):
        data = {"algorithm": self.name, "weights": self.online.get_weights()}
        if training:
            data.update(
                optimizer=[v.numpy() for v in self.online.optimizer.variables()],
                target=self.target.get_weights(),
                history=list(self.history),
                replay=list(self.replay),
                rng=self.rng.bit_generator.state,
                round=self.round,
            )
        return data

    def load_state_dict(self, state, training: bool = True):
        if self.name != state["algorithm"]:
            raise ValueError("XLight checkpoint belongs to another algorithm")
        self.online.set_weights(state["weights"])
        if training:
            self.target.set_weights(state["target"])
            self.online.optimizer.set_weights(state["optimizer"])
            self.round = state["round"]
            self.rng.bit_generator.state = state["rng"]
            self.history = deque(state["history"], maxlen=self.config["target_lag"])
            self.replay = deque(state["replay"], maxlen=self.config["max_memory_len"])

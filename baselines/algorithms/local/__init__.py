"""Independent Grid5 controllers, with one learner per signal."""

import random
from contextlib import contextmanager, nullcontext

import numpy as np
import torch

_RESCO = {
    "budget": 100,
    "unit": "episodes",
    "validation_interval": 5,
    "workers": 1,
    "number_of_layers": 3,
    "number_of_units": 64,
}
_LIB = {
    "budget": 200,
    "unit": "episodes",
    "validation_interval": 10,
    "workers": 1,
    "learning_rate": 1e-3,
    "batch_size": 64,
    "gamma": 0.95,
    "grad_clip": 5.0,
    "learning_start": 1000,
    "buffer_size": 5000,
    "update_target_rate": 10,
    "epsilon": 0.1,
    "epsilon_decay": 0.995,
    "epsilon_min": 0.01,
}
DEFAULTS = {
    "ippo": dict(
        _RESCO,
        learning_rate=2.5e-5,
        adam_epsilon=1e-5,
        clip_eps=0.1,
        update_interval=1024,
        batch_size=256,
        epochs=4,
        entropy_coef=0.001,
        max_grad_norm=0.5,
        standardize_advantages=True,
    ),
    "idqn": dict(
        _RESCO,
        learning_rate=1e-3,
        batch_size=32,
        discount=0.99,
        epsilon_begin=1.0,
        epsilon_end=0.0,
        epsilon_decay_period=0.8,
        target_update_steps=500,
        buffer_size=20000,
    ),
    "presslight": dict(_LIB, d_dense=20),
    "frap": dict(_LIB),
}


def features(name, obs):
    phase = obs["phase"].astype(np.int64)
    if name in ("ippo", "idqn"):
        # RESCO drq uses lane index == phase index, even for shared movements.
        indicator = np.eye(6, dtype=np.float32)[phase, :, None]
        x = np.concatenate((indicator, obs["drq"]), axis=-1).reshape(len(phase), -1)
    elif name == "presslight":
        x = np.column_stack((obs["count"], obs["out_count"], np.eye(5)[phase]))
    else:
        x = np.column_stack((phase, obs["count"]))
    return x.astype(np.float32, copy=False)


def rewards(name, obs):
    if name in ("ippo", "idqn"):
        return -obs["drq"][:, :, 1].sum(axis=1)
    return -obs["avg_pressure" if name == "presslight" else "avg_queue"]


def phase_pairs(obs):
    """Each Grid5 phase serves two distinct non-right-turn demand lanes."""
    active = obs["green"].astype(bool)
    active[:, :, ::3] = (
        False  # Each approach's SUMO link order is right, straight, left.
    )
    pairs = np.empty((len(active), 5, 2), dtype=np.int64)
    for i, signal in enumerate(active):
        for j, mask in enumerate(signal):
            lanes = np.unique(obs["links"][i, mask, 0])
            if len(lanes) != 2 or lanes.min() < 0 or lanes.max() >= 6:
                raise ValueError(
                    f"Grid5 signal {i}, phase {j} must serve two demand lanes"
                )
            pairs[i, j] = lanes
    return pairs


class Agent:
    def __init__(self, algorithm, config, seed):
        self.name = algorithm
        cfg = config
        self.device = torch.device(cfg.get("device", "cpu"))
        self._rng = {
            "python": random.Random(seed).getstate(),
            "numpy": np.random.RandomState(seed).get_state(),
            "torch": torch.Generator().manual_seed(seed).get_state(),
        }
        if self.device.type == "cuda":
            self._rng["cuda"] = (
                torch.Generator(device=self.device).manual_seed(seed).get_state()
            )
        if algorithm in ("ippo", "idqn"):
            from .resco import Resco as Controller
        else:
            from .libsignal import LibSignal as Controller
        with self._activate_rng():
            self.agents = [Controller(algorithm, cfg, self.device) for _ in range(25)]
        self.models = [a.model for a in self.agents]
        self.updates = 0
        self.reset()

    @contextmanager
    def _activate_rng(self):
        # PFRL uses three module-level random streams. Isolate this training run
        # from model validation, newly constructed learners and caller randomness.
        def capture():
            state = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
            }
            if self.device.type == "cuda":
                state["cuda"] = torch.cuda.get_rng_state(self.device)
            return state

        def restore(state):
            random.setstate(state["python"])
            np.random.set_state(state["numpy"])
            torch.set_rng_state(state["torch"].cpu())
            if self.device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda"].cpu(), self.device)

        outer = capture()
        try:
            restore(self._rng)
            yield
            self._rng = capture()
        finally:
            restore(outer)

    def reset(self):
        # PFRL receives episode boundaries via observe(done). Keep partial rollouts.
        self.check_pairs = self.name == "frap"

    def act(self, obs, training):
        if self.check_pairs:
            for learner, pairs in zip(self.agents, phase_pairs(obs), strict=True):
                learner.set_pairs(pairs)
            self.check_pairs = False
        x = features(self.name, obs)
        with self._activate_rng() if training else nullcontext():
            return np.asarray(
                [a.act(s, training) for a, s in zip(self.agents, x, strict=True)],
                dtype=np.int64,
            )

    def learn(self, obs, actions, next_obs, done):
        r = rewards(self.name, next_obs)
        before, after = features(self.name, obs), features(self.name, next_obs)
        losses = []
        with self._activate_rng():
            for learner, x, action, y, reward in zip(
                self.agents, before, actions, after, r, strict=True
            ):
                n, loss = learner.learn(x, int(action), y, float(reward), done)
                self.updates += n
                if n:
                    losses.append(loss)
        stats = {"reward": float(np.mean(r))}
        if losses:
            stats["loss"] = float(np.mean(losses))
        return stats

    def state_dict(self, training=True):
        state = {"name": self.name, "models": [m.state_dict() for m in self.models]}
        if training:
            state.update(
                learners=[a.training_state() for a in self.agents],
                updates=self.updates,
                rng=self._rng,
            )
        return state

    def load_state_dict(self, state, training=True):
        if state["name"] != self.name:
            raise ValueError("Checkpoint algorithm mismatch")
        for model, weights in zip(self.models, state["models"], strict=True):
            model.load_state_dict(weights)
        if training:
            for a, saved in zip(self.agents, state["learners"], strict=True):
                a.load_training_state(saved)
            self.updates = state["updates"]
            self._rng = {**self._rng, **state["rng"]}
        self.reset()

"""RESCO independent learners, adapted for Grid5 on 2026-12-30. See README.md.

SPDX-License-Identifier: GPL-3.0-only
"""

import numpy as np
import pfrl
import torch
from torch import nn


def _lecun(layer, gain=1):
    pfrl.initializers.init_lecun_normal(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class _MeasuredPPO(pfrl.agents.PPO):
    """Record the actual last minibatch loss, including the entropy term."""

    def _lossfun(self, *args, **kwargs):
        loss = super()._lossfun(*args, **kwargs)
        self.last_loss = loss.detach()
        return loss


def _build(name, cfg, gpu):
    # flat_state=True, drq: six lanes with five features each.
    layers = []
    width = cfg["number_of_units"]
    for i in range(cfg["number_of_layers"]):
        layer = nn.Linear(width if i else 30, width)
        layers.extend([_lecun(layer) if name == "ippo" else layer, nn.ReLU()])
    batch = cfg["batch_size"]
    if name == "ippo":
        policy = nn.Sequential(
            _lecun(nn.Linear(width, 5), 1e-2), pfrl.policies.SoftmaxCategoricalHead()
        )
        model = nn.Sequential(
            *layers, pfrl.nn.Branched(policy, _lecun(nn.Linear(width, 1)))
        )
        optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg["learning_rate"], eps=cfg["adam_epsilon"]
        )
        return _MeasuredPPO(
            model,
            optimizer,
            gpu=gpu,
            clip_eps=cfg["clip_eps"],
            minibatch_size=batch,
            epochs=cfg["epochs"],
            update_interval=cfg["update_interval"],
            standardize_advantages=cfg["standardize_advantages"],
            entropy_coef=cfg["entropy_coef"],
            max_grad_norm=cfg["max_grad_norm"],
            act_deterministically=True,
        )

    model = nn.Sequential(
        *layers, nn.Linear(width, 5), pfrl.q_functions.DiscreteActionValueHead()
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    decay = (
        cfg["epsilon_decay_period"] * cfg["budget"] * (cfg.get("seconds", 3600) // 15)
    )
    explorer = pfrl.explorers.LinearDecayEpsilonGreedy(
        cfg["epsilon_begin"], cfg["epsilon_end"], decay, lambda: np.random.randint(5)
    )
    return pfrl.agents.DQN(
        model,
        optimizer,
        pfrl.replay_buffers.ReplayBuffer(cfg["buffer_size"]),
        cfg["discount"],
        explorer,
        gpu=gpu,
        minibatch_size=batch,
        replay_start_size=batch,
        target_update_interval=cfg["target_update_steps"],
    )


class Resco:
    def __init__(self, name, cfg, device):
        self.ppo = name == "ippo"
        gpu = (device.index or 0) if device.type == "cuda" else None
        self.agent = _build(name, cfg, gpu)
        self.model = self.agent.model

    def act(self, state, training):
        if training:
            return self.agent.act(state)
        with self.agent.eval_mode():
            return self.agent.act(state)

    def learn(self, state, action, next_state, reward, done):
        # PFRL has already cached the state and sampled action during act().
        a = self.agent
        before = a.n_updates if self.ppo else a.optim_t
        a.observe(next_state, reward, done, reset=False)
        n = (a.n_updates if self.ppo else a.optim_t) - before
        if not n:
            return 0, None
        return n, float(a.last_loss if self.ppo else a.loss_record[-1])

    def training_state(self):
        a = self.agent
        state = {"optimizer": a.optimizer.state_dict()}
        if self.ppo:
            state.update(
                updates=a.n_updates, memory=a.memory, rollout=a.batch_last_episode
            )
        else:
            state.update(
                updates=a.optim_t,
                steps=a.t,
                target=a.target_model.state_dict(),
                replay=a.replay_buffer.memory,
                decay_steps=a.explorer.decay_steps,
            )
        return state

    def load_training_state(self, state):
        a = self.agent
        a.optimizer.load_state_dict(state["optimizer"])
        if self.ppo:
            a.n_updates = state["updates"]
            a.memory = state["memory"]
            if state["rollout"] is not None:
                a.batch_last_episode = state["rollout"]
                a.batch_last_state = [None]
                a.batch_last_action = [None]
        else:
            a.optim_t = state["updates"]
            a.t = a._cumulative_steps = state["steps"]
            a.target_model.load_state_dict(state["target"])
            # The one-step replay updater holds a reference to the original buffer.
            a.replay_buffer.memory = state["replay"]
            a.explorer.decay_steps = state["decay_steps"]
            a.explorer.epsilon = a.explorer.compute_epsilon(a.t)

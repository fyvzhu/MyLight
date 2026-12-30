"""Common optimizer, rollout and checkpoint handling for the two PPO agents."""

import numpy as np
import torch
from torch import nn

from .common import Episodic


def linear(width, size, gain=2**0.5):
    layer = nn.Linear(width, size)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def recurrent(size):
    gru = nn.GRU(size, size)
    for name, p in gru.named_parameters():
        if "bias" in name:
            nn.init.zeros_(p)
        else:
            nn.init.orthogonal_(p)
    return gru


def clipped_surrogate(log_ratio, advantage, clip):
    ratio = log_ratio.exp()
    return torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)


def move(data, device):
    """Keep pickled checkpoints portable across CUDA and CPU hosts."""
    if isinstance(data, torch.Tensor):
        return data.detach().to(device, copy=True)
    if isinstance(data, dict):
        return {key: move(v, device) for key, v in data.items()}
    if isinstance(data, (list, tuple)):
        return type(data)(move(v, device) for v in data)
    return data


class TorchAgent(Episodic):
    def __init__(self, config, seed, actor, critic, epsilon):
        self.config = config
        self.device = torch.device(config.get("device", "cpu"))
        self.rng = np.random.default_rng(seed)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.actor_opt = torch.optim.Adam(
            actor.parameters(), lr=config["actor_lr"], eps=epsilon
        )
        self.critic_opt = torch.optim.Adam(
            critic.parameters(), lr=config["critic_lr"], eps=epsilon
        )
        self.epochs = config["epochs"]
        self.updates = 0
        self.reset()

    def sample(self, dist, training):
        if not training:
            return dist.probs.argmax(-1)
        return torch.multinomial(
            dist.probs.reshape(-1, 5), 1, generator=self.generator
        ).reshape(dist.batch_shape)

    def optimize(self, actor_loss, critic_loss):
        for loss, model, opt in (
            (actor_loss, self.actor, self.actor_opt),
            (critic_loss, self.critic, self.critic_opt),
        ):
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), self.config["grad_clip"], error_if_nonfinite=True
            )
            opt.step()
            self.updates += 1

    def state_dict(self, training=True):
        state = {"actor": self.actor.state_dict(), "updates": self.updates}
        if training:
            state.update(
                critic=self.critic.state_dict(),
                actor_opt=self.actor_opt.state_dict(),
                critic_opt=self.critic_opt.state_dict(),
                rng=self.rng.bit_generator.state,
                generator=self.generator.get_state(),
                rollout=self.rollout,
                hidden=self.hidden,
                mask=self.mask,
                pending=self.pending,
            )
        return move(state, "cpu")

    def load_state_dict(self, state, training=True):
        self.reset()
        self.actor.load_state_dict(state["actor"])
        self.updates = state["updates"]
        if training:
            self.critic.load_state_dict(state["critic"])
            self.actor_opt.load_state_dict(state["actor_opt"])
            self.critic_opt.load_state_dict(state["critic_opt"])
            self.rng.bit_generator.state = state["rng"]
            self.generator.set_state(state["generator"])
            self.rollout, self.hidden, self.mask, self.pending = move(
                [state[k] for k in ("rollout", "hidden", "mask", "pending")],
                self.device,
            )

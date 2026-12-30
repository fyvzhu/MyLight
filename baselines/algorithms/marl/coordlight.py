"""CoordLight spatial and temporal aggregation, queue prediction and PPO-MAC."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .common import discount, neighbor_actions, region, with_neighbors
from .torch_agent import TorchAgent, clipped_surrogate, linear, recurrent


def qdse(obs):
    local = np.concatenate(
        (
            obs["queue"] / 25,
            (obs["count"] - obs["queue"]) / 25,
            obs["left"] / 10,
            obs["entered"] / 10,
            obs["first_distance"] / 500,
            obs["platoon"] / 10,
        ),
        -1,
    )
    tokens = with_neighbors(local, obs["neighbors"])
    position = np.broadcast_to(np.eye(5, dtype=np.float32), (len(local), 5, 5))
    return np.concatenate((tokens, position), -1)


class Spatial(nn.Module):
    """The original four bias-free attention heads with shared pre-normalization."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.attention = nn.MultiheadAttention(128, 4, bias=False, batch_first=True)
        nn.init.uniform_(self.attention.in_proj_weight, -(32**-0.5), 32**-0.5)
        nn.init.uniform_(self.attention.out_proj.weight, -(128**-0.5), 128**-0.5)

    def forward(self, state, memory, mask):
        kv = self.norm(memory)
        att, _ = self.attention(
            self.norm(state), kv, kv, key_padding_mask=mask, need_weights=False
        )
        return state + att


class Network(nn.Module):
    def __init__(self, critic=False):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(41), linear(41, 128), nn.ReLU(), linear(128, 128), nn.ReLU()
        )
        self.spatial = Spatial()
        if critic:
            self.action_encoder = nn.Sequential(linear(10, 128), nn.ReLU())
            self.action_attention = Spatial()
        self.gru = recurrent(128)
        self.output = linear(128, 1 if critic else 5)
        self.predict = linear(128, 12)

    def forward(self, x, mask, hidden=None, actions=None):
        t, n = x.shape[:2]
        neighbours = self.encoder(x.reshape(-1, 5, 41))
        mask = mask.reshape(-1, 4)
        s = self.spatial(neighbours[:, :1], neighbours[:, 1:], mask)
        if actions is not None:
            onehot = nn.functional.one_hot(actions.reshape(-1, 4), 6)
            directions = torch.eye(4, device=x.device).expand(len(onehot), -1, -1)
            memory = self.action_encoder(torch.cat((onehot.float(), directions), -1))
            s = self.action_attention(s, memory, mask)
        s = s.reshape(t, n, 128)
        temporal, hidden = self.gru(s, hidden)
        z = s + temporal
        return self.output(z), self.predict(z), hidden


class CoordLight(TorchAgent):
    def __init__(self, config, seed):
        torch.manual_seed(seed)
        super().__init__(config, seed, Network(), Network(critic=True), 1e-8)

    def inputs(self, obs_list):
        x = np.concatenate([qdse(o) for o in obs_list])
        mask = np.concatenate([o["neighbors"] < 0 for o in obs_list])
        return (
            torch.as_tensor(x[None], dtype=torch.float32, device=self.device),
            torch.as_tensor(mask[None], device=self.device),
        )

    @torch.no_grad()
    def act_batch(self, obs_list, training):
        x, mask = self.inputs(obs_list)
        logits, _, self.hidden = self.actor(x, mask, self.hidden)
        dist = Categorical(logits=logits)
        actions = self.sample(dist, training)
        if training:
            self.pending = (x, mask, actions, dist.log_prob(actions))
        return actions.cpu().numpy().reshape(len(obs_list), -1)

    def transition(self, obs, actions, next_obs):
        neighbors = np.concatenate(
            [neighbor_actions(a, o["neighbors"]) for a, o in zip(actions, obs)]
        )
        queue = np.concatenate(
            [np.concatenate((o["queue"], o["out_queue"]), -1) for o in next_obs]
        )
        rewards = np.concatenate(
            [region(-o["queue"].sum(-1) / 100, o["neighbors"]) for o in next_obs]
        )
        return rewards, (
            *self.pending,
            torch.as_tensor(neighbors[None], dtype=torch.long, device=self.device),
            torch.as_tensor(queue[None] / 50, dtype=torch.float32, device=self.device),
            torch.as_tensor(rewards[None], dtype=torch.float32, device=self.device),
        )

    def update(self):
        x, mask, actions, old_logp, others, queue, rewards = [
            torch.cat(b) for b in zip(*self.rollout)
        ]
        cfg = self.config
        with torch.no_grad():
            values = self.critic(x, mask, actions=others)[0].squeeze(-1).cpu().numpy()
            # Runner.calculate_advantage_values uses the final stored value as
            # bootstrap and trains queue prediction on all observations.
            if len(values) > 1:
                train = slice(None, -1)
                v = values
            else:  # single-decision diagnostic episode
                train = slice(None)
                v = np.concatenate((values, np.zeros_like(values)))
            r = rewards[train].cpu().numpy()
            delta = r + cfg["gamma"] * v[1:] - v[:-1]
            adv = discount(delta, cfg["gamma"] * cfg["gae_lambda"])
            adv = torch.as_tensor(
                (adv - adv.mean()) / (adv.std() + 1e-6), device=self.device
            )
            target = discount(np.concatenate((r, v[-1:])), cfg["gamma"])[:-1]
            target = torch.as_tensor(target, device=self.device)

        for _ in range(self.epochs):
            logits, actor_pred, _ = self.actor(x, mask)
            dist = Categorical(logits=logits)
            log_ratio = (dist.log_prob(actions) - old_logp)[train]
            policy = -clipped_surrogate(log_ratio, adv, cfg["clip"]).sum(-1).mean()
            entropy = dist.entropy()[train].mean()
            value, critic_pred, _ = self.critic(x, mask, actions=others)
            value_loss = (value.squeeze(-1)[train] - target).square().mean()
            ap = (actor_pred - queue).square().sum(-1).mean()
            cp = (critic_pred - queue).square().sum(-1).mean()
            actor_loss = (
                policy - cfg["entropy_weight"] * entropy + cfg["prediction_weight"] * ap
            )
            critic_loss = (
                cfg["value_weight"] * value_loss + cfg["prediction_weight"] * cp
            )
            self.optimize(actor_loss, critic_loss)
        return {
            "loss": (actor_loss + critic_loss).item(),
            "queue_loss": (ap + cp).item(),
            "value_loss": value_loss.item(),
        }

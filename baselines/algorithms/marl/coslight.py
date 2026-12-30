"""CoSLight. Jointly learn a collaborator policy and a phase policy."""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .common import discount
from .torch_agent import TorchAgent, clipped_surrogate, linear, recurrent


def observation(o):
    # Grid5 lists the right, through and left links of each approach in order.
    # A right-only green must not activate the through demand on a shared lane.
    active = o["green"].astype(bool)
    active[..., ::3] = False
    lanes_by_link = np.eye(6, dtype=np.float32)[o["links"][..., 0]]
    green = np.minimum(active @ lanes_by_link, 1.0)
    phase = green[np.arange(len(green)), o["phase"]]
    missing = ~green.astype(bool).any(axis=1)
    lanes = np.stack(
        [
            o["count"],
            o["queue_length"],
            o["occupancy"] * 100,
            o["left"] / 15,
            o["queue"],
            phase,
            missing,
        ],
        axis=-1,
    )
    return np.concatenate((lanes, green.transpose(0, 2, 1)), -1)


def reward(o):
    pressure = np.abs(o["queue"].sum(-1) - o["out_queue"].sum(-1))
    return -(
        o["queue_length"].mean(-1) / 1000
        + o["wait_delta"].mean(-1) / 1000
        + o["delay_delta"].mean(-1) / 10000
        + pressure / 5000
    )


class PhaseEncoder(nn.Module):
    """FRAP ordered phase pairs. Linear maps here are pointwise 1x1 convolutions."""

    def __init__(self):
        super().__init__()
        self.features = nn.ModuleList(nn.Linear(1, 4) for _ in range(5))
        self.phase = nn.Embedding(2, 4)
        self.missing = nn.Embedding(2, 4)
        self.relation = nn.Sequential(nn.Embedding(2, 16), nn.Linear(16, 32), nn.ReLU())
        self.pair = nn.Sequential(nn.Linear(56, 32), nn.ReLU())
        self.combine = nn.Sequential(nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 8))
        self.project = nn.Linear(5 * 8, 64)
        i, j = torch.where(~torch.eye(5, dtype=torch.bool))
        self.register_buffer("i", i)
        self.register_buffer("j", j)
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)

    def forward(self, x):
        z = [fc(x[..., i : i + 1]) for i, fc in enumerate(self.features)]
        z.extend([self.phase(x[..., 5].long()), self.missing(x[..., 6].long())])
        lanes = torch.cat(z, -1).sigmoid()
        incidence = x[..., 7:].transpose(-1, -2)
        phase = incidence @ lanes
        pair = torch.cat((phase[..., self.i, :], phase[..., self.j, :]), -1)
        shared = (incidence @ incidence.transpose(-1, -2))[..., self.i, self.j] > 0
        z = self.combine(self.pair(pair) * self.relation(shared.long()))
        return self.project(z.unflatten(-2, (5, 4)).sum(-2).flatten(-2))


class EncoderLayer(nn.TransformerEncoderLayer):
    """Expose attention for the KL objective with stock PyTorch."""

    def forward(self, x, mask):
        y, weights = self.self_attn(x, x, x, attn_mask=mask, need_weights=True)
        x = self.norm1(x + self.dropout1(y))
        y = self.linear2(self.dropout(self.activation(self.linear1(x))))
        return self.norm2(x + self.dropout2(y)), weights


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = PhaseEncoder()
        self.position = nn.Embedding(25, 64)
        self.layers = nn.ModuleList(
            EncoderLayer(64, 8, 64, 0.1, batch_first=True) for _ in range(2)
        )
        self.output = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64))
        self.score = linear(64, 25, 0.01)
        self.phase = linear(128, 5, 0.01)

    def forward(self, x, mask):
        x = self.local(x) + self.position.weight
        mask = mask.repeat_interleave(8, dim=0)
        for layer in self.layers:
            x, attention = layer(x, mask)
        features = self.output(x)
        return features, Categorical(logits=self.score(features)), attention

    def decide(self, features, selected):
        worker = torch.arange(len(features), device=features.device)[:, None, None]
        group = features[worker, selected].mean(-2)
        combined = torch.cat((features, group), -1)
        return Categorical(logits=self.phase(combined)), combined


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        gain = nn.init.calculate_gain("tanh")
        self.encoder = nn.Sequential(
            nn.LayerNorm(128),
            linear(128, 64, gain),
            nn.Tanh(),
            nn.LayerNorm(64),
            linear(64, 64, gain),
            nn.Tanh(),
            nn.LayerNorm(64),
        )
        self.gru = recurrent(64)
        self.value = nn.Sequential(nn.LayerNorm(64), linear(64, 1, 1.0))
        self.register_buffer("moments", torch.zeros(3))

    def forward(self, features, hidden):
        t = len(features)
        x = self.encoder(features).reshape(t, -1, 64)
        out, hidden = self.gru(x, hidden)
        return self.value(out).reshape(features.shape[:-1]), hidden

    def stats(self):
        mean, square = self.moments[:2] / self.moments[2].clamp_min(1e-5)
        return mean, (square - mean.square()).clamp_min(0.01).sqrt()

    @torch.no_grad()
    def normalize(self, target):
        stats = torch.stack(
            (target.mean(), target.square().mean(), target.new_tensor(1.0))
        )
        self.moments.mul_(0.99999).add_(stats, alpha=0.00001)
        mean, std = self.stats()
        return (target - mean) / std


class CoSLight(TorchAgent):
    def __init__(self, config, seed):
        torch.manual_seed(seed)
        super().__init__(config, seed, Actor(), Critic(), 1e-5)
        self.k = config["collaborators"]
        if not 1 <= self.k <= 25:
            raise ValueError("collaborators must be between 1 and 25")

    @torch.no_grad()
    def act_batch(self, obs_list, training):
        self.actor.eval()
        n = len(obs_list)
        x = torch.as_tensor(
            np.stack([observation(o) for o in obs_list]),
            device=self.device,
            dtype=torch.float32,
        )
        if self.mask is None:
            self.mask = torch.zeros(n, 25, 25, dtype=torch.bool, device=self.device)
        features, score, _ = self.actor(x, self.mask)
        if training:
            picked = torch.multinomial(
                score.probs.reshape(-1, 25),
                self.k,
                replacement=False,
                generator=self.generator,
            ).reshape(n, 25, self.k)
        else:
            picked = score.probs.topk(self.k, dim=-1).indices
        dist, combined = self.actor.decide(features, picked)
        actions = self.sample(dist, training)
        if training:
            if self.hidden is None:
                self.hidden = x.new_zeros((1, n * 25, 64))
            value, hidden = self.critic(combined[None], self.hidden)
            self.pending = (
                x,
                self.mask,
                picked,
                score.logits.gather(-1, picked).sum(-1),
                combined,
                actions,
                dist.log_prob(actions),
                value[0],
                self.hidden.view(n, 25, 64),
            )
            self.hidden = hidden
        self.mask = torch.ones_like(self.mask).scatter_(-1, picked, False)
        return actions.cpu().numpy()

    def transition(self, obs, actions, next_obs):
        rewards = np.stack([reward(o) for o in next_obs])
        return rewards, (
            *self.pending,
            torch.as_tensor(rewards, dtype=torch.float32, device=self.device),
        )

    def batches(self, t, workers):
        # Keep all nodes of a graph together and never join two workers' GRU sequences.
        length = self.config["chunk_length"]
        chunks = [(start, w) for start in range(0, t, length) for w in range(workers)]
        self.rng.shuffle(chunks)
        groups = self.config["minibatches"]
        for group in np.array_split(chunks, min(len(chunks), groups)):
            start, worker = torch.as_tensor(group, device=self.device).T
            row = (
                start[None, :]
                + torch.arange(min(t, length), device=self.device)[:, None]
            )
            valid = row < t
            yield row.clamp(max=t - 1), worker, valid

    def update(self):
        data = [torch.stack(b) for b in zip(*self.rollout)]
        old, rewards = data[7], data[-1]
        cfg = self.config
        mean, std = self.critic.stats()
        values = old * std + mean
        delta = rewards - values
        delta[:-1] += cfg["gamma"] * values[1:]
        adv = torch.as_tensor(
            discount(delta.cpu().numpy(), cfg["gamma"] * cfg["gae_lambda"]),
            device=self.device,
        )
        returns = values + adv
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-5)
        self.actor.train()
        # Give dropout its own reproducible stream without perturbing other agents.
        devices = [torch.cuda.current_device()] if self.device.type == "cuda" else []
        metrics = []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(int(self.rng.integers(2**31)))
            for _ in range(self.epochs):
                for rows, workers, valid in self.batches(*old.shape[:2]):
                    batch = [
                        field[rows, workers] for field in data[:-1] + [adv, returns]
                    ]
                    metrics.append(self.step(batch, valid))
        return dict(
            zip(("loss", "kl", "value_loss"), np.mean(metrics, axis=0).tolist())
        )

    def step(self, batch, valid):
        (
            x,
            mask,
            picked,
            old_score,
            combined,
            actions,
            old_logp,
            old_v,
            hidden,
            adv,
            returns,
        ) = batch
        cfg = self.config
        features, score, attention = self.actor(x[valid], mask[valid])
        dist, _ = self.actor.decide(features, picked[valid])
        action_ratio = dist.log_prob(actions[valid]) - old_logp[valid]
        score_ratio = score.logits.gather(-1, picked[valid]).sum(-1) - old_score[valid]
        policy = -clipped_surrogate(action_ratio, adv[valid], cfg["clip"]).mean()
        selection = -clipped_surrogate(score_ratio, adv[valid], cfg["clip"]).mean()
        # Dropout and hard masks can leave exact zeros in the attention target.
        kl = F.kl_div(score.logits, attention.detach(), reduction="batchmean")
        diagonal = -score.probs.diagonal(dim1=-2, dim2=-1).mean()
        symmetry = torch.norm(score.probs - score.probs.transpose(-2, -1))
        entropy = dist.entropy().mean() + score.entropy().mean()
        actor_loss = (
            policy
            + selection
            + cfg["kl_weight"] * kl
            + diagonal
            + symmetry
            - cfg["entropy_weight"] * entropy
        )
        value, _ = self.critic(combined, hidden[0].reshape(1, -1, 64))
        value, old_v = value[valid], old_v[valid]
        clipped = old_v + (value - old_v).clamp(-cfg["clip"], cfg["clip"])
        target = self.critic.normalize(returns[valid])
        losses = [
            F.huber_loss(v, target, reduction="none", delta=cfg["huber_delta"])
            for v in (value, clipped)
        ]
        critic_loss = torch.maximum(*losses).mean()
        self.optimize(actor_loss, critic_loss)
        return (float(actor_loss + critic_loss), float(kl), float(critic_loss))

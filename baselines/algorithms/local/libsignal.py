"""Grid5 implementation of LibSignal's PressLight and FRAP specifications."""

import random
from collections import deque
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class FRAP(nn.Module):
    """Vectorized ordered phase competition, for five two-lane phase pairs."""

    def __init__(self):
        super().__init__()
        self.p = nn.Embedding(2, 4)
        self.d = nn.Linear(1, 4)
        self.lane_embedding = nn.Linear(8, 16)
        self.lane_conv = nn.Conv2d(32, 20, 1)
        self.relation_embedding = nn.Embedding(2, 4)
        self.relation_conv = nn.Conv2d(4, 20, 1)
        self.hidden_layer = nn.Conv2d(20, 20, 1)
        self.before_merge = nn.Conv2d(20, 1, 1)
        # Static geometry is reconstructed from SUMO at the first decision.
        others = torch.where(~torch.eye(5, dtype=torch.bool))[1].view(5, 4)
        self.register_buffer("others", others, persistent=False)
        self.register_buffer(
            "served", torch.zeros(5, 6, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "relation", torch.zeros(5, 4, dtype=torch.long), persistent=False
        )

    def set_pairs(self, pairs):
        incidence = np.zeros((5, 6), dtype=np.int64)
        incidence[np.arange(5)[:, None], pairs] = 1
        shared = (incidence @ incidence.T) == 1
        self.served.copy_(torch.as_tensor(incidence))
        self.relation.copy_(
            torch.as_tensor(shared[~np.eye(5, dtype=bool)].reshape(5, 4))
        )

    def forward(self, x):
        enabled = self.served[x[:, 0].long()]
        phase = torch.sigmoid(self.p(enabled))
        demand = torch.sigmoid(self.d(x[:, 1:, None]))
        lanes = F.relu(self.lane_embedding(torch.cat((phase, demand), dim=-1)))
        scores = self.served.to(lanes.dtype) @ lanes
        competitors = scores[:, self.others]
        focal = scores.unsqueeze(2).expand_as(competitors)
        ordered = torch.cat((focal, competitors), dim=-1).permute(0, 3, 1, 2)
        movements = F.relu(self.lane_conv(ordered))
        relation = F.relu(self.relation_embedding(self.relation)).permute(2, 0, 1)
        weights = F.relu(self.relation_conv(relation.unsqueeze(0)))
        hidden = F.relu(self.hidden_layer(movements * weights))
        return self.before_merge(hidden).squeeze(1).sum(-1)


class LibSignal:
    def __init__(self, name, cfg, device):
        self.cfg = cfg
        self.device = device
        if name == "presslight":
            width = cfg["d_dense"]
            self.model = nn.Sequential(
                nn.Linear(17, width),
                nn.ReLU(),
                nn.Linear(width, width),
                nn.ReLU(),
                nn.Linear(width, 5),
            ).to(device)
            self.optimizer = torch.optim.RMSprop(
                self.model.parameters(), lr=cfg["learning_rate"], alpha=0.9, eps=1e-7
            )
        else:
            self.model = FRAP().to(device)
            self.optimizer = torch.optim.Adam(
                self.model.parameters(), lr=cfg["learning_rate"], eps=1e-7
            )
        self.target = deepcopy(self.model).requires_grad_(False)
        self.replay = deque(maxlen=cfg["buffer_size"])
        self.steps = 0
        self.epsilon = cfg["epsilon"]

    def set_pairs(self, pairs):
        self.model.set_pairs(pairs)
        self.target.set_pairs(pairs)

    @torch.no_grad()
    def act(self, state, training):
        if training and (
            self.steps <= self.cfg["learning_start"] or np.random.rand() <= self.epsilon
        ):
            return np.random.randint(5)
        batch = torch.as_tensor(state[None], device=self.device)
        return self.model(batch).argmax(1).item()

    def learn(self, state, action, next_state, reward, done):
        cfg = self.cfg
        self.replay.append((state, action, reward, next_state))
        self.steps += 1
        if self.steps <= cfg["learning_start"] or len(self.replay) < cfg["batch_size"]:
            return 0, None
        batch = random.sample(self.replay, cfg["batch_size"])
        states, actions, rewards, following = (
            torch.as_tensor(np.asarray(column), device=self.device)
            for column in zip(*batch)
        )
        prediction = self.model(states)
        # LibSignal bootstraps across the simulation time limit. The full-vector
        # MSE leaves all unselected action errors zero, scaling by 1 / n_actions.
        with torch.no_grad():
            value = rewards.float() + cfg["gamma"] * self.target(following).amax(dim=1)
            target = prediction.detach().clone()
            target.scatter_(1, actions[:, None], value[:, None])
        loss = F.mse_loss(prediction, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), cfg["grad_clip"])
        self.optimizer.step()
        if self.epsilon > cfg["epsilon_min"]:
            self.epsilon *= cfg["epsilon_decay"]
        # tsc_trainer updates at decision indices 1009, 1019, ... by default.
        if (self.steps + 1) % cfg["update_target_rate"] == 0:
            self.target.load_state_dict(self.model.state_dict())
        return 1, loss.item()

    def training_state(self):
        return {
            "optimizer": self.optimizer.state_dict(),
            "target": self.target.state_dict(),
            "replay": self.replay,
            "steps": self.steps,
            "epsilon": self.epsilon,
        }

    def load_training_state(self, state):
        self.optimizer.load_state_dict(state["optimizer"])
        self.target.load_state_dict(state["target"])
        self.replay = state["replay"]
        self.steps = state["steps"]
        self.epsilon = state["epsilon"]

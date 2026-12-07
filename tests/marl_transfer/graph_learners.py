"""Traffic adaptations of DDFG and DMCG, independent of Unicorn/PPO agents.

DDFG uses one categorical factor slot per intersection: off, a road-neighbor
pair, or a road-neighbor triple. A clipped importance-weighted graph-policy
objective uses detached joint TD advantages, separately from factor TD learning.
This replaces the original unconstrained quasi-multinomial graph generator.
DMCG composes directed, reverse, symmetric and identity traffic relations with
learned channel mixtures and edge gates before recurrent encoding; its value
graph remains complete, as in the released DMCG controller. Both use signed CP
payoffs, Double Q targets, and bounded, normalized, anytime max-sum. CP factors
are a bounded-rank traffic adaptation, not a benchmark reproduction.

No episode is concatenated along the agent axis. Every recurrent unroll and
every graph operation is confined to one episode and one decision time.
"""
from __future__ import annotations

import copy
import itertools
import math
from collections.abc import Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _get(obj, name, default=None):
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _tensor(value, device, dtype=torch.float32):
    return torch.as_tensor(value, device=device, dtype=dtype)


def td_targets(rewards, next_q, terminated, dt, gamma):
    """A time limit has terminated=False and therefore retains bootstrap."""
    return rewards + (~terminated.bool()).to(rewards.dtype) * gamma ** (dt / 15.) * next_q


def joint_q(utilities, groups, actions):
    """Mean unary utilities plus mean signed factor values (DCG convention)."""
    value = utilities.gather(-1, actions.long().unsqueeze(-1)).mean()
    count = sum(len(scope) for scope, _ in groups)
    for scopes, tables in groups:
        index = (torch.arange(len(scopes), device=utilities.device),)
        index += tuple(actions[scopes[:, k]] for k in range(scopes.shape[1]))
        value = value + tables[index].sum() / max(1, count)
    return value


@torch.no_grad()
def max_sum(utilities, groups, valid, iterations=5, damping=.5):
    """Finite factor-to-variable max-sum, supporting pair and triple factors.

    Normalization is over legal actions only; finite sentinels avoid inf-inf
    when agents have different phase sets. An anytime incumbent keeps the
    highest actual joint value seen, including independent unary selection.
    """
    if not bool(valid.any(-1).all()):
        raise ValueError("Every intersection must have at least one legal phase")
    n, a = utilities.shape
    base = (utilities / n).masked_fill(~valid, -1e9)
    total_factors = sum(len(scopes) for scopes, _ in groups)
    messages = [utilities.new_zeros((len(scopes), scopes.shape[1], a))
                for scopes, _ in groups]
    beliefs = base.clone()
    best_actions = beliefs.argmax(-1)
    best_value = joint_q(utilities, groups, best_actions)
    for _ in range(int(iterations)):
        new_messages = []
        for (scopes, tables), old in zip(groups, messages):
            order = scopes.shape[1]
            incoming = beliefs[scopes] - old
            new = torch.empty_like(old)
            for destination in range(order):
                score = tables / max(1, total_factors)
                for source in range(order):
                    if source == destination:
                        continue
                    shape = [len(scopes)] + [1] * order
                    shape[source + 1] = a
                    score = score + incoming[:, source].reshape(shape)
                axes = tuple(k + 1 for k in range(order) if k != destination)
                message = score.amax(dim=axes)
                legal = valid[scopes[:, destination]]
                center = (message * legal).sum(-1, keepdim=True) / legal.sum(-1, keepdim=True)
                message = (message - center).masked_fill(~legal, 0.)
                new[:, destination] = damping * old[:, destination] + (1. - damping) * message
            new_messages.append(new)
        messages = new_messages
        beliefs = base.clone()
        for (scopes, _), message in zip(groups, messages):
            beliefs.index_add_(0, scopes.reshape(-1), message.reshape(-1, a))
        actions = beliefs.argmax(-1)
        value = joint_q(utilities, groups, actions)
        if bool(value > best_value):
            best_value, best_actions = value, actions.clone()
    return best_actions


class TrafficEncoder(nn.Module):
    """Shared movement/phase descriptors and a full-history recurrent encoder."""
    def __init__(self, feature_dim, hidden_dim, n_agents, kind, config):
        super().__init__()
        h = hidden_dim
        self.h = h
        self.kind = kind
        self.movement = nn.Sequential(nn.Linear(feature_dim, h), nn.Tanh())
        self.local = nn.Sequential(nn.Linear(h + 4, h), nn.Tanh())
        self.phase = nn.Sequential(nn.Linear(h + 1, h), nn.Tanh())
        self.rnn = nn.GRU(h, h)
        if kind == "dmcg":
            self.channels = int(config.get("relation_channels", 2))
            self.layers = int(config.get("relation_layers", 2))
            self.relation_logits = nn.Parameter(torch.empty(self.layers, self.channels, 4))
            nn.init.normal_(self.relation_logits, std=.15)
            self.edge_gates = nn.Parameter(torch.zeros(4, n_agents, n_agents))
            self.graph_projection = nn.Linear(self.channels * h, h)
            self.graph_features = nn.Linear(h, h)

    def relations(self, adj):
        # adj is [T,N,N], supplied in upstream->downstream orientation.
        n = adj.shape[-1]
        eye = torch.eye(n, device=adj.device).expand_as(adj)
        upstream = adj.transpose(-1, -2).clamp_min(0.)
        downstream = adj.clamp_min(0.)
        symmetric = torch.maximum(upstream, downstream)
        bases = torch.stack((eye, upstream, downstream, symmetric), dim=1)
        bases = bases * F.softplus(self.edge_gates).unsqueeze(0)
        bases = bases / bases.sum(-1, keepdim=True).clamp_min(1e-6)
        mixture = torch.einsum("lck,tknm->ltcnm", self.relation_logits.softmax(-1), bases)
        composed = mixture[0]
        for layer in range(1, self.layers):
            composed = composed @ mixture[layer]
            composed = composed / composed.sum(-1, keepdim=True).clamp_min(1e-6)
        composed = composed + eye.unsqueeze(1)
        return composed / composed.sum(-1, keepdim=True).clamp_min(1e-6)

    def forward(self, frames, hidden=None):
        device = next(self.parameters()).device
        obs = _tensor(np.stack([f["obs"] for f in frames]), device)
        movement_valid = _tensor(np.stack([f["move_valid"] for f in frames]), device)
        phase = _tensor(np.stack([f["phase"] for f in frames]), device)
        context = _tensor(np.stack([f["context"] for f in frames]), device)
        movement = self.movement(obs) * movement_valid.unsqueeze(-1)
        pooled = movement.sum(-2) / movement_valid.sum(-1, keepdim=True).clamp_min(1.)
        local = self.local(torch.cat((pooled, context), -1))
        if self.kind == "dmcg":
            adj = _tensor(np.stack([f["adj"] for f in frames]), device)
            relation = self.relations(adj)
            features = self.graph_features(local)
            communicated = torch.tanh(torch.einsum("tcnm,tmh->tcnh", relation, features))
            communicated = communicated.permute(0, 2, 1, 3).flatten(-2)
            local = torch.tanh(self.graph_projection(communicated))
        # Agents are the GRU batch dimension, time is the sequence dimension.
        output, next_hidden = self.rnn(local, hidden)
        weights = phase * movement_valid.unsqueeze(-2)
        count = weights.sum(-1, keepdim=True)
        phase_pool = torch.einsum("tnam,tnmh->tnah", weights, movement) / count.clamp_min(1.)
        descriptor = self.phase(torch.cat((phase_pool, count / max(1, obs.shape[-2])), -1))
        return output, descriptor, next_hidden


class FactorNetwork(nn.Module):
    def __init__(self, spec, config, kind):
        super().__init__()
        h = int(config.get("hidden_dim", _get(spec, "hidden_dim", 64)))
        self.kind = kind
        self.n = int(_get(spec, "n_agents"))
        self.a = int(_get(spec, "n_actions"))
        self.rank = int(config.get("factor_rank", 4))
        self.encoder = TrafficEncoder(int(_get(spec, "feature_dim", 8)), h, self.n, kind, config)
        self.utility = nn.Sequential(nn.Linear(2 * h, h), nn.Tanh(), nn.Linear(h, 1))
        self.factor_components = nn.ModuleList(nn.Linear(2 * h, self.rank) for _ in range(3))
        self.factor_weights = nn.ModuleDict({str(k): nn.Sequential(
            nn.Linear(k * h, h), nn.Tanh(), nn.Linear(h, self.rank)) for k in (2, 3)})
        if kind == "ddfg":
            self.graph_policy = nn.Sequential(nn.Linear(2 * h + 3, h), nn.Tanh(), nn.Linear(h, 1))
        self.max_neighbors = int(config.get("max_neighbors", 4))

    def candidates(self, frame):
        adjacency = np.asarray(frame["adj"])
        candidates = []
        for anchor in range(self.n):
            neighbors = np.flatnonzero((adjacency[anchor] > 0) | (adjacency[:, anchor] > 0))
            neighbors = [int(i) for i in neighbors if i != anchor][:self.max_neighbors]
            scopes = [(), *((anchor, neighbor) for neighbor in neighbors)]
            scopes.extend((anchor, i, j) for i, j in itertools.combinations(neighbors, 2))
            candidates.append(scopes)
        return candidates

    def topology(self, frame, hidden, rng=None, choices=None):
        """Topology scores use detached histories and a separate optimizer."""
        candidates = self.candidates(frame)
        features, offsets = [], [0]
        for anchor, options in enumerate(candidates):
            for scope in options:
                members = scope if scope else (anchor,)
                arity = hidden.new_zeros(3)
                arity[0 if not scope else len(scope) - 1] = 1.
                features.append(torch.cat((hidden[anchor].detach(), hidden[list(members)].detach().mean(0), arity)))
            offsets.append(len(features))
        scores = self.graph_policy(torch.stack(features)).squeeze(-1)
        chosen, logs, entropy, scopes = [], [], [], []
        for anchor, options in enumerate(candidates):
            logits = scores[offsets[anchor]:offsets[anchor + 1]]
            log_probability = logits.log_softmax(-1)
            probability = log_probability.exp()
            if choices is not None:
                choice = int(choices[anchor])
                if not 0 <= choice < len(options):
                    raise ValueError("Replay topology is incompatible with the physical road graph")
            elif rng is None:
                choice = int(logits.argmax())
            else:
                p = probability.detach().cpu().numpy().astype(np.float64)
                choice = int(rng.choice(len(options), p=p / p.sum()))
            chosen.append(choice)
            logs.append(log_probability[choice])
            entropy.append(-(probability * log_probability).sum())
            if options[choice]:
                scopes.append(options[choice])
        return scopes, chosen, torch.stack(logs), torch.stack(entropy)

    def factors(self, hidden, phase, scopes):
        expanded = hidden.unsqueeze(1).expand(-1, phase.shape[1], -1)
        embedding = torch.cat((expanded, phase), -1)
        utilities = self.utility(embedding).squeeze(-1)
        components = [torch.tanh(layer(embedding)) for layer in self.factor_components]
        groups = []
        for order in (2, 3):
            selected = [scope for scope in scopes if len(scope) == order]
            if not selected:
                continue
            indices = torch.tensor(selected, device=hidden.device, dtype=torch.long)
            weights = self.factor_weights[str(order)](hidden[indices].flatten(1))
            if order == 2:
                tables = torch.einsum("far,fbr,fr->fab", components[0][indices[:, 0]],
                                      components[1][indices[:, 1]], weights) / math.sqrt(self.rank)
                if self.kind == "dmcg":
                    # Reverse orientation is averaged, as in the reference DCG payoff head.
                    reverse_weights = self.factor_weights["2"](hidden[indices.flip(-1)].flatten(1))
                    reverse = torch.einsum("far,fbr,fr->fab", components[1][indices[:, 0]],
                                           components[0][indices[:, 1]], reverse_weights) / math.sqrt(self.rank)
                    tables = .5 * (tables + reverse)
            else:
                tables = torch.einsum("far,fbr,fcr,fr->fabc", components[0][indices[:, 0]],
                                      components[1][indices[:, 1]], components[2][indices[:, 2]], weights)
                tables = tables / math.sqrt(self.rank)
            groups.append((indices, tables))
        return utilities, groups


class _GraphLearner:
    kind = None

    def __init__(self, spec, config, device="cpu"):
        self.config = dict(config)
        self.device = torch.device(device)
        self.spec = spec
        self.rng = np.random.default_rng(int(config.get("seed", 0)))
        # Isolated initialization does not perturb another learner's Torch RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(config.get("seed", 0)))
            self.model = FactorNetwork(spec, config, self.kind).to(self.device)
        self.target = copy.deepcopy(self.model).requires_grad_(False)
        self.graph_parameters = list(self.model.graph_policy.parameters()) if self.kind == "ddfg" else []
        graph_ids = {id(p) for p in self.graph_parameters}
        self.q_parameters = [p for p in self.model.parameters() if id(p) not in graph_ids]
        self.optimizer = torch.optim.Adam(self.q_parameters, lr=float(config.get("lr", 3e-4)))
        self.graph_optimizer = (torch.optim.Adam(self.graph_parameters,
                                lr=float(config.get("graph_lr", config.get("lr", 3e-4))))
                                if self.graph_parameters else None)
        self.updates = 0
        self.advantage_second_moment = 1.
        self.pair_scopes = list(itertools.combinations(range(self.model.n), 2))

    def _valid(self, frame):
        valid = _tensor(frame["valid"], self.device, torch.bool)
        if valid.shape != (self.model.n, self.model.a) or not bool(valid.any(-1).all()):
            raise ValueError("valid must be [N,A] with at least one legal action per agent")
        return valid

    def _greedy(self, utility, groups, frame):
        return max_sum(utility, groups, self._valid(frame), int(self.config.get("maxsum_iterations", 5)),
                       float(self.config.get("message_damping", .5)))

    @torch.no_grad()
    def act(self, frame, memory=None, epsilon=0., evaluate=False):
        self.model.eval()
        previous = None if memory is None else _tensor(memory["hidden"], self.device)
        hidden, descriptors, next_hidden = self.model.encoder([frame], previous)
        info = {}
        if self.kind == "ddfg":
            scopes, choices, logs, _ = self.model.topology(frame, hidden[0], None if evaluate else self.rng)
            info.update(graph_choices=choices, graph_log_probs=logs.cpu().tolist(),
                        graph_scopes=[list(scope) for scope in scopes])
        else:
            scopes = self.pair_scopes
        utility, factors = self.model.factors(hidden[0], descriptors[0], scopes)
        actions = self._greedy(utility, factors, frame).cpu().numpy()
        if not evaluate and epsilon > 0.:
            valid = np.asarray(frame["valid"], dtype=bool)
            for agent in range(self.model.n):
                if self.rng.random() < epsilon:
                    actions[agent] = self.rng.choice(np.flatnonzero(valid[agent]))
        info["joint_q"] = float(joint_q(utility, factors, _tensor(actions, self.device, torch.long)))
        return actions, {"hidden": next_hidden.cpu().numpy().copy()}, info

    def _episode_loss(self, episode):
        frames = episode["frames"]
        length = len(episode["actions"])
        if len(frames) != length + 1 or length == 0:
            raise ValueError("An episode requires T actions and T+1 frames, T > 0")
        hidden, descriptors, _ = self.model.encoder(frames)
        with torch.no_grad():
            target_hidden, target_descriptors, _ = self.target.encoder(frames)
        actions = _tensor(episode["actions"], self.device, torch.long)
        rewards = _tensor(episode["rewards"], self.device)
        rewards = rewards.mean(-1) if rewards.ndim == 2 else rewards
        terminal = _tensor(episode["terminated"], self.device, torch.bool)
        durations = _tensor(episode["dt"], self.device)
        infos = episode.get("infos", [{} for _ in range(length)])
        predictions, bootstraps, policy_terms = [], [], []
        for t in range(length):
            frame = frames[t]
            if not bool(self._valid(frame).gather(-1, actions[t].unsqueeze(-1)).all()):
                raise ValueError("Replay contains an illegal executed action")
            if self.kind == "ddfg":
                info = infos[t] if t < len(infos) and isinstance(infos[t], dict) else {}
                scopes, _, logs, entropy = self.model.topology(frame, hidden[t], choices=info.get("graph_choices"))
                # No behavior topology means no justified off-policy graph-policy update.
                if "graph_log_probs" in info and "graph_choices" in info:
                    old = _tensor(info["graph_log_probs"], self.device)
                    if old.shape != logs.shape:
                        raise ValueError("Replay graph log probabilities have the wrong shape")
                    policy_terms.append((t, logs, old, entropy))
            else:
                scopes = self.pair_scopes
            utility, factors = self.model.factors(hidden[t], descriptors[t], scopes)
            predictions.append(joint_q(utility, factors, actions[t]))
            with torch.no_grad():
                if bool(terminal[t]):
                    # Absorbing observations may expose no legal next action.
                    bootstraps.append(utility.new_zeros(()))
                    continue
                # Double Q: online chooses topology and actions; target evaluates
                # exactly that topology and joint action, never its own argmax.
                if self.kind == "ddfg":
                    next_scopes = self.model.topology(frames[t + 1], hidden[t + 1])[0]
                else:
                    next_scopes = self.pair_scopes
                next_utility, next_factors = self.model.factors(hidden[t + 1], descriptors[t + 1], next_scopes)
                next_action = self._greedy(next_utility, next_factors, frames[t + 1])
                target_utility, target_factors = self.target.factors(target_hidden[t + 1], target_descriptors[t + 1], next_scopes)
                bootstraps.append(joint_q(target_utility, target_factors, next_action))
        prediction = torch.stack(predictions)
        target = td_targets(rewards, torch.stack(bootstraps), terminal, durations,
                            float(self.config.get("gamma", .99)))
        delta = target - prediction
        td_loss = F.smooth_l1_loss(prediction, target)
        graph_loss = prediction.new_zeros(())
        for t, logs, old, entropy in policy_terms:
            advantage = (delta[t].detach() / math.sqrt(self.advantage_second_moment + 1e-6)).clamp(-5., 5.)
            ratio = (logs - old).clamp(-10., 10.).exp()
            clip = float(self.config.get("graph_clip", .2))
            surrogate = torch.minimum(ratio * advantage, ratio.clamp(1. - clip, 1. + clip) * advantage)
            graph_loss = graph_loss - surrogate.mean() - float(self.config.get("graph_entropy", .01)) * entropy.mean()
        graph_loss = graph_loss / max(1, len(policy_terms))
        return td_loss, graph_loss, delta.detach().square().mean(), target.detach().mean(), bool(policy_terms)

    def learn(self, episodes):
        if not episodes:
            return {"td_loss": 0., "graph_loss": 0., "grad_norm": 0., "graph_grad_norm": 0.,
                    "target_mean": 0., "updates": float(self.updates)}
        self.model.train()
        # Replay selection belongs to the shared replay owner; never randomly drop
        # supplied episodes, which would make recurrent sample weighting opaque.
        self.optimizer.zero_grad(set_to_none=True)
        if self.graph_optimizer is not None:
            self.graph_optimizer.zero_grad(set_to_none=True)
        totals = dict(td_loss=0., graph_loss=0., target_mean=0., delta_square=0.)
        graph_active = False
        for episode in episodes:
            td, graph, delta_square, target, active = self._episode_loss(episode)
            ((td + graph) / len(episodes)).backward()
            graph_active = graph_active or active
            for key, value in (("td_loss", td), ("graph_loss", graph),
                               ("target_mean", target), ("delta_square", delta_square)):
                totals[key] += float(value.detach()) / len(episodes)
        clipping = float(self.config.get("grad_clip", 10.))
        gradient = nn.utils.clip_grad_norm_(self.q_parameters, clipping)
        if not bool(torch.isfinite(gradient)):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("Nonfinite factor-value gradient")
        self.optimizer.step()
        graph_gradient = torch.tensor(0.)
        if self.graph_optimizer is not None and graph_active:
            graph_gradient = nn.utils.clip_grad_norm_(self.graph_parameters, clipping)
            if not bool(torch.isfinite(graph_gradient)):
                raise FloatingPointError("Nonfinite topology-policy gradient")
            self.graph_optimizer.step()
        self.advantage_second_moment = .95 * self.advantage_second_moment + .05 * totals.pop("delta_square")
        self.updates += 1
        if self.updates % max(1, int(self.config.get("target_interval", 200))) == 0:
            self.target.load_state_dict(self.model.state_dict())
        totals.update(grad_norm=float(gradient), graph_grad_norm=float(graph_gradient), updates=float(self.updates))
        return totals

    def state_dict(self):
        # Return independent tensors: callers can snapshot before another update.
        return copy.deepcopy(dict(version=1, kind=self.kind, config=self.config,
                                  model=self.model.state_dict(), target=self.target.state_dict(),
                                  optimizer=self.optimizer.state_dict(),
                                  graph_optimizer=None if self.graph_optimizer is None else self.graph_optimizer.state_dict(),
                                  updates=self.updates, advantage_second_moment=self.advantage_second_moment,
                                  rng=self.rng.bit_generator.state))

    def load_state_dict(self, state):
        if state.get("kind") != self.kind or state.get("version") != 1:
            raise ValueError("Incompatible coordination graph checkpoint")
        if state.get("config") != self.config:
            raise ValueError("Resume requires the checkpoint's learner configuration")
        self.model.load_state_dict(state["model"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.graph_optimizer is not None:
            self.graph_optimizer.load_state_dict(state["graph_optimizer"])
        self.updates = int(state["updates"])
        self.advantage_second_moment = float(state["advantage_second_moment"])
        self.rng.bit_generator.state = copy.deepcopy(state["rng"])


class DDFGLearner(_GraphLearner):
    kind = "ddfg"


class DMCGLearner(_GraphLearner):
    kind = "dmcg"

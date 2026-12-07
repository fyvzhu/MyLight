"""Traffic adaptation of agent-centric asynchronous actor critic (ACAC).

Each intersection's GRU consumes observations ONLY at its own option decisions.
The attention critic aggregates the latest such memories, with current option
clocks and held macros. It never reads a nondeciding agent's fresh observation.
Phase x effective-green (10/15/20s) initiation/clearance is managed by the adapter.

Differences from the reference implementation: shared movement/phase/GRU weights,
a small PyTorch attention set critic and per-intersection values/rewards replace
separate per-agent GRUs and GPT2's joint scalar value. Actors use local-option
SMDP GAE: lambda is applied once per LOCAL option, gamma per 15 physical seconds.
The critic uses union-of-agent-event SMDP GAE, supervising held-option continuation
values too. This is an explicit alternative to the reference joint-event advantage
alignment; no held five-second action is a PPO sample. No PopArt, target networks,
hysteresis, or epsilon schedule is copied. Stored collection epsilon is part of
the exact masked behavior distribution in every PPO epoch. Horizon truncations
bootstrap, including incomplete options; true terminal transitions do not.
"""
import copy
from collections.abc import Mapping

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def _get(value, key, default=None):
    return value.get(key, default) if isinstance(value, Mapping) else getattr(value, key, default)


def event_gae(rewards, values, events, terminated, dt, gamma=.99, lam=.95):
    """SMDP GAE at each agent's selected event clock, zero elsewhere.

    R(start,end) = sum_k gamma**(seconds(start,k)/15) * reward[k].
    delta = R + gamma**(duration/15) * V(end) - V(start).
    Lambda is applied once between successive events on this selected clock.
    Rewards already integrate native queue over dt/15; do not rescale them again.
    """
    rewards, values = np.asarray(rewards, np.float64), np.asarray(values, np.float64)
    events = np.asarray(events, bool)
    terminated, dt = np.asarray(terminated, bool), np.asarray(dt, np.float64)
    t_len, agents = rewards.shape
    if values.shape != (t_len + 1, agents) or events.shape != rewards.shape:
        raise ValueError("event GAE requires T+1 values and T,N rewards/events")
    if dt.shape != (t_len,) or np.any(dt <= 0) or not 0 < gamma <= 1 or not 0 <= lam <= 1:
        raise ValueError("invalid physical time or discount")
    if terminated.shape != (t_len,) or np.any(terminated[:-1]):
        raise ValueError("episodes must end at the first true terminal")
    advantage = np.zeros_like(rewards)
    returns = np.zeros_like(rewards)
    discount = gamma ** (dt / 15.)
    for agent in range(agents):
        starts = np.flatnonzero(events[:, agent])
        continuation = 0.
        for index in range(len(starts) - 1, -1, -1):
            start = int(starts[index])
            end = int(starts[index + 1]) if index + 1 < len(starts) else t_len
            reward, factor = 0., 1.
            for k in range(start, end):
                reward += factor * rewards[k, agent]
                factor *= discount[k]
            alive = not terminated[end - 1]
            delta = reward + factor * float(alive) * values[end, agent] - values[start, agent]
            continuation = delta + factor * float(alive) * lam * continuation
            advantage[start, agent] = continuation
            returns[start, agent] = continuation + values[start, agent]
    return advantage.astype(np.float32), returns.astype(np.float32)


class EventActorCritic(nn.Module):
    def __init__(self, spec, hidden):
        super().__init__()
        self.hidden = hidden
        self.n_actions = int(_get(spec, "n_actions"))
        self.movement = nn.Sequential(nn.Linear(int(_get(spec, "feature_dim", 8)), hidden), nn.Tanh())
        self.local = nn.GRUCell(hidden + 4 + 4, hidden)
        self.phase_key = nn.Linear(hidden, hidden)
        self.actor_query = nn.Linear(hidden, hidden)
        self.duration_bias = nn.Linear(hidden, 3)
        self.critic_token = nn.Sequential(nn.Linear(hidden + 8, hidden), nn.Tanh())
        heads = 4 if hidden % 4 == 0 else (2 if hidden % 2 == 0 else 1)
        self.attention = nn.MultiheadAttention(hidden, heads, dropout=0., batch_first=True)
        self.value = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def step(self, frame, hidden, held, device):
        obs = torch.as_tensor(_get(frame, "obs"), dtype=torch.float32, device=device)
        context = torch.as_tensor(_get(frame, "context"), dtype=torch.float32, device=device)
        move_valid = torch.as_tensor(_get(frame, "move_valid"), dtype=torch.bool, device=device)
        valid = torch.as_tensor(_get(frame, "valid"), dtype=torch.bool, device=device)
        phase = torch.as_tensor(_get(frame, "phase"), dtype=torch.float32, device=device)
        if valid.shape != (obs.shape[0], self.n_actions) or not valid.any(-1).all():
            raise ValueError("each agent must have a legal macro action with the expanded action shape")
        if phase.shape != (obs.shape[0], self.n_actions, obs.shape[1]):
            raise ValueError("phase descriptors must be expanded in phase*3+duration order")
        events = context[:, 3] > .5
        # Padded movements cannot leak through encoder biases or phase descriptors.
        move = self.movement(obs.masked_fill(~move_valid.unsqueeze(-1), 0.))
        move = move * move_valid.unsqueeze(-1)
        pooled = move.sum(1) / move_valid.sum(1, keepdim=True).clamp_min(1)
        previous = self.action_descriptor(held, device)
        proposed = self.local(torch.cat([pooled, context, previous], -1), hidden)
        hidden = torch.where(events.unsqueeze(-1), proposed, hidden)
        weights = phase * move_valid.unsqueeze(1)
        phases = torch.einsum("nam,nmh->nah", weights, move) / weights.sum(-1, keepdim=True).clamp_min(1)
        # Descriptor encoding avoids learned semantics for arbitrary phase indices.
        logits = (self.phase_key(phases) * self.actor_query(hidden).unsqueeze(1)).sum(-1) / self.hidden ** .5
        duration = torch.arange(self.n_actions, device=device) % 3
        logits = logits + self.duration_bias(hidden)[:, duration]
        # Central value sees the latest LOCAL memories, never pooled fresh obs.
        held_descriptor = previous * (~events).unsqueeze(-1)
        token = self.critic_token(torch.cat([hidden, context, held_descriptor], -1))
        attended, _ = self.attention(token.unsqueeze(0), token.unsqueeze(0), token.unsqueeze(0), need_weights=False)
        value = self.value(torch.cat([token, attended.squeeze(0)], -1)).squeeze(-1)
        return logits, value, hidden, events, valid

    def action_descriptor(self, action, device):
        action = action.to(device)
        present = action >= 0
        # Duration one-hot plus normalized phase ordinal for held-option value.
        duration = nn.functional.one_hot(action.clamp_min(0) % 3, 3).float()
        phase = (action.clamp_min(0) // 3).float().unsqueeze(-1) / max(1, self.n_actions // 3 - 1)
        return torch.cat([phase, duration], -1) * present.unsqueeze(-1)


class ACACLearner:
    def __init__(self, spec, config, device="cpu"):
        self.spec, self.config = copy.deepcopy(spec), copy.deepcopy(dict(config))
        self.device = torch.device(device)
        self.n_agents = int(_get(spec, "n_agents"))
        self.hidden_dim = int(self.config.get("hidden_dim", _get(spec, "hidden_dim", 64)))
        if int(_get(spec, "n_actions")) % 3:
            raise ValueError("ACAC requires phase*3+duration macro actions")
        self.model = EventActorCritic(spec, self.hidden_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(self.config.get("lr", 3e-4)))
        # Rollout workers run on CPU even when the updating learner uses CUDA.
        # CPU/CUDA generators have incompatible serialized state formats; keep
        # the small categorical sampler on CPU so checkpoints transfer exactly.
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(int(self.config.get("seed", 0)))
        self.rng = np.random.default_rng(int(self.config.get("seed", 0)))
        self.policy_version = 0
        self.updates = 0

    @staticmethod
    def distribution(logits, valid, epsilon=0.):
        epsilon = float(epsilon)
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must lie in [0,1]")
        probabilities = logits.masked_fill(~valid, -torch.inf).softmax(-1)
        probabilities = (1 - epsilon) * probabilities + epsilon * valid / valid.sum(-1, keepdim=True)
        # The SAME distribution constructs samples, entropy and replay logprobs.
        return Categorical(probs=probabilities)

    def _memory(self, memory):
        if memory is None:
            return (torch.zeros(self.n_agents, self.hidden_dim, device=self.device),
                    torch.full((self.n_agents,), -1, dtype=torch.long, device=self.device))
        return (torch.as_tensor(memory["hidden"], dtype=torch.float32, device=self.device),
                torch.as_tensor(memory["action"], dtype=torch.long, device=self.device))

    @torch.no_grad()
    def act(self, frame, memory=None, epsilon=0., evaluate=False):
        hidden, held = self._memory(memory)
        logits, values, hidden, events, valid = self.model.step(frame, hidden, held, self.device)
        if ((held < 0) & ~events).any():
            raise ValueError("first frame must provide a decision event for every agent")
        distribution = self.distribution(logits, valid, epsilon)
        selected = torch.multinomial(
            distribution.probs.cpu(), 1, generator=self.generator).squeeze(-1).to(self.device)
        actions = torch.where(events, selected, held)
        logp = distribution.log_prob(actions)
        info = dict(old_logp=logp.cpu().numpy().copy(), value=values.cpu().numpy().copy(),
                    valid=valid.cpu().numpy().copy(), epsilon=float(epsilon),
                    policy_version=-1 if evaluate else self.policy_version,
                    events=events.cpu().numpy().copy())
        return actions.cpu().numpy().copy(), dict(hidden=hidden.cpu().numpy().copy(),
                                                 action=actions.cpu().numpy().copy()), info

    def evaluate_episode(self, episode):
        """Differentiable causal reconstruction, retaining the full local history."""
        frames, actions, infos = _get(episode, "frames"), _get(episode, "actions"), _get(episode, "infos")
        hidden, held = self._memory(None)
        logps, entropies, values, event_rows = [], [], [], []
        t_len = len(actions)
        for t, frame in enumerate(frames):
            logits, value, hidden, events, valid = self.model.step(frame, hidden, held, self.device)
            values.append(value)
            if t == t_len:
                break
            info = infos[t]
            if not np.array_equal(_get(info, "valid"), valid.cpu().numpy()):
                raise ValueError("collection and PPO legal mask differ")
            if not np.array_equal(_get(info, "events"), events.cpu().numpy()):
                raise ValueError("collection and PPO event mask differ")
            action = torch.as_tensor(actions[t], dtype=torch.long, device=self.device)
            if ((action < 0) | (action >= valid.shape[1])).any():
                raise ValueError("macro action outside expanded action range")
            if not valid.gather(1, action.unsqueeze(-1)).squeeze(-1)[events].all():
                raise ValueError("illegal macro action at a decision event")
            if t and not torch.equal(action[~events], held[~events]):
                raise ValueError("held macro changed without an event")
            distribution = self.distribution(logits, valid, _get(info, "epsilon", 0.))
            logps.append(distribution.log_prob(action))
            entropies.append(distribution.entropy())
            event_rows.append(events)
            held = action
        return dict(logp=torch.stack(logps), entropy=torch.stack(entropies),
                    value=torch.stack(values), events=torch.stack(event_rows))

    def learn(self, episodes):
        # Replay may contain old episodes; these must NEVER enter an on-policy loss.
        current = []
        for episode in episodes:
            infos = _get(episode, "infos", [])
            if infos and all(_get(info, "policy_version", -1) == self.policy_version for info in infos):
                current.append(episode)
        current = current[-6:]
        metrics = dict(loss=0., actor_loss=0., critic_loss=0., entropy=0., initial_ratio=0.,
                       actor_events=0, critic_events=0, episodes=len(current), updates=self.updates)
        if not current:
            return metrics
        prepared = []
        gamma = float(self.config.get("gamma", .99))
        lam = float(self.config.get("gae_lambda", .95))
        for episode in current:
            t_len = len(_get(episode, "actions"))
            if len(_get(episode, "frames")) != t_len + 1:
                raise ValueError("training episodes require T+1 frames")
            with torch.no_grad():
                old = self.evaluate_episode(episode)
            events = old["events"].cpu().numpy()
            supplied_events = _get(episode, "events")
            if supplied_events is not None and not np.array_equal(events, supplied_events):
                raise ValueError("episode and frame event masks differ")
            old_values = np.vstack([np.asarray(_get(info, "value"), np.float32)
                                    for info in _get(episode, "infos")] +
                                   [old["value"][-1:].cpu().numpy()])
            old_logp = torch.as_tensor(np.stack([_get(info, "old_logp") for info in _get(episode, "infos")]),
                                       dtype=torch.float32, device=self.device)
            kwargs = dict(rewards=_get(episode, "rewards"), values=old_values,
                          terminated=_get(episode, "terminated"), dt=_get(episode, "dt"), gamma=gamma, lam=lam)
            advantage, _ = event_gae(events=events, **kwargs)
            joint = np.repeat(events.any(-1, keepdims=True), self.n_agents, axis=1)
            _, targets = event_gae(events=joint, **kwargs)
            actor_mask = old["events"]
            critic_mask = torch.as_tensor(joint, dtype=torch.bool, device=self.device)
            actor_adv = torch.as_tensor(advantage, device=self.device)
            initial_ratio = (old["logp"] - old_logp).exp()[actor_mask]
            if initial_ratio.numel() and not torch.allclose(initial_ratio, torch.ones_like(initial_ratio), atol=1e-4, rtol=1e-4):
                raise ValueError("on-policy initial PPO ratio differs from one")
            metrics["actor_events"] += int(actor_mask.sum())
            metrics["critic_events"] += int(critic_mask.sum())
            prepared.append((episode, actor_mask, critic_mask, actor_adv,
                             torch.as_tensor(targets, device=self.device), old_logp))
        actor_count, critic_count = metrics["actor_events"], metrics["critic_events"]
        if not actor_count:
            return metrics
        # Global event-only normalization, independent of held frame count.
        if self.config.get("normalize_advantage", True):
            all_adv = torch.cat([item[3][item[1]] for item in prepared])
            mean, std = all_adv.mean(), all_adv.std(unbiased=False).clamp_min(1e-8)
            prepared = [(ep, am, cm, (adv - mean) / std, target, logp)
                        for ep, am, cm, adv, target, logp in prepared]
        epochs = int(self.config.get("ppo_epochs", 4))
        if epochs < 1:
            raise ValueError("ppo_epochs must be positive")
        clip = float(self.config.get("clip_ratio", .2))
        vf_coef = float(self.config.get("vf_coef", .5))
        entropy_coef = float(self.config.get("entropy_coef", .01))
        totals = np.zeros(4)
        for _ in range(epochs):
            self.optimizer.zero_grad()
            for ep, am, cm, adv, target, old_logp in prepared:
                new = self.evaluate_episode(ep)
                ratio = (new["logp"][am] - old_logp[am]).exp()
                actor = -torch.minimum(ratio * adv[am], ratio.clamp(1 - clip, 1 + clip) * adv[am]).sum() / actor_count
                critic = (new["value"][:-1][cm] - target[cm]).square().sum() / critic_count
                entropy = new["entropy"][am].sum() / actor_count
                loss = actor + vf_coef * critic - entropy_coef * entropy
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite ACAC loss")
                loss.backward()
                totals += [float(loss.detach()), float(actor.detach()), float(critic.detach()), float(entropy.detach())]
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(self.config.get("grad_clip", 10.)))
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite ACAC gradient")
            self.optimizer.step()
        self.updates += 1
        self.policy_version += 1
        metrics.update(zip(["loss", "actor_loss", "critic_loss", "entropy"], (totals / epochs).tolist()))
        metrics.update(initial_ratio=1., updates=self.updates)
        return metrics

    def state_dict(self):
        return copy.deepcopy(dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                                  config=self.config, spec=self.spec, policy_version=self.policy_version,
                                  updates=self.updates, torch_rng=self.generator.get_state(),
                                  numpy_rng=self.rng.bit_generator.state))

    def load_state_dict(self, state):
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.config = copy.deepcopy(state["config"])
        self.policy_version, self.updates = int(state["policy_version"]), int(state["updates"])
        self.generator.set_state(state["torch_rng"].cpu())
        self.rng.bit_generator.state = copy.deepcopy(state["numpy_rng"])


Learner = ACACLearner

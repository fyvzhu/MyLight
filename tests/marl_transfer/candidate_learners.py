"""Tests-only traffic adaptations of S2Q and TRAMA (not benchmark reproductions).

S2Q follows successive weighted monotonic TD objectives, an unrestricted central
critic, and a jointly trained history encoder/decoder and shared candidate selector.
Its positive suppression floor restores paper Eq. 2 for negative queue rewards;
a configurable upper bound is an additional traffic numerical safeguard. Evaluation
uses Q0 by default. Selector execution needs all agents' hidden-state messages.

TRAMA uses global-state VQ reconstruction and quantized whole-episode embeddings
for train-only Lloyd clustering (the paper also considers mean-VQ clustering).
A local recurrent classifier supplies a differentiable class embedding to utilities.
Its duplex value/advantage mixer has positive action-dependent advantage weights,
as in QPLEX. Offline labels supervise the predictor but never enter actor inputs.
Both use one-step physical-time TD targets rather than the source TD(lambda)
return. No benchmark-specific win labels, pretrained classifiers, or installed
packages are required. Full episodes are unrolled from zero, using previously executed actions.
"""
import copy
import math
from collections.abc import Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _cpu_state(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: _cpu_state(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_state(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(v) for v in value)
    return copy.deepcopy(value)


class _Local(nn.Module):
    """Shared across agents; explicit movement masking precedes every operation."""
    def __init__(self, feature_dim, hidden, n_actions, classes=0):
        super().__init__()
        self.hidden = hidden
        self.move = nn.Sequential(nn.Linear(feature_dim, hidden), nn.ReLU())
        self.recurrent = nn.GRUCell(hidden + 4 + n_actions, hidden)
        self.phase = nn.Sequential(nn.Linear(hidden + 2, hidden), nn.ReLU())
        self.classes = classes
        extra = hidden if classes else 0
        if classes:
            self.classifier = nn.Linear(hidden, classes)
            self.class_embedding = nn.Embedding(classes, hidden)
        self.q = nn.Sequential(nn.Linear(hidden * 2 + extra, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, f, hidden, previous):
        movement = self.move(f['obs']) * f['move_valid'][..., None]
        pooled = movement.sum(1) / f['move_valid'].sum(1, keepdim=True).clamp_min(1)
        hidden = self.recurrent(torch.cat((pooled, f['context'], previous), -1), hidden)
        membership = f['phase'] * f['move_valid'][:, None, :]
        count = membership.sum(-1, keepdim=True)
        phase = torch.einsum('nam,nmh->nah', membership, movement) / count.clamp_min(1)
        descriptors = torch.cat((phase, count / f['obs'].shape[1], f['valid'][..., None].float()), -1)
        encoded_phase = self.phase(descriptors)
        pieces = [hidden[:, None, :].expand_as(encoded_phase), encoded_phase]
        logits = None
        if self.classes:
            logits = self.classifier(hidden)
            # Keep this path differentiable: TD gradients train class representations
            # and the causal predictor, rather than detaching selected embeddings.
            representation = logits.softmax(-1) @ self.class_embedding.weight
            pieces.append(representation[:, None, :].expand_as(encoded_phase))
        q = self.q(torch.cat(pieces, -1)).squeeze(-1)
        return q, hidden, encoded_phase, logits


class _Monotonic(nn.Module):
    def __init__(self, state_dim, agents, hidden):
        super().__init__()
        self.agents, self.hidden = agents, hidden
        self.w1 = nn.Linear(state_dim, agents * hidden)
        self.b1 = nn.Linear(state_dim, hidden)
        self.w2 = nn.Linear(state_dim, hidden)
        self.bias = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, values, state):
        w1 = F.softplus(self.w1(state)).reshape(self.agents, self.hidden) / self.agents
        h = F.elu(values @ w1 + self.b1(state))
        return (h * F.softplus(self.w2(state))).sum() / self.hidden + self.bias(state).squeeze(-1)


class _Central(nn.Module):
    """Unrestricted critic over joint recurrent phase-action representations."""
    def __init__(self, state_dim, agents, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(state_dim + 2 * agents * hidden, hidden * 2),
                                 nn.ReLU(), nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, state, hidden, phase, actions):
        chosen = phase[torch.arange(len(actions), device=actions.device), actions]
        return self.net(torch.cat((state, hidden.flatten(), chosen.flatten()))).squeeze(-1)


class _S2QModel(nn.Module):
    def __init__(self, fdim, hidden, agents, actions, state_dim):
        super().__init__()
        self.agents = nn.ModuleList([_Local(fdim, hidden, actions) for _ in range(3)])
        self.mixers = nn.ModuleList([_Monotonic(state_dim, agents, hidden) for _ in range(3)])
        self.central_agent = _Local(fdim, hidden, actions)
        self.central = _Central(state_dim, agents, hidden)
        self.selector_encoder = nn.Sequential(nn.Linear(3 * agents * hidden, hidden), nn.ReLU())
        self.selector = nn.Linear(hidden, 3)
        self.decoder = nn.Linear(hidden, state_dim)

    def coordinate(self, histories):
        latent = self.selector_encoder(torch.cat([h.flatten() for h in histories], -1))
        return self.selector(latent), self.decoder(latent)


class _Duplex(nn.Module):
    """QPLEX-style V + sum_i lambda_i(s,a) A_i, with positive lambdas.

    The action-dependent lambda network permits nonmonotonic joint action values;
    A_i <= 0 and positive weights retain the greedy joint-action consistency.
    """
    def __init__(self, state_dim, agents, actions, hidden):
        super().__init__()
        self.agents, self.actions = agents, actions
        self.value_weight = nn.Linear(state_dim, agents)
        self.value_bias = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.advantage_weight = nn.Sequential(nn.Linear(state_dim + agents * actions, hidden),
                                              nn.ReLU(), nn.Linear(hidden, agents))

    def forward(self, q, state, actions, valid):
        maximum = q.masked_fill(~valid, -torch.inf).max(-1).values
        chosen = q.gather(-1, actions[:, None]).squeeze(-1)
        weights = F.softplus(self.value_weight(state)) + 1e-4
        value = (weights * maximum).sum() / self.agents + self.value_bias(state).squeeze(-1)
        action_onehot = F.one_hot(actions, self.actions).float().flatten()
        lam = F.softplus(self.advantage_weight(torch.cat((state, action_onehot)))) + 1e-4
        return value + (lam * weights * (chosen - maximum)).sum() / self.agents


class _VQ(nn.Module):
    def __init__(self, state_dim, latent, codes, hidden):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(state_dim, hidden), nn.ReLU(), nn.Linear(hidden, latent))
        self.codebook = nn.Embedding(codes, latent)
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, state_dim))
        nn.init.uniform_(self.codebook.weight, -1 / codes, 1 / codes)

    def forward(self, state):
        latent = self.encoder(state)
        distances = (latent[:, None] - self.codebook.weight[None]).square().sum(-1)
        index = distances.argmin(-1)
        quantized = self.codebook(index)
        straight_through = latent + (quantized - latent).detach()
        reconstruction = self.decoder(straight_through)
        loss = F.mse_loss(reconstruction, state) + F.mse_loss(quantized, latent.detach())
        loss = loss + .25 * F.mse_loss(latent, quantized.detach())
        return loss, quantized, index


class _TRAMAModel(nn.Module):
    def __init__(self, fdim, hidden, agents, actions, state_dim, classes, latent, codes):
        super().__init__()
        self.agent = _Local(fdim, hidden, actions, classes)
        self.mixer = _Duplex(state_dim, agents, actions, hidden)
        self.vq = _VQ(state_dim, latent, codes, hidden)


class _Base:
    def __init__(self, spec, config, device):
        self.spec = {k: int(_get(spec, k, d)) for k, d in [('n_agents', 1), ('n_movements', 1),
                    ('n_actions', 1), ('feature_dim', 8)]}
        self.config = dict(config) if isinstance(config, Mapping) else dict(vars(config))
        self.device = torch.device(device)
        self.n = self.spec['n_agents']
        self.a = self.spec['n_actions']
        self.hidden = int(_get(config, 'hidden_dim', _get(spec, 'hidden_dim', 64)))
        self.gamma = float(_get(config, 'gamma', .99))
        self.target_interval = max(1, int(_get(config, 'target_interval', 200)))
        self.grad_clip = float(_get(config, 'grad_clip', 10.))
        self.batch_size = int(_get(config, 'batch_size', 0))
        self.rng = np.random.RandomState(int(_get(config, 'seed', 0)))
        self.updates = self.episodes_seen = self.environment_steps = 0
        self.state_dim = self.n * self.spec['n_movements'] * self.spec['feature_dim'] + self.n * 4 + self.n**2

    def _frame(self, frame):
        f = {}
        for key in ('obs', 'phase', 'valid', 'move_valid', 'adj', 'context'):
            dtype = torch.bool if key in ('valid', 'move_valid') else torch.float32
            f[key] = torch.as_tensor(np.asarray(frame[key]), dtype=dtype, device=self.device)
        expected = {'obs': (self.n, self.spec['n_movements'], self.spec['feature_dim']),
                    'phase': (self.n, self.a, self.spec['n_movements']), 'valid': (self.n, self.a),
                    'move_valid': (self.n, self.spec['n_movements']), 'adj': (self.n, self.n), 'context': (self.n, 4)}
        for key, shape in expected.items():
            if tuple(f[key].shape) != shape:
                raise ValueError(f'{key}: expected {shape}, got {tuple(f[key].shape)}')
            if f[key].dtype != torch.bool and not torch.isfinite(f[key]).all():
                raise ValueError(f'{key} contains nonfinite values')
        if not f['valid'].any(-1).all():
            raise ValueError('each agent needs at least one legal action')
        # Padded movements must affect neither global training inputs nor execution.
        f['obs'] = f['obs'] * f['move_valid'][..., None]
        return f

    def _state(self, f):
        return torch.cat((f['obs'].flatten(), f['context'].flatten(), f['adj'].flatten()))

    def _zero(self):
        return torch.zeros(self.n, self.hidden, device=self.device)

    def _previous(self, actions=None):
        if actions is None:
            return torch.zeros(self.n, self.a, device=self.device)
        return F.one_hot(torch.as_tensor(actions, device=self.device, dtype=torch.long), self.a).float()

    def _greedy(self, q, f):
        return q.masked_fill(~f['valid'], -torch.inf).argmax(-1)

    def _explore(self, actions, f, epsilon):
        result = actions.cpu().numpy().copy()
        if not 0. <= float(epsilon) <= 1.:
            raise ValueError('epsilon must be in [0, 1]')
        if epsilon == 0.:
            return result.astype(np.int64)
        legal = f['valid'].cpu().numpy()
        for i in range(self.n):
            if self.rng.random_sample() < epsilon:
                result[i] = self.rng.choice(np.flatnonzero(legal[i]))
        return result.astype(np.int64)

    def _td_target(self, reward, bootstrap, terminated, dt):
        if float(dt) <= 0 or not math.isfinite(float(dt)):
            raise ValueError('dt must be finite and positive')
        return reward + (0. if bool(terminated) else self.gamma ** (float(dt) / 15.)) * bootstrap

    def _episodes(self, episodes):
        if not episodes:
            raise ValueError('learn needs at least one full episode')
        selected = list(episodes)
        if self.batch_size > 0 and len(selected) > self.batch_size:
            selected = [selected[i] for i in self.rng.choice(len(selected), self.batch_size, replace=False)]
        for ep in selected:
            t = len(ep['actions'])
            if t < 1 or len(ep['frames']) != t + 1:
                raise ValueError('full episodes require T actions and T+1 frames')
            for key in ('rewards', 'terminated', 'dt'):
                if len(ep[key]) != t:
                    raise ValueError(f'{key} length differs from actions')
            if np.asarray(ep['terminated'][:-1]).any():
                raise ValueError('episode continues after genuine termination')
            for i, actions in enumerate(ep['actions']):
                valid = np.asarray(ep['frames'][i]['valid'])
                actions = np.asarray(actions)
                if actions.shape != (self.n,) or (actions < 0).any() or (actions >= self.a).any():
                    raise ValueError('invalid executed action shape or range')
                if not valid[np.arange(self.n), actions].all():
                    raise ValueError('replay contains illegal executed action')
        return selected

    def _finish(self, loss, episodes):
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite learner loss')
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
        if not torch.isfinite(grad):
            raise FloatingPointError('nonfinite learner gradient')
        self.optimizer.step()
        self.updates += 1
        self.episodes_seen += len(episodes)
        self.environment_steps += sum(len(ep['actions']) for ep in episodes)
        if self.updates % self.target_interval == 0:
            self.target.load_state_dict(self.model.state_dict())
        return float(grad)

    def state_dict(self):
        return _cpu_state(dict(version=1, algorithm=type(self).__name__, spec=self.spec, config=self.config,
                               model=self.model.state_dict(), target=self.target.state_dict(),
                               optimizer=self.optimizer.state_dict(), updates=self.updates,
                               episodes_seen=self.episodes_seen, environment_steps=self.environment_steps,
                               rng=self.rng.get_state()))

    def load_state_dict(self, state):
        if state['algorithm'] != type(self).__name__ or state['spec'] != self.spec:
            raise ValueError('checkpoint algorithm/spec mismatch')
        if state['config'] != self.config:
            raise ValueError('checkpoint config mismatch')
        self.model.load_state_dict(state['model'])
        self.target.load_state_dict(state['target'])
        self.optimizer.load_state_dict(state['optimizer'])
        for slots in self.optimizer.state.values():
            for key, value in slots.items():
                if torch.is_tensor(value):
                    slots[key] = value.to(self.device)
        for key in ('updates', 'episodes_seen', 'environment_steps'):
            setattr(self, key, int(state[key]))
        self.rng.set_state(state['rng'])


class S2QLearner(_Base):
    def __init__(self, spec, config, device='cpu'):
        super().__init__(spec, config, device)
        self.suppression_alpha = float(_get(config, 'suppression_alpha', 1.))
        self.suppression_floor = float(_get(config, 'suppression_floor', 1.))
        self.suppression_cap = float(_get(config, 'suppression_cap', 1e4))
        if not (self.suppression_alpha > 0 and 0 < self.suppression_floor <= self.suppression_cap):
            raise ValueError('suppression needs alpha>0 and 0<floor<=cap')
        self.temperature = float(_get(config, 'selector_temperature', .1))
        if self.temperature <= 0:
            raise ValueError('selector_temperature must be positive')
        self.w_c = float(_get(config, 'w_c', .1))
        self.model = _S2QModel(self.spec['feature_dim'], self.hidden, self.n, self.a, self.state_dim).to(self.device)
        self.target = copy.deepcopy(self.model).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(_get(config, 'lr', 5e-4)))

    def _suppression(self, central):
        return self.suppression_alpha * central.clamp(min=self.suppression_floor, max=self.suppression_cap)

    @torch.no_grad()
    def act(self, frame, memory=None, epsilon=0., evaluate=False):
        f = self._frame(frame)
        if memory is None:
            q0_episode = True if evaluate else bool(self.rng.random_sample() < .5)
            histories = [self._zero() for _ in range(3)]
            previous = self._previous()
        else:
            q0_episode = bool(memory['q0_episode'])
            histories = [torch.as_tensor(h, device=self.device) for h in memory['hidden']]
            previous = self._previous(memory['previous'])
        outputs = [agent(f, h, previous) for agent, h in zip(self.model.agents, histories)]
        histories = [o[1] for o in outputs]
        selector, _ = self.model.coordinate(histories)
        if evaluate:
            candidate = int(_get(self.config, 'eval_candidate', 0))
            if candidate < 0:
                candidate = int(selector.argmax())
        else:
            # Half of complete rollout episodes exclusively execute Q0. Otherwise
            # sample one shared candidate; all agents use the same choice.
            candidate = 0 if q0_episode else int(self.rng.choice(3, p=selector.softmax(-1).cpu().numpy()))
        if candidate not in (0, 1, 2):
            raise ValueError('eval_candidate must be -1, 0, 1 or 2')
        actions = self._explore(self._greedy(outputs[candidate][0], f), f, 0. if evaluate else epsilon)
        new_memory = dict(hidden=[h.cpu().numpy().copy() for h in histories], previous=actions.copy(), q0_episode=q0_episode)
        return actions, new_memory, dict(candidate=candidate, q0_episode=q0_episode,
                                         selector_probabilities=selector.softmax(-1).cpu().tolist())

    def _unroll(self, model, frames, actions):
        histories = [self._zero() for _ in range(3)]
        central_h = self._zero()
        rows = []
        for t, f in enumerate(frames):
            previous = self._previous(None if t == 0 else actions[t-1])
            outputs = [agent(f, h, previous) for agent, h in zip(model.agents, histories)]
            histories = [o[1] for o in outputs]
            _, central_h, phase, _ = model.central_agent(f, central_h, previous)
            logits, reconstruction = model.coordinate(histories)
            rows.append((outputs, central_h, phase, logits, reconstruction))
        return rows

    def learn(self, episodes):
        episodes = self._episodes(episodes)
        ranked_losses, central_losses, selector_losses, reconstruction_losses = [[], [], []], [], [], []
        suppressions = []
        for ep in episodes:
            frames = [self._frame(f) for f in ep['frames']]
            actions = torch.as_tensor(np.asarray(ep['actions']), device=self.device, dtype=torch.long)
            online = self._unroll(self.model, frames, actions)
            with torch.no_grad():
                target = self._unroll(self.target, frames, actions)
            for t in range(len(actions)):
                f, state = frames[t], self._state(frames[t])
                outputs, ch, phase, logits, reconstruction = online[t]
                greedy = [self._greedy(out[0].detach(), f) for out in outputs]
                with torch.no_grad():
                    next_greedy = self._greedy(online[t+1][0][0][0], frames[t+1])
                    nxt = target[t+1]
                    bootstrap = self.target.central(self._state(frames[t+1]), nxt[1], nxt[2], next_greedy)
                    reward = torch.as_tensor(np.asarray(ep['rewards'][t]), device=self.device, dtype=torch.float32).mean()
                    td = self._td_target(reward, bootstrap, ep['terminated'][t], ep['dt'][t])
                    target_central = self.target.central(state, target[t][1], target[t][2], actions[t])
                    scores = torch.stack([self.target.central(state, target[t][1], target[t][2], a) for a in greedy])
                    distribution = (scores / self.temperature).softmax(-1)
                    suppression = self._suppression(target_central)
                central = self.model.central(state, ch, phase, actions[t])
                central_losses.append((central - td).square())
                seen = torch.zeros((), dtype=torch.bool, device=self.device)
                for k in range(3):
                    taken = outputs[k][0].gather(-1, actions[t, :, None]).squeeze(-1)
                    value = self.model.mixers[k](taken, state)
                    goal = td - suppression * seen.float()
                    error = value - goal
                    if k == 0:
                        weight = torch.where(target_central >= scores.max(), 1., self.w_c)
                    else:
                        weight = torch.where(error.detach() < 0, 1., self.w_c)
                    ranked_losses[k].append(weight * error.square())
                    seen = seen | (actions[t] == greedy[k]).all()
                selector_losses.append(-(distribution * logits.log_softmax(-1)).sum())
                reconstruction_losses.append(F.mse_loss(reconstruction, state))
                suppressions.append(suppression)
        ranks = [torch.stack(loss).mean() for loss in ranked_losses]
        critic = torch.stack(central_losses).mean()
        select = torch.stack(selector_losses).mean()
        reconstruct = torch.stack(reconstruction_losses).mean()
        loss = sum(ranks) + critic + select + reconstruct
        grad = self._finish(loss, episodes)
        metrics = dict(loss=float(loss.detach()), central_loss=float(critic.detach()), selector_loss=float(select.detach()),
                       reconstruction_loss=float(reconstruct.detach()), suppression=float(torch.stack(suppressions).mean()),
                       grad_norm=grad, updates=self.updates)
        metrics.update({f'candidate_{i}_loss': float(v.detach()) for i, v in enumerate(ranks)})
        return metrics


class TRAMALearner(_Base):
    def __init__(self, spec, config, device='cpu'):
        super().__init__(spec, config, device)
        self.classes = int(_get(config, 'n_classes', 4))
        self.codes = int(_get(config, 'n_codes', 16))
        self.latent = int(_get(config, 'latent_dim', 16))
        self.warmup_updates = int(_get(config, 'warmup_updates', 5))
        self.bank_size = max(self.classes, int(_get(config, 'trajectory_bank_size', 256)))
        self.trajectory_bank = []
        self.centroids = None
        self.cluster_counts = np.zeros(self.classes, dtype=np.int64)
        self.model = _TRAMAModel(self.spec['feature_dim'], self.hidden, self.n, self.a, self.state_dim,
                                 self.classes, self.latent, self.codes).to(self.device)
        self.target = copy.deepcopy(self.model).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(_get(config, 'lr', 5e-4)))

    @torch.no_grad()
    def act(self, frame, memory=None, epsilon=0., evaluate=False):
        f = self._frame(frame)
        h = self._zero() if memory is None else torch.as_tensor(memory['hidden'], device=self.device)
        previous = self._previous(None if memory is None else memory['previous'])
        q, h, _, logits = self.model.agent(f, h, previous)
        actions = self._explore(self._greedy(q, f), f, 0. if evaluate else epsilon)
        return actions, dict(hidden=h.cpu().numpy().copy(), previous=actions.copy()), dict(
            predicted_classes=logits.argmax(-1).cpu().tolist(), class_probabilities=logits.softmax(-1).cpu().tolist())

    def _unroll(self, model, frames, actions):
        h, rows = self._zero(), []
        for t, frame in enumerate(frames):
            q, h, _, logits = model.agent(frame, h, self._previous(None if t == 0 else actions[t-1]))
            rows.append((q, logits))
        return rows

    def _trajectory(self, quantized, codes):
        # The whole trajectory is used only to construct supervised training labels.
        # Mean quantized embeddings in early/late halves preserve coarse ordering.
        split = max(1, len(codes) // 2)
        early = quantized[:split].detach().mean(0)
        late = quantized[split:].detach().mean(0) if split < len(codes) else early
        histogram = F.one_hot(codes, self.codes).float().mean(0)
        return torch.cat((early, late, histogram)).cpu().numpy().astype(np.float32)

    def _cluster(self, descriptors):
        self.trajectory_bank.extend(np.asarray(d, dtype=np.float32).copy() for d in descriptors)
        self.trajectory_bank = self.trajectory_bank[-self.bank_size:]
        ready = self.updates >= self.warmup_updates and len(self.trajectory_bank) >= self.classes
        if not ready:
            return None
        data = np.stack(self.trajectory_bank)
        if self.centroids is None:
            centers = [data[0].copy()]
            # Deterministic farthest-first initialization; no random class relabeling.
            for _ in range(1, self.classes):
                distance = ((data[:, None] - np.stack(centers)[None])**2).sum(-1).min(-1)
                centers.append(data[distance.argmax()].copy())
            self.centroids = np.stack(centers)
        for _ in range(5):
            labels = ((data[:, None] - self.centroids[None])**2).sum(-1).argmin(-1)
            for k in range(self.classes):
                if (labels == k).any():
                    self.centroids[k] = data[labels == k].mean(0)
        labels = ((np.stack(descriptors)[:, None] - self.centroids[None])**2).sum(-1).argmin(-1)
        self.cluster_counts += np.bincount(labels, minlength=self.classes)
        return labels

    def learn(self, episodes):
        episodes = self._episodes(episodes)
        records, descriptors, vq_losses, visited = [], [], [], []
        for ep in episodes:
            frames = [self._frame(f) for f in ep['frames']]
            states = torch.stack([self._state(f) for f in frames])
            actions = torch.as_tensor(np.asarray(ep['actions']), device=self.device, dtype=torch.long)
            online = self._unroll(self.model, frames, actions)
            with torch.no_grad():
                target = self._unroll(self.target, frames, actions)
            vq_loss, quantized, codes = self.model.vq(states)
            vq_losses.append(vq_loss)
            visited.append(codes.detach())
            descriptors.append(self._trajectory(quantized, codes))
            records.append((ep, frames, states, actions, online, target))
        labels = self._cluster(descriptors)
        td_losses, prediction_losses, correct, predictions = [], [], [], []
        for e, (ep, frames, states, actions, online, target) in enumerate(records):
            for t in range(len(actions)):
                q, logits = online[t]
                value = self.model.mixer(q, states[t], actions[t], frames[t]['valid'])
                with torch.no_grad():
                    next_actions = self._greedy(online[t+1][0], frames[t+1])
                    boot = self.target.mixer(target[t+1][0], states[t+1], next_actions, frames[t+1]['valid'])
                    reward = torch.as_tensor(np.asarray(ep['rewards'][t]), device=self.device, dtype=torch.float32).mean()
                    td = self._td_target(reward, boot, ep['terminated'][t], ep['dt'][t])
                td_losses.append((value - td).square())
                predictions.append(logits.detach().argmax(-1))
                if labels is not None:
                    label = torch.full((self.n,), int(labels[e]), device=self.device, dtype=torch.long)
                    prediction_losses.append(F.cross_entropy(logits, label))
                    correct.append((logits.detach().argmax(-1) == label).float().mean())
        td_loss = torch.stack(td_losses).mean()
        vq_loss = torch.stack(vq_losses).mean()
        classification = torch.stack(prediction_losses).mean() if prediction_losses else td_loss * 0
        loss = td_loss + float(_get(self.config, 'vq_weight', 1.)) * vq_loss
        loss = loss + float(_get(self.config, 'classification_weight', 1.)) * classification
        grad = self._finish(loss, episodes)
        embedding_grad = self.model.agent.class_embedding.weight.grad
        class_grad = float(embedding_grad.norm()) if embedding_grad is not None else 0.
        counts = torch.bincount(torch.cat(predictions), minlength=self.classes).float()
        probabilities = counts / counts.sum().clamp_min(1)
        entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum()
        used_codes = torch.unique(torch.cat(visited)).numel()
        active = int((counts > 0).sum())
        return dict(loss=float(loss.detach()), td_loss=float(td_loss.detach()), vq_loss=float(vq_loss.detach()),
                    classification_loss=float(classification.detach()), class_embedding_grad=class_grad,
                    classification_accuracy=float(torch.stack(correct).mean()) if correct else 0.,
                    cluster_ready=int(labels is not None), class_entropy=float(entropy), active_predicted_classes=active,
                    class_collapse=int(active <= 1), active_label_classes=int(len(np.unique(labels))) if labels is not None else 0,
                    codebook_usage=float(used_codes / self.codes), grad_norm=grad, updates=self.updates)

    def state_dict(self):
        state = super().state_dict()
        state.update(trajectory_bank=copy.deepcopy(self.trajectory_bank), centroids=copy.deepcopy(self.centroids),
                     cluster_counts=self.cluster_counts.copy())
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.trajectory_bank = copy.deepcopy(state['trajectory_bank'])
        self.centroids = copy.deepcopy(state['centroids'])
        self.cluster_counts = np.asarray(state['cluster_counts'], dtype=np.int64).copy()

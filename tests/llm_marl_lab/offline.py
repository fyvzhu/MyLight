"""Independent test-only offline traffic adaptations; see OFFLINE.md.

No native production agents, PPO, online reward feedback or future deployment
observations are imported here. Both methods consume immutable complete episodes.
"""
from __future__ import annotations

import copy
import hashlib
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STATE_DIM, PHASE_DIM = 20, 11


def _get(obj, key, default):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def _geometry(frame):
    """Observation pooling plus movement-semantic phase representations.

    Phase IDs never enter a shared embedding. The last three phase channels
    describe coverage and two movement-position moments in this fixed road.
    """
    obs = np.asarray(frame['obs'], dtype=np.float32)
    move = np.asarray(frame['move_valid'], dtype=bool)
    phase = np.asarray(frame['phase'], dtype=np.float32) * move[:, None]
    valid = np.asarray(frame['valid'], dtype=bool)
    if not valid.any(-1).all():
        raise ValueError('Every intersection requires a legal phase')
    count = move.sum(-1, keepdims=True).clip(1)
    mean = (obs * move[..., None]).sum(1) / count
    maximum = np.where(move[..., None], obs, -1e20).max(1)
    maximum[~move.any(-1)] = 0
    state = np.concatenate([mean, maximum, np.asarray(frame['context'], dtype=np.float32)], -1)
    served = phase.sum(-1, keepdims=True).clip(1)
    pooled = np.einsum('nam,nmd->nad', phase, obs) / served
    pos = np.linspace(-1, 1, obs.shape[1], dtype=np.float32)
    semantics = np.concatenate([pooled, phase.mean(-1, keepdims=True),
                                (phase * pos).sum(-1, keepdims=True) / served,
                                (phase * pos**2).sum(-1, keepdims=True) / served], -1)
    return state.astype('float32'), semantics.astype('float32'), valid


def _episode_id(ep):
    h = hashlib.sha256()
    for frame in ep['frames']:
        h.update(np.asarray(frame['obs'], dtype=np.float32).tobytes())
        h.update(np.asarray(frame['context'], dtype=np.float32).tobytes())
    for key in ('actions', 'rewards'):
        h.update(np.asarray(ep[key]).tobytes())
    return h.hexdigest()


def _norm_grad(parameters):
    values = [p.grad.detach().square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.0


class _Offline:
    offline = True

    def __init__(self, spec, config, device='cpu'):
        self.spec, self.config, self.device = copy.deepcopy(spec), copy.deepcopy(config), torch.device(device)
        self.hidden = int(_get(config, 'hidden_dim', _get(config, 'hidden', 64)))
        self.capacity = int(_get(config, 'memory_capacity', 512))
        self.seq = int(_get(config, 'sequence_length', 16))
        if self.capacity < 1 or self.seq < 1:
            raise ValueError('memory_capacity and sequence_length must be positive')
        self.seed = int(_get(config, 'seed', 0))
        self.rng = np.random.default_rng(self.seed)
        self.generator = torch.Generator(device='cpu').manual_seed(self.seed)
        self.bank, self.seen = [], set()
        self.mean, self.std = np.zeros(STATE_DIM, np.float32), np.ones(STATE_DIM, np.float32)
        self.return_scale, self.steps, self.rollout_memory = 1.0, 0, None
        self.empirical_target_return = 0.0
        self.model, self.optimizers = None, {}
        n = _get(spec, 'n_agents', _get(spec, 'num_agents', None))
        if n is not None:
            self._ensure_model(int(n))

    def _ensure_model(self, n):
        if self.model is None:
            # Construction is reproducible without changing the worker global RNG.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.seed)
                self.model = self._build(n).to(self.device)
            self.n_agents = n
            self._make_optimizers()
        elif self.n_agents != n:
            raise ValueError('A checkpoint/dataset cannot change the number of intersections')

    def _tensor(self, x, dtype=torch.float32):
        return torch.as_tensor(x, dtype=dtype, device=self.device)

    def _normalized(self, x):
        return (self._tensor(x) - self._tensor(self.mean)) / self._tensor(self.std)

    def _records(self, episodes, heldout=False):
        for ep in episodes:
            if not heldout and ep.get('split', 'train') not in ('train', 'training'):
                raise ValueError('Only training episodes may enter an offline bank/update')
            length = len(ep['actions'])
            if len(ep['frames']) != length + 1 or length == 0:
                raise ValueError('Offline data require nonempty complete T+1-frame episodes')
            arrays = [_geometry(f) for f in ep['frames']]
            states = np.stack([a[0] for a in arrays])
            phases = np.stack([a[1] for a in arrays[:-1]])
            valid = np.stack([a[2] for a in arrays[:-1]])
            actions = np.asarray(ep['actions'], dtype=np.int64)
            if actions.shape != valid.shape[:2] or not valid[np.arange(length)[:, None], np.arange(states.shape[1]), actions].all():
                raise ValueError('Dataset action is not a legal recorded phase')
            rewards = np.asarray(ep['rewards'], dtype=np.float32)
            if rewards.ndim == 1:
                rewards = np.repeat(rewards[:, None], states.shape[1], axis=1)
            if rewards.shape == (length, 1):
                rewards = np.repeat(rewards, states.shape[1], axis=1)
            if rewards.shape != (length, states.shape[1]):
                raise ValueError('Rewards must be [T] or [T,N]')
            if not all(np.isfinite(a).all() for a in (states, phases, rewards)):
                raise ValueError('Offline trajectories must contain finite numbers')
            semantic = phases[np.arange(length)[:, None], np.arange(states.shape[1]), actions]
            rtg = np.flip(np.cumsum(np.flip(rewards, axis=0), axis=0), axis=0).copy()
            identity = _episode_id(ep)
            for start in range(0, length, self.seq):
                end = min(start + self.seq, length)
                yield dict(identity=identity, start=start, states=states[start:end+1].copy(),
                           phases=phases[start:end].copy(), valid=valid[start:end].copy(),
                           adj=np.stack([np.asarray(f['adj'], dtype=np.float32) for f in ep['frames'][start:end]]),
                           actions=actions[start:end].copy(), semantic=semantic[start:end].copy(),
                           rewards=rewards[start:end].copy(), rtg=rtg[start:end].copy())

    def ingest_dataset(self, episodes):
        # Validate before mutation, and retain bounded deterministic prefix windows.
        if self.steps:
            raise ValueError('The persistent offline corpus is frozen after learning starts')
        records = list(self._records(episodes))
        candidates = self.bank + [r for r in records if (r['identity'], r['start']) not in self.seen]
        # Evenly spaced strata cover the entire supplied corpus, including its end.
        if len(candidates) > self.capacity:
            indices = np.linspace(0, len(candidates)-1, self.capacity).round().astype(int)
            candidates = [candidates[int(i)] for i in indices]
        for record in candidates:
            self._ensure_model(record['states'].shape[1])
        self.bank = candidates
        self.seen = {(r['identity'], r['start']) for r in self.bank}
        if self.steps == 0 and self.bank:
            states = np.concatenate([r['states'].reshape(-1, STATE_DIM) for r in self.bank])
            self.mean, self.std = states.mean(0), states.std(0).clip(0.1)
            returns = np.concatenate([r['rtg'].ravel() for r in self.bank])
            self.return_scale = max(float(np.std(returns)), 1.0)
            self.empirical_target_return = float(np.quantile(returns, float(_get(self.config, 'target_return_quantile', .9)))) / self.return_scale
        self._invalidate_cache()
        return {'bank_size': len(self.bank)}

    def _invalidate_cache(self):
        pass

    def _batch_records(self, episodes):
        records = list(self._records(episodes))
        if not records:
            raise ValueError('learn requires nonempty offline episodes')
        if not self.bank:
            self.ingest_dataset(episodes)
        budget = int(_get(self.config, 'batch_windows', 4))
        ids = self.rng.choice(len(records), size=min(budget, len(records)), replace=False)
        return [records[int(i)] for i in ids]

    def _choose(self, logits, valid, epsilon, evaluate):
        values = logits.detach().cpu().numpy()
        actions = values.argmax(-1)
        if not (evaluate and bool(_get(self.config, 'deterministic_eval', False))):
            for i, legal in enumerate(valid):
                if not evaluate and self.rng.random() < epsilon:
                    actions[i] = self.rng.choice(np.flatnonzero(legal))
                else:
                    p = np.exp(values[i] - values[i].max()) * legal
                    p /= p.sum()
                    actions[i] = self.rng.choice(len(p), p=p)
        return actions.astype(np.int64)

    def reset_sampling_seed(self, seed):
        self.rng = np.random.default_rng(int(seed))
        self.generator.manual_seed(int(seed))

    @torch.no_grad()
    def diagnose(self, episodes):
        """Heldout offline diagnostics; no ingestion, updates, or RNG side effects."""
        rng_state = copy.deepcopy(self.rng.bit_generator.state)
        torch_state = self.generator.get_state().clone()
        cache = getattr(self, '_keys', None)
        sums = {}
        count = 0
        try:
            records = list(self._records(episodes, heldout=True))
            limit = max(1, int(_get(self.config, 'diagnostic_windows', 16)))
            for record in records[:limit]:
                if self.model is None:
                    raise ValueError('Ingest the training corpus before heldout diagnosis')
                if isinstance(self, MAICCLearner):
                    _, _, local, _ = self._inputs(record)
                    query = self.model.local(local)[0][:, -1]
                    context, retrieved = self._retrieve(query, record['identity'])
                    phases = self._tensor(record['phases'][-1])[:, None].expand(-1, local.shape[1], -1, -1)
                    logits = self._policy_logits(local, context, phases)[:, -1]
                    valid = self._tensor(record['valid'][-1], torch.bool)
                    labels = self._tensor(record['actions'][-1], torch.long)
                    keys = self._bank_keys()
                    distance = 0. if keys is None else float((1-F.cosine_similarity(query[:, None, None], keys[None], dim=-1)).flatten(1).min(-1).values.mean())
                    metrics = dict(retrieval_use=retrieved / len(query), retrieval_distance=distance)
                else:
                    states = self._normalized(record['states'])
                    logits = self._inverse(states[:-1], states[1:], self._tensor(record['phases']))
                    valid = self._tensor(record['valid'], torch.bool)
                    labels = self._tensor(record['actions'], torch.long)
                    length = min(len(states), self.horizon)
                    clean = states[:length][None]
                    time = torch.tensor([self.diffusion_steps // 2], device=self.device)
                    noise = torch.randn(clean.shape, generator=self.generator, device='cpu').to(self.device)
                    abar = self.alpha_bar[time].view(1, 1, 1, 1)
                    noisy = abar.sqrt()*clean + (1-abar).sqrt()*noise
                    noisy[:, 0] = clean[:, 0]
                    returns = self._tensor(record['rtg'][0])[None, :, None] / self.return_scale
                    error = F.mse_loss(self.predict_noise(noisy, time, returns)[:, 1:], noise[:, 1:])
                    metrics = dict(denoising_error=float(error), inverse_error=0.)
                logits = logits.masked_fill(~valid, -1e9)
                ce = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1)))
                metrics.update(action_ce=ce, action_accuracy=float((logits.argmax(-1) == labels).float().mean()))
                if 'inverse_error' in metrics:
                    metrics['inverse_error'] = ce
                for key, value in metrics.items():
                    sums[key] = sums.get(key, 0.) + value
                count += 1
            return dict({key: value / max(count, 1) for key, value in sums.items()}, diagnostic_samples=count)
        finally:
            self.rng.bit_generator.state = rng_state
            self.generator.set_state(torch_state)
            if hasattr(self, '_keys'):
                self._keys = cache

    def state_dict(self):
        return copy.deepcopy(dict(version=1, method=type(self).__name__, config=self.config,
                                  n_agents=getattr(self, 'n_agents', None),
                                  model=None if self.model is None else self.model.state_dict(),
                                  optimizers={k: v.state_dict() for k, v in self.optimizers.items()},
                                  bank=self.bank, seen=self.seen, mean=self.mean, std=self.std,
                                  return_scale=self.return_scale, empirical_target_return=self.empirical_target_return, steps=self.steps,
                                  rng=self.rng.bit_generator.state, torch_rng=self.generator.get_state(),
                                  rollout_memory=self.rollout_memory))

    def load_state_dict(self, state):
        if state['method'] != type(self).__name__ or state['config'] != self.config:
            raise ValueError('Offline checkpoint method/config mismatch')
        if state['n_agents'] is not None:
            self._ensure_model(state['n_agents'])
            self.model.load_state_dict(state['model'])
            for key, opt in self.optimizers.items():
                opt.load_state_dict(copy.deepcopy(state['optimizers'][key]))
        for key in ('bank', 'seen', 'mean', 'std', 'return_scale', 'empirical_target_return', 'steps', 'rollout_memory'):
            setattr(self, key, copy.deepcopy(state[key]))
        self.rng.bit_generator.state = copy.deepcopy(state['rng'])
        self.generator.set_state(state['torch_rng'].cpu())
        self._invalidate_cache()


class _CausalTransformer(nn.Module):
    """Small causal token encoder with deterministic sinusoidal positions."""
    def __init__(self, input_dim, h, layers=2):
        super().__init__()
        self.input = nn.Linear(input_dim, h)
        heads = 4 if h % 4 == 0 else 1
        layer = nn.TransformerEncoderLayer(h, heads, 2*h, dropout=0., batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.h = h

    def forward(self, tokens):
        x = self.input(tokens)
        positions = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)[:, None]
        frequencies = torch.exp(torch.arange(0, self.h, 2, device=x.device, dtype=x.dtype) * (-math.log(10000.) / self.h))
        angles = positions * frequencies[None]
        encoding = torch.zeros((x.shape[1], self.h), device=x.device, dtype=x.dtype)
        encoding[:, 0::2] = angles.sin()
        encoding[:, 1::2] = angles[:, :encoding[:, 1::2].shape[1]].cos()
        mask = torch.ones((x.shape[1], x.shape[1]), dtype=torch.bool, device=x.device).triu(1)
        output = self.encoder(x + encoding[None], mask=mask)
        return output, output[:, -1:]


class _MAICC(nn.Module):
    def __init__(self, h, layers):
        super().__init__()
        self.central = _CausalTransformer(52, h, layers)
        self.central_decoder = nn.Linear(h, 32)
        self.central_logvar = nn.Linear(h, STATE_DIM)
        self.local = _CausalTransformer(31, h, layers)
        self.demonstration = _CausalTransformer(32, h, layers)
        self.policy_input = nn.Linear(31, h)
        self.policy = _CausalTransformer(h, h, layers)
        self.phase = nn.Sequential(nn.Linear(PHASE_DIM, h), nn.Tanh(), nn.Linear(h, h))
        self.policy_query = nn.Linear(h, h)


class MAICCLearner(_Offline):
    def _build(self, n):
        return _MAICC(self.hidden, max(1, int(_get(self.config, 'transformer_layers', 2))))

    def _make_optimizers(self):
        lr = float(_get(self.config, 'lr', 3e-4))
        self.optimizers = dict(
            central=torch.optim.Adam(list(self.model.central.parameters()) + list(self.model.central_decoder.parameters()) + list(self.model.central_logvar.parameters()), lr=lr),
            alignment=torch.optim.Adam(self.model.local.parameters(), lr=lr),
            policy=torch.optim.Adam([p for name, p in self.model.named_parameters()
                                     if not name.startswith(('central', 'local'))], lr=lr))

    def _invalidate_cache(self):
        self._keys = None

    def _inputs(self, record):
        states = self._normalized(record['states'])
        sem = self._tensor(record['semantic'])
        previous = torch.cat([torch.zeros_like(sem[:1]), sem[:-1]], 0)
        local = torch.cat([states[:-1], previous], -1).transpose(0, 1)
        rew = self._tensor(record['rewards']).mean(1, keepdim=True)
        prev_rew = torch.cat([torch.zeros_like(rew[:1]), rew[:-1]], 0)
        adjacency = self._tensor(record['adj'])
        adjacency = adjacency / adjacency.sum(-1, keepdim=True).clamp_min(1)
        # CEM sees directed neighborhood and team state; DEM sees its own history.
        neighbor_state = torch.einsum('tnm,tmd->tnd', adjacency, states[:-1])
        global_state = .5 * (states[:-1].mean(1, keepdim=True) + neighbor_state)
        global_reward = (prev_rew / self.return_scale)[:, None].expand(-1, states.shape[1], -1)
        central = torch.cat([states[:-1], global_state, previous, global_reward], -1).transpose(0, 1)
        return states, sem, local, central

    def _bank_keys(self):
        if self._keys is None:
            with torch.no_grad():
                self._keys = torch.stack([self.model.central(self._inputs(r)[3])[0][:, -1]
                                          for r in self.bank]) if self.bank else None
        return self._keys

    def _retrieve(self, queries, exclude=None):
        keys = self._bank_keys()
        result, count = [], 0
        for query in queries:
            eligible = [i for i, r in enumerate(self.bank) if r['identity'] != exclude]
            if not eligible:
                result.append(torch.zeros((self.seq, self.hidden), device=self.device))
                continue
            sims = F.cosine_similarity(query.detach()[None, None], keys[eligible], dim=-1)
            winner = int(sims.reshape(-1).argmax())
            index = eligible[winner // self.n_agents]
            demo_agent = winner % self.n_agents
            record = self.bank[index]
            states = self._normalized(record['states'])[:-1]
            demo = torch.cat([states, self._tensor(record['semantic']),
                              self._tensor(record['rewards'])[..., None] / self.return_scale], -1).transpose(0, 1)
            context = self.model.demonstration(demo[demo_agent:demo_agent+1])[0][0]
            # Keep every retrieved historical token; zero sentinels fill shorter windows.
            context = F.pad(context, (0, 0, self.seq-context.shape[0], 0))
            result.append(context)
            count += 1
        return torch.stack(result), count

    def _policy_logits(self, local, context, phases):
        # Retrieved demonstration TOKENS precede the causal query token sequence.
        x = torch.cat([context, self.model.policy_input(local)], dim=1)
        hidden = self.model.policy_query(self.model.policy(x)[0][:, -local.shape[1]:])
        return (hidden[:, :, None] * self.model.phase(phases)).sum(-1) / math.sqrt(self.hidden)

    def learn(self, episodes):
        records = self._batch_records(episodes)
        stages = max(1, int(_get(self.config, 'embedding_updates', 100)))
        stage = 0 if self.steps < stages else (1 if self.steps < 2 * stages else 2)
        loss, retrieval_count, gaussian_nll = 0, 0, 0.
        for record in records:
            if stage == 2:
                # Sample a causal decision prefix so every offline action can be a label.
                end = int(self.rng.integers(1, len(record['actions']) + 1))
                record = {key: (value[:end+1] if key == 'states' else value[:end])
                          if isinstance(value, np.ndarray) else value for key, value in record.items()}
            states, sem, local, central = self._inputs(record)
            if stage == 0:
                encoded = self.model.central(central)[0]
                target = torch.cat([states[1:], sem, self._tensor(record['rewards'])[..., None] / self.return_scale], -1).transpose(0, 1)
                reconstructed = self.model.central_decoder(encoded)
                logvar = self.model.central_logvar(encoded).clamp(-8, 4)
                # Source CEM reconstructs a Gaussian next observation (not a latent VAE).
                nll = F.gaussian_nll_loss(reconstructed[..., :STATE_DIM], target[..., :STATE_DIM], logvar.exp())
                gaussian_nll = gaussian_nll + float(nll.detach())
                loss = loss + nll + F.mse_loss(reconstructed[..., STATE_DIM:], target[..., STATE_DIM:])
            elif stage == 1:
                with torch.no_grad():
                    target = self.model.central(central)[0]
                loss = loss + F.mse_loss(self.model.local(local)[0], target)
            else:
                with torch.no_grad():
                    query = self.model.local(local)[0][:, -1]
                context, count = self._retrieve(query, record['identity'])
                retrieval_count += count
                phases = self._tensor(record['phases']).transpose(0, 1)
                logits = self._policy_logits(local, context, phases)
                valid = self._tensor(record['valid'], torch.bool).transpose(0, 1)
                logits = logits.masked_fill(~valid, -1e9)
                actions = self._tensor(record['actions'], torch.long).transpose(0, 1)
                # Retrieval uses this causal prefix; only its final action is a label.
                loss = loss + F.cross_entropy(logits[:, -1], actions[:, -1])
        loss = loss / len(records)
        self.model.zero_grad(set_to_none=True)
        loss.backward()
        key = ('central', 'alignment', 'policy')[stage]
        params = [p for group in self.optimizers[key].param_groups for p in group['params']]
        grad = _norm_grad(params)
        variance_grad = _norm_grad(self.model.central_logvar.parameters()) if stage == 0 else 0.
        nn.utils.clip_grad_norm_(params, 10)
        self.optimizers[key].step()
        self.steps += 1
        if stage == 0:
            self._invalidate_cache()
        return dict(loss=float(loss.detach()), stage=stage, bank_size=len(self.bank),
                    central_loss=float(loss.detach()) if stage == 0 else 0.,
                    central_gaussian_nll=gaussian_nll / len(records), central_variance_grad_norm=variance_grad,
                    alignment_loss=float(loss.detach()) if stage == 1 else 0.,
                    policy_loss=float(loss.detach()) if stage == 2 else 0.,
                    central_grad_norm=grad if stage == 0 else 0.,
                    alignment_grad_norm=grad if stage == 1 else 0.,
                    policy_grad_norm=grad if stage == 2 else 0.,
                    retrieval_count=retrieval_count, retrieval_self_matches=0)

    @torch.no_grad()
    def act(self, frame, memory=None, epsilon=0., evaluate=False):
        states, phases, valid = _geometry(frame)
        self._ensure_model(len(states))
        prev_sem = np.zeros((len(states), PHASE_DIM), np.float32) if memory is None else memory['previous_semantic']
        token = np.concatenate([self._normalized(states).cpu().numpy(), prev_sem], -1)
        history = token[None] if memory is None else np.concatenate([memory['history'], token[None]], 0)[-self.seq:]
        local = self._tensor(history).transpose(0, 1)
        query = self.model.local(local)[0][:, -1]
        context, count = self._retrieve(query, None if memory is None else memory.get('episode_id'))
        logits = self._policy_logits(local, context, self._tensor(phases)[:, None].expand(-1, local.shape[1], -1, -1))[:, -1]
        logits = logits.masked_fill(~self._tensor(valid, torch.bool), -1e9)
        actions = self._choose(logits, valid, epsilon, evaluate)
        new_memory = dict(history=history.copy(), previous_semantic=phases[np.arange(len(states)), actions].copy())
        self.rollout_memory = copy.deepcopy(new_memory)
        return actions, new_memory, dict(retrieval_count=count, bank_size=len(self.bank), stage=min(2, self.steps // max(1, int(_get(self.config, 'embedding_updates', 100)))))


class _Factor(nn.Module):
    def __init__(self, horizon, h, steps):
        super().__init__()
        self.time = nn.Embedding(steps, h)
        self.input = nn.Linear(STATE_DIM + 1 + h, h)
        self.temporal = nn.GRU(h, h, batch_first=True)
        self.output = nn.Linear(h, STATE_DIM)

    def forward(self, x, time, returns):
        n, length, _ = x.shape
        t = self.time(time)[:, None].expand(-1, length, -1)
        r = returns[:, None].expand(-1, length, -1)
        h = F.silu(self.input(torch.cat([x, r, t], -1)))
        return self.output(self.temporal(h)[0])


class _DoF(nn.Module):
    def __init__(self, n, horizon, h, steps):
        super().__init__()
        self.factors = nn.ModuleList([_Factor(horizon, h, steps) for _ in range(n)])
        self.data_logits = nn.Parameter(torch.linspace(-.05, .05, n))
        self.inverse = nn.Sequential(nn.Linear(STATE_DIM * 2, h), nn.SiLU(), nn.Linear(h, h))
        self.phase = nn.Sequential(nn.Linear(PHASE_DIM, h), nn.Tanh(), nn.Linear(h, h))
        self.forward_model = nn.Sequential(nn.Linear(STATE_DIM + PHASE_DIM, h), nn.SiLU(), nn.Linear(h, STATE_DIM))


class DoFLearner(_Offline):
    def __init__(self, spec, config, device='cpu'):
        self.horizon = max(2, int(_get(config, 'diffusion_horizon', 4)))
        self.diffusion_steps = int(_get(config, 'diffusion_steps', 8))
        if self.diffusion_steps < 2:
            raise ValueError('Diffusion needs at least two noise levels')
        super().__init__(spec, config, device)
        # Cosine cumulative alpha schedule, as the reference squaredcos DDPM.
        t = torch.linspace(0, 1, self.diffusion_steps + 1, device=self.device)
        cumulative = torch.cos((t + .008) / 1.008 * math.pi / 2).square()
        cumulative = cumulative / cumulative[0]
        self.beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(.0001, .999)
        self.alpha = 1 - self.beta
        self.alpha_bar = self.alpha.cumprod(0)

    def _build(self, n):
        return _DoF(n, self.horizon, self.hidden, self.diffusion_steps)

    def _make_optimizers(self):
        self.optimizers = dict(joint=torch.optim.Adam(self.model.parameters(), lr=float(_get(self.config, 'lr', 3e-4))))

    def factor_data(self, x):
        weights = self.model.data_logits.softmax(0) * self.n_agents
        return x * weights[None, None, :, None]

    def predict_noise(self, x, time, returns):
        # Concat f: independent diagonal Gaussian factors, no agent mixing.
        return torch.stack([factor(x[:, :, i], time, returns[:, i])
                            for i, factor in enumerate(self.model.factors)], 2)

    def _inverse(self, current, following, phases):
        query = self.model.inverse(torch.cat([current, following], -1))
        return (query[..., None, :] * self.model.phase(phases)).sum(-1) / math.sqrt(self.hidden)

    def learn(self, episodes):
        records = self._batch_records(episodes)
        dloss, iloss, floss, hloss = 0, 0, 0, 0
        for record in records:
            states = self._normalized(record['states'])
            length = len(states) - 1
            start = int(self.rng.integers(length))
            window = states[start:min(start + self.horizon, len(states))]
            actual = len(window)
            if actual < self.horizon:
                window = torch.cat([window, window[-1:].expand(self.horizon-actual, -1, -1)], 0)
            clean = window[None]
            time = torch.randint(self.diffusion_steps, (1,), generator=self.generator, device='cpu').to(self.device)
            noise = torch.randn(clean.shape, generator=self.generator, device='cpu').to(self.device)
            abar = self.alpha_bar[time].view(-1, 1, 1, 1)
            noisy = abar.sqrt() * clean + (1 - abar).sqrt() * noise
            # Hard condition only the observed first state; future slots remain noisy.
            noisy[:, 0] = clean[:, 0]
            returns = self._tensor(record['rtg'][start])[None, :, None] / self.return_scale
            if self.rng.random() < float(_get(self.config, 'return_dropout', .15)):
                returns = torch.zeros_like(returns)
            predicted = self.predict_noise(noisy, time, returns)
            # Learned WConcat h couples positive per-agent scales through a simplex.
            reconstructed = (noisy - (1-abar).sqrt() * predicted) / abar.sqrt()
            factored = self.factor_data(reconstructed)
            hloss = hloss + abar.mean() * F.mse_loss(factored[:, 1:actual], clean[:, 1:actual])
            dloss = dloss + F.mse_loss(predicted[:, 1:actual], noise[:, 1:actual])
            phases = self._tensor(record['phases'])
            logits = self._inverse(states[:-1], states[1:], phases)
            logits = logits.masked_fill(~self._tensor(record['valid'], torch.bool), -1e9)
            iloss = iloss + F.cross_entropy(logits.reshape(-1, logits.shape[-1]), self._tensor(record['actions'], torch.long).reshape(-1))
            forward = self.model.forward_model(torch.cat([states[:-1], self._tensor(record['semantic'])], -1))
            floss = floss + F.mse_loss(forward, states[1:])
        dloss, iloss, floss, hloss = [l / len(records) for l in (dloss, iloss, floss, hloss)]
        loss = dloss + iloss + float(_get(self.config, 'forward_loss_weight', .1)) * floss + float(_get(self.config, 'data_factor_loss_weight', .25)) * hloss
        self.model.zero_grad(set_to_none=True)
        loss.backward()
        dg = _norm_grad(self.model.factors.parameters())
        ig = _norm_grad(self.model.inverse.parameters())
        hg = _norm_grad([self.model.data_logits])
        nn.utils.clip_grad_norm_(self.model.parameters(), 10)
        self.optimizers['joint'].step()
        self.steps += 1
        return dict(loss=float(loss.detach()), diffusion_loss=float(dloss.detach()),
                    inverse_loss=float(iloss.detach()), forward_loss=float(floss.detach()),
                    diffusion_grad_norm=dg, inverse_grad_norm=ig, data_factor_loss=float(hloss.detach()), data_factor_grad_norm=hg, bank_size=len(self.bank),
                    stage=0, noise_factors=self.n_agents)

    @torch.no_grad()
    def act(self, frame, memory=None, epsilon=0., evaluate=False):
        states, phases, valid = _geometry(frame)
        self._ensure_model(len(states))
        current = self._normalized(states)
        shape = (1, self.horizon, len(states), STATE_DIM)
        # Seed once at evaluation entry via reset_sampling_seed, then advance normally.
        generator = self.generator
        x = torch.randn(shape, generator=generator, device='cpu').to(self.device)
        goal = _get(self.config, 'target_return', None)
        goal = self.empirical_target_return if goal is None else float(goal)
        returns = torch.full((1, len(states), 1), goal, device=self.device)
        guidance = float(_get(self.config, 'guidance_scale', 1.2))
        for k in reversed(range(self.diffusion_steps)):
            x[:, 0] = current
            time = torch.full((1,), k, dtype=torch.long, device=self.device)
            conditional = self.predict_noise(x, time, returns)
            unconditional = self.predict_noise(x, time, torch.zeros_like(returns))
            prediction = unconditional + guidance * (conditional - unconditional)
            mean = (x - self.beta[k] / (1-self.alpha_bar[k]).sqrt() * prediction) / self.alpha[k].sqrt()
            if k > 0:
                variance = self.beta[k] * (1-self.alpha_bar[k-1]) / (1-self.alpha_bar[k])
                mean = mean + variance.sqrt() * torch.randn(shape, generator=generator, device='cpu').to(self.device)
            x = mean.clamp(-10, 10)
        x = self.factor_data(x)
        x[:, 0] = current
        following = x[0, 1]
        logits = self._inverse(current, following, self._tensor(phases))
        logits = logits.masked_fill(~self._tensor(valid, torch.bool), -1e9)
        actions = self._choose(logits, valid, epsilon, evaluate)
        semantic = self._tensor(phases[np.arange(len(states)), actions])
        realized = self.model.forward_model(torch.cat([current, semantic], -1))
        error = float(F.mse_loss(realized, following))
        executed = 0. if memory is None else float(F.mse_loss(self._tensor(memory['predicted_next']), current))
        new_memory = dict(predicted_next=realized.cpu().numpy().copy(), planned_next=following.cpu().numpy().copy(), actions=actions.copy())
        self.rollout_memory = copy.deepcopy(new_memory)
        return actions, new_memory, dict(denoising_steps=self.diffusion_steps,
                                        planned_realizability_error=error,
                                        executed_prediction_error=executed,
                                        predicted_next_error_available=int(memory is not None),
                                        target_return=float(returns[0, 0, 0]), noise_factors=len(states))

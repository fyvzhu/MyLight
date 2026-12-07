"""Test-only Traffic Sable: multi-scale retention and causal joint-action PPO.

Independent PyTorch traffic adaptation of the ideas in Mava's rec_sable,
retention.py and sable_network.py; see SABLE.md for deliberate differences.
No production Unicorn model or simulator imports occur here.
"""
import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def _get(config, key, default):
    return config.get(key, default) if isinstance(config, dict) else getattr(config, key, default)


def gae(rewards, values, terminated, gamma=.99, lam=.95):
    """Time limits bootstrap; a true terminal cuts both TD and GAE recurrence."""
    advantages = torch.zeros_like(rewards)
    carry = rewards.new_zeros(())
    for t in reversed(range(len(rewards))):
        continuation = 1. - float(terminated[t])
        delta = rewards[t] + gamma * values[t+1] * continuation - values[t]
        carry = delta + gamma * lam * continuation * carry
        advantages[t] = carry
    return advantages, advantages + values[:-1]


def ppo_actor_loss(new_conditional_logprob, old_conditional_logprob, advantages,
                   clip=.2, mode='conditional'):
    """Mava discrete Sable clips per-agent conditionals by default.

    Team advantages broadcast to agents. Joint clipping remains an explicit
    control; its product ratio can become very sharp for large traffic grids.
    """
    difference = new_conditional_logprob-old_conditional_logprob
    if mode == 'conditional':
        ratio = difference.clamp(-30, 30).exp()
        advantage = advantages[:, None]
    elif mode == 'joint':
        ratio = difference.sum(-1).clamp(-30, 30).exp()
        advantage = advantages
    else:
        raise ValueError('clip_mode must be conditional or joint')
    return -torch.minimum(ratio*advantage,
                          ratio.clamp(1-clip, 1+clip)*advantage).mean()


class Retention(nn.Module):
    """Matrix-state retention, with independent exponential time scales per head."""
    def __init__(self, hidden, heads):
        super().__init__()
        self.heads, self.dim = heads, hidden // heads
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.k = nn.Linear(hidden, hidden, bias=False)
        self.v = nn.Linear(hidden, hidden, bias=False)
        self.gate = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, hidden, bias=False)
        self.norm = nn.LayerNorm(self.dim)
        self.register_buffer('decay', 1. - torch.exp(torch.linspace(math.log(1/32), math.log(1/512), heads)))

    def empty(self, x):
        return x.new_zeros(self.heads, self.dim, self.dim)

    def project(self, layer, x):
        return layer(x).reshape(*x.shape[:-1], self.heads, self.dim)

    def add(self, memory, token):
        k, v = self.project(self.k, token), self.project(self.v, token)
        return memory + torch.einsum('...hd,...he->...hde', k, v) / math.sqrt(self.dim)

    def read(self, query, memory):
        q = self.project(self.q, query)
        output = torch.einsum('...hd,hde->...he', q, memory)
        output = self.norm(output).flatten(-2)
        return self.out(F.silu(self.gate(query)) * output)

    def encode(self, tokens, memory):
        k, v = self.project(self.k, tokens), self.project(self.v, tokens)
        # Every agent observes the complete current joint observation. A mean
        # avoids state magnitude depending on road intersection count.
        memory = memory * self.decay[:, None, None] + torch.einsum('nhd,nhe->hde', k, v) / (len(tokens) * math.sqrt(self.dim))
        return self.read(tokens, memory), memory


class TrafficSable(nn.Module):
    def __init__(self, hidden=64, heads=4):
        super().__init__()
        if hidden % heads or hidden // heads < 2:
            raise ValueError('hidden_dim must be divisible by heads with head dimension >=2')
        self.movement_embedding = nn.Sequential(nn.Linear(8, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.context_embedding = nn.Linear(4, hidden)
        self.neighbor_embedding = nn.Linear(hidden, hidden, bias=False)
        self.encoder_retention = Retention(hidden, heads)
        self.encoder_norm = nn.LayerNorm(hidden)
        self.encoder_ff = nn.Sequential(nn.Linear(hidden, hidden*2), nn.GELU(), nn.Linear(hidden*2, hidden))
        self.action_embedding = nn.Linear(hidden, hidden, bias=False)
        self.decoder_retention = Retention(hidden, heads)
        self.decoder_norm = nn.LayerNorm(hidden)
        self.decoder_query = nn.Linear(hidden, hidden)
        self.phase_key = nn.Linear(hidden, hidden)
        self.value_head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.bos = nn.Parameter(torch.randn(hidden) * .02)
        self.hidden = hidden

    def encode(self, frame, memory):
        moves = self.movement_embedding(frame['obs'])
        mask = frame['move_valid'].to(moves.dtype)
        pooled = (moves * mask[..., None]).sum(1) / mask.sum(1).clamp_min(1)[:, None]
        neighbors = frame['adj'].clamp_min(0)
        neighbors = neighbors / neighbors.sum(-1, keepdim=True).clamp_min(1)
        tokens = pooled + self.context_embedding(frame['context']) + self.neighbor_embedding(neighbors @ pooled)
        old = self.encoder_retention.empty(tokens) if memory is None else memory['encoder']
        retained, enc = self.encoder_retention.encode(tokens, old)
        rep = self.encoder_norm(tokens + retained)
        rep = self.encoder_norm(rep + self.encoder_ff(rep))
        weights = frame['phase'] * mask[:, None, :]
        phase = torch.einsum('nam,nmh->nah', weights, moves) / weights.sum(-1).clamp_min(1)[..., None]
        value = self.value_head(rep).mean()
        return rep, phase, value, enc

    def forward(self, frame, memory=None, actions=None, epsilon=0., evaluate=False, generator=None):
        rep, phases, value, enc = self.encode(frame, memory)
        state = self.decoder_retention.empty(rep) if memory is None else memory['decoder']
        state = state * self.decoder_retention.decay[:, None, None]
        state = self.decoder_retention.add(state, self.bos)
        chosen, logprobs, entropies, logits = [], [], [], []
        for i in range(len(rep)):
            # Query includes this agent's observation and strictly earlier
            # chosen movement embeddings. No current/future action is visible.
            decoded = self.decoder_norm(rep[i] + self.decoder_retention.read(rep[i], state))
            scores = (self.phase_key(phases[i]) * self.decoder_query(decoded)).sum(-1) / math.sqrt(self.hidden)
            scores = scores.masked_fill(~frame['valid'][i], -1e9)
            probs = scores.softmax(-1)
            legal = frame['valid'][i].to(probs.dtype)
            probs = (1.-epsilon) * probs + epsilon * legal / legal.sum()
            if actions is not None:
                action = actions[i]
            elif evaluate:
                action = probs.argmax()
            else:
                action = torch.multinomial(probs.detach().cpu(), 1, generator=generator).squeeze(0).to(probs.device)
            chosen.append(action)
            logprobs.append(probs[action].clamp_min(1e-30).log())
            entropies.append(-(probs * probs.clamp_min(1e-30).log()).sum())
            logits.append(scores)
            # The selected phase is represented by its actual active movements,
            # never by an arbitrary phase integer shared across intersections.
            token = self.action_embedding(phases[i, action]) + rep[i]
            state = self.decoder_retention.add(state, token)
        lp, ent = torch.stack(logprobs), torch.stack(entropies)
        return dict(actions=torch.stack(chosen), conditional_logprob=lp,
                    joint_logprob=lp.sum(), conditional_entropy=ent,
                    joint_entropy=ent.sum(), logits=torch.stack(logits), value=value,
                    memory=dict(encoder=enc, decoder=state,
                                step=1 if memory is None else memory['step']+1))


class Learner:
    offline = False

    def __init__(self, spec, config, device='cpu'):
        self.spec, self.config, self.device = spec, copy.deepcopy(config), torch.device(device)
        hidden = int(_get(config, 'hidden_dim', _get(config, 'hidden', 64)))
        heads = int(_get(config, 'heads', 4))
        seed = int(_get(config, 'seed', 0))
        # Parameter initialization must not alter other learners' RNG streams.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.model = TrafficSable(hidden, heads).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(_get(config, 'learning_rate', _get(config, 'lr', 3e-4))))
        self.generator = torch.Generator(device='cpu').manual_seed(seed+1)
        self.updates = self.policy_version = self.act_steps = 0
        self.last_memory = None

    def _frame(self, frame):
        output = {k: torch.as_tensor(frame[k], device=self.device, dtype=torch.bool if k in ('valid', 'move_valid') else torch.float32)
                  for k in ('obs', 'phase', 'valid', 'move_valid', 'adj', 'context')}
        if not output['valid'].any(-1).all():
            raise ValueError('each agent must have at least one legal action')
        if not all(torch.isfinite(v).all() for v in output.values()):
            raise ValueError('nonfinite traffic frame')
        return output

    def _memory(self, memory):
        if memory is None:
            return None
        return {k: int(v) if k == 'step' else torch.as_tensor(v, device=self.device, dtype=torch.float32) for k, v in memory.items()}

    @staticmethod
    def _export_memory(memory):
        return {k: int(v) if k == 'step' else v.detach().cpu().numpy().copy() for k, v in memory.items()}

    def evaluate_actions(self, frame, actions, memory=None, epsilon=0.):
        f = self._frame(frame)
        actions = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        if actions.shape != f['valid'].shape[:1] or ((actions < 0) | (actions >= f['valid'].shape[1])).any():
            raise ValueError('invalid action shape or index')
        if not f['valid'][torch.arange(len(actions), device=self.device), actions].all():
            raise ValueError('action is not legal')
        return self.model(f, self._memory(memory), actions=actions, epsilon=epsilon)

    @torch.no_grad()
    def act(self, frame, memory=None, epsilon=0., evaluate=False):
        if not 0. <= epsilon <= 1.:
            raise ValueError('epsilon must lie in [0,1]')
        if evaluate:
            epsilon = 0.
        result = self.model(self._frame(frame), self._memory(memory), epsilon=epsilon,
                            evaluate=evaluate and bool(_get(self.config, 'deterministic_eval', False)), generator=self.generator)
        exported = self._export_memory(result['memory'])
        self.last_memory = copy.deepcopy(exported)
        self.act_steps += 1
        info = {k: float(result[k]) for k in ('joint_logprob', 'joint_entropy', 'value')}
        info.update(conditional_logprob=result['conditional_logprob'].cpu().tolist(),
                    conditional_entropy=result['conditional_entropy'].cpu().tolist(),
                    epsilon=float(epsilon), policy_version=self.policy_version,
                    memory_step=0 if memory is None else int(memory['step']))
        return result['actions'].cpu().numpy(), exported, info

    def _prepare(self, episode):
        frames, infos = episode['frames'], episode['infos']
        length = len(episode['actions'])
        if length < 1 or len(frames) != length+1 or any(len(episode[k]) != length for k in ('infos', 'rewards', 'terminated', 'dt')):
            raise ValueError('complete episode needs T+1 frames and T transition fields')
        for t, info in enumerate(infos):
            if any(k not in info for k in ('conditional_logprob', 'value', 'epsilon', 'policy_version', 'memory_step')):
                raise ValueError('missing rollout logprob/value/recurrent metadata')
            if info['policy_version'] != self.policy_version:
                raise ValueError('stale on-policy episode')
            if info['memory_step'] != t:
                raise ValueError('rollout must start at an episode boundary and preserve memory')
        if any(bool(v) for v in episode['terminated'][:-1]):
            raise ValueError('episode contains an internal terminal boundary')
        with torch.no_grad():
            memory = None
            for t in range(length):
                replay = self.evaluate_actions(frames[t], episode['actions'][t], memory, infos[t]['epsilon'])
                memory = replay['memory']
            _, _, bootstrap, _ = self.model.encode(self._frame(frames[-1]), memory)
            values = torch.tensor([i['value'] for i in infos] + [float(bootstrap)], device=self.device)
            rewards = torch.tensor([float(np.asarray(r).mean()) for r in episode['rewards']], device=self.device)
            # Explicit team mean rewards and one team value; discount per decision,
            # optionally adjusted for variable dt relative to reference_dt.
            reference_dt = _get(self.config, 'reference_dt', 15.)
            gamma = float(_get(self.config, 'gamma', .99))
            if reference_dt is None:
                adv, targets = gae(rewards, values, episode['terminated'], gamma, float(_get(self.config, 'gae_lambda', .95)))
            else:
                adv = torch.zeros_like(rewards)
                carry = rewards.new_zeros(())
                for t in reversed(range(length)):
                    discount = gamma ** (float(episode['dt'][t]) / float(reference_dt))
                    cont = 1.-float(episode['terminated'][t])
                    carry = rewards[t] + discount * values[t+1]*cont-values[t] + discount*float(_get(self.config, 'gae_lambda', .95))*cont*carry
                    adv[t] = carry
                targets = adv+values[:-1]
        old_lp = torch.tensor([sum(i['conditional_logprob']) for i in infos], device=self.device)
        return adv, targets, values[:-1], old_lp

    def learn(self, episodes):
        if not episodes:
            raise ValueError('at least one complete on-policy episode is required')
        prepared = [self._prepare(ep) for ep in episodes]
        all_adv = torch.cat([p[0] for p in prepared])
        mean, std = all_adv.mean(), all_adv.std(unbiased=False).clamp_min(1e-8)
        total_steps = len(all_adv)
        epochs = int(_get(self.config, 'ppo_epochs', _get(self.config, 'epochs', 4)))
        chunk = int(_get(self.config, 'chunk_length', 16))
        if epochs < 1 or chunk < 1:
            raise ValueError('epochs and chunk_length must be positive')
        clip = float(_get(self.config, 'clip_ratio', _get(self.config, 'clip_eps', .2)))
        clip_mode = _get(self.config, 'clip_mode', 'conditional')
        metrics, initial_ratio = {}, 0.
        observations = 0
        for epoch in range(epochs):
            self.optimizer.zero_grad(set_to_none=True)
            epoch_metrics = {}
            for ep, (adv, targets, old_value, old_lp) in zip(episodes, prepared):
                normalized = (adv-mean)/std
                memory = None
                for start in range(0, len(adv), chunk):
                    rows = []
                    for t in range(start, min(start+chunk, len(adv))):
                        result = self.evaluate_actions(ep['frames'][t], ep['actions'][t], memory, ep['infos'][t]['epsilon'])
                        memory = result['memory']
                        rows.append(result)
                    stop = start+len(rows)
                    lp = torch.stack([r['joint_logprob'] for r in rows])
                    entropy = torch.stack([r['joint_entropy'] for r in rows])
                    value = torch.stack([r['value'] for r in rows])
                    logratio = lp-old_lp[start:stop]
                    conditional_lp = torch.stack([r['conditional_logprob'] for r in rows])
                    old_conditional_lp = torch.tensor([info['conditional_logprob'] for info in ep['infos'][start:stop]], device=self.device)
                    conditional_ratio = (conditional_lp-old_conditional_lp).clamp(-30, 30).exp()
                    ratio = logratio.clamp(-30, 30).exp()
                    if epoch == 0:
                        initial_ratio += float(ratio.detach().mean())*len(rows)/total_steps
                    actor = ppo_actor_loss(conditional_lp, old_conditional_lp, normalized[start:stop], clip, mode=clip_mode)
                    clipped_value = old_value[start:stop]+(value-old_value[start:stop]).clamp(-clip, clip)
                    value_loss = .5*torch.maximum((value-targets[start:stop]).square(), (clipped_value-targets[start:stop]).square()).mean()
                    loss = actor + float(_get(self.config, 'value_coef', _get(self.config, 'vf_coef', .5)))*value_loss - float(_get(self.config, 'entropy_coef', .01))*(entropy.mean()/conditional_lp.shape[-1])
                    if not torch.isfinite(loss):
                        raise FloatingPointError('nonfinite Sable PPO loss')
                    (loss * (len(rows)/total_steps)).backward()
                    # Truncated BPTT cuts autograd only: numerical recurrent
                    # memory carries continuously across every chunk boundary.
                    memory = {k: v if k == 'step' else v.detach() for k, v in memory.items()}
                    row_metrics = dict(loss=loss, actor_loss=actor, value_loss=value_loss,
                                       joint_entropy=entropy.mean(), conditional_entropy=entropy.mean()/len(ep['actions'][0]),
                                       joint_logprob=lp.mean(), conditional_logprob=lp.mean()/len(ep['actions'][0]),
                                       ratio=ratio.mean(), conditional_ratio=conditional_ratio.mean(),
                                       conditional_clip_fraction=((conditional_ratio-1).abs()>clip).float().mean(), clip_fraction=((ratio-1).abs()>clip).float().mean(),
                                       approx_kl=((ratio-1)-logratio).mean(), value=value.mean(),
                                       memory_norm=sum(v.norm() for k,v in memory.items() if k != 'step'))
                    for k,v in row_metrics.items():
                        epoch_metrics[k] = epoch_metrics.get(k, 0.) + float(v.detach())*len(rows)/total_steps
                    observations += len(rows)
            norm = nn.utils.clip_grad_norm_(self.model.parameters(), float(_get(self.config, 'max_grad_norm', _get(self.config, 'grad_clip', .5))))
            if not torch.isfinite(norm):
                self.optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError('nonfinite Sable gradient')
            self.optimizer.step()
            self.updates += 1
            metrics = epoch_metrics
            metrics['grad_norm'] = float(norm)
        self.policy_version += 1
        metrics.update(clip_mode_joint=float(clip_mode == 'joint'), initial_ratio=initial_ratio, updates=float(self.updates), policy_version=float(self.policy_version),
                       rollout_steps=float(total_steps), trained_steps=float(observations),
                       chunk_length=float(chunk), team_reward=float(np.mean([np.asarray(r).mean() for ep in episodes for r in ep['rewards']])))
        return metrics

    def state_dict(self):
        return copy.deepcopy(dict(format_version=1, model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                                  config=self.config, updates=self.updates, policy_version=self.policy_version,
                                  act_steps=self.act_steps, generator_state=self.generator.get_state(), last_memory=self.last_memory))

    def load_state_dict(self, state):
        if state.get('format_version') != 1:
            raise ValueError('unsupported Sable checkpoint version')
        if state['config'] != self.config:
            raise ValueError('Sable checkpoint config differs')
        self.model.load_state_dict(state['model'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.updates, self.policy_version, self.act_steps = state['updates'], state['policy_version'], state['act_steps']
        self.generator.set_state(state['generator_state'].cpu())
        self.last_memory = copy.deepcopy(state['last_memory'])

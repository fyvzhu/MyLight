"""Actor-only phase-conditioned ISR auxiliary learning; native KL/PPO are untouched.

This is a JEPA/successor-feature-inspired adaptation, not full TD-JEPA or DreamerV3.
The target is the next observed state + next executed behaviour-policy action.
"""
import ast
import copy
import inspect
import math
import textwrap

import torch
from torch import nn
from torch.nn import functional as F


def select_phase(value, actions):
    if value.shape[:-2] != actions.shape:
        raise ValueError('Phase/action layout mismatch')
    return value.gather(-2, actions.long()[..., None, None].expand(
        *actions.shape, 1, value.shape[-1])).squeeze(-2)


def selected_mu(actor, obs, phase, attrs, actions, detach_normalization=True):
    """Same deterministic ISR computation, only for executed phases.

    LayerNorm is shared with UTR in Unicorn. Detach HERE so this auxiliary branch
    cannot directly change UTR's normalization. Main native losses still train it.
    """
    flat = actor.normalization(obs.reshape(*actions.shape, -1))
    if detach_normalization:
        flat = flat.detach()
    phase = select_phase(phase, actions)
    attrs = select_phase(attrs, actions)
    return actor.linear_mean(actor.linear_vae(torch.cat((flat, attrs, phase), -1)))


def validate_sequence(obs, next_obs, phase, attrs, mask, actions):
    if len(actions) < 2 or actions.ndim != 2 or actions.shape != obs.shape[:2]:
        raise ValueError('Need complete [time, Worker*junction] sequences, not shuffled transitions')
    if next_obs.shape != obs.shape or not torch.equal(next_obs[:-1], obs[1:]):
        raise ValueError('Next state is not the adjacent state in this episode/Worker/junction')
    if phase.shape[:3] != mask.shape or attrs.shape[:3] != mask.shape:
        raise ValueError('Phase attributes/masks are misaligned')
    if actions.min() < 0 or actions.max() >= mask.shape[-1]:
        raise ValueError('Executed action outside padded phase range')
    if (mask.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1) != 0).any():
        raise ValueError('Executed action selects an invalid masked phase')


def reference_kl(mu, logvar, reference_count, alpha=1., free_nats=0.):
    """Diagnostic only. Not used in the training objective of this first study."""
    k = -.5 * (1 + logvar - mu.square() - logvar.exp()).sum(-1)
    return alpha * reference_count * k.clamp_min(free_nats).mean()


def vector_grads(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                      for p, g in zip(params, grads)]).detach()


def representation_stats(mu, logvar=None):
    with torch.no_grad():
        x = mu.detach().float().reshape(-1, mu.shape[-1])
        centered = x - x.mean(0)
        cov = centered.T @ centered / max(len(x), 1)
        eigen = torch.linalg.eigvalsh(cov).clamp_min(0)
        probability = eigen / eigen.sum().clamp_min(1e-12)
        rank = torch.exp(-(probability * probability.clamp_min(1e-12).log()).sum())
        result = dict(mu_norm=float(x.norm(dim=-1).mean()),
                      mu_temporal_std=float(mu.float().std(0, unbiased=False).mean()),
                      mu_effective_rank=float(rank), mu_variance=float(x.var(0, unbiased=False).mean()))
        if logvar is not None:
            kl = (-.5 * (1 + logvar.detach().double() - mu.detach().double().square()
                          - logvar.detach().double().exp()).sum(-1)).reshape(-1)
            for q in (.1, .25, .5, .9):
                result[f'kl_p{int(q*100)}'] = float(torch.quantile(kl, q))
            result.update(kl_mean=float(kl.mean()), posterior_std=float((.5*logvar).exp().mean()))
        return result


class TargetISR(nn.Module):
    def __init__(self, actor):
        super().__init__()
        for name in ('normalization', 'linear_vae', 'linear_mean'):
            setattr(self, name, copy.deepcopy(getattr(actor, name)))


class Auxiliary:
    """Plain object: helper weights are NOT registered in the policy state_dict."""
    def __init__(self, actor, method, config):
        self.actor, self.method, self.config = actor, method, dict(config)
        self.active = method != 'baseline'
        self.coefficient = None
        self.completed_updates, self.epoch = 0, 0
        self.last, self.batch = {}, None
        self.gamma = config['td_discount'] if method == 'isr_td' else 0.
        if self.active:
            d = actor.vae_hidden_dim
            if d != config['latent_dim']:
                raise ValueError('Preserve original ISR dimension in this study')
            # Do not consume the native policy/rollout RNG stream.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(config['initialization_seed'])
                self.projector = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d))
                self.predictor = nn.Sequential(nn.Linear(d + actor.flat_phase_vec_dim, 64),
                                               nn.SiLU(), nn.Linear(64, d))
            self.target_isr = TargetISR(actor)
            self.target_projector = copy.deepcopy(self.projector)
            self.target_predictor = copy.deepcopy(self.predictor)
            for module in self.targets():
                module.requires_grad_(False).eval()
            self.optimizer = torch.optim.Adam(self.head_parameters(), lr=config['learning_rate'])

    def targets(self):
        return (self.target_isr, self.target_projector, self.target_predictor)

    def head_parameters(self):
        return list(self.projector.parameters()) + list(self.predictor.parameters())

    def isr_parameters(self):
        return list(self.actor.linear_vae.parameters()) + list(self.actor.linear_mean.parameters())

    def to(self, device):
        if self.active:
            for module in (self.projector, self.predictor, *self.targets()):
                module.to(device)
        return self

    def begin(self, buffers, device):
        self.epoch = 0
        self.batch = [x.to(device) for x in buffers[:8]]
        obs, actions, _, mask, phase, attrs, next_obs, _ = self.batch
        validate_sequence(obs, next_obs, phase, attrs, mask, actions)

    def prediction_loss(self):
        obs, actions, _, mask, phase, attrs, next_obs, _ = self.batch
        mu = selected_mu(self.actor, obs[:-1], phase[:-1], attrs[:-1], actions[:-1])
        u = self.projector(mu)
        prediction = self.predictor(torch.cat((u, select_phase(phase[:-1], actions[:-1])), -1))
        with torch.no_grad():
            next_mu = selected_mu(self.target_isr, next_obs[:-1], phase[1:], attrs[1:], actions[1:])
            next_u = self.target_projector(next_mu)
            target_future = self.target_predictor(torch.cat((next_u, select_phase(phase[1:], actions[1:])), -1))
            target = (1-self.gamma)*next_u + self.gamma*target_future
        return F.mse_loss(prediction, target)

    def add(self, base, policy, vae, contrastive, mu, logvar):
        diagnostic = self.epoch == 0 and (self.completed_updates < 10 or (self.completed_updates+1) % 50 == 0)
        params = self.isr_parameters()
        if diagnostic:
            self.last = representation_stats(mu, logvar)
            gradients = vector_grads(base, params)
            self.last['base_isr_grad_norm'] = float(gradients.norm())
            for name, loss in (('ppo', policy), ('vae', vae), ('contrastive', contrastive)):
                self.last[f'{name}_isr_grad_norm'] = float(vector_grads(loss, params).norm())
        if not self.active:
            self.epoch += 1
            return base
        self.optimizer.zero_grad()
        auxiliary = self.prediction_loss()
        if diagnostic or self.coefficient is None:
            g_base = vector_grads(base, params)
            g_aux = vector_grads(auxiliary, params)
            bnorm, anorm = float(g_base.norm()), float(g_aux.norm())
            if not all(map(math.isfinite, (bnorm, anorm))):
                raise FloatingPointError('Non-finite ISR gradient')
            if self.coefficient is None:
                if min(bnorm, anorm) <= 1e-12:
                    raise ValueError('Cannot initially calibrate a zero ISR gradient')
                lo, hi = self.config['coefficient_bounds']
                raw = self.config['initial_gradient_ratio'] * bnorm / anorm
                self.coefficient = max(lo, min(hi, raw))
                self.last.update(calibration_unclamped=raw, calibration_clamped=raw != self.coefficient)
            self.last.update(aux_isr_grad_norm=anorm,
                             aux_to_base_gradient_ratio=self.coefficient*anorm/bnorm if bnorm > 1e-12 else None,
                             gradient_cosine=float(F.cosine_similarity(g_base, g_aux, dim=0)) if min(bnorm,anorm)>1e-12 else None,
                             coefficient=self.coefficient, prediction_loss=float(auxiliary.detach()),
                             auxiliary_gamma=self.gamma)
        if not torch.isfinite(auxiliary):
            raise FloatingPointError('Non-finite ISR prediction loss')
        self.epoch += 1
        return base + self.coefficient * auxiliary

    def step(self):
        if self.active:
            norm = torch.nn.utils.clip_grad_norm_(self.head_parameters(), 10., error_if_nonfinite=True)
            self.optimizer.step()
            self.last['head_gradient_norm'] = float(norm)

    @torch.no_grad()
    def finish(self):
        if self.active:
            decay = self.config['ema_decay']
            pairs = [(getattr(self.target_isr, name), getattr(self.actor, name))
                     for name in ('normalization', 'linear_vae', 'linear_mean')]
            pairs += [(self.target_projector, self.projector), (self.target_predictor, self.predictor)]
            for target, source in pairs:
                for t, s in zip(target.parameters(), source.parameters()):
                    t.mul_(decay).add_(s, alpha=1-decay)
                for t, s in zip(target.buffers(), source.buffers()):
                    t.copy_(s)
        self.completed_updates += 1
        self.batch = None

    def state_dict(self):
        state = dict(method=self.method, config=self.config, coefficient=self.coefficient,
                     completed_updates=self.completed_updates)
        if self.active:
            for name in ('projector', 'predictor', 'target_isr', 'target_projector', 'target_predictor', 'optimizer'):
                state[name] = getattr(self, name).state_dict()
        return state

    def load_state_dict(self, state):
        if state['method'] != self.method or state['config'] != self.config:
            raise ValueError('Auxiliary checkpoint protocol mismatch')
        self.coefficient, self.completed_updates = state['coefficient'], state['completed_updates']
        if self.active:
            for name in ('projector', 'predictor', 'target_isr', 'target_projector', 'target_predictor', 'optimizer'):
                getattr(self, name).load_state_dict(state[name])


def instrument(original, helper):
    """Insert exactly two hooks; keep the native scalar PPO, KL and Critic code."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
    hits = [0, 0]
    class Insert(ast.NodeTransformer):
        def visit_Expr(self, node):
            if ast.unparse(node) == 'actor_loss.backward()':
                hits[0] += 1
                return ast.parse('actor_loss = _isr.add(actor_loss, policy_loss, '
                                 'pl_factor * vae_loss, cl_factor * a_cl_loss, mu, logvar)\n'
                                 'actor_loss.backward()').body
            if ast.unparse(node) == 'network.actor_optimizer.step()':
                hits[1] += 1
                return [node, *ast.parse('_isr.step()').body]
            return self.generic_visit(node)
    tree = Insert().visit(tree)
    if hits != [1, 1]:
        raise ValueError(f'Native PPO changed: expected two unique hook sites, found {hits}')
    scope = dict(original.__globals__, _isr=helper)
    exec(compile(ast.fix_missing_locations(tree), '<tests-only ISR hooks>', 'exec'), scope)
    return scope[tree.body[0].name]

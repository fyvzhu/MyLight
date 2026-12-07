"""Test-only scalar traffic-group value conditioning and bounded aggregation.

This is not a quantile Critic, a PopArt output transformation, or a full TOPPO
implementation. Targets supply cumulative group scales; raw predictions stay in
their original units. Positive Gram weights combine normalized squared errors.
The detached weights and global multiplier are fixed during each backward pass,
and the returned scalar is the actual weighted objective (no value correction).
Native VAE/contrastive terms belong to the caller and are not rescaled here.
"""
import math

import torch
from torch import nn


class Balancer(nn.Module):
    """Condition shared scalar value gradients for a small, fixed set of roles.

    ``cfg`` accepts ``num_groups`` (2), ``scale_floor`` (1), ``scale_ceiling``
    (1e6), and ``max_scale_ratio`` (2). The last setting bounds the shared
    parameter gradient norm relative to native MSE, before native gradient
    clipping. If the native gradient is zero, the native objective is retained.
    The scalar objective's value need not equal native MSE; both are logged.
    """

    def __init__(self, cfg=None):
        super().__init__()
        cfg = {} if cfg is None else dict(cfg)
        self.num_groups = int(cfg.get('num_groups', 2))
        self.scale_floor = float(cfg.get('scale_floor', 1.0))
        self.scale_ceiling = float(cfg.get('scale_ceiling', 1e6))
        self.max_scale_ratio = float(cfg.get('max_scale_ratio', 2.0))
        if not 1 <= self.num_groups <= 32:
            raise ValueError('num_groups must be between 1 and 32')
        if not (math.isfinite(self.scale_floor) and self.scale_floor > 0 and
                math.isfinite(self.scale_ceiling) and self.scale_ceiling >= self.scale_floor):
            raise ValueError('group scale bounds must be finite and positive')
        if not math.isfinite(self.max_scale_ratio) or self.max_scale_ratio < 1:
            raise ValueError('max_scale_ratio must be finite and at least one')
        self.register_buffer('target_count', torch.zeros(self.num_groups, dtype=torch.float64))
        self.register_buffer('target_mean', torch.zeros(self.num_groups, dtype=torch.float64))
        self.register_buffer('target_m2', torch.zeros(self.num_groups, dtype=torch.float64))
        self.stats = {}

    @torch.no_grad()
    def _update_moments(self, target, group):
        if not self.training:
            return
        for k in range(self.num_groups):
            batch = target[group == k].detach().to(self.target_mean)
            if not batch.numel():
                continue
            n = batch.numel()
            mean = batch.mean()
            m2 = (batch - mean).square().sum()
            old_n = self.target_count[k]
            total = old_n + n
            delta = mean - self.target_mean[k]
            new_mean = self.target_mean[k] + delta * (n / total)
            new_m2 = self.target_m2[k] + m2 + delta.square() * old_n * n / total
            if torch.isfinite(new_mean) and torch.isfinite(new_m2):
                self.target_count[k].copy_(total)
                self.target_mean[k].copy_(new_mean)
                self.target_m2[k].copy_(new_m2.clamp_min(0))

    def _scales(self):
        var = self.target_m2 / self.target_count.clamp_min(1)
        return var.clamp_min(0).sqrt().nan_to_num(
            nan=self.scale_floor, posinf=self.scale_ceiling,
            neginf=self.scale_floor).clamp(self.scale_floor, self.scale_ceiling)

    @staticmethod
    def _grad(loss, parameters):
        if not parameters or not loss.requires_grad:
            return tuple(None for _ in parameters)
        return torch.autograd.grad(loss, parameters, retain_graph=True,
                                   allow_unused=True)

    @staticmethod
    def _dot(left, right, device):
        result = torch.zeros((), dtype=torch.float64, device=device)
        for a, b in zip(left, right):
            if a is not None and b is not None:
                result = result + (a.detach().double() * b.detach().double()).sum()
        return result

    @staticmethod
    def _json_safe(value):
        if isinstance(value, dict):
            return {k: Balancer._json_safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [Balancer._json_safe(v) for v in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    @staticmethod
    def _weights(gram):
        """Positive log-barrier Gram aggregation with conservative fallbacks.

        Minimize .5*w'G*w - sum(log(w)), then normalize positive weights.
        Its stationarity condition balances each group's weighted influence.
        Singular, zero, or conflicting systems keep equal positive weights.
        """
        n = gram.shape[0]
        uniform = torch.full((n,), 1. / n, dtype=gram.dtype, device=gram.device)
        if not torch.isfinite(gram).all():
            return uniform, 'fallback_nonfinite_gram'
        largest = gram.diag().max()
        if largest <= 0:
            return uniform, 'fallback_zero_gram'
        g = gram / largest
        if (g < -1e-10).any():
            return uniform, 'fallback_conflicting_gram'
        try:
            eigen = torch.linalg.eigvalsh(g)
        except RuntimeError:
            return uniform, 'fallback_solver_failure'
        if eigen[0] <= 1e-10 * eigen[-1].clamp_min(1):
            return uniform, 'fallback_singular_gram'
        w = torch.ones(n, dtype=g.dtype, device=g.device)
        for _ in range(48):
            residual = g @ w - w.reciprocal()
            if residual.abs().max() < 1e-8:
                return w / w.sum(), 'solved'
            hessian = g + torch.diag(w.reciprocal().square())
            try:
                direction = torch.linalg.solve(hessian, residual)
            except RuntimeError:
                return uniform, 'fallback_solver_failure'
            objective = .5 * (w @ g @ w) - w.log().sum()
            step = 1.
            accepted = False
            for _ in range(32):
                trial = w - step * direction
                if (trial > 0).all() and torch.isfinite(trial).all():
                    trial_obj = .5 * (trial @ g @ trial) - trial.log().sum()
                    if trial_obj <= objective - 1e-4 * step * (residual @ direction):
                        w = trial
                        accepted = True
                        break
                step *= .5
            if not accepted:
                return uniform, 'fallback_solver_linesearch'
        return uniform, 'fallback_solver_iterations'

    def loss(self, values, targets, groups, parameters):
        """Return a differentiable scalar without writing parameter ``.grad``.

        Invalid/nonfinite entries are excluded from both moments and objective.
        All-invalid batches return differentiable zero. ``parameters`` should be
        the shared Critic parameters; unused auxiliary parameters are supported.
        """
        if values.ndim == 3 and values.shape[-1] == 1:
            values = values.squeeze(-1)
        if values.ndim != 2 or targets.shape != values.shape or groups.shape != values.shape:
            raise ValueError('expected values [T,N,1] or [T,N], targets/groups [T,N]')
        if not values.is_floating_point():
            raise TypeError('values must be floating point')
        if groups.dtype != torch.long:
            raise TypeError('groups must be torch.long')
        target = targets.detach().to(values)
        group = groups.to(device=values.device)
        error = values - target
        # Avoid overflow even in a mean implemented as sum / count. Entries
        # outside representable squared-error range are invalid for this loss.
        limit = math.sqrt(torch.finfo(values.dtype).max / max(values.numel(), 1)) / 4
        valid = (torch.isfinite(values) & torch.isfinite(target) & torch.isfinite(error)
                 & (error.abs() <= limit) & (group >= 0) & (group < self.num_groups))
        v, t, g = values[valid], target[valid], group[valid]
        self._update_moments(t, g)
        scales = self._scales()
        sizes = [int((g == k).sum().item()) for k in range(self.num_groups)]
        self.stats = {
            'solver_status': 'empty', 'valid_count': int(v.numel()),
            'invalid_count': int(values.numel() - v.numel()),
            'group_sizes': sizes, 'scales': scales.detach().cpu().tolist(),
            'target_counts': self.target_count.detach().cpu().tolist(),
            'target_means': self.target_mean.detach().cpu().tolist(),
            'group_losses': [None] * self.num_groups,
            'normalized_group_losses': [None] * self.num_groups,
            'target_bias': [None] * self.num_groups,
            'gradient_norms': [None] * self.num_groups,
            'gradient_cosines': [[None] * self.num_groups for _ in range(self.num_groups)],
            'weights': [0.] * self.num_groups, 'native_loss': 0., 'weighted_loss': 0.,
            'native_gradient_norm': 0., 'weighted_gradient_norm': 0.,
            'gradient_ratio': 1., 'global_multiplier': 1.,
            'max_scale_ratio': self.max_scale_ratio, 'gradient_bound_satisfied': True,
        }
        if not v.numel():
            return (torch.nan_to_num(values, nan=0., posinf=0., neginf=0.) * 0.).sum()
        errors = v - t
        raw = errors.square().mean()
        active = [k for k, n in enumerate(sizes) if n]
        losses = []
        for k in active:
            local = errors[g == k]
            original = local.square().mean()
            # Internal double division protects tiny configured scale floors;
            # conversion back to native dtype follows bounded rescaling below.
            normalized = original.double() / scales[k].to(values.device).square()
            losses.append(normalized)
            self.stats['group_losses'][k] = float(original.detach())
            self.stats['normalized_group_losses'][k] = float(normalized.detach())
            self.stats['target_bias'][k] = float(local.detach().double().mean())
        params = tuple({id(p): p for p in parameters if p.requires_grad}.values())
        gradients = [self._grad(x, params) for x in losses]
        gram = torch.stack([torch.stack([self._dot(a, b, values.device)
                                         for b in gradients]) for a in gradients])
        weights, status = self._weights(gram)
        norms = gram.diag().clamp_min(0).sqrt()
        for i, k in enumerate(active):
            self.stats['weights'][k] = float(weights[i])
            self.stats['gradient_norms'][k] = float(norms[i])
            for j, other in enumerate(active):
                denominator = norms[i] * norms[j]
                cosine = float((gram[i, j] / denominator).clamp(-1, 1)) if denominator > 0 else 0.
                self.stats['gradient_cosines'][k][other] = cosine
        candidate = sum(w * loss for w, loss in zip(weights.detach(), losses))
        native_grad = self._grad(raw, params)
        native_norm = self._dot(native_grad, native_grad, values.device).clamp_min(0).sqrt()
        candidate_norm = (weights @ gram @ weights).clamp_min(0).sqrt()
        multiplier = 1.
        if not torch.isfinite(native_norm):
            # A finite forward value can have an overflowing model derivative.
            # Reusing native MSE would propagate it. A zero weighted objective
            # supplies a finite stop for this value term; auxiliaries stay native.
            candidate = raw * 0.
            self.stats.update({
                'solver_status': 'fallback_nonfinite_native_gradient',
                'native_loss': float(raw.detach()), 'weighted_loss': 0.,
                'native_gradient_norm': None, 'weighted_gradient_norm': 0.,
                'gradient_ratio': None, 'global_multiplier': 0.,
                'gradient_bound_satisfied': False,
            })
            self.stats = self._json_safe(self.stats)
            return candidate
        if not params:
            candidate = raw
            status = 'fallback_no_parameters'
        elif not (torch.isfinite(native_norm) and torch.isfinite(candidate_norm)):
            candidate = raw
            status = 'fallback_nonfinite_gradient'
        elif native_norm <= 0 or candidate_norm <= 0:
            candidate = raw
            # Preserve zero/conflicting/singular solver status for diagnosis.
            status = status if status.startswith('fallback') else 'fallback_zero_gradient'
        else:
            # Match native shared-gradient norm, maintaining the normalized
            # direction. The multiplier is detached, just like group weights.
            multiplier = float(native_norm / candidate_norm)
            scaled = candidate * multiplier
            if math.isfinite(multiplier) and torch.isfinite(scaled) and scaled <= torch.finfo(values.dtype).max:
                candidate = scaled.to(values.dtype)
            else:
                candidate = raw
                multiplier = 1.
                status = 'fallback_nonfinite_objective'
        candidate = candidate.to(dtype=values.dtype)
        # Verify actual rounded objective gradients, rather than only Gram
        # predictions. A failed bound uses native MSE with its original graph.
        final_grad = self._grad(candidate, params)
        final_norm = self._dot(final_grad, final_grad, values.device).clamp_min(0).sqrt()
        ratio = float(final_norm / native_norm) if native_norm > 0 else (1. if final_norm == 0 else math.inf)
        if not math.isfinite(ratio) or not (1 / self.max_scale_ratio - 1e-6 <= ratio <= self.max_scale_ratio + 1e-6):
            candidate, final_norm, ratio, multiplier = raw, native_norm, 1., 1.
            status = 'fallback_gradient_bound'
        self.stats.update({
            'solver_status': status, 'native_loss': float(raw.detach()),
            'weighted_loss': float(candidate.detach()),
            'native_gradient_norm': float(native_norm), 'weighted_gradient_norm': float(final_norm),
            'gradient_ratio': ratio, 'global_multiplier': multiplier,
        })
        self.stats = self._json_safe(self.stats)
        return candidate

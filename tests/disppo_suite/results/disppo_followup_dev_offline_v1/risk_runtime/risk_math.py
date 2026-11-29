"""Diagnostic statistics and a trajectory-level CVaR reference, NOT a PPO adapter."""
import numpy as np


def tail_mean(values, fraction=.2, upper=False, weights=None):
    """Exact fractional-mass empirical tail; includes the boundary's partial mass."""
    x = np.asarray(values, dtype=float).reshape(-1)
    if not x.size or not 0 < fraction <= 1 or not np.isfinite(x).all():
        raise ValueError('A finite nonempty sample and fraction in (0,1] are required')
    w = np.ones(len(x)) / len(x) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != x.shape or (w < 0).any() or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError('Invalid tail probabilities')
    w = w / w.sum()
    order = np.argsort(-x if upper else x, kind='stable')
    mass = np.minimum(w[order], np.maximum(0., fraction - np.r_[0., np.cumsum(w[order])[:-1]]))
    return float(np.dot(x[order], mass) / fraction)


def finite_returns(rewards, horizon, gamma):
    r = np.asarray(rewards, dtype=float)
    if r.ndim != 2 or not np.isfinite(r).all() or not 1 <= horizon <= len(r) or not 0 <= gamma <= 1:
        raise ValueError('Invalid finite-return inputs')
    out = np.zeros((len(r) - horizon + 1, r.shape[1]))
    for k in range(horizon):
        out += gamma ** k * r[k:k + len(out)]
    return out


def rank(x):
    x = np.asarray(x, dtype=float).reshape(-1)
    order = np.argsort(x, kind='stable')
    out = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        out[order[i:j]] = (i + j - 1) / 2
        i = j
    return out


def correlation(x, y, controls=None):
    x, y = rank(x), rank(y)
    if x.shape != y.shape or len(x) < 3:
        return None
    if controls is not None:
        c = np.column_stack([np.ones(len(x)), *[rank(v) for v in controls]])
        x = x - c @ np.linalg.lstsq(c, x, rcond=None)[0]
        y = y - c @ np.linalg.lstsq(c, y, rcond=None)[0]
    x, y = x - x.mean(), y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.clip(x @ y / denom, -1, 1)) if denom > 1e-10 else None


def quantile_probe(q, target):
    q, target = np.asarray(q, dtype=float), np.asarray(target, dtype=float)
    if q.shape[:-1] != target.shape or q.ndim != 3 or not np.isfinite(q).all() or not np.isfinite(target).all():
        raise ValueError('Quantiles [time, agents, N] and finite targets [time, agents] required')
    tau = (np.arange(q.shape[-1]) + .5) / q.shape[-1]
    error = target[..., None] - q
    coverage = (target[..., None] <= q).mean(axis=(0, 1))
    delta = q.mean(-1) - target
    variance = target.var()
    return {'count': int(target.size), 'mean_prediction': float(q.mean()),
            'mean_return': float(target.mean()), 'mean_bias': float(delta.mean()),
            'rmse': float(np.sqrt((delta ** 2).mean())),
            'explained_variance': float(1 - delta.var() / variance) if variance > 1e-12 else None,
            'quantile_count': q.shape[-1], 'quantile_levels': tau.tolist(),
            'empirical_coverage': coverage.tolist() if q.shape[-1] > 1 else None,
            'mean_absolute_coverage_gap': float(np.abs(coverage - tau).mean()) if q.shape[-1] > 1 else None,
            'pinball_loss': float(np.maximum(tau * error, (tau - 1) * error).mean()) if q.shape[-1] > 1 else None,
            'crossing_fraction': float((np.diff(q, axis=-1) < -1e-6).mean()) if q.shape[-1] > 1 else 0.,
            'mean_spread': float((q[..., -1] - q[..., 0]).mean())}


def factorial(matrix):
    """Descriptive balanced seed-grid variance; NOT inferential ANOVA."""
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2 or min(m.shape) < 2 or not np.isfinite(m).all():
        raise ValueError('A finite crossed seed grid, at least 2 x 2, is required')
    grand = m.mean()
    a, b = m.mean(1, keepdims=True) - grand, m.mean(0, keepdims=True) - grand
    interaction = m - grand - a - b
    return {'mean': float(grand), 'total_variance': float(m.var()),
            'latent_main_variance': float((a ** 2).mean()),
            'action_main_variance': float((b ** 2).mean()),
            'interaction_variance': float((interaction ** 2).mean()),
            'note': 'Finite deterministic crossed seed grid; no significance or population variance claim.'}


def trajectory_risk_utility(reward_return, cost_return, eta, beta, alpha):
    """Fixed-eta score-function weight for E[R]-beta*CVaR_alpha(C).

    eta + E[(C-eta)+]/(1-alpha) is the CVaR variational objective. eta is
    fitted separately. This helper is for mathematical checks only: it does
    not implement recurrent PPO, GAE, a risk Critic, or importance sampling.
    """
    if not 0 <= alpha < 1 or beta < 0:
        raise ValueError('alpha in [0,1), beta >= 0 required')
    if beta == 0:
        return reward_return
    return reward_return - beta * (cost_return - eta).clamp_min(0) / (1 - alpha)

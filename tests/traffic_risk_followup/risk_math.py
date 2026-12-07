"""Finite empirical mechanism checks, not neural PPO/CVaR guarantees.

alpha always denotes upper-tail probability mass, not confidence level.
R1 uses a single old-policy joint-mixture threshold, frozen across actions.
R2 applies a frozen RU terminal utility to the global trajectory total; its
Bellman recursion is on (physical state, accumulated cost, remaining horizon).
"""
import argparse
import json
from pathlib import Path
import numpy as np


def _distribution(values, alpha, weights=None):
    x = np.asarray(values, dtype=float).reshape(-1)
    w = np.ones(x.size) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    if (not 0 < alpha <= 1 or not x.size or w.shape != x.shape
            or not np.isfinite(x).all() or not np.isfinite(w).all()
            or (w < 0).any() or w.sum() <= 0):
        raise ValueError('Finite samples, nonnegative weights and alpha in (0,1] required')
    keep = w > 0
    return x[keep], w[keep] / w.sum()


def upper_tail(values, alpha, weights=None):
    """Exact weighted empirical upper tail, including partial boundary mass."""
    x, w = _distribution(values, alpha, weights)
    order = np.argsort(-x, kind='stable')
    x, w = x[order], w[order]
    mass = np.minimum(w, np.maximum(0, alpha - np.r_[0, np.cumsum(w)[:-1]]))
    return float(x @ mass / alpha)


def tail_threshold(values, alpha, weights=None):
    """One minimizer of eta + E[(cost-eta)+]/alpha for this distribution."""
    x, w = _distribution(values, alpha, weights)
    order = np.argsort(x, kind='stable')
    k = np.searchsorted(np.cumsum(w[order]), 1 - alpha, side='left')
    return float(x[order[min(k, len(x) - 1)]])


def ru_score(costs, eta, alpha):
    if not 0 < alpha <= 1 or not np.isfinite(eta):
        raise ValueError('Finite eta and alpha in (0,1] required')
    costs = np.asarray(costs, dtype=float)
    if not np.isfinite(costs).all():
        raise ValueError('Finite costs required')
    return eta + np.maximum(costs - eta, 0) / alpha


def counterfactual_credit(costs, own_policy, other_policy, noise_probs, alpha):
    """costs[own action, other joint action, shared outcome]; old policies only.

    The other-action axis may enumerate the Cartesian joint action of every
    other agent. No independence assumption is made about local costs.
    The baseline is a scalar independent of the sampled own action.
    """
    c = np.asarray(costs, dtype=float)
    p, q, n = [np.asarray(v, dtype=float) for v in (own_policy, other_policy, noise_probs)]
    if (any(v.ndim != 1 or (v < 0).any() or not np.isclose(v.sum(), 1)
            for v in (p, q, n)) or c.shape != (len(p), len(q), len(n))):
        raise ValueError('Normalized old policies and matching action/outcome axes required')
    weights = p[:, None, None] * q[None, :, None] * n[None, None, :]
    eta = tail_threshold(c, alpha, weights)
    scores = np.einsum('ijk,j,k->i', ru_score(c, eta, alpha), q, n)
    baseline = float(p @ scores)
    return dict(eta=eta, scores=scores.tolist(), baseline=baseline,
                advantages=(scores - baseline).tolist())


def penalized_advantage(reward_advantage, risk_advantage, coefficient):
    """PPO maximizes reward likelihood; positive cost advantage is subtracted."""
    return np.asarray(reward_advantage) - coefficient * np.asarray(risk_advantage)


def trajectory_check():
    """Enumerate both decisions plus exogenous noise; no sampling or training.

    Decision zero incurs cost 0 or 6. Decision one sees that accumulated cost:
    safe costs 4; risky costs 0/10 with probabilities .8/.2. One physical
    state at decision one is insufficient: the frozen total-cost utility can
    rank actions differently at past costs 0 and 6. gamma_utility=1 even if
    original costs were accumulated with their own discount convention.
    """
    import torch
    logits = torch.tensor(np.log([.55, .45, .65, .35, .3, .7]),
                          dtype=torch.float64, requires_grad=True)
    p = torch.softmax(logits[:2], 0)
    q = torch.softmax(logits[2:].reshape(2, 2), 1)
    noise = torch.tensor([.8, .2], dtype=torch.float64)
    past = np.array([0., 6.])
    total = past[:, None, None] + np.array([[4., 4.], [0., 10.]])[None]
    weights = p[:, None, None] * q[:, :, None] * noise
    alpha = .25
    eta = tail_threshold(total, alpha, weights.detach().numpy())
    utility = torch.tensor(ru_score(total, eta, alpha), dtype=torch.float64)
    direct = (weights * utility).sum()
    direct_grad = torch.autograd.grad(direct, logits, retain_graph=True)[0]
    # Terminal V_2(S)=f_eta(S); intermediate reward=0, V_t=E[V_{t+1}].
    q1 = (utility * noise).sum(2)
    v1 = (q * q1).sum(1)
    v0 = (p * v1).sum()
    a1, a0 = q1 - v1[:, None], v1 - v0
    surrogate = (weights.detach() * (
        torch.log(p)[:, None, None] * a0.detach()[:, None, None]
        + torch.log(q)[:, :, None] * a1.detach()[:, :, None])).sum()
    score_grad = torch.autograd.grad(surrogate, logits, retain_graph=True)[0]
    # Naive conditional CVaR Qs re-optimize eta at each state/action. A state
    # baseline alone cannot bias a score gradient; replacing utility Q can.
    naive_q1 = np.array([[upper_tail(total[i, j], alpha, noise.numpy())
                          for j in range(2)] for i in range(2)])
    naive_q0 = np.array([upper_tail(total[i], alpha,
                       (q[i, :, None] * noise).detach().numpy()) for i in range(2)])
    nq1, nq0 = torch.tensor(naive_q1), torch.tensor(naive_q0)
    naive_a1 = nq1 - (q.detach() * nq1).sum(1)[:, None]
    naive_a0 = nq0 - (p.detach() * nq0).sum()
    naive_surrogate = (weights.detach() * (
        torch.log(p)[:, None, None] * naive_a0[:, None, None]
        + torch.log(q)[:, :, None] * naive_a1[:, :, None])).sum()
    naive_grad = torch.autograd.grad(naive_surrogate, logits)[0]
    values = q1.detach().numpy()
    return dict(eta=eta, alpha=alpha, objective=float(direct.detach()),
                gamma_utility=1, horizon=2, terminal_utility=utility.reshape(4, 2).tolist(),
                past_cost_action_values=values.tolist(),
                preferred_actions_by_past=values.argmin(1).tolist(),
                direct_gradient=direct_grad.tolist(), score_gradient=score_grad.tolist(),
                naive_gradient=naive_grad.tolist(),
                gradient_error=float((direct_grad - score_grad).abs().max()),
                naive_gradient_error=float((direct_grad - naive_grad).abs().max()),
                bellman_error=abs(float(v0.detach() - direct.detach())),
                interpretation='Exact finite old-policy utility advantage matches the frozen-eta '
                'trajectory objective gradient. Conditional CVaR Q substitution fails here; '
                'state-only baselines remain valid. This does not prove neural PPO convergence '
                'or exact CVaR optimization after policy updates or clipping.')


def run_checks():
    """Pure JSON-serializable CPU calculations: no environment, writes or training."""
    import torch
    c = np.array([[[0, 0], [0, 0]], [[10, 10], [10, 10]]])
    r1 = counterfactual_credit(c, [.9, .1], [.4, .6], [.7, .3], .2)
    logits = torch.tensor(np.log([.9, .1]), dtype=torch.float64, requires_grad=True)
    old = torch.softmax(logits.detach(), 0)
    likelihood_ratio = torch.softmax(logits, 0) / old
    advantages = torch.tensor(r1['advantages'])
    objective = (old * likelihood_ratio * -advantages).sum()
    gradient = torch.autograd.grad(objective, logits)[0]
    local_x, local_y = np.array([0., 10.]), np.array([10., 0.])
    r1.update(risky_logit_ascent_gradient=float(gradient[1]), alpha=.2,
              centered_mean=float(np.dot([.9, .1], r1['advantages'])),
              uniform_action_eta=tail_threshold(c, .2),
              joint_cost_tail=upper_tail(local_x + local_y, .5),
              sum_local_tails=upper_tail(local_x, .5) + upper_tail(local_y, .5),
              difference_of_risks=upper_tail(local_x, .5) - upper_tail(local_y, .5),
              risk_of_counterfactual_difference=upper_tail(local_x - local_y, .5),
              interpretation='One policy-mixture eta is frozen for all joint-cost '
              'counterfactuals. Positive centered cost advantage reduces action likelihood '
              'under reward maximization at the old policy. Local quantile sums and '
              'risk of paired differences answer different questions.')
    return dict(r1=r1, r2=trajectory_check(), alpha_convention='upper tail fraction in (0,1]')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Explicitly save only results/math.json')
    args = parser.parse_args(argv)
    allowed = Path(__file__).resolve().parent / 'results' / 'math.json'
    if args.output is not None and args.output.resolve() != allowed.resolve():
        raise ValueError('Only this directory/results/math.json is an allowed output')
    report = json.dumps(run_checks(), indent=2, allow_nan=False)
    if args.output is not None:
        allowed.parent.mkdir(parents=True, exist_ok=True)
        allowed.write_text(report + '\n')
    print(report)


if __name__ == '__main__':
    main()

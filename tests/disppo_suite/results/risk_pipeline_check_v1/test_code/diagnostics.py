"""Per-episode probes, explicitly distinguishing finite samples from calibration."""
import numpy as np
from risk_math import correlation, finite_returns, quantile_probe


def analyse(arrays, observation_seconds, horizons, gamma, interval=15):
    r, q = arrays['rewards'], arrays['quantiles']
    n = observation_seconds // interval
    if len(r) < n + max(horizons) or len(q) != n:
        raise ValueError('Missing post-window continuation: late-state probes would be censored')
    result = {'gamma': gamma, 'horizons': {},
              'observation_seconds': observation_seconds,
              'continuation_seconds': (len(r) - n) * interval,
              'target_note': 'Own-policy finite discounted return samples, without Critic bootstrap. '
                             'Predictions are continuing-value quantiles conditional on one seeded Critic latent draw. '
                             'Coverage against finite returns is a diagnostic, NOT proof of conditional or asymptotic calibration.',
              'dependence_note': 'Time windows overlap and agents interact; counts are NOT independent sample sizes.',
              'network_risk_note': 'Mean of local lower-tail scores is a proxy, NOT CVaR of the joint network return.'}
    times = np.arange(n) * interval
    means = q.mean(-1)
    width = q[..., -1] - q[..., 0]
    # Fractional quantile bins: use 3.4 bins when N=17 and alpha=.2.
    mass = np.minimum(1 / q.shape[-1], np.maximum(0, .2 - np.arange(q.shape[-1]) / q.shape[-1])) / .2
    local_risk = -(q * mass).sum(-1)
    for h in horizons:
        reference = finite_returns(r, h, gamma)[:n]
        future_queue = np.stack([arrays['full_queue'][i:i+h].mean(0) for i in range(n)])
        future_demand = np.array([arrays['demand_cost'][i:i+h].sum() for i in range(n)])
        row = {'discounted_omitted_tail_mass': gamma ** h,
               'all': quantile_probe(q, reference), 'periods': {},
               'local_tail_score_vs_future_full_queue_spearman': correlation(local_risk, future_queue),
               'local_mean_score_vs_future_full_queue_spearman': correlation(-means, future_queue),
               'local_tail_incremental_partial_spearman': correlation(
                   local_risk, future_queue,
                   controls=[-means.reshape(-1), arrays['full_queue'][:n].reshape(-1),
                             np.repeat(times, q.shape[1])]),
               'network_tail_proxy_vs_future_uncompleted_time_spearman': correlation(local_risk.mean(1), future_demand),
               'network_tail_incremental_partial_spearman': correlation(
                   local_risk.mean(1), future_demand,
                   controls=[-means.mean(1), arrays['unfinished_start'][:n], times]),
               'tail_score_vs_negative_mean_spearman': correlation(local_risk, -means),
               'tail_minus_mean_score_std': float((local_risk + means).std()),
               'spread_vs_future_queue_spearman': correlation(width, future_queue)}
        boundaries = sorted(set([0, min(1200, observation_seconds), min(2400, observation_seconds), observation_seconds]))
        for start, end in zip(boundaries, boundaries[1:]):
            take = (times >= start) & (times < end)
            if take.any():
                row['periods'][f'{start}_{end}'] = quantile_probe(q[take], reference[take])
        result['horizons'][str(h)] = row
    return result

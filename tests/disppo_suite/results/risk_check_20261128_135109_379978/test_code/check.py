"""Short CPU mathematical + real-SUMO checks for the risk diagnostic pipeline."""
import argparse
from datetime import datetime
import math
from pathlib import Path
import time
from zoneinfo import ZoneInfo

from common import DEFAULT_REFERENCE, HERE, ROOT, digest, launch, prepare, read, runtime_files, sha, write


def mathematical_checks():
    import numpy as np
    import torch
    from diagnostics import analyse
    from randomness import LatentStream
    from risk_math import correlation, factorial, finite_returns, quantile_probe, tail_mean, trajectory_risk_utility
    torch.set_num_threads(1)
    results = {}
    np.testing.assert_allclose(tail_mean([0, 10, 20], .5, upper=True), 50 / 3)
    np.testing.assert_allclose(tail_mean(np.arange(17), .2), 4.2 / 3.4)
    np.testing.assert_allclose(tail_mean([0, 1, 2], 1, weights=[.2, .5, .3]), 1.1)
    for fraction in (0, -1, 1.1):
        try:
            tail_mean([0, 1], fraction)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid tail fraction accepted')
    results['fractional_tail_boundary'] = True
    rewards = np.arange(14).reshape(7, 2)
    expected = np.array([sum(.9**j * rewards[i+j] for j in range(3)) for i in range(5)])
    np.testing.assert_allclose(finite_returns(rewards, 3, .9), expected)
    results['future_return_alignment'] = True
    v = factorial([[0, 2], [2, 4]])
    assert v['latent_main_variance'] == v['action_main_variance'] == 1 and v['interaction_variance'] == 0
    assert factorial([[1, -1], [-1, 1]])['interaction_variance'] == 1
    assert correlation([1, 1, 1], [1, 2, 3]) is None
    np.testing.assert_allclose(correlation([1, 2, 2, 4], [4, 2, 2, 1]), -1)
    results['randomness_variance_and_ties'] = True

    # Enumerated two-action bandit: both reward means are 1; risky action has cost tail 2.
    # Fixed optimal eta=1, alpha=.5. Correct risk utility must oppose the risky action.
    logit = torch.tensor(math.log(.4 / .6), dtype=torch.float64, requires_grad=True)
    risk_probability = torch.sigmoid(logit)
    probability = torch.stack((1-risk_probability, risk_probability/2, risk_probability/2))
    returns = torch.tensor([1., 3., -1.], dtype=torch.float64)
    costs = torch.tensor([1., 0., 2.], dtype=torch.float64)
    utility = trajectory_risk_utility(returns, costs, eta=1., beta=.5, alpha=.5)
    exact_objective = (probability * returns).sum() - .5 * (1 + (probability * (costs-1).clamp_min(0)).sum() / .5)
    exact_gradient = torch.autograd.grad(exact_objective, logit, retain_graph=True)[0]
    score_objective = (probability.detach() * probability.log() * utility).sum()
    score_gradient = torch.autograd.grad(score_objective, logit, retain_graph=True)[0]
    torch.testing.assert_close(score_gradient, exact_gradient)
    def objective(value):
        p = 1 / (1 + math.exp(-value))
        return 1 - .5 * tail_mean([1, 0, 2], .5, upper=True, weights=[1-p, p/2, p/2])
    eps = 1e-5
    numerical = (objective(float(logit)+eps) - objective(float(logit)-eps)) / (2*eps)
    np.testing.assert_allclose(float(exact_gradient), numerical, atol=1e-8)
    assert exact_gradient < 0
    baseline_only = (probability.detach() * probability.log() * (returns - 1.4)).sum()
    baseline_gradient = torch.autograd.grad(baseline_only, logit)[0]
    assert abs(float(baseline_gradient)) < 1e-12
    assert trajectory_risk_utility(returns, costs, 1, 0, .5) is returns
    results['risk_policy_gradient_not_just_changed_baseline'] = {
        'exact_gradient': float(exact_gradient), 'score_function_gradient': float(score_gradient),
        'finite_difference_gradient': numerical, 'baseline_only_gradient': float(baseline_gradient),
        'beta_zero_exact_neutral_path': True,
        'scope': 'Enumerated bandit reference only, NOT a validated recurrent PPO integration.'}

    class Noise(torch.nn.Module):
        def forward(self, fail=False):
            value = torch.randn(11)
            if fail:
                raise RuntimeError('intentional')
            return value
    torch.manual_seed(987)
    state = torch.get_rng_state().clone()
    module = Noise()
    with LatentStream(21).wrap(module):
        first = module()
        try:
            module(True)
        except RuntimeError:
            pass
    assert torch.equal(state, torch.get_rng_state()) and 'forward' not in module.__dict__
    with LatentStream(21).wrap(module):
        torch.testing.assert_close(first, module(), rtol=0, atol=0)
    results['latent_stream_independence_exception_and_replay'] = True

    q = np.tile(np.arange(3, dtype=float), (20, 2, 1))
    assert quantile_probe(q, np.ones((20, 2)))['crossing_fraction'] == 0
    bad = q.copy()
    bad[..., 1] = 4
    assert quantile_probe(bad, np.ones((20, 2)))['crossing_fraction'] > 0
    arrays = {'rewards': -np.ones((24, 2)), 'quantiles': q,
              'full_queue': np.ones((24, 2)), 'demand_cost': np.ones(24), 'unfinished_start': np.ones(24)}
    result = analyse(arrays, 300, [2, 4], .95)
    assert result['horizons']['4']['all']['count'] == 40
    try:
        analyse({**arrays, 'rewards': arrays['rewards'][:-1]}, 300, [4], .95)
    except ValueError:
        pass
    else:
        raise AssertionError('Missing late-state continuation accepted')
    results['quantile_crossing_and_late_state_continuation_guard'] = True
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--math-only', action='store_true')
    args = parser.parse_args()
    output = (args.output or HERE.parent / 'results' / ('risk_check_' + datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    if output.exists():
        parser.error('Choose a new check output directory')
    if not output.is_relative_to(ROOT / 'tests'):
        parser.error('Check output must be below tests')
    before = runtime_files(ROOT)
    started = time.monotonic()
    result = {'status': 'running', 'checks': mathematical_checks(), 'optimizer_updates': 0}
    print('[PASS] mathematical, gradient, fractional-tail, RNG, continuation checks', flush=True)
    if args.math_only:
        output.mkdir(parents=True)
    else:
        options = {'traffic_seeds': [32363], 'latent_seeds': [21, 121], 'action_seeds': [21, 121],
                   'observation_seconds': 300, 'horizons': [2, 4]}
        protocol = prepare(output, args.reference, options)
        from run import parser as study_parser, validate
        from common import reserved_traffic_seeds
        reserved = reserved_traffic_seeds(args.reference, read(args.reference / 'protocol.json'))
        bad = study_parser().parse_args(['--reference', str(args.reference), '--traffic-seeds', str(reserved[0])])
        try:
            validate(bad)
        except ValueError:
            result['checks']['actual_checkpoint_validation_seeds_excluded'] = True
        else:
            raise AssertionError('Actual checkpoint selection seeds accepted for diagnosis')
        for method in ('baseline', 'disppo'):
            job = {'output': str(output), 'identity': digest(protocol), 'method': method,
                   'checkpoint_sha256': protocol['inputs'][method]['sha256'],
                   'cases': [{'traffic_seed': 32363, 'latent_seed': 21, 'action_seed': 21},
                             {'traffic_seed': 32363, 'latent_seed': 21, 'action_seed': 21, 'rng_mode': 'legacy_joint'}],
                   'critic_seed': 190001, 'selfcheck': True, **options}
            launch(output, protocol, job)
            # Second invocation must validate cache and not launch a new simulation.
            launch(output, protocol, job)
            records = list((output / 'trials').glob(method + '*.json'))
            assert len(records) == 2
            result['checks'][method + '_SUMO'] = {
                read(path)['case'].get('rng_mode', 'split'): read(path)['selfcheck'] for path in records}
        # A changed frozen option must fail rather than mixing cached experiments.
        try:
            prepare(output, args.reference, {**options, 'horizons': [3, 4]})
        except ValueError:
            result['checks']['resume_rejects_changed_protocol'] = True
        else:
            raise AssertionError('Changed resume protocol was accepted')
        assert runtime_files(output / 'source') == protocol['runtime_hashes']
        assert all(sha(v['original']) == v['sha256'] for v in protocol['inputs'].values())
    assert runtime_files(ROOT) == before
    result.update(status='passed', production_runtime_and_config_unchanged=True,
                  wall_seconds=time.monotonic() - started,
                  limits='Short diagnostic selfcheck; not traffic-effectiveness evidence or a risk Actor training test.')
    write(output / 'check_results.json', result)
    print(f'[PASS] {output}/check_results.json ({result["wall_seconds"]:.1f}s); no model training', flush=True)


if __name__ == '__main__':
    main()

"""Short numerical + real simulator checks for conditional continuations."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import time
from zoneinfo import ZoneInfo

from stage_common import HERE, ROOT, REFERENCE, digest, isolation, launch, prepare, read, write


def math_checks():
    import numpy as np
    from branch_report import decompose, information_probe
    from offline import causal_features, ridge_fit_predict
    r = np.array([[1.], [3.]])
    q = np.full((2, 2, 1, 3), 3.)
    d = decompose(r, q)
    assert d['fixed_prediction_mse'] == 2
    assert d['return_sample_variance_component'] == d['squared_mean_bias_component'] == 1
    assert d['mean_prediction_bias'] == 1
    n = 12
    a = {'quantiles': np.arange(n*3).reshape(n, 3, 1).astype(float),
         'full_queue': np.ones((n+4, 3)), 'downstream_occupancy': np.ones((n+4, 3)),
         'unfinished_start': np.arange(n+4),
         'second_counters': np.zeros(((n+4)*15, 6))}
    first = causal_features(a)
    changed = {k: v.copy() for k, v in a.items()}
    for key in ('quantiles', 'full_queue', 'downstream_occupancy', 'unfinished_start'):
        changed[key][6:] += 100000
    changed['second_counters'][6*15:] += 100000
    for key, value in causal_features(changed).items():
        np.testing.assert_array_equal(value[:6], first[key][:6])
    x = first['value']
    y = np.arange(n).astype(float)**2
    p1 = ridge_fit_predict(x, y, x[:1])
    p2 = ridge_fit_predict(x, y, np.concatenate([x[:1], np.full_like(x[:1], 1e8)]))
    np.testing.assert_array_equal(p1, p2[:1])
    # A scalar model has no within-state distribution information. Extra columns
    # must be exactly zero rather than duplicating its mean and changing ridge strength.
    np.testing.assert_allclose(ridge_fit_predict(first['value'], y, first['value']),
                               ridge_fit_predict(first['quantiles'], y, first['quantiles']), atol=1e-8)
    float_source = {**a, 'quantiles': (np.arange(n*3).reshape(n, 3, 1)*.01234567).astype(np.float32)}
    scalar = causal_features(float_source)
    np.testing.assert_array_equal(scalar['quantiles'][:, -3:], np.zeros((n, 3)))
    groups = []
    for seed in range(3):
        features = {name: np.column_stack([np.arange(8)+seed, np.arange(8)**2])
                    for name in ('quantiles', 'actor_encoding', 'raw_observation_summary', 'physical', 'actor_and_physical')}
        groups.append({'traffic_seed': seed, 'features': features, 'cost': {4: np.arange(8)+seed}})
    probe = information_probe(groups, 4)
    assert len(probe['folds']) == 3
    assert {r['heldout_traffic_seed'] for r in probe['folds']} == {0, 1, 2}
    return {'sample_bias_variance_identity': True, 'causal_feature_time_boundary': True,
            'no_test_scaler_leakage': True, 'scalar_quantile_extra_information_is_zero': True,
            'cross_traffic_actor_information_probe': True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    p.add_argument('--math-only', action='store_true')
    args = p.parse_args()
    output = (args.output or HERE.parent / 'results' / ('followup_check_' + datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    if output.exists() or not output.is_relative_to(ROOT / 'tests'):
        p.error('Choose a fresh check output below tests')
    began = time.monotonic()
    result = {'status': 'running', 'checks': math_checks(), 'optimizer_updates': 0}
    print('[PASS] conditional bias/variance and causal grouped-probe numerical checks', flush=True)
    if args.math_only:
        output.mkdir(parents=True)
    else:
        from branch_report import summarize
        options = {'traffic_seeds': [1400], 'anchors': [60], 'horizons': [2, 4],
                   'max_replicates': 4, 'critic_draws': 3, 'prefix_policy_seed': 21}
        protocol = prepare(output, REFERENCE, options)
        job = {'output': str(output), 'reference': str(REFERENCE), 'options': options, 'identity': digest(protocol)}
        launch(output, protocol, 'offline.py', job)
        for method in ('baseline', 'disppo'):
            cases = [{'traffic_seed': 1400, 'anchor_seconds': 60, 'replicate': k,
                      'future_latent_seed': 61001+101*k, 'future_action_seed': 71003+103*k} for k in range(2)]
            job = {'output': str(output), 'reference': str(REFERENCE), 'method': method,
                   'identity': digest(protocol), 'cases': cases, 'critic_seed': 190001,
                   'horizons': [2, 4], 'critic_draws': 3, 'prefix_policy_seed': 21}
            launch(output, protocol, 'branch_worker.py', job)
            launch(output, protocol, 'branch_worker.py', job)
            # Replay a real branch, not just its cache, and compare semantic arrays.
            import numpy as np
            record = output / 'branches' / f'{method}_1400_60_00.json'
            with np.load(record.with_suffix('.npz')) as archive:
                original_arrays = {k: archive[k].copy() for k in archive.files}
            record.unlink()  # Own temporary selfcheck artifact only; never a reference trajectory.
            launch(output, protocol, 'branch_worker.py', {**job, 'cases': cases[:1]})
            with np.load(record.with_suffix('.npz')) as archive:
                assert set(archive.files) == set(original_arrays)
                for k in archive.files:
                    np.testing.assert_array_equal(archive[k], original_arrays[k])
        report = summarize(output, protocol, 2)
        assert len(report['groups']) == 2 and all(r['same_prefix_verified'] for r in report['groups'])
        result['checks']['real_recurrent_prefix_and_original_physics_match'] = True
        result['checks']['cached_continuations_resume'] = True
        result['checks']['real_branch_replay_arrays_exact'] = True
        result['checks']['pooled_actor_features_equal_across_branch_seeds'] = True
        # Check malformed prefix protection on our own output, never on source data.
        path = next((output / 'branches').glob('*.json'))
        original = read(path)
        try:
            write(path, {**original, 'prefix_fingerprint': 'deliberately-invalid'})
            try:
                summarize(output, protocol, 2)
            except ValueError:
                result['checks']['rejects_mismatched_prefix'] = True
            else:
                raise AssertionError('Different prefixes accepted as one state')
        finally:
            write(path, original)
        try:
            prepare(output, REFERENCE, {**options, 'anchors': [75]})
        except ValueError:
            result['checks']['rejects_changed_resume_options'] = True
        else:
            raise AssertionError('Changed protocol accepted')
        isolation(output, protocol)
    result.update(status='passed', wall_seconds=time.monotonic()-began,
                  scope='Diagnostic numerical/simulator checks only. No new traffic controller trained.')
    write(output / 'check_results.json', result)
    print(f'[PASS] {output}/check_results.json ({result["wall_seconds"]:.1f}s)', flush=True)


if __name__ == '__main__':
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    main()

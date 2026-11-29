"""Offline probes + conditional continuations. No PPO training in this stage."""
import argparse
import fcntl
import os
from pathlib import Path
from stage_common import (OUTPUT, REFERENCE, ROOT, digest, isolation, launch, prepare, read, sha)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('offline', 'branch', 'report'), default='branch')
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--reference', type=Path, default=REFERENCE)
    p.add_argument('--traffic-seeds', type=int, nargs='+', default=[1000, 1400, 32361])
    p.add_argument('--anchors', type=int, nargs='+', default=[1200, 2400])
    p.add_argument('--horizons', type=int, nargs='+', default=[40, 80])
    p.add_argument('--max-replicates', type=int, default=16)
    p.add_argument('--until-replicates', type=int, default=8)
    p.add_argument('--critic-draws', type=int, default=8)
    return p


def validate(args):
    parent = read(args.reference / 'protocol.json')
    for name in ('traffic_seeds', 'anchors', 'horizons'):
        values = getattr(args, name)
        if not values or len(values) != len(set(values)) or min(values) < 1:
            raise ValueError('Positive distinct values required: ' + name)
    if any(x % 15 or x >= parent['arguments']['observation_seconds'] for x in args.anchors):
        raise ValueError('Anchors must be decision boundaries inside the original observation window')
    if max(args.horizons) > max(parent['arguments']['horizons']):
        raise ValueError('Horizon exceeds the preceding experiment continuation budget')
    if not 2 <= args.until_replicates <= args.max_replicates <= 64 or not 2 <= args.critic_draws <= 64:
        raise ValueError('2 <= until <= max <= 64 and 2 <= Critic draws <= 64 required')
    if set(args.traffic_seeds) & set(parent['excluded_validation_and_final_traffic_seeds']):
        raise ValueError('Do not use checkpoint-validation or reserved final test traffic')
    return parent


def main():
    p = parser()
    args = p.parse_args()
    args.reference, args.output = args.reference.resolve(), args.output.resolve()
    try:
        parent = validate(args)
    except ValueError as error:
        p.error(str(error))
    if (not args.output.is_relative_to(ROOT / 'tests') or args.output == args.reference
            or args.output.is_relative_to(args.reference) or args.reference.is_relative_to(args.output)):
        p.error('Choose a separate output below tests, outside the preceding experiment')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_name(args.output.name + '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        options = {k: getattr(args, k) for k in ('traffic_seeds', 'anchors', 'horizons', 'max_replicates', 'critic_draws')}
        options['prefix_policy_seed'] = parent['arguments']['legacy_policy_seed']
        protocol = prepare(args.output, args.reference, options)
        try:
            if args.phase in ('offline', 'branch'):
                job = {'output': str(args.output), 'reference': str(args.reference), 'options': options,
                       'identity': digest(protocol)}
                if not (args.output / 'offline.json').exists():
                    launch(args.output, protocol, 'offline.py', job)
                elif read(args.output / 'offline.json')['identity'] != job['identity']:
                    raise ValueError('Offline evidence identity changed')
            if args.phase == 'offline':
                print(f'[Complete] {args.output}/offline_report.md; no simulation or PPO training', flush=True)
                return
            if args.phase == 'branch':
                count = 2 * len(options['traffic_seeds']) * len(options['anchors']) * args.until_replicates
                print(f'[Study] {count} conditional evaluations to replicate {args.until_replicates}; ZERO PPO updates', flush=True)
                for method in ('baseline', 'disppo'):
                    cases = [{'traffic_seed': t, 'anchor_seconds': anchor, 'replicate': k,
                              'future_latent_seed': 61001 + 101*k, 'future_action_seed': 71003 + 103*k}
                             for t in options['traffic_seeds'] for anchor in options['anchors']
                             for k in range(args.until_replicates)]
                    job = {'output': str(args.output), 'reference': str(args.reference), 'method': method,
                           'identity': digest(protocol), 'cases': cases, 'critic_seed': 190001,
                           'horizons': options['horizons'], 'critic_draws': options['critic_draws'],
                           'prefix_policy_seed': options['prefix_policy_seed']}
                    launch(args.output, protocol, 'branch_worker.py', job)
            from branch_report import summarize
            summarize(args.output, protocol, args.until_replicates)
            print(f'[Complete] {args.output}/conditional_report.md; training candidate awaits evidence review', flush=True)
        finally:
            isolation(args.output, protocol)


if __name__ == '__main__':
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    main()

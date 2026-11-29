"""Risk pre-study: existing audit or resumable frozen-policy diagnosis; NO training."""
import argparse
import fcntl
import itertools
from pathlib import Path

from common import DEFAULT_OUTPUT, DEFAULT_REFERENCE, ROOT, digest, launch, prepare, read, runtime_files, sha, write
from report import analyse_study, existing


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('existing', 'diagnose', 'report'), default='diagnose')
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    p.add_argument('--traffic-seeds', nargs='+', type=int, default=[1000, 1400, 32361])
    p.add_argument('--latent-seeds', nargs='+', type=int, default=[21, 121, 221])
    p.add_argument('--action-seeds', nargs='+', type=int, default=[21, 121, 221])
    p.add_argument('--legacy-policy-seed', type=int, default=21,
                   help='Additional original joint-RNG replay for each traffic seed/model')
    p.add_argument('--observation-seconds', type=int, default=3600)
    p.add_argument('--horizons', nargs='+', type=int, default=[40, 80])
    return p


def validate(args):
    for name in ('traffic_seeds', 'latent_seeds', 'action_seeds'):
        values = getattr(args, name)
        if len(set(values)) != len(values) or any(v < 0 or v >= 2**31 for v in values):
            raise ValueError(f'{name}: distinct integer seeds in [0,2**31) required')
    if min(len(args.latent_seeds), len(args.action_seeds)) < 2:
        raise ValueError('Separating randomness requires at least 2 latent x 2 action seeds')
    if not 0 <= args.legacy_policy_seed < 2**31:
        raise ValueError('legacy-policy-seed must be in [0,2**31)')
    if args.observation_seconds <= 0 or args.observation_seconds % 15:
        raise ValueError('observation-seconds must be a positive multiple of 15')
    if not args.horizons or len(set(args.horizons)) != len(args.horizons) or min(args.horizons) < 1:
        raise ValueError('Positive distinct return horizons required')
    parent = read(args.reference / 'protocol.json')
    reserved = set(parent['base_config']['validation']['seeds']) | set(parent['base_config']['evaluation']['seeds'])
    if reserved & set(args.traffic_seeds):
        raise ValueError('Diagnostic traffic overlaps checkpoint-validation or reserved final-test seeds')


def main():
    p = parser()
    args = p.parse_args()
    args.output, args.reference = args.output.resolve(), args.reference.resolve()
    try:
        validate(args)
    except ValueError as error:
        p.error(str(error))
    if (not args.output.is_relative_to(ROOT / 'tests') or args.output == args.reference
            or args.output.is_relative_to(args.reference) or args.reference.is_relative_to(args.output)):
        p.error('--output must be a separate tests directory outside the reference experiment')
    # The lock is beside the output, so preparing.json can detect incomplete preparation.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_name(args.output.name + '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == 'existing':
            args.output.mkdir(parents=True, exist_ok=True)
            existing(args.output, args.reference)
            print(f'[Audit complete] {args.output}/existing_report.md; optimizer updates=0', flush=True)
            return
        if args.phase == 'report':
            analyse_study(args.output, read(args.output / 'protocol.json'))
            print(f'[Report] {args.output}/report.md', flush=True)
            return
        # An existing-only audit can precede preparation in the same output.
        if (args.output / 'existing_audit.json').exists() and not (args.output / 'protocol.json').exists():
            allowed = {'existing_audit.json', 'existing_report.md', 'preparing.json'}
            if not {p.name for p in args.output.iterdir()} <= allowed:
                raise ValueError('Unrecognized output files before snapshot preparation')
            write(args.output / 'preparing.json', {'audit_precedes_collection': True})
        before = runtime_files(ROOT)
        options = {k: getattr(args, k) for k in ('traffic_seeds', 'latent_seeds', 'action_seeds',
                                               'legacy_policy_seed', 'observation_seconds', 'horizons')}
        protocol = prepare(args.output, args.reference, options)
        existing(args.output, args.reference)
        identity = digest(protocol)
        cases = [dict(zip(('traffic_seed', 'latent_seed', 'action_seed'), values))
                 for values in itertools.product(args.traffic_seeds, args.latent_seeds, args.action_seeds)]
        cases += [{'traffic_seed': t, 'latent_seed': args.legacy_policy_seed,
                   'action_seed': args.legacy_policy_seed, 'rng_mode': 'legacy_joint'} for t in args.traffic_seeds]
        print(f'[Study] {args.output}; {len(cases)*2} evaluations, ZERO training updates', flush=True)
        print(f'[Window] {args.observation_seconds}s observed + {max(args.horizons)*15}s continuation; CPU threads=1', flush=True)
        try:
            for method in ('baseline', 'disppo'):
                job = {'output': str(args.output), 'identity': identity, 'method': method, 'cases': cases,
                       'checkpoint_sha256': protocol['inputs'][method]['sha256'],
                       'legacy_reference_root': str(args.reference / 'repeated_evaluation'),
                       'critic_seed': 190001, **options}
                launch(args.output, protocol, job)
            analyse_study(args.output, protocol)
        finally:
            unchanged = runtime_files(ROOT) == before
            write(args.output / 'isolation.json', {'production_runtime_and_config_unchanged': unchanged,
                  'frozen_runtime_unchanged': runtime_files(args.output / 'source') == protocol['runtime_hashes'],
                  'original_models_unchanged': all(sha(v['original']) == v['sha256'] for v in protocol['inputs'].values()),
                  'optimizer_updates': 0, 'best_model_selection_changed': False})
            if not unchanged:
                raise RuntimeError('Production inputs changed during the diagnostic; inspect isolation.json')
        print(f'[Complete] {args.output}/report.md; review diagnostics before designing a training candidate', flush=True)


if __name__ == '__main__':
    main()

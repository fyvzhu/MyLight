"""One command: matched training arms, development checks and an honest report."""
import argparse
import copy
from pathlib import Path
import sys
import fcntl

from common import HERE, ROOT, METHODS, case_dir, child_env, command, freeze, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=HERE/'results/pilot_grid5x5_v1')
    parser.add_argument('--until', type=int, default=300)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--methods', choices=METHODS, nargs='+', default=list(METHODS))
    parser.add_argument('--resume', action='store_true', help='Resume is automatic; this flag is also accepted')
    parser.add_argument('--skip-probes', action='store_true', help='Train only; report remains incomplete until probes run')
    parser.add_argument('--smoke', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.until <= 0 or args.until > 2500 or (not args.smoke and args.until % 50):
        parser.error('--until must be a multiple of 50 in [50, 2500]')
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error('Training seeds must be unique nonnegative integers')
    study = args.study.resolve()
    study.mkdir(parents=True, exist_ok=True)
    lock = (study/'.running.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('This study is already running; do not launch a second recovery process')
    protocol = freeze(study, args.seeds, args.smoke)
    source = study/'source'
    print(f'Study: {study}\nMethods: {args.methods}; until={args.until}; automatic recovery enabled', flush=True)
    print('Sequential execution preserves available resources for other terminals. Root config is frozen.', flush=True)
    methods = [m for m in METHODS if m in args.methods]
    for seed in args.seeds:
        for method in methods:
            case = case_dir(study, method, seed)
            if method != 'baseline' and not (study/'pairing'/f'seed_{seed}.json').exists():
                raise ValueError('Run baseline first to verify paired initialization and first rollout')
            stage = case/'stages'/str(args.until)
            config = copy.deepcopy(protocol['config'])
            config['training']['seed'] = seed
            env = child_env(source, config, cpu=args.smoke)
            if not (stage/'complete.json').exists():
                command([HERE/'entry.py', '--study', study, '--method', method,
                         '--seed', seed, '--until', args.until], cwd=source, env=env,
                        log=case/'train.log', label=f'{method}/seed{seed}')
            if not args.skip_probes:
                for kind in ('traffic', 'representation'):
                    command([HERE/'probe.py', '--study', study, '--method', method,
                             '--seed', seed, '--until', args.until, '--kind', kind],
                            cwd=source, env=child_env(source, config, cpu=True),
                            log=stage/f'{kind}.log', label=f'{method}/{kind}')
    from analyze import analyze
    analyze(study, args.until)


if __name__ == '__main__':
    main()

"""Five frozen experiments, paused at 100 updates within a 400-update budget."""
import argparse
from contextlib import contextmanager
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml
from common import ENDPOINTS, METHODS, inventory, read, sha, source_files, write

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


@contextmanager
def study_lock(study):
    with (study / 'coordinator.lock').open('w') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepare(study, seeds, updates=400, seconds=3600, interval=50, smoke=False):
    if len(seeds) != len(set(seeds)) or any(seed < 0 for seed in seeds):
        raise ValueError('Training seeds must be distinct nonnegative integers')
    if (study / 'protocol.json').exists():
        raise FileExistsError('Study exists. Use --resume or select a new output directory.')
    original = inventory(ROOT)
    source = study / 'source'
    source.mkdir()
    for path in source_files(ROOT):
        target = source / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    shutil.copyfile(HERE / 'entry.py', source / 'experiment_entry.py')
    shutil.copyfile(HERE / 'common.py', source / '_comparison_common.py')
    if seconds != 3600:
        path = source / 'parameters.py'
        text = path.read_text()
        if text.count('MAX_SUMO_STEP       = 3600') != 1:
            raise ValueError('Review smoke-test horizon adaptation')
        path.write_text(text.replace('MAX_SUMO_STEP       = 3600',
                                     f'MAX_SUMO_STEP       = {seconds}'))
    base = yaml.safe_load((ROOT / 'config.yaml').read_text())
    base.update(max_episodes=updates, output_ild=False, aes=False, advanced_vae=False,
                ppo_variant='unicorn', clipping='fixed_clipping')
    base['training'] = {'mode': 'single', 'seed': 0,
                        'networks': [{'name': 'grid_network_5_5', 'workers': 6}]}
    base['validation'] = {'interval': interval, 'num_seeds': 1 if smoke else 5,
                          'seeds': [21001] if smoke else list(range(21001, 21006)),
                          'policy_seed': 2026, 'max_steps': seconds, 'metric': 'ATT'}
    base['evaluation'] = {'algorithm': 'Unicorn', 'checkpoint': None, 'network': 'grid_network_5_5',
                          'seeds': [61001, 61002] if smoke else list(range(61001, 61011)),
                          'policy_seed': 21, 'max_steps': seconds}
    base['early_stopping']['enabled'] = False
    base['checkpoints'] = {'interval': 1 if smoke else 25, 'keep': 2}
    cases = []
    for seed in seeds:
        for method, options in METHODS.items():
            case = study / 'cases' / f'{method}_seed_{seed}'
            case.mkdir(parents=True)
            config = copy.deepcopy(base)
            config.update(options)
            config['training']['seed'] = seed
            write(case / 'config.json', config)
            cases.append(str(case.relative_to(study)))
    protocol = {'version': 1, 'updates': updates, 'training_seeds': seeds,
        'methods': METHODS, 'cases': cases, 'base_config': base, 'smoke': smoke,
        'baseline': 'Current scalar Unicorn with centered_std_v1; same normalization in all five arms.',
        'primary_endpoint': 'final', 'secondary_endpoints': ['best_att', 'best_queue'],
        'selection': {'att': 'Mean validation ATT with completed trips for every seed.',
                      'queue': 'Mean validation Queue Length; each seed flow >= MaxPressure (ratio 1.0).',
                      'ties': 'Keep earliest update. Test results never select models.'},
        'production_before': original, 'source_hashes': inventory(source),
        'case_hashes': {name: sha(study / name / 'config.json') for name in cases},
        'environment': {'python': sys.version, 'interpreter': sys.executable},
        'repeated_training_required_for_stability': True}
    write(study / 'protocol.json', protocol)
    if inventory(ROOT) != original:
        raise RuntimeError('Production inputs changed during study preparation')
    return protocol


def verify(study):
    protocol = read(study / 'protocol.json')
    if protocol['methods'] != METHODS:
        raise ValueError('Study uses a different method list; select a new study directory')
    if inventory(study / 'source') != protocol['source_hashes']:
        raise ValueError('Frozen source has changed')
    for case, digest in protocol['case_hashes'].items():
        if sha(study / case / 'config.json') != digest:
            raise ValueError(f'Frozen config changed: {case}')
    return protocol


def invoke(study, case, mode, endpoint=None, stop_after=None, timeout=None, stage=None):
    source = study / 'source'
    env = {**os.environ, 'PYTHONPATH': str(source), 'PYTHONDONTWRITEBYTECODE': '1',
           'UNICORN_SETTINGS_JSON': json.dumps(read(case / 'config.json')),
           'OMP_NUM_THREADS': '14', 'MKL_NUM_THREADS': '14', 'OMP_WAIT_POLICY': 'PASSIVE',
           'SUMO_HOME': os.environ.get('SUMO_HOME') or str(ROOT.parent / 'software/sumo-1.16.0')}
    env.pop('RAY_ADDRESS', None)
    if mode != 'train':
        env['CUDA_VISIBLE_DEVICES'] = ''
        env['OMP_NUM_THREADS'] = env['MKL_NUM_THREADS'] = '1'
    args = [sys.executable, '-B', '-u', str(source / 'experiment_entry.py'),
            '--case', str(case), '--mode', mode, '--reference', str(study / 'reference')]
    if endpoint:
        args += ['--endpoint', endpoint]
    if stop_after is not None:
        args += ['--stop-after', str(stop_after)]
    if stage is not None:
        args += ['--stage', str(stage)]
    label = mode + ('_' + endpoint if endpoint else '')
    with (case / f'{label}.log').open('a') as stream:
        process = subprocess.Popen(args, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except BaseException:
            import signal
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            raise
    if code:
        raise RuntimeError(f'{case.name} {label} failed ({code}). See {case / (label + ".log")}')


def pairing(study, seeds):
    result = {}
    for seed in seeds:
        cases = [study / 'cases' / f'{name}_seed_{seed}' for name in METHODS]
        if any(not (case / 'first_rollout.json').exists() for case in cases):
            continue
        for name, key in [('initialization.json', 'common_weights_sha256'),
                          ('first_rollout.json', 'common_buffers_sha256')]:
            values = [read(case / name)[key] for case in cases]
            if len(set(values)) != 1:
                raise ValueError(f'Initial pairing failed for seed={seed}, {name}')
        result[str(seed)] = {'common_initial_weights': True, 'first_rollout_common_buffers': True}
    write(study / 'pairing.json', result)
    return result


def execute(study, protocol, until=None):
    until = protocol['updates'] if until is None else until
    if until < 1 or until > protocol['updates'] or until % protocol['base_config']['validation']['interval']:
        raise ValueError('Stage must be a validation boundary within the frozen budget')
    cases = [study / name for name in protocol['cases']]
    if not (study / 'reference/data/metrics.json').exists():
        print('[Reference] MaxPressure on validation seeds', flush=True)
        invoke(study, cases[0], 'reference')
    reference = study / 'reference/data/metrics.json'
    reference_lock = study / 'reference.lock.json'
    if reference_lock.exists():
        if read(reference_lock)['sha256'] != sha(reference):
            raise ValueError('Frozen MaxPressure reference changed')
    else:
        if [r['seed'] for r in read(reference)['episodes']] != protocol['base_config']['validation']['seeds']:
            raise ValueError('Reference validation seeds differ')
        write(reference_lock, {'sha256': sha(reference)})
    for case in cases:
        target = case / 'stages' / str(until)
        if (target / 'completed.json').exists():
            print(f'[Stage already trained] {case.name} update={until}; checking evaluations', flush=True)
        if not (target / 'selection.json').exists():
            print(f'[Training] {case.name}; progress in {case / "train.log"}', flush=True)
            invoke(study, case, 'train', stop_after=until)
        selection = read(target / 'selection.json')
        if selection['completed_updates'] != until:
            raise ValueError(f'Incomplete training: {case.name}')
        pairing(study, protocol['training_seeds'])
        for endpoint in ENDPOINTS:
            weights = target / 'endpoints' / f'{endpoint}.pkl'
            if not weights.exists():
                if endpoint == 'best_queue':
                    print(f'[Evaluation] {case.name}: no eligible best_queue', flush=True)
                    continue
                raise FileNotFoundError(weights)
            report = target / 'evaluation' / endpoint / 'data/metrics.json'
            if report.exists() and read(report).get('comparison', {}).get('checkpoint_sha256') == sha(weights):
                continue
            print(f'[Evaluation] {case.name} {endpoint}', flush=True)
            invoke(study, case, 'evaluate', endpoint, stage=until)
        write(target / 'completed.json', {'updates': until, 'endpoints': selection['endpoints']})
    from analyze import analyze
    analyze(study, until)
    write(study / 'integrity.json', {'production_matches_start': inventory(ROOT) == protocol['production_before'],
                                    'frozen_source_verified': verify(study)['version'] == 1})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'results/grid5x5_400')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 31, 47])
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--until', type=int, default=100,
                        help='Pause and evaluate at this update, within the fixed 400-update budget')
    args = parser.parse_args()
    study = args.output.resolve()
    if not study.is_relative_to(ROOT / 'tests'):
        raise ValueError('Experiment output must be inside this project tests directory')
    study.mkdir(parents=True, exist_ok=True)
    with study_lock(study):
        if args.resume:
            protocol = verify(study)
        else:
            protocol = prepare(study, args.seeds)
        print('Study:', study, flush=True)
        if not args.prepare_only:
            execute(study, protocol, args.until)


if __name__ == '__main__':
    main()

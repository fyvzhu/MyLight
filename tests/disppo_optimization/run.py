"""Four DisPPO ablations, paused at 100 updates; final test evaluation is opt-in."""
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
from study_common import ENDPOINTS, METHODS, inventory, read, sha, source_files, write

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


@contextmanager
def study_lock(study):
    with (study / 'coordinator.lock').open('w') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepare(study, seeds, updates=400, seconds=3600, interval=50, smoke=False, calibration=None, device='cuda', workers=6):
    if len(seeds) != len(set(seeds)) or any(seed < 0 for seed in seeds):
        raise ValueError('Training seeds must be distinct nonnegative integers')
    if (study / 'protocol.json').exists():
        raise FileExistsError('Study exists. Use --resume or select a new output directory.')
    calibration = Path(calibration or HERE / 'results/hybrid_calibration/results.json').resolve()
    evidence = read(calibration)
    if evidence.get('status') != 'passed' or not evidence.get('selected_weights'):
        raise ValueError('Run hybrid_diagnostics.py successfully before preparing a study')
    weights = evidence['selected_weights']
    if not 0 < weights['low'] < weights['high']:
        raise ValueError('Invalid calibrated auxiliary weights')
    original = inventory(ROOT)
    if evidence.get('production_inputs') != original:
        raise ValueError('Production inputs changed since calibration; re-run hybrid_diagnostics.py')
    source = study / 'source'
    source.mkdir()
    for path in source_files(ROOT):
        target = source / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    shutil.copyfile(HERE / 'entry.py', source / 'experiment_entry.py')
    shutil.copyfile(HERE / 'study_common.py', source / '_comparison_common.py')
    shutil.copyfile(HERE / 'variants.py', source / 'variants.py')
    shutil.copyfile(calibration, study / 'calibration.json')
    runner = source / 'runner_unicorn.py'
    runner.write_text(runner.read_text() + '\nimport os as _experiment_os\nif _experiment_os.environ.get("UNICORN_EXPERIMENT_CASE"):\n    from variants import install_runner as _install_experiment_runner, install_progress as _install_experiment_progress\n    import json as _experiment_json\n    _install_experiment_runner(Runner, _experiment_json.loads(_experiment_os.environ["UNICORN_EXPERIMENT_CASE"]))\n    _install_experiment_progress(Runner)\n')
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
                        'networks': [{'name': 'grid_network_5_5', 'workers': workers}]}
    base['validation'] = {'interval': interval, 'num_seeds': 1 if smoke else 5,
                          'seeds': [22001] if smoke else list(range(22001, 22006)),
                          'policy_seed': 2026, 'max_steps': seconds, 'metric': 'ATT'}
    base['evaluation'] = {'algorithm': 'Unicorn', 'checkpoint': None, 'network': 'grid_network_5_5',
                          'seeds': [72001] if smoke else list(range(73001, 73011)),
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
            write(case / 'experiment.json', {'version': 'scalar_mse_empirical_return_quantile_aux_v1',
                'method': method, 'eta': weights['low'] if method == 'hybrid_low' else
                weights['high'] if method == 'hybrid_high' else 0.0})
            cases.append(str(case.relative_to(study)))
    protocol = {'version': 1, 'updates': updates, 'training_seeds': seeds,
        'methods': METHODS, 'cases': cases, 'base_config': base, 'smoke': smoke,
        'baseline': 'Current scalar Unicorn with centered_std_v1; same normalization in all four arms.',
        'primary_endpoint': 'final', 'secondary_endpoints': ['best_att', 'best_queue'],
        'selection': {'att': 'Mean validation ATT with completed trips for every seed.',
                      'queue': 'Mean validation Queue Length; each seed flow >= MaxPressure (ratio 1.0).',
                      'ties': 'Keep earliest update. Test results never select models.'},
        'production_before': original, 'source_hashes': inventory(source),
        'device': device, 'calibrated_weights': weights, 'calibration_sha256': sha(study / 'calibration.json'),
        'experiment_hashes': {name: sha(study / name / 'experiment.json') for name in cases},
        'coordinator_hashes': {name: sha(HERE/name) for name in ('run.py','analyze.py','study_common.py')},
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
    for name, digest in protocol['coordinator_hashes'].items():
        if sha(HERE/name) != digest:
            raise ValueError(f'Coordinator changed since study preparation: {name}')
    if sha(study / 'calibration.json') != protocol['calibration_sha256']:
        raise ValueError('Frozen calibration changed')
    for case, digest in protocol['experiment_hashes'].items():
        if sha(study / case / 'experiment.json') != digest:
            raise ValueError(f'Frozen experiment changed: {case}')
    for case, digest in protocol['case_hashes'].items():
        if sha(study / case / 'config.json') != digest:
            raise ValueError(f'Frozen config changed: {case}')
    return protocol


def invoke(study, case, mode, endpoint=None, stop_after=None, timeout=None, stage=None, split='validation'):
    source = study / 'source'
    env = {**os.environ, 'PYTHONPATH': str(source), 'PYTHONDONTWRITEBYTECODE': '1',
           'UNICORN_SETTINGS_JSON': json.dumps(read(case / 'config.json')),
           'OMP_NUM_THREADS': '14', 'MKL_NUM_THREADS': '14', 'OMP_WAIT_POLICY': 'PASSIVE',
           'SUMO_HOME': os.environ.get('SUMO_HOME') or str(ROOT.parent / 'software/sumo-1.16.0')}
    env.pop('RAY_ADDRESS', None)
    env['UNICORN_EXPERIMENT_CASE'] = json.dumps(read(case / 'experiment.json'))
    env['UNICORN_EXPERIMENT_DEVICE'] = read(study / 'protocol.json')['device']
    env['OPENBLAS_NUM_THREADS'] = '1'
    env['RAY_DEDUP_LOGS'] = '0'
    if env['UNICORN_EXPERIMENT_DEVICE'] == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
        env['OMP_NUM_THREADS'] = env['MKL_NUM_THREADS'] = '1'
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
    args += ['--split', split]
    label = mode + ('_' + split + '_' + endpoint if endpoint else '')
    import selectors
    import time
    import signal
    with (case / f'{label}.log').open('a') as stream:
        process = subprocess.Popen(args, cwd=source, env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, start_new_session=True)
        selector = selectors.DefaultSelector()
        selector.register(process.stdout, selectors.EVENT_READ)
        partial = b''
        began = last_output = time.monotonic()
        try:
            while selector.get_map():
                events = selector.select(timeout=1)
                for key, _ in events:
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    partial += chunk
                    while b'\n' in partial:
                        raw, partial = partial.split(b'\n', 1)
                        line = raw.decode('utf-8', errors='replace')
                        stream.write(line + '\n'); stream.flush()
                        print(f'[{case.name}][{label}] {line}', flush=True)
                    last_output = time.monotonic()
                if time.monotonic() - last_output >= 30:
                    print(f'[{case.name}][{label}] still running; elapsed={time.monotonic()-began:.0f}s', flush=True)
                    last_output = time.monotonic()
                if timeout and time.monotonic()-began > timeout:
                    raise TimeoutError(f'{case.name} {label} exceeded {timeout}s')
            if partial:
                line = partial.decode('utf-8',errors='replace')
                stream.write(line); print(f'[{case.name}][{label}] {line}',flush=True)
            code = process.wait()
        except BaseException:
            # Only the new process group created above belongs to this invocation.
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=10)
            raise
        finally:
            selector.close()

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


def execute(study, protocol, until=None, evaluate_test=False):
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
    for case_index, case in enumerate(cases, 1):
        print(f'[Case {case_index}/{len(cases)}] {case.name}; target update={until}', flush=True)
        target = case / 'stages' / str(until)
        if (target / 'completed.json').exists():
            print(f'[Stage already trained] {case.name} update={until}; checking evaluations', flush=True)
        if not (target / 'selection.json').exists():
            print(f'[Training] {case.name}; progress in {case / "train.log"}', flush=True)
            invoke(study, case, 'train', stop_after=until)
        selection = read(target / 'selection.json')
        if selection['completed_updates'] != until:
            raise ValueError(f'Incomplete training: {case.name}')
        missing_exports = [name for name in selection['endpoints']
                           if not (target / 'endpoints' / f'{name}.pkl').exists()]
        if missing_exports:
            print(f'[Repair] {case.name}: rebuilding committed stage exports {missing_exports}', flush=True)
            invoke(study, case, 'train', stop_after=until)
            selection = read(target / 'selection.json')
        pairing(study, protocol['training_seeds'])
        for split in ('validation', 'test') if evaluate_test else ('validation',):
            for endpoint in ENDPOINTS:
                weights = target / 'endpoints' / f'{endpoint}.pkl'
                if not weights.exists():
                    if endpoint in ('best_att', 'best_queue') and endpoint not in selection['endpoints']:
                        print(f'[Evaluation] {case.name}: no eligible {endpoint}', flush=True)
                        continue
                    raise FileNotFoundError(weights)
                report = target / 'evaluation' / split / endpoint / 'data/metrics.json'
                if report.exists() and read(report).get('comparison', {}).get('checkpoint_sha256') == sha(weights):
                    print(f'[Skip] {case.name} {split}/{endpoint}: verified report already exists', flush=True)
                    continue
                print(f'[Evaluation] {case.name} {split}/{endpoint}', flush=True)
                invoke(study, case, 'evaluate', endpoint, stage=until, split=split)
        write(target / 'completed.json', {'updates': until, 'endpoints': selection['endpoints']})
    from analyze import analyze
    analyze(study, until, 'validation')
    if evaluate_test:
        analyze(study, until, 'test')
    write(study / 'integrity.json', {'production_matches_start': inventory(ROOT) == protocol['production_before'],
                                    'frozen_source_verified': verify(study)['version'] == 1})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'results/hybrid_grid5x5_400')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0])
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--calibration', type=Path, default=HERE/'results/hybrid_calibration/results.json')
    parser.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    parser.add_argument('--evaluate-test', action='store_true', help='Explicit final held-out test evaluation; off during screening')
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
            protocol = prepare(study, args.seeds, calibration=args.calibration, device=args.device)
        print('Study:', study, flush=True)
        if not args.prepare_only:
            execute(study, protocol, args.until, args.evaluate_test)


if __name__ == '__main__':
    main()

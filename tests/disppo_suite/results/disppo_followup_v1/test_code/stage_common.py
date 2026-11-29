"""Frozen inputs for the second DisPPO diagnostic stage; never imported by production."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REFERENCE = HERE.parent / 'results/risk_diagnostics_v1'
OUTPUT = HERE.parent / 'results/disppo_followup_v1'
VERSION = 'conditional_policy_continuations_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def code_inventory(root):
    """Root config changes are recorded separately: another authorized run may edit it."""
    root = Path(root)
    files = list(root.glob('*.py'))
    for folder in ('env', 'models', 'maps'):
        files += list((root / folder).rglob('*.py'))
        files += list((root / folder).rglob('*.xml'))
        files += list((root / folder).rglob('*.json'))
    return {str(p.relative_to(root)): sha(p) for p in sorted(set(files))}


def verify_reference(reference):
    reference = Path(reference)
    protocol = read(reference / 'protocol.json')
    manifest = {'protocol.json': sha(reference / 'protocol.json')}
    for rel, expected in protocol['runtime_hashes'].items():
        key = 'source/' + rel
        if sha(reference / key) != expected:
            raise ValueError('Frozen source changed: ' + key)
        manifest[key] = expected
    for name, expected in protocol['scripts'].items():
        key = 'test_code/' + name
        if sha(reference / key) != expected:
            raise ValueError('Frozen diagnostic helper changed: ' + key)
        manifest[key] = expected
    for method, item in protocol['inputs'].items():
        key = f'inputs/{method}.pkl'
        if sha(reference / key) != item['sha256']:
            raise ValueError('Frozen model changed')
        manifest[key] = item['sha256']
    identities = set()
    paths = sorted((reference / 'trials').glob('*.json'))
    expected = 2 * len(protocol['arguments']['traffic_seeds']) * (
        len(protocol['arguments']['latent_seeds']) * len(protocol['arguments']['action_seeds']) + 1)
    if len(paths) != expected:
        raise ValueError('Incomplete preceding diagnostic')
    for path in paths:
        row = read(path)
        if row['status'] != 'passed' or row['identity'] != digest(protocol) or row['optimizer_updates'] != 0:
            raise ValueError('Invalid preceding trial')
        case = row['case']
        identity = (row['method'], case['traffic_seed'], case['latent_seed'], case['action_seed'], case.get('rng_mode', 'split'))
        if identity in identities:
            raise ValueError('Duplicate preceding trial')
        identities.add(identity)
        archive = path.with_suffix('.npz')
        if sha(archive) != row['arrays_sha256']:
            raise ValueError('Preceding trajectory checksum mismatch')
        manifest[str(path.relative_to(reference))] = sha(path)
        manifest[str(archive.relative_to(reference))] = row['arrays_sha256']
    opt = protocol['arguments']
    expected_keys = {(m, t, v, a, 'split') for m in ('baseline', 'disppo')
                     for t in opt['traffic_seeds'] for v in opt['latent_seeds'] for a in opt['action_seeds']}
    expected_keys |= {(m, t, opt['legacy_policy_seed'], opt['legacy_policy_seed'], 'legacy_joint')
                      for m in ('baseline', 'disppo') for t in opt['traffic_seeds']}
    if identities != expected_keys:
        raise ValueError('Preceding trial grid does not match its protocol')
    return protocol, manifest


def scripts():
    return {p.name: sha(p) for p in sorted(HERE.glob('*.py'))}


def prepare(output, reference, options):
    output, reference = Path(output).resolve(), Path(reference).resolve()
    if (not output.is_relative_to(ROOT / 'tests') or output == reference
            or output.is_relative_to(reference) or reference.is_relative_to(output)):
        raise ValueError('Use a separate tests output outside the preceding experiment')
    parent, manifest = verify_reference(reference)
    if set(options['traffic_seeds']) - set(parent['arguments']['traffic_seeds']):
        raise ValueError('This stage replays only previously diagnosed development seeds')
    expected = {'version': VERSION, 'reference': str(reference), 'input_manifest': manifest,
                'options': options, 'scripts': scripts(),
                'launcher_sha256': sha(HERE.parent / 'suite_common.py'),
                'configuration': parent['configuration'], 'selection_rule': parent['selection_rule'],
                'validation_config': parent['validation_config'],
                'excluded_seeds': parent['excluded_validation_and_final_traffic_seeds'],
                'model_metadata': parent['inputs'], 'optimizer_updates': 0,
                'production_before': code_inventory(ROOT),
                'root_config_at_preparation': sha(ROOT / 'config.yaml')}
    path = output / 'protocol.json'
    if path.exists():
        previous = read(path)
        # The active HeteroLight run may legitimately change only the root YAML.
        expected['root_config_at_preparation'] = previous['root_config_at_preparation']
        if expected != previous:
            raise ValueError('Frozen inputs/code/options changed; use a NEW --output')
        for rel, value in parent['runtime_hashes'].items():
            if sha(output / 'source' / rel) != value:
                raise ValueError('Frozen runtime changed')
        for name, value in parent['scripts'].items():
            if sha(output / 'risk_runtime' / name) != value:
                raise ValueError('Frozen predecessor helper changed')
        for name, value in previous['scripts'].items():
            if sha(output / 'test_code' / name) != value:
                raise ValueError('Frozen follow-up script changed')
        for method, item in parent['inputs'].items():
            if sha(output / 'inputs' / (method + '.pkl')) != item['sha256']:
                raise ValueError('Frozen model changed')
        return previous
    output.mkdir(parents=True, exist_ok=True)
    marker = output / 'preparing.json'
    if any(output.iterdir()) and not marker.exists():
        raise ValueError('Unrecognized output contents')
    write(marker, {'version': VERSION})
    for directory, files, origin in (
        ('source', parent['runtime_hashes'], reference / 'source'),
        ('risk_runtime', parent['scripts'], reference / 'test_code'),
        ('test_code', expected['scripts'], HERE)):
        for rel in files:
            target = output / directory / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(origin / rel, target)
    (output / 'inputs').mkdir(exist_ok=True)
    for method in parent['inputs']:
        shutil.copy2(reference / 'inputs' / (method + '.pkl'), output / 'inputs' / (method + '.pkl'))
    write(path, expected)
    marker.unlink()
    return expected


def launch(output, protocol, worker, job):
    sys.path.insert(0, str(HERE.parent))
    from suite_common import stream_process
    output = Path(output)
    path = output / (job.get('method', 'offline') + '_job.json')
    write(path, job)
    env = {**os.environ, 'PYTHONPATH': str(output / 'source'), 'PYTHONDONTWRITEBYTECODE': '1',
           'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1', 'OMP_WAIT_POLICY': 'PASSIVE',
           'SUMO_HOME': str(ROOT.parent / 'software/sumo-1.16.0'),
           'UNICORN_SETTINGS_JSON': json.dumps(protocol['configuration'])}
    for key in ('RAY_ADDRESS', 'UNICORN_EXPERIMENT_CASE'):
        env.pop(key, None)
    stream_process([sys.executable, '-B', '-u', str(HERE / worker), '--job', str(path)],
                   cwd=output / 'source', env=env, log=output / (job.get('method', 'offline') + '.log'))


def isolation(output, protocol):
    output = Path(output)
    code_ok = code_inventory(ROOT) == protocol['production_before']
    runtime_ok = all(sha(output / rel) == value for rel, value in (
        (key, val) for key, val in protocol['input_manifest'].items()
        if key.startswith('source/') or key.startswith('inputs/')))
    helpers_ok = all(sha(output / 'risk_runtime' / Path(rel).name) == value
                     for rel, value in protocol['input_manifest'].items() if rel.startswith('test_code/'))
    scripts_ok = scripts() == protocol['scripts'] and all(
        sha(output / 'test_code' / name) == value for name, value in protocol['scripts'].items())
    result = {'production_code_unchanged': code_ok,
              'frozen_runtime_and_models_unchanged': runtime_ok,
              'frozen_helpers_unchanged': helpers_ok, 'followup_scripts_unchanged': scripts_ok,
              'root_config_changed_by_external_run': sha(ROOT / 'config.yaml') != protocol['root_config_at_preparation'],
              'root_config_is_not_an_input_to_this_frozen_study': True, 'optimizer_updates': 0}
    write(Path(output) / 'isolation.json', result)
    if not all((code_ok, runtime_ok, helpers_ok, scripts_ok)):
        raise RuntimeError('Code/model inputs changed during follow-up; inspect isolation.json')

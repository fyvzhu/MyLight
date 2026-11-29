"""Read-only inputs and isolated, resumable evaluation for the risk pre-study."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_REFERENCE = HERE.parent / 'results/grid5x5_400'
DEFAULT_OUTPUT = HERE.parent / 'results/risk_diagnostics_v1'
VERSION = 'disppo_risk_diagnostics_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def runtime_files(root):
    """Only the runtime and Grid map; do not copy old models or experiment outputs."""
    root = Path(root)
    files = list(root.glob('*.py')) + [root / 'config.yaml']
    for folder in ('env', 'models'):
        files += list((root / folder).rglob('*.py'))
    files += list((root / 'maps').glob('*.py'))
    files += [p for p in (root / 'maps/grid_network_5_5').iterdir()
              if p.is_file() and p.suffix in ('.py', '.xml', '.sumocfg', '.json')]
    return {str(p.relative_to(root)): sha(p) for p in sorted(set(files))}


def scripts():
    return {p.name: sha(p) for p in sorted(HERE.glob('*.py'))}


def reserved_traffic_seeds(reference, parent):
    """Include the ACTUAL formal models' selection seeds, not only suite seeds."""
    import torch
    reserved = set(parent['base_config']['validation']['seeds']) | set(parent['base_config']['evaluation']['seeds'])
    for item in parent['inputs'].values():
        checkpoint = Path(reference) / item['checkpoint']
        if sha(checkpoint) != item['sha256']:
            raise ValueError('Archived model checksum mismatch')
        saved = torch.load(checkpoint, map_location='cpu')
        reserved.update(saved['validation_seeds'])
    return sorted(reserved)


def prepare(output, reference, arguments):
    output, reference = Path(output).resolve(), Path(reference).resolve()
    if not output.is_relative_to(ROOT / 'tests') or output == reference or output.is_relative_to(reference):
        raise ValueError('Use a separate output directory below tests, outside the reference experiment')
    parent = read(reference / 'protocol.json')
    hashes = runtime_files(reference / 'source')
    if any(parent['source_hashes'].get(k) != v for k, v in hashes.items()):
        raise ValueError('Archived runtime differs from its frozen protocol')
    inputs = {}
    for method in ('baseline', 'disppo'):
        item = parent['inputs'][method]
        checkpoint = reference / item['checkpoint']
        if sha(checkpoint) != item['sha256']:
            raise ValueError('Archived input checkpoint checksum mismatch')
        inputs[method] = {'original': str(checkpoint), 'sha256': item['sha256'],
                          'selected_update': item['selected_update']}
    expected = {'version': VERSION, 'reference': str(reference),
                'reference_protocol_sha256': sha(reference / 'protocol.json'),
                'runtime_hashes': hashes, 'inputs': inputs, 'scripts': scripts(),
                'launcher_sha256': sha(HERE.parent / 'suite_common.py'),
                'arguments': arguments, 'selection_rule': 'trex_inspired_validation_att_v1',
                'validation_config': parent['base_config']['validation'],
                'excluded_validation_and_final_traffic_seeds': reserved_traffic_seeds(reference, parent),
                'actor_updates': 0, 'critic_updates': 0, 'new_checkpoint_selection': False,
                'configuration': parent['base_config'],
                'limits': ['Development diagnostics only; no untouched final test seeds.',
                           'Original formal checkpoints have different selected updates; not a new equal-budget efficacy comparison.',
                           'No risk Actor is trained or automatically approved by this diagnostic.']}
    path = output / 'protocol.json'
    if path.exists():
        old = read(path)
        if old != expected:
            raise ValueError('Frozen inputs/options/scripts changed; use a NEW --output directory')
        for name, item in inputs.items():
            if sha(output / 'inputs' / (name + '.pkl')) != item['sha256']:
                raise ValueError('Frozen model changed')
        if runtime_files(output / 'source') != hashes:
            raise ValueError('Frozen runtime changed')
        if {p.name: sha(p) for p in (output / 'test_code').glob('*.py')} != old['scripts']:
            raise ValueError('Frozen diagnostic scripts changed')
        return old
    output.mkdir(parents=True, exist_ok=True)
    marker = output / 'preparing.json'
    if any(output.iterdir()) and not marker.exists():
        raise ValueError('Output already contains unrecognized files; use a NEW --output')
    write(marker, {'version': VERSION})
    (output / 'test_code').mkdir(exist_ok=True)
    for name in expected['scripts']:
        shutil.copy2(HERE / name, output / 'test_code' / name)
    for rel in hashes:
        dest = output / 'source' / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(reference / 'source' / rel, dest)
    for name, item in inputs.items():
        dest = output / 'inputs' / (name + '.pkl')
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(item['original'], dest)
        if sha(dest) != item['sha256']:
            raise ValueError('Checkpoint changed during snapshot')
    write(path, expected)
    marker.unlink()
    return expected


def child_environment(output, protocol):
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'OMP_WAIT_POLICY': 'PASSIVE',
           'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': str(Path(output) / 'source'),
           'UNICORN_SETTINGS_JSON': json.dumps(protocol['configuration']),
           'SUMO_HOME': str(ROOT.parent / 'software/sumo-1.16.0')}
    for key in ('UNICORN_EXPERIMENT_CASE', 'RAY_ADDRESS'):
        env.pop(key, None)
    return env


def launch(output, protocol, job):
    # Reuse the tested streaming/30-second heartbeat launcher, not its trainer.
    sys.path.insert(0, str(HERE.parent))
    from suite_common import stream_process
    path = Path(output) / (job['method'] + '_job.json')
    write(path, job)
    stream_process([sys.executable, '-B', '-u', str(HERE / 'worker.py'), '--job', str(path)],
                   cwd=Path(output) / 'source', env=child_environment(output, protocol),
                   log=Path(output) / (job['method'] + '_console.log'))

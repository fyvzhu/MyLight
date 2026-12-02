"""Isolated diagnostic utilities. Importing this module never imports Unicorn/Ray."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/'driver_unicorn.py').exists() and (p/'.venv/bin/python').exists())
RISK = ROOT / 'tests/disppo_suite/results/risk_diagnostics_v1'
SUITE = ROOT / 'tests/disppo_suite/results/grid5x5_400'
FORMAL = {
    'baseline': ROOT / 'evaluate_outputs/Unicorn/Unicorn_20261127_105551_147895',
    'disppo': ROOT / 'evaluate_outputs/Unicorn/Unicorn_20261128_001502_394968',
}
TRAFFIC_SEEDS = list(range(1000, 2000, 100))
VERSION = 'disppo_traffic_failure_diagnostics_v1'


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
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def output_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(HERE / 'results') or path == HERE / 'results':
        raise ValueError('Outputs must be in a separate directory inside this test/results/')
    return path


def code_hashes():
    return {p.name: sha(p) for p in sorted(HERE.glob('*.py'))}


def production_hashes():
    files = list(ROOT.glob('*.py')) + [ROOT / 'config.yaml']
    for folder in ('env', 'models', 'maps'):
        files += [p for p in (ROOT / folder).rglob('*') if p.is_file()
                  and '__pycache__' not in p.parts and p.suffix in ('.py', '.json', '.xml', '.sumocfg')]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def low_priority():
    try:
        os.nice(10)
    except OSError:
        pass


def cpu_environment():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'


def verified_risk_records(reference=RISK):
    """Validate the archived model, runtime, identity and every consumed array."""
    reference = Path(reference).resolve()
    p = read(reference / 'protocol.json')
    identity = digest(p)
    manifest = {'protocol.json': sha(reference / 'protocol.json')}
    for rel, expected in p['runtime_hashes'].items():
        f = reference / 'source' / rel
        if sha(f) != expected:
            raise ValueError('Archived runtime mismatch: ' + str(f))
    import yaml
    for method, item in p['inputs'].items():
        f = reference / 'inputs' / (method + '.pkl')
        cfg = yaml.safe_load((FORMAL[method] / 'config.yaml').read_text())
        if sha(f) != item['sha256'] or item['sha256'] != cfg['checkpoint']['sha256']:
            raise ValueError('Archived model is not the original formal model')
        manifest[str(f.relative_to(reference))] = sha(f)
    rows = []
    for f in sorted((reference / 'trials').glob('*.json')):
        d = read(f)
        if d['identity'] != identity or d['status'] != 'passed' or d['optimizer_updates'] != 0:
            raise ValueError('Invalid prior diagnostic: ' + str(f))
        if sha(f.with_suffix('.npz')) != d['arrays_sha256']:
            raise ValueError('Archived trajectory mismatch: ' + str(f))
        manifest[str(f.relative_to(reference))] = sha(f)
        manifest[str(f.with_suffix('.npz').relative_to(reference))] = d['arrays_sha256']
        if d['case'].get('rng_mode', 'split') == 'split':
            rows.append((f, d))
    opt = p['arguments']
    expected = {(m, t, l, a) for m in ('baseline', 'disppo') for t in opt['traffic_seeds']
                for l in opt['latent_seeds'] for a in opt['action_seeds']}
    actual = {(d['method'], d['case']['traffic_seed'], d['case']['latent_seed'], d['case']['action_seed'])
              for _, d in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError('Incomplete or duplicate archived split-RNG grid')
    return rows, manifest

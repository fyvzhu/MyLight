"""Frozen, paired comparison support. Imported only by experiment processes."""
import hashlib
import json
import math
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = ROOT / 'tests/disppo_optimization'
DEFAULT_REFERENCE = LEGACY / 'results/hybrid_grid5x5_400'
DEFAULT_OUTPUT = HERE / 'results/grid5x5_td_lambda'


def invoke(study, case, mode, **kwargs):
    """Reuse the exact frozen coordinator's streaming, heartbeat and private child."""
    import ast
    import json
    import subprocess
    import sys
    path = Path(study) / 'backend_coordinator.py'
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'invoke')
    scope = {**globals(), 'sys': sys, 'subprocess': subprocess}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), scope)
    return scope['invoke'](Path(study), Path(case), mode, **kwargs)


def script_hashes():
    return {p.name: sha(p) for p in sorted(HERE.glob('*.py'))}


def check_reference(reference):
    reference = Path(reference)
    protocol = read(reference / 'protocol.json')
    if inventory(reference / 'source') != protocol['source_hashes']:
        raise ValueError('Reference experiment frozen source changed')
    for case, digest in protocol['case_hashes'].items():
        if sha(reference / case / 'config.json') != digest:
            raise ValueError(f'Reference case settings changed: {case}')
    for case, digest in protocol['experiment_hashes'].items():
        if sha(reference / case / 'experiment.json') != digest:
            raise ValueError(f'Reference experiment metadata changed: {case}')
    return protocol


def stage_input(case, stage, endpoint, split='validation'):
    """Verify the archived model/report binding; never edit the source study."""
    target = Path(case) / 'stages' / str(stage)
    selection = read(target / 'selection.json')
    if endpoint not in selection['endpoints']:
        return None
    weights = target / 'endpoints' / f'{endpoint}.pkl'
    if sha(weights) != selection['endpoints'][endpoint]['sha256']:
        raise ValueError(f'Archived model hash mismatch: {weights}')
    report = target / 'evaluation' / split / endpoint / 'data/metrics.json'
    if report.exists() and read(report)['comparison']['checkpoint_sha256'] != sha(weights):
        raise ValueError(f'Archived evaluation/model mismatch: {report}')
    return weights, report, selection['endpoints'][endpoint]['update']


METHODS = ('baseline', 'scalar_td_lambda', 'disppo')
ENDPOINTS = ('final', 'best_att', 'best_queue')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_files(root):
    root = Path(root)
    files = list(root.glob('*.py')) + [root / 'config.yaml']
    for folder in ('env', 'models', 'maps'):
        files.extend(p for p in (root / folder).rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts)
    return sorted(files)


def inventory(root):
    return {str(p.relative_to(root)): sha(p) for p in source_files(root)}


def queue_score(report, reference):
    """Legacy Queue Length rule, with the original per-seed flow ratio 1.0."""
    rows, refs = report['episodes'], reference['episodes']
    if not rows or [r['seed'] for r in rows] != [r['seed'] for r in refs]:
        raise ValueError('Candidate/reference seeds differ')
    failures = []
    for row, ref in zip(rows, refs):
        queue, flow = row['Queue Length'], row['Trip Completion Rate']
        if (row['completed_vehicles'] <= 0 or queue is None or not math.isfinite(queue)
                or flow is None or not math.isfinite(flow)
                or flow < ref['Trip Completion Rate']):
            failures.append(row['seed'])
    if failures:
        return None, f'completion/validity constraint failed for seeds {failures}'
    return sum(row['Queue Length'] for row in rows) / len(rows), None


def tensor_hash(tensors):
    digest = hashlib.sha256()
    for name, tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(str((name, tuple(value.shape), str(value.dtype))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def fingerprint_initial(model):
    return tensor_hash((name, tensor) for name, tensor in model.state_dict().items()
                       if '.quantile_head.' not in name)


def best_record(history, key):
    valid = [row for row in history if row[key] is not None]
    return min(valid, key=lambda row: (row[key], row['update'])) if valid else None

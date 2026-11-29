"""Frozen, paired comparison support. Imported only by experiment processes."""
import hashlib
import json
import math
import os
from pathlib import Path


METHODS = {
    'baseline': {'ppo_variant': 'unicorn', 'advanced_vae': False, 'clipping': 'fixed_clipping', 'aes': False},
    'disppo': {'ppo_variant': 'disppo', 'advanced_vae': False, 'clipping': 'fixed_clipping', 'aes': False},
    'joint': {'ppo_variant': 'unicorn', 'advanced_vae': True, 'clipping': 'fixed_clipping', 'aes': False},
    'kl2clip': {'ppo_variant': 'unicorn', 'advanced_vae': False, 'clipping': 'kl2clip', 'aes': False},
    'aes': {'ppo_variant': 'unicorn', 'advanced_vae': False, 'clipping': 'fixed_clipping', 'aes': True},
}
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
                     if p.is_file() and p.suffix in ('.py', '.xml', '.json', '.sumocfg')
                     and '__pycache__' not in p.parts)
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

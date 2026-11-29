"""Shared utilities for the single-entry DisPPO development experiment."""
import ast
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = ROOT/'tests/disppo_optimization'
REFERENCE = LEGACY/'results/hybrid_grid5x5_400'
OUTPUT = HERE/'results/grid5x5_400'
METHODS = ('baseline', 'scalar_td_lambda', 'disppo')
ENDPOINTS = ('final', 'best_att', 'best_queue')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def inventory(root):
    root = Path(root)
    files = list(root.glob('*.py'))+[root/'config.yaml']
    for name in ('env', 'models', 'maps'):
        files.extend(p for p in (root/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return {str(p.relative_to(root)): sha(p) for p in sorted(files)}


def scripts():
    return {p.name: sha(p) for p in sorted(HERE.glob('*.py'))}


def extract(source, names, destination):
    text = Path(source).read_text(); lines = text.splitlines(keepends=True)
    nodes = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise ValueError(f'Cannot freeze helpers: {source}')
    Path(destination).write_text('\n\n'.join(''.join(lines[n.lineno-1:n.end_lineno]) for n in nodes))


def invoke(study, case, mode, **kwargs):
    """Keep the tested private-process launcher and its 30-second heartbeat."""
    import subprocess
    import sys
    path = Path(study)/'backend_coordinator.py'
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == 'invoke')
    scope = {**globals(), 'sys':sys, 'subprocess':subprocess}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), str(path), 'exec'), scope)
    return scope['invoke'](Path(study), Path(case), mode, **kwargs)


def stream_process(command, cwd, env, log):
    """Stream and heartbeat; only terminate the subprocess group we created."""
    import selectors
    import signal
    import subprocess
    import time
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with Path(log).open('a') as stream:
        child = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        selector = selectors.DefaultSelector(); selector.register(child.stdout, selectors.EVENT_READ)
        pending = b''; last = time.monotonic()
        def output(line):
            print(line, flush=True); stream.write(line+'\n'); stream.flush()
        try:
            while selector.get_map():
                ready = selector.select(timeout=1)
                for key, _ in ready:
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(key.fileobj); continue
                    pending += chunk
                    while b'\n' in pending:
                        line, pending = pending.split(b'\n',1); output(line.decode(errors='replace'))
                    last = time.monotonic()
                if time.monotonic()-last >= 30:
                    output('[Heartbeat] subprocess is still running'); last = time.monotonic()
            if pending: output(pending.decode(errors='replace'))
            code = child.wait()
            if code: raise RuntimeError(f'Subprocess failed ({code}); see {log}')
        finally:
            selector.close()
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try: child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL); child.wait()

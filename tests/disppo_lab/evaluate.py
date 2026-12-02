"""Explicit held-out evaluation of each case's own frozen best/final checkpoint."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
from lab_common import HERE, environment, read, sha, verify_files, write


def execute(study, until, methods=None, endpoint='best_att', device=None):
    study = Path(study).resolve(); p = read(study/'protocol.json')
    requested_device = device or p['device']
    if requested_device == 'cuda':
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA evaluation requested but unavailable; use explicit --device cpu for a different protocol')
    cases = [study/'cases'/m for m in methods] if methods else sorted((study/'cases').iterdir())
    for case in cases:
        stage = case/'stages'/str(until)
        if not (stage/'complete.json').exists():
            print('[Skip] no requested stage', case.name, until); continue
        cp = stage/(endpoint+'.pkl')
        if not cp.exists(): raise ValueError('No valid selected model yet: '+str(cp))
        complete = read(stage/'complete.json')
        if sha(cp) != complete['checkpoint_hashes'][cp.name]: raise ValueError('Stage checkpoint changed')
        manifest = read(case/'manifest.json'); verify_files(case/'source', manifest['source_hashes'])
        output = study/'evaluations'/str(until)/case.name/endpoint
        marker = output/'complete.json'
        if marker.exists():
            cached = read(marker)
            if cached['checkpoint_sha256'] != sha(cp): raise ValueError('Evaluation cache/checkpoint mismatch')
            if cached['device'] != requested_device: raise ValueError('Existing evaluation uses a different device; preserve it and use a separate output/study')
            print('[Cached evaluation]', case.name, endpoint); continue
        if output.exists():
            raise ValueError('Partial evaluation output exists; rename it before retrying: '+str(output))
        env = environment(study, case, p)
        if requested_device == 'cpu': env['CUDA_VISIBLE_DEVICES'] = ''
        output.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, '-B', '-u', str(case/'source/evaluate_entry.py'),
               '--checkpoint', str(cp), '--output', str(output)]
        # A separate advisory lease prevents overlapping evaluation launches.
        with (study/'evaluation.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with output.with_suffix('.log').open('w') as log:
                child = subprocess.Popen(cmd, cwd=case/'source', env=env, stdout=log, stderr=subprocess.STDOUT)
                while True:
                    try: code = child.wait(timeout=30); break
                    except subprocess.TimeoutExpired: print('[Evaluating]', case.name, endpoint, flush=True)
            if code: raise RuntimeError('Evaluation failed; see '+str(output.with_suffix('.log')))
        write(marker, dict(checkpoint_sha256=sha(cp), device=requested_device,
                           seeds=p['config']['evaluation']['seeds'],
                           policy_seed=p['config']['evaluation']['policy_seed']))
        print('[Evaluated]', case.name, endpoint, flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--study', type=Path, default=HERE/'results/screen_v2')
    a.add_argument('--until', type=int, default=300)
    a.add_argument('--methods', nargs='+', type=str.lower)
    a.add_argument('--endpoint', choices=['best_att', 'final'], default='best_att')
    a.add_argument('--device', choices=['cpu', 'cuda'], help='Default frozen study device; CPU changes evaluation protocol')
    args = a.parse_args(); execute(args.study, args.until, args.methods, args.endpoint, args.device)

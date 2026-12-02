"""Launch frozen native experiments; --until is a stage boundary, not a new budget."""
import argparse
import concurrent.futures
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from lab_common import HERE, ROOT, BATCHES, environment, prepare, prepare_case, read


def validate_methods(methods, study):
    if isinstance(methods, str): raise ValueError('methods must be a list of 1 to 4 method names')
    methods = [m.lower() for m in methods]
    if not 1 <= len(methods) <= 4:
        raise ValueError('Select 1 to 4 methods per invocation')
    if len(set(methods)) != len(methods):
        raise ValueError('Method names must be unique')
    for method in methods:
        if not method.replace('_', '').isalnum(): raise ValueError('Invalid method name: '+method)
        if not (HERE/'plugins'/f'{method}.py').is_file() and not (Path(study)/'cases'/method/'manifest.json').is_file():
            raise ValueError('Unknown method: '+method)
    return methods


def execute(study, methods, until, device='cuda', budget=2500, seed=0,
            smoke=False, parallel=4, local=False, passive=True):
    methods = validate_methods(methods, study)
    if not 1 <= parallel <= 4: raise ValueError('parallel must be between 1 and 4')
    study = Path(study).resolve(); study.mkdir(parents=True, exist_ok=True)
    with (study/'prepare.lock').open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        p = prepare(study, device, budget, seed, smoke)
        if not 0 < until <= budget: raise ValueError('Require 0 < --until <= frozen --budget')
        cases = [prepare_case(study, m, p) for m in methods]
    stop = threading.Event()
    def run(case):
        with (case/'case.lock').open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            cmd = [sys.executable, '-B', '-u', str(case/'source/entry.py'), '--until', str(until)]
            if local: cmd += ['--local-check']
            env = environment(study, case, p, passive)
            with (case/'console.log').open('a') as log:
                child = subprocess.Popen(cmd, cwd=case/'source', env=env, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                print(f'[Started] {case.name} pid={child.pid} until={until}; {case}/console.log', flush=True)
                last_notice = time.monotonic(); interrupted = None
                try:
                    while child.poll() is None:
                        if stop.is_set() and interrupted is None:
                            child.send_signal(__import__('signal').SIGINT); interrupted = time.monotonic()
                        if interrupted is not None and time.monotonic()-interrupted > 45:
                            # Only our new process group, after allowing native Ray cleanup.
                            os.killpg(child.pid, __import__('signal').SIGTERM)
                        try: child.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            if time.monotonic()-last_notice > 30:
                                print(f'[Running] {case.name} pid={child.pid}; follow console.log', flush=True)
                                last_notice = time.monotonic()
                except BaseException:
                    # Only this launcher's direct child; never ray stop or pkill.
                    child.send_signal(__import__('signal').SIGINT)
                    stop.set(); child.wait(); raise
                if child.returncode:
                    stop.set()
                    tail = '\n'.join((case/'console.log').read_text().splitlines()[-25:])
                    raise RuntimeError(f'{case.name} exited {child.returncode}\n{tail}')
            print('[Stage finished]', case.name, until, flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(parallel, len(cases))) as pool:
        tasks = [pool.submit(run, c) for c in cases]
        try:
            for task in concurrent.futures.as_completed(tasks): task.result()
        except BaseException:
            stop.set()
            for task in tasks: task.cancel()
            raise
    return p


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--study', type=Path, default=HERE/'results/screen_v2')
    selection = a.add_mutually_exclusive_group()
    selection.add_argument('--methods', nargs='+', type=str.lower,
                           help='Select 1 to 4 unique methods, e.g. c1 c5; only selected methods run/resume')
    selection.add_argument('--batch', choices=['1', '2'],
                           help='Shortcut for a predefined group of four; default batch 1')
    a.add_argument('--until', type=int, default=300)
    a.add_argument('--budget', type=int, default=2500, help='Frozen total budget; keep unchanged on resume')
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    a.add_argument('--parallel', type=int, choices=range(1, 5), default=4)
    a.add_argument('--smoke', action='store_true', help=argparse.SUPPRESS)
    a.add_argument('--local-check', action='store_true', help=argparse.SUPPRESS)
    args = a.parse_args()
    if args.local_check and (not args.smoke or args.device != 'cpu'):
        a.error('--local-check is CPU smoke correctness only')
    try:
        methods = validate_methods(args.methods or BATCHES[int(args.batch or '1')], args.study)
    except ValueError as error:
        a.error(str(error))
    execute(args.study, methods, args.until, args.device, args.budget, args.seed,
            args.smoke, args.parallel, args.local_check)


if __name__ == '__main__': main()

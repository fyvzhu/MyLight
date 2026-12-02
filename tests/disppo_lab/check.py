"""Real SUMO/PPO, native controls, exact recovery and isolated Ray correctness checks."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
from lab_common import HERE, ROOT, BATCHES, environment, inventory, prepare, prepare_case, read, write
from run import execute


def equal(a, b):
    import torch
    import numpy as np
    if isinstance(a, torch.Tensor): return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray): return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict): return isinstance(b, dict) and a.keys()==b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)): return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a == b


def checkpoint(study, method, n):
    import torch
    return torch.load(Path(study)/'cases'/method/'train/models/checkpoints'/f'checkpoint_{n:08d}.pkl',
                      map_location='cpu', weights_only=False)


def compare(a, b):
    assert equal(a['model_state_dict'], b['model_state_dict']), 'Model recovery/transport differs'
    for key in ('optimizers', 'rng', 'workers', 'summary_window', 'lab'):
        assert equal(a['training_state'][key], b['training_state'][key]), key+' recovery/transport differs'
    for key in ('best_score', 'best_update', 'training_status'):
        assert equal(a['training_state']['selection'][key], b['training_state']['selection'][key]), key+' differs'


def resource_worker(study, kind, barrier, queue):
    os.environ['UNICORN_LAB_STUDY'] = str(study)
    from lab_resources import lease
    barrier.wait()
    with lease(kind):
        start = time.monotonic(); time.sleep(.1); end = time.monotonic()
    queue.put((start, end))


def check_resources(output):
    import multiprocessing as mp
    context = mp.get_context('spawn')
    for kind, capacity in [('sample', 2), ('gpu', 1), ('validation', 1)]:
        queue = context.Queue(); barrier = context.Barrier(4)
        workers = [context.Process(target=resource_worker, args=(output, kind, barrier, queue)) for _ in range(4)]
        for w in workers: w.start()
        intervals = [queue.get(timeout=30) for _ in workers]
        for w in workers: w.join(timeout=10); assert w.exitcode==0
        events = sorted([(a, 1) for a,b in intervals]+[(b, -1) for a,b in intervals])
        active = peak = 0
        for _, delta in events: active += delta; peak = max(peak, active)
        assert peak==capacity, (kind, peak)


def invoke(study, method, until, passive=True, native=False, local=True):
    p = read(Path(study)/'protocol.json'); case = Path(study)/'cases'/method
    env = environment(study, case, p, passive)
    if native: env['UNICORN_LAB_NATIVE_PPO'] = '1'
    cmd = [sys.executable, '-B', '-u', str(case/'source/entry.py'), '--until', str(until)]
    if local: cmd.append('--local-check')
    with (case/'check_console.log').open('a') as log:
        child = subprocess.Popen(cmd, cwd=case/'source', env=env, stdout=log, stderr=subprocess.STDOUT)
        while True:
            try: code = child.wait(timeout=30); break
            except subprocess.TimeoutExpired: print('[Check running]', method, until, 'local=', local, flush=True)
    if code: raise AssertionError((case/'check_console.log').read_text()[-5000:])


def execute_checks(output, ray_check=True):
    import numpy as np
    import torch
    from evaluate import execute as evaluate
    from analyze import execute as analyze
    start = time.monotonic(); before = inventory(ROOT)
    output = Path(output).resolve()
    if output.exists(): raise ValueError('Choose a new --output for a fresh correctness check')
    output.mkdir(parents=True)
    a = output/'resumed'; b = output/'continuous'
    methods = BATCHES[1]+BATCHES[2]
    for group in BATCHES.values():
        p = execute(a, group, 1, 'cpu', 6, 0, True, 4, True)
    initial = checkpoint(a, 'disppo', 0)['model_state_dict']
    for method in methods[2:]:
        other = checkpoint(a, method, 0)['model_state_dict']
        assert all(equal(v, other[k]) for k,v in initial.items())
    print('[Check] all six modules preserve native initialization', flush=True)
    for group in BATCHES.values():
        execute(a, group, 3, 'cpu', 6, 0, True, 4, True)
    # Rebuild an export interrupted after its authoritative atomic checkpoint commit.
    orphan = a/'cases/c5/stages/3'
    for file in orphan.iterdir(): file.unlink()
    invoke(a, 'c5', 3)
    assert (orphan/'complete.json').exists()
    case = a/'cases/c4'
    subprocess.run([sys.executable, '-B', str(HERE/'check_math.py')], cwd=case/'source',
                   env=environment(a, case, p), check=True)
    # Exact same protocol, from scratch without the stage-1 stop.
    p2 = prepare(b, 'cpu', 6, 0, True)
    for m in methods: prepare_case(b, m, p2)
    def continuous(m): invoke(b, m, 3, passive=m not in ('unicorn','disppo'), native=m in ('unicorn','disppo'))
    for group in BATCHES.values():
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(continuous, group): pass
    for m in methods: compare(checkpoint(a, m, 3), checkpoint(b, m, 3))
    print('[Check] all eight resume exactly; both controls match uninstrumented native PPO/rollouts', flush=True)
    for m in methods:
        selection = checkpoint(a, m, 3)['training_state']['selection']
        assert [r['completed_updates'] for r in selection['history']]==[2], 'Off-cadence save added validation'
        log = [json.loads(l) for l in (a/'cases'/m/'training.jsonl').read_text().splitlines()]
        assert [r['completed_updates'] for r in log]==[1,2,3]
        assert all(sorted(r['worker_order'])==[0,1] for r in log)
        trace = np.load(a/'cases'/m/'traces/update_00000001_worker_0.npz')
        f = trace['features']
        for j, lag in enumerate((1,2,4,8)):
            if len(f)>lag: assert np.array_equal(f[lag:,...,(j+1)*8:(j+2)*8], f[lag:,...,:8]-f[:-lag,...,:8])
        if m!='unicorn':
            q = trace['buffer_10']; assert np.all(np.diff(q, axis=-1)>=-1e-6)
        assert (a/'cases'/m/'best_full.pkl').is_file()
    # No full CDF dependency: C6 shares C5's observed local cost, with a frozen threshold.
    c6log = [json.loads(l) for l in (a/'cases/c6/training.jsonl').read_text().splitlines()]
    assert all('old_empirical_threshold' in r['mechanism'] for r in c6log)
    # Extension creates a new case without changing any previous source/manifest.
    extension = HERE/'plugins/extension_probe.py'
    if extension.exists(): raise ValueError('Reserved extension test filename already exists')
    old_manifest = read(a/'cases/disppo/manifest.json')
    try:
        extension.write_text("from lab_method import BaseMethod\nclass Method(BaseMethod):\n    SPEC={'name':'extension_probe','mechanism':'No-op extension API check'}\n")
        execute(a, ['extension_probe'], 1, 'cpu', 6, 0, True, 1, True)
        assert read(a/'cases/disppo/manifest.json')==old_manifest
        execute(a, ['disppo'], 3, 'cpu', 6, 0, True, 1, True)
    finally: extension.unlink(missing_ok=True)
    evaluate(a, 3, ['unicorn','disppo','c1','c5'], device='cpu')
    report = analyze(a, 3); assert len(report['cases'])==8
    if ray_check:
        ray_study = output/'ray'
        rp = prepare(ray_study, 'cpu', 6, 0, True)
        for m in ('disppo','c1'): prepare_case(ray_study, m, rp)
        for m in ('disppo','c1'):
            invoke(ray_study, m, 3, local=False)
            compare(checkpoint(a, m, 3), checkpoint(ray_study, m, 3))
        print('[Check] private Ray and local transport match exactly', flush=True)
    check_resources(output)
    assert not torch.cuda.is_initialized()
    assert inventory(ROOT)==before, 'Production source/config changed'
    result = dict(status='passed', all_eight_real_SUMO_native_PPO=True,
        both_controls_exact_native_PPO_Adam_RNG=True, all_eight_full_state_resume_exact=True,
        original_initialization_preserved=True, off_cadence_stage_no_extra_validation=True,
        original_shuffled_worker_order_preserved=True, causal_history_and_ordered_quantiles=True,
        new_plugin_does_not_invalidate_existing_cases=True, case_specific_heldout_evaluation_and_reports=True,
        private_Ray_matches_local_exactly=ray_check, production_unchanged=True,
        incomplete_stage_export_recovered=True, positive_cost_and_switch_gradient_directions=True,
        four_process_resource_limits_verified=True,
        CUDA_initialized=False, performance_evidence=False, wall_seconds=time.monotonic()-start)
    write(output/'checks.json', result); print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE/'results/checks_release')
    parser.add_argument('--skip-ray', action='store_true')
    args = parser.parse_args(); execute_checks(args.output, not args.skip_ray)

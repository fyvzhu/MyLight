"""Execute official training.train with audited test-only stage/resource hooks."""
import argparse
import ast
import copy
import inspect
import json
import os
from pathlib import Path
import tempfile

from lab_common import digest, read, sha, write


class StageComplete(Exception): pass


def export_boundary(runpath, case, p, manifest, payload, until):
    """Idempotently finish exports after an atomic commit, including crash recovery."""
    from model_io import atomic_save
    n = payload['completed_updates']
    latest = runpath.model/'checkpoints'/f'checkpoint_{n:08d}.pkl'
    write(latest.with_suffix('.json'), dict(sha256=sha(latest), completed_updates=n))
    for marker in latest.parent.glob('checkpoint_*.json'):
        if not marker.with_suffix('.pkl').exists(): marker.unlink()
    def link(target):
        target.parent.mkdir(exist_ok=True, parents=True)
        temporary = target.with_suffix('.tmp'); temporary.unlink(missing_ok=True)
        os.link(latest, temporary); os.replace(temporary, target)
    selection = payload['training_state']['selection']
    if n > 0 and selection['best_update'] == n: link(case/'best_full.pkl')
    if n > 0 and (n % 100 == 0 or n == until or n == p['budget']):
        stage = case/'stages'/str(n)
        if (stage/'complete.json').exists():
            complete = read(stage/'complete.json')
            if complete['manifest_id'] != digest(manifest): raise ValueError('Stage belongs to another method')
            for name, expected in complete['checkpoint_hashes'].items():
                if sha(stage/name) != expected: raise ValueError('Completed stage checkpoint checksum mismatch')
            return
        link(stage/'full.pkl')
        atomic_save({k:v for k,v in payload.items() if k!='training_state'}, stage/'final.pkl')
        if selection['best_weights'] is not None: atomic_save(selection['best_weights'], stage/'best_att.pkl')
        write(stage/'complete.json', dict(completed_updates=n, best_update=selection['best_update'],
            best_score=selection['best_score'], manifest_id=digest(manifest),
            checkpoint_hashes={f.name:sha(f) for f in stage.glob('*.pkl')}, smoke=p['smoke']))


def native_train(training, until):
    tree = ast.parse(inspect.getsource(training.train))
    class Schedule(ast.NodeTransformer):
        save_count = sample_count = 0
        def visit_If(self, node):
            self.generic_visit(node)
            if ast.unparse(node.test) == 'validate_now or completed % TRAIN_PARAMS.CHECKPOINT_INTERVAL == 0':
                self.save_count += 1
                node.test = ast.parse(f'validate_now or completed % TRAIN_PARAMS.CHECKPOINT_INTERVAL == 0 or completed == {until}', mode='eval').body
            return node
        def visit_Assign(self, node):
            if len(node.targets)==1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id=='jobs':
                self.sample_count += 1
                wrapper = ast.parse("with lab_lease('sample'):\n    pass").body[0]
                wrapper.body = [node]; return wrapper
            return node
    transform = Schedule(); tree = transform.visit(tree)
    if (transform.save_count, transform.sample_count) != (1, 1):
        raise ValueError('Native training lifecycle changed; review stage/resource hooks')
    from lab_resources import lease
    scope = dict(training.__dict__); scope['lab_lease'] = lease
    exec(compile(ast.fix_missing_locations(tree), str(Path(training.__file__)), 'exec'), scope)
    return scope['train']


def local_transport(driver, training):
    """Deterministic CPU-only transport for correctness checks, never formal results."""
    import types
    from model_io import capture_rng, restore_rng
    base = driver.Runner.__ray_metadata__.modified_class.__ray_actor_class__
    class Worker:
        def __init__(self, i, run):
            outer = capture_rng()
            try: self.obj = base(i, run); self.rng = capture_rng()
            finally: restore_rng(outer)
        def __getattr__(self, name):
            def call(*args):
                outer = capture_rng(); restore_rng(self.rng)
                try:
                    value = getattr(self.obj, name)(*args); self.rng = capture_rng(); return value
                finally: restore_rng(outer)
            return types.SimpleNamespace(remote=call)
    driver.Runner = types.SimpleNamespace(remote=Worker)
    training.ray = types.SimpleNamespace(init=lambda **kw: None, get=lambda v:v,
        kill=lambda v:None, shutdown=lambda:None, is_initialized=lambda:False)


def execute(until, local=False):
    import torch
    study = Path(os.environ['UNICORN_LAB_STUDY']); case = Path(os.environ['UNICORN_LAB_CASE'])
    p = read(study/'protocol.json'); manifest = read(case/'manifest.json')
    from lab_common import verify_files
    verify_files(case/'source', manifest['source_hashes'])
    import parameters as P
    P.TRAIN_PARAMS.USE_GPU = p['device']=='cuda'; P.TRAIN_PARAMS.NUM_GPU = int(P.TRAIN_PARAMS.USE_GPU)
    if p['smoke']:
        torch.set_num_threads(1); torch.set_num_interop_threads(1)
        P.SAMPLING_RUNTIME_ENV.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    if local and (not p['smoke'] or p['device']!='cpu'): raise ValueError('Local is CPU smoke only')
    if p['device']=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA is unavailable')
    if not 0 < until <= p['budget']: raise ValueError('until exceeds frozen budget')
    import driver_unicorn as driver
    import training
    import lab_runtime as runtime
    from lab_resources import lease
    from model_io import atomic_save
    from run_paths import RunPaths
    run = RunPaths(case/'train', 'train', 'Unicorn')
    for f in (run.model, run.simulation, run.tensorboard): f.mkdir(parents=True, exist_ok=True)
    RunPaths.create = classmethod(lambda cls, stage, algorithm: run)
    checkpoints = sorted((run.model/'checkpoints').glob('checkpoint_????????.pkl'))
    start = 0; saved = None
    if checkpoints:
        path = checkpoints[-1]
        marker = path.with_suffix('.json')
        if marker.exists() and read(marker)['sha256'] != sha(path): raise ValueError('Committed checkpoint checksum mismatch')
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if saved.get('lab', {}).get('manifest_id') != digest(manifest): raise ValueError('Checkpoint method/source mismatch')
        if saved['training_state']['contract'] != training.training_contract('Unicorn'):
            raise ValueError('Native training contract changed')
        start = saved['completed_updates']
        if start > until: raise ValueError('Cannot rewind a case; use archived stage checkpoint in a separate fork')
        training.write_selection(run, saved['training_state']['selection'])
        export_boundary(run, case, p, manifest, saved, until)
    # Logs are transactional at the same boundary as model/optimizers/RNGs.
    training.prepare_aes_log(case/'training.jsonl', start)
    for file in (case/'traces').glob('update_*_worker_*.npz'):
        if int(file.name.split('_')[1]) > start: file.unlink()
    if start == until:
        print('[Cached] already at requested stage', start, flush=True); return
    if local: local_transport(driver, training)
    else:
        ray = training.ray
        if ray.is_initialized(): raise RuntimeError('Refusing to attach to an existing Ray runtime')
        original_init = ray.init
        private = tempfile.mkdtemp(prefix='disppo-lab-ray-', dir='/tmp')
        def init(**kw):
            with lease('sample'):
                # Four private Ray clusters must not each allocate 30% of host RAM.
                return original_init(address='local', _temp_dir=private,
                                     object_store_memory=512*1024**2, **kw)
        ray.init = init
    original_snapshot = training.weights_snapshot
    def snapshot(model, *args, **kwargs):
        value = original_snapshot(model, *args, **kwargs)
        value['lab'] = dict(manifest_id=digest(manifest), method=runtime.METHOD.SPEC)
        return value
    training.weights_snapshot = snapshot
    original_load = training.load_weights
    def load(*args, **kwargs):
        value = original_load(*args, **kwargs)
        runtime.METHOD.restore_extra(args[1], value['training_state']['lab'])
        return value
    training.load_weights = load
    original_commit = training.commit
    def commit(runpath, payload):
        n = payload['completed_updates']
        payload['training_state']['lab'] = runtime.METHOD.extra_state(runtime.MODEL)
        original_commit(runpath, payload)
        export_boundary(runpath, case, p, manifest, payload, until)
        runtime.committed(payload, until)
        if n == until and n < p['budget']: raise StageComplete()
    training.commit = commit
    original_validation = training.run_validation
    def validation(*args, **kwargs):
        runtime.validation_start()
        with lease('validation'): result = original_validation(*args, **kwargs)
        runtime.validation_end(result)
        return result
    training.run_validation = validation
    update = runtime.Update(driver, p, start)
    print('[Lab method]', runtime.METHOD.SPEC, flush=True)
    print('[Lab protocol] frozen budget=', p['budget'], 'stage until=', until,
          'device=', p['device'], 'smoke=', p['smoke'], flush=True)
    train = native_train(training, until)
    try:
        train('Unicorn', driver.Unicorn, driver.Runner, update.combine, update.update,
              driver.write_to_Tensorboard, resume_run=str(run.root) if saved else None)
    except StageComplete:
        print('[Stage] full optimizer/root/Worker RNG state committed at', until, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--until', type=int, required=True)
    parser.add_argument('--local-check', action='store_true')
    args = parser.parse_args(); execute(args.until, args.local_check)

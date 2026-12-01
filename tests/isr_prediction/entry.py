"""Run one arm using the frozen production lifecycle with test-local hooks."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from common import case_dir, read_json, verify, write_json, MILESTONES


class StageComplete(Exception):
    pass


def tensor_hash(items):
    h = hashlib.sha256()
    iterable = sorted(items.items()) if isinstance(items, dict) else enumerate(items)
    for key, value in iterable:
        h.update(str(key).encode())
        value = value.detach().cpu().contiguous()
        h.update(str((tuple(value.shape), str(value.dtype))).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--method', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--until', type=int, required=True)
    args = parser.parse_args()
    study = args.study.resolve()
    protocol = verify(study)
    source = study / 'source'
    # These are the FIRST production imports: all resolve to the frozen snapshot.
    sys.path.insert(0, str(source))
    import torch
    import ray
    import training
    import driver_unicorn as driver
    import parameters as settings
    from run_paths import RunPaths
    from model_io import atomic_save
    from mechanism import Auxiliary, instrument

    if Path(driver.__file__).resolve().parent != source:
        raise RuntimeError('Production imports escaped the frozen source')
    case = case_dir(study, args.method, args.seed)
    case.mkdir(parents=True, exist_ok=True)
    train_root = case / 'train'
    stage = case / 'stages' / str(args.until)
    existing = sorted((train_root / 'models/checkpoints').glob('checkpoint_????????.pkl'))
    saved = torch.load(existing[-1], map_location='cpu') if existing else None
    start = int(saved['completed_updates']) if saved else 0
    if start > args.until:
        raise ValueError('Already past requested budget; choose the current or a later stage')

    original_contract = training.training_contract
    def contract(algorithm):
        return {**original_contract(algorithm), 'isr_study': {
            'version': protocol['version'], 'method': args.method,
            'auxiliary': protocol['auxiliary'], 'smoke': protocol['smoke']}}
    training.training_contract = contract

    state = {'model': None, 'updates': start, 'diagnostics': []}
    class Model(driver.Unicorn):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.__dict__['_isr'] = Auxiliary(self.actor_network, args.method, protocol['auxiliary'])
            state['model'] = self
        def to(self, *a, **kw):
            result = super().to(*a, **kw)
            self._isr.to(next(self.parameters()).device)
            if saved is not None:
                self._isr.load_state_dict(saved['training_state']['isr_prediction'])
                if self._isr.completed_updates != start:
                    raise ValueError('Auxiliary and native training clocks disagree')
            return result

    def create(cls, mode, algorithm):
        train_root.mkdir(parents=True, exist_ok=False)
        run = cls(train_root, mode, algorithm)
        for child in (run.model, run.tensorboard, run.simulation):
            child.mkdir()
        return run
    RunPaths.create = classmethod(create)

    # Isolated Ray head even when another terminal already has an active cluster.
    original_ray_init = ray.init
    ray_dir = tempfile.mkdtemp(prefix='isr-ray-', dir='/tmp')
    def init(**kwargs):
        return original_ray_init(**kwargs, address='local', include_dashboard=False,
                                 object_store_memory=512*1024**2, _temp_dir=ray_dir)
    ray.init = init

    original_commit = training.commit
    def export(payload):
        n = int(payload['completed_updates'])
        selection = payload['training_state']['selection']
        stage.mkdir(parents=True, exist_ok=True)
        weights = {k: v for k, v in payload.items() if k != 'training_state'}
        atomic_save(weights, stage / 'final.pkl')
        if selection['best_weights'] is not None:
            atomic_save(selection['best_weights'], stage / 'best_att.pkl')
        write_json(stage / 'selection.json', {k: v for k, v in selection.items() if k != 'best_weights'})
        write_json(stage / 'complete.json', dict(completed_updates=n, method=args.method,
                   training_seed=args.seed, smoke=protocol['smoke'],
                   auxiliary=payload['training_state']['isr_prediction']['coefficient']))

    def commit(run, payload):
        helper = state['model']._isr
        payload['training_state']['isr_prediction'] = helper.state_dict()
        original_commit(run, payload)
        n = int(payload['completed_updates'])
        if n in MILESTONES and n < 2500:
            atomic_save(payload, run.model / 'milestones' / f'update_{n:08d}.pkl')
        if n == args.until:
            export(payload)
            if n < 2500:
                raise StageComplete()
    training.commit = commit

    diagnostics_path = case / 'mechanism.jsonl'
    if diagnostics_path.exists():
        rows = []
        for line in diagnostics_path.read_text().splitlines():
            try:
                row = json.loads(line)
                if row['completed_updates'] <= start:
                    rows.append(row)
            except json.JSONDecodeError:
                pass
        diagnostics_path.write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows))

    pair_path = study / 'pairing' / f'seed_{args.seed}.json'
    def update(network, device, experience_buffers, **kwargs):
        if state['updates'] == 0:
            identity = dict(initial_weights=tensor_hash(network.state_dict()),
                            first_rollout=tensor_hash(experience_buffers))
            if args.method == 'baseline':
                if pair_path.exists() and read_json(pair_path) != identity:
                    raise RuntimeError('Baseline first batch changed on recovery')
                write_json(pair_path, identity)
            elif not pair_path.exists() or read_json(pair_path) != identity:
                raise RuntimeError('Initial weights/first rollout differ from matched baseline')
            write_json(case / 'paired_initialization.json', identity)
        helper = network._isr
        helper.begin(experience_buffers, device)
        native = instrument(driver.calculate_gradients_ma_ppo, helper)
        started = time.monotonic()
        print(f'[PPO] update={state["updates"]+1}/{args.until} Actor+Critic epochs={settings.NETWORK_PARAMS.K_EPOCH}', flush=True)
        result = native(network, device, experience_buffers, **kwargs)
        helper.finish()
        state['updates'] += 1
        row = dict(completed_updates=state['updates'], seconds=time.monotonic()-started,
                   diagnostic_update=state['updates'] <= 10 or state['updates'] % 50 == 0,
                   **helper.last)
        with diagnostics_path.open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False)+'\n'); stream.flush()
        print(f'[ISR] update={state["updates"]}/{args.until} coefficient={helper.coefficient} '
              f'PPO_seconds={row["seconds"]:.1f}', flush=True)
        return result

    if start == args.until:
        # Repair exports if a network/power failure happened after commit but before export.
        if saved['training_state']['contract'] != contract('Unicorn'):
            raise ValueError('Recovered contract does not match')
        export(saved)
        print(f'[Stage complete] recovered update={start}; no training repeated', flush=True)
        return
    try:
        training.train('Unicorn', Model, driver.Runner, driver.get_global_train_buffer,
                       update, driver.write_to_Tensorboard,
                       str(train_root) if saved is not None else None)
    except StageComplete:
        print(f'[Stage complete] {args.method} update={args.until}; continue with a larger --until', flush=True)
    finally:
        import shutil
        shutil.rmtree(ray_dir, ignore_errors=True)


if __name__ == '__main__':
    main()

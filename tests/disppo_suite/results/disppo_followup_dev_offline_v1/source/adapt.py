"""Install test-local target, coefficient, pairing and rotating-checkpoint hooks."""
import json
from pathlib import Path


def install_runner(remote, experiment):
    from target_variant import install_runner as target_install
    target_install(remote, experiment)


def install_value_scale(experiment):
    from parameters import NETWORK_PARAMS as P
    factor = experiment.get('value_multiplier', 1.)
    if factor <= 0: raise ValueError('Invalid value-loss multiplier')
    P.VL_FACTOR *= factor


def pairing(case, filename, key):
    case = Path(case)
    reference = case.parent/'baseline_seed_0'/filename
    if not reference.exists():
        raise RuntimeError(f'Baseline pairing record is missing: {reference}')
    if json.loads(reference.read_text())[key] != json.loads((case/filename).read_text())[key]:
        raise RuntimeError(f'A/B/C initial pairing mismatch: {filename}; refusing PPO update')
    seen = getattr(pairing, '_seen', set())
    if (str(case),filename) not in seen:
        print(f'[Pairing] {case.name} {filename}: matches baseline', flush=True)
        seen.add((str(case),filename)); pairing._seen = seen


def validate_payload(value):
    required = {'model_state_dict', 'completed_updates', 'training_state'}
    if not required <= value.keys(): raise ValueError('Incomplete recovery checkpoint')
    if not {'optimizers','rng','workers','selection','contract','comparison'} <= value['training_state'].keys():
        raise ValueError('Checkpoint lacks full optimizer/RNG/worker/selection state')


def install_checkpoint_rotation():
    """Write, fsync, reload and hash BEFORE pruning the previous recovery point."""
    import torch
    import training
    from model_io import atomic_save
    from suite_common import read, write, sha
    def commit(run, payload):
        validate_payload(payload)
        folder = run.model/'checkpoints'
        path = folder/f"checkpoint_{payload['completed_updates']:08d}.pkl"
        if path.exists() and path.with_suffix('.json').exists():
            if sha(path)!=read(path.with_suffix('.json'))['sha256']:
                raise ValueError('Existing checkpoint hash mismatch')
            # Endpoint repair on resume is idempotent; avoid replacing an already
            # committed file at the same update and creating a file/manifest window.
            validate_payload(torch.load(path,map_location='cpu'))
            training.write_selection(run,payload['training_state']['selection'])
            print(f'[Checkpoint] reused verified update={payload["completed_updates"]}',flush=True)
            return
        atomic_save(payload,path)
        restored = torch.load(path,map_location='cpu')
        validate_payload(restored)
        if restored['completed_updates'] != payload['completed_updates']:
            raise ValueError('Checkpoint read-back update mismatch')
        write(path.with_suffix('.json'), {'sha256':sha(path),'completed_updates':payload['completed_updates']})
        write(run.root/'resume.json', {'checkpoint':str(path.relative_to(run.root)),
              'sha256':sha(path),'completed_updates':payload['completed_updates'],
              'retained_recovery_points':1})
        for previous in folder.glob('checkpoint_????????.pkl'):
            if previous != path:
                previous.unlink(); previous.with_suffix('.json').unlink(missing_ok=True)
        training.write_selection(run,payload['training_state']['selection'])
        # Keep scalar metrics/history, remove only this suite's regenerable validation CSVs.
        for csv in (run.root/'validation').glob('*/data/*.csv'): csv.unlink()
        print(f'[Checkpoint] verified update={payload["completed_updates"]}; previous recovery point replaced',flush=True)
    training.commit = commit


def recover(case):
    """Accept a complete orphan after interrupted metadata export; never use .tmp."""
    import torch
    from suite_common import read, write, sha
    folder = Path(case)/'train/models/checkpoints'
    # An abruptly killed writer can leave a large .tmp; the per-case process
    # lock guarantees that no active writer owns these files during recovery.
    for pattern in ('checkpoint_????????.pkl.tmp','checkpoint_????????.json.tmp'):
        for temporary in folder.glob(pattern):temporary.unlink()
    candidates = sorted(folder.glob('checkpoint_????????.pkl'),reverse=True)
    for path in candidates:
        value = torch.load(path,map_location='cpu'); validate_payload(value)
        sidecar = path.with_suffix('.json')
        digest = sha(path)
        if sidecar.exists() and read(sidecar)['sha256'] != digest:
            raise ValueError(f'Recovery checkpoint hash mismatch: {path}')
        if not sidecar.exists():
            write(sidecar,{'sha256':digest,'completed_updates':value['completed_updates']})
        write(Path(case)/'train/resume.json',{'checkpoint':str(path.relative_to(Path(case)/'train')),
              'sha256':digest,'completed_updates':value['completed_updates'],'retained_recovery_points':1})
        for older in candidates[1:]:
            older.unlink();older.with_suffix('.json').unlink(missing_ok=True)
        print(f'[Resume] complete recovery point: {value["completed_updates"]}',flush=True)
        return value['completed_updates']
    return 0

"""Read-only access to the previous study; all new outputs stay in this suite."""
import importlib.util
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / 'tests/isr_prediction'
DEFAULT_STUDY = PREVIOUS / 'results/isr_grid5x5_v1'


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


legacy = load_module('isr_previous_files', PREVIOUS / 'common.py')
digest, inventory = legacy.digest, legacy.inventory
write_json, read_json, command = legacy.write_json, legacy.read_json, legacy.command


def configure(study, workers=1):
    """Must be called before any production imports, in a fresh process."""
    protocol = legacy.verify(study)
    config = json.loads(json.dumps(protocol['config']))
    config['training']['networks'][0]['workers'] = workers
    os.environ['UNICORN_SETTINGS_JSON'] = json.dumps(config)
    sys.path.insert(0, str(Path(study) / 'source'))
    return protocol


def old_mechanism():
    return load_module('isr_previous_objective', PREVIOUS / 'mechanism.py')


def load_model(study, method, seed, until, kind='final'):
    import torch
    from models.Unicorn import Unicorn
    path = Path(study) / 'cases' / f'{method}_seed_{seed}' / 'stages' / str(until) / f'{kind}.pkl'
    saved = torch.load(path, map_location='cpu')
    schema = saved['schema']
    model = Unicorn(schema['input_dim'], 25, schema['int_vec_dim'], 1e-4, 2e-4,
                    ppo_variant='unicorn')
    model.load_state_dict(saved['model_state_dict'])
    return model.eval(), path


def load_episodes(study, seed, until):
    import numpy as np
    folder = Path(study) / 'common_data' / f'seed_{seed}_stage_{until}'
    baseline = Path(study) / 'cases' / f'baseline_seed_{seed}' / 'stages' / str(until) / 'best_att.pkl'
    protocol = read_json(Path(study) / 'protocol.json')
    result, identities = [], []
    for traffic in protocol['representation_seeds']:
        path = folder / f'episode_{traffic}.npz'
        meta = read_json(path.with_suffix('.json'))
        if digest(path) != meta['dataset_sha256'] or digest(baseline) != meta['baseline_sha256']:
            raise ValueError(f'Changed common trajectory or collection checkpoint: {path}')
        with np.load(path, allow_pickle=False) as stored:
            values = {k: stored[k] for k in stored.files}
        validate_episode(values)
        result.append(values)
        identities.append(dict(path=str(path), **meta, traffic_seed=traffic))
    if len(result) != 2:
        raise ValueError('Need two distinct whole episodes for train/test split')
    return result, identities


def validate_episode(values):
    import numpy as np
    obs, nxt, action, mask = [values[k] for k in ('obs', 'next_obs', 'actions', 'mask')]
    if obs.ndim != 4 or obs.shape != nxt.shape or obs.shape[-1] != 8:
        raise ValueError('Requires V1 movement observations with 8 channels')
    if not np.array_equal(nxt[:-1], obs[1:]):
        raise ValueError('Broken adjacent-state alignment')
    if len(obs) < 5 or obs.shape[:2] != action.shape or mask.shape[:2] != action.shape:
        raise ValueError('Invalid episode layout')
    if action.min() < 0 or action.max() >= mask.shape[-1]:
        raise ValueError('Invalid action index')
    if np.take_along_axis(mask, action[..., None], axis=-1).any():
        raise ValueError('Masked action in episode')
    if any(not np.isfinite(v).all() for v in values.values()):
        raise ValueError('Nonfinite trajectory')

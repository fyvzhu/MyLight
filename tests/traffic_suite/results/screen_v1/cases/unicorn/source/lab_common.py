"""Immutable experiment inputs; adding a plugin never changes an existing case."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/'driver_unicorn.py').exists())
VERSION = 'traffic_disppo_lab_v2'
BATCHES = {1: ['unicorn', 'disppo', 'c1', 'c2'], 2: ['c3', 'c4', 'c5', 'c6']}
CORE = ['lab_common.py', 'lab_runtime.py', 'lab_traffic.py', 'lab_method.py',
        'lab_resources.py', 'entry.py', 'evaluate_entry.py']


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.replace(temporary, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def inventory(root):
    root = Path(root)
    files = list(root.glob('*.py')) + [root/'config.yaml']
    for folder in ('env', 'models'):
        files += list((root/folder).rglob('*.py'))
    files += list((root/'maps').glob('*.py'))
    # Keep all static network inputs, not the generated historical outputs.
    import yaml
    cfg = yaml.safe_load((root/'config.yaml').read_text())
    for item in cfg['training']['networks']:
        files += [p for p in (root/'maps'/item['name']).rglob('*')
                  if p.is_file() and p.suffix in ('.py', '.xml', '.json', '.sumocfg')]
    return {str(p.relative_to(root)): sha(p) for p in sorted(set(files))}


def verify_files(root, hashes):
    for name, expected in hashes.items():
        if sha(Path(root)/name) != expected:
            raise ValueError('Frozen file changed: '+str(Path(root)/name))


def prepare(study, device='cuda', budget=2500, seed=0, smoke=False):
    import yaml
    study = Path(study).resolve()
    if not study.is_relative_to(ROOT/'tests/disppo_lab/results'):
        raise ValueError('--study must be inside tests/disppo_lab/results/')
    if (study/'protocol.json').exists():
        p = read(study/'protocol.json')
        if (p['device'], p['budget'], p['seed'], p['smoke']) != (device, budget, seed, smoke):
            raise ValueError('Device/budget/seed/smoke are frozen; use another study for a new protocol')
        verify_files(study/'native', p['native_hashes'])
        verify_files(study/'framework', p['core_hashes'])
        if {n: sha(HERE/n) for n in CORE} != p['core_hashes']:
            raise ValueError('Framework core changed. Keep the archived study unchanged; use --study tests/disppo_lab/results/screen_v2 for the internal-link ownership fix.')
        return p
    study.mkdir(parents=True, exist_ok=True)
    if any(f.name != 'prepare.lock' for f in study.iterdir()):
        raise ValueError('Unrecognized partial study; choose an empty --study directory')
    hashes = inventory(ROOT)
    for name in hashes:
        dst = study/'native'/name; dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT/name, dst)
    cfg = yaml.safe_load((ROOT/'config.yaml').read_text())
    if cfg['training']['mode'] != 'single' or cfg.get('aes') or cfg.get('advanced_vae'):
        raise ValueError('This registered suite requires native single-network training with AES/advanced VAE disabled')
    if cfg['clipping'] != 'fixed_clipping' or len(cfg['training']['networks']) != 1:
        raise ValueError('Review suite compatibility before changing clipping/network plan')
    cfg = copy.deepcopy(cfg); cfg['max_episodes'] = budget; cfg['training']['seed'] = seed
    if not smoke and cfg['training']['networks'][0]['workers'] != 6:
        raise ValueError('The agreed formal experiment requires six Workers per algorithm')
    if smoke:
        cfg['training']['networks'][0]['workers'] = 2
        cfg['validation'].update(interval=2, num_seeds=1, seeds=[2000], max_steps=600)
        cfg['evaluation'].update(seeds=[1000], max_steps=600)
        cfg['checkpoints'].update(interval=2, keep=2)
    if cfg['early_stopping']['enabled']:
        raise ValueError('Disable native early stopping before this fixed-budget comparison')
    core = {n: sha(HERE/n) for n in CORE}
    for name in core:
        dst = study/'framework'/name; dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(HERE/name, dst)
    p = dict(version=VERSION, config=cfg, device=device, budget=budget, seed=seed, smoke=smoke,
             native_hashes=hashes, core_hashes=core, batches=BATCHES,
             source_config_sha256=sha(ROOT/'config.yaml'),
             resources=dict(sampling_groups=2, update_groups=1, validation_groups=1),
             selection='Unchanged native mean ATT over the frozen validation seeds; diagnostics never select checkpoints.',
             detail_every=100, cost_window=2 if smoke else 8,
             limits=['300 updates are an early screen, not a 2500-update superiority claim.',
                     'One training seed is not evidence of training-seed robustness.',
                     'Receiving blockage is a physical proxy, not a causal spillback label.',
                     'C6 uses an empirical excess-cost surrogate, not exact trajectory CVaR optimization.'])
    if inventory(ROOT) != hashes: raise RuntimeError('Production inputs changed while being copied')
    write(study/'protocol.json', p)
    return p


def prepare_case(study, method, p):
    if not method.replace('_', '').isalnum(): raise ValueError('Invalid method name')
    case = Path(study)/'cases'/method
    if (case/'manifest.json').exists():
        m = read(case/'manifest.json'); verify_files(case/'source', m['source_hashes'])
        if m['protocol_id'] != digest(p): raise ValueError('Case protocol mismatch')
        # Resume its archived plugin even if the working copy has been edited.
        return case
    plugin = HERE/'plugins'/f'{method}.py'
    if not plugin.is_file(): raise ValueError('Unknown plugin '+method)
    if case.exists() and any(f.name != 'case.lock' for f in case.iterdir()):
        raise ValueError('Incomplete case snapshot; use a new case/study')
    src = case/'source'; shutil.copytree(Path(study)/'native', src)
    for name in CORE: shutil.copy2(Path(study)/'framework'/name, src/name)
    shutil.copy2(plugin, src/'lab_plugin.py')
    cfg = copy.deepcopy(p['config']); cfg['ppo_variant'] = 'unicorn' if method == 'unicorn' else 'disppo'
    cfg['evaluation']['checkpoint'] = str(case/'train/models/best_model.pkl')
    (src/'config.yaml').write_text(__import__('yaml').safe_dump(cfg, sort_keys=False))
    model = src/'models/Unicorn.py'
    model.write_text(model.read_text()+'\nfrom lab_runtime import install_model\ninstall_model(Unicorn)\n')
    runner = src/'runner_unicorn.py'
    runner.write_text(runner.read_text()+'\nfrom lab_runtime import install_runner\ninstall_runner(Runner)\n')
    evaluator = src/'evaluator_rl.py'
    # Bootstrap before its __main__ block as well as on regular imports.
    text = evaluator.read_text(); anchor = "if __name__ == '__main__':"
    addition = '\nfrom lab_runtime import install_evaluator\ninstall_evaluator(Evaluator)\n\n'
    if anchor in text: text = text.replace(anchor, addition+anchor, 1)
    else: text += addition
    evaluator.write_text(text)
    if p['smoke']:
        f = src/'parameters.py'; text = f.read_text()
        if text.count('MAX_SUMO_STEP       = 3600') != 1: raise ValueError('Review smoke horizon anchor')
        f.write_text(text.replace('MAX_SUMO_STEP       = 3600', 'MAX_SUMO_STEP       = 150'))
    files = {str(f.relative_to(src)): sha(f) for f in src.rglob('*') if f.is_file()}
    write(case/'settings.json', cfg)
    write(case/'manifest.json', dict(method=method, protocol_id=digest(p), plugin_sha256=sha(plugin), source_hashes=files))
    return case


def environment(study, case, p, passive=True):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
               PYTHONPATH=str(case/'source'), UNICORN_SETTINGS_JSON=json.dumps(read(case/'settings.json')),
               UNICORN_LAB_STUDY=str(Path(study).resolve()), UNICORN_LAB_CASE=str(case.resolve()),
               UNICORN_LAB_PASSIVE=str(int(passive)),
               SUMO_HOME=str(ROOT.parent/'software/sumo-1.16.0'))
    env.pop('RAY_ADDRESS', None)
    if p['device'] == 'cpu': env['CUDA_VISIBLE_DEVICES'] = ''
    if p['smoke']: env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    return env

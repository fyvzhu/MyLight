"""Immutable inputs for test-only A–F experiments; no production writes."""
import copy
import importlib.util
import os
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENGINE = ROOT / 'tests/disppo_lab'
spec = importlib.util.spec_from_file_location('traffic_suite_shared', ENGINE / 'lab_common.py')
shared = importlib.util.module_from_spec(spec); spec.loader.exec_module(shared)
read, write, sha, digest = shared.read, shared.write, shared.sha, shared.digest
METHODS = ('unicorn', 'a', 'b', 'c', 'd', 'e', 'f', 'f_uniform')
OWN = ('lab_runtime.py', 'methods.py', 'features.py', 'timing.py', 'critic_balance.py', 'teacher.py', 'teacher_replay.py', 'curriculum.py')
COPIES = {'entry.py':'entry.py', 'lab_common.py':'lab_common.py', 'lab_resources.py':'lab_resources.py',
          'engine_traffic.py':'lab_traffic.py', 'evaluate_entry.py':'evaluate_entry.py'}


def select_methods(methods):
    if isinstance(methods, str): raise ValueError('Supply 1–4 distinct method names')
    names = [m.lower() for m in methods]
    if not 1 <= len(names) <= 4 or len(set(names)) != len(names) or any(m not in METHODS for m in names):
        raise ValueError('Select 1–4 unique methods from: ' + ' '.join(METHODS))
    return names


def progress_text(name, state):
    done = state.get('computed_updates', state.get('committed_updates', 0))
    message = f"[{name}] {state.get('phase','starting')} update={done}/{state.get('until','?')} committed={state.get('committed_updates',0)}"
    if 'reward' in state: message += f" reward={state['reward']:.3f}"
    if 'best_att' in state and state['best_att'] is not None: message += f" best_ATT={state['best_att']:.3f}"
    if 'seconds' in state: message += f" elapsed={state['seconds']:.0f}s"
    return message


def prepare(study, device='cuda', budget=2500, seed=0, smoke=False):
    import yaml
    study = Path(study).resolve()
    if not study.is_relative_to(HERE / 'results'): raise ValueError('Use --study inside tests/traffic_suite/results')
    if (study/'protocol.json').exists():
        p = read(study/'protocol.json')
        if (p['device'],p['budget'],p['seed'],p['smoke']) != (device,budget,seed,smoke):
            raise ValueError('Device/budget/seed/smoke are frozen; use a new study')
        shared.verify_files(study/'native',p['native_hashes'])
        shared.verify_files(study/'framework',p['core_hashes'])
        # Existing studies always resume their own archived implementation.
        return p
    study.mkdir(parents=True,exist_ok=True)
    if any(f.name!='prepare.lock' for f in study.iterdir()): raise ValueError('Unrecognized partial study')
    cfg = yaml.safe_load((ROOT/'config.yaml').read_text())
    if cfg['training']['mode']!='single' or len(cfg['training']['networks'])!=1:
        raise ValueError('This initial suite supports one source network')
    if cfg['training']['networks'][0]['name']!='grid_network_5_5':
        raise ValueError('F traffic contexts are registered for Grid5x5; review before extending maps')
    if cfg['aes'] or cfg['advanced_vae'] or cfg['clipping']!='fixed_clipping' or cfg['early_stopping']['enabled']:
        raise ValueError('Preserve native fixed PPO without old experimental modules')
    if not smoke and cfg['training']['networks'][0]['workers']!=6: raise ValueError('Preserve six Workers')
    cfg=copy.deepcopy(cfg);cfg['ppo_variant']='unicorn';cfg['max_episodes']=budget;cfg['training']['seed']=seed
    if smoke:
        cfg['training']['networks'][0]['workers']=2
        cfg['validation'].update(interval=2,num_seeds=1,seeds=[2000],max_steps=150)
        cfg['evaluation'].update(seeds=[1000],max_steps=150)
        cfg['checkpoints'].update(interval=1,keep=2)
    native=shared.inventory(ROOT)
    for name in native:
        dst=study/'native'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dst)
    (study/'framework').mkdir()
    for name,source in COPIES.items():shutil.copy2(ENGINE/source,study/'framework'/name)
    for name in OWN:shutil.copy2(HERE/name,study/'framework'/name)
    core={f.name:sha(f) for f in (study/'framework').glob('*.py')}
    p=dict(version='unicorn_traffic_suite_v1',device=device,budget=budget,seed=seed,smoke=smoke,config=cfg,
           native_hashes=native,core_hashes=core,resources=dict(sample=2,gpu=1,validation=1),
           selection='Unchanged native mean ATT over frozen validation seeds; each case selects its own weights.',
           method_configs={m:dict(method=m,seed=seed,context_dim=3 if m=='a' else 6 if m in ('b','c') else 0,
               teacher=dict(horizon=30 if smoke else 60,alternatives=1 if smoke else 2,margin=.01,
                   max_simseconds=60 if smoke else 180,max_total_simseconds=6000,every=1 if smoke else 10,queries=1 if smoke else 2,
                   query_steps=[2] if smoke else [40,120]),
               balance=dict(num_groups=2,scale_floor=1.,max_scale_ratio=2.),
               curriculum=dict(nominal_fraction=.6,seed=seed),detail_every=25,
               imitation_weight=.05,imitation_decay_updates=300) for m in METHODS},
           limits=['Smoke tests establish correctness, not traffic efficacy.',
               'A changes action timing and observation clock; E adds teacher simulation budget; B/C add measured information.',
               'F/f_uniform change training demand only; validation always uses original source demand.',
               'No method is a claimed full reproduction of the source papers.'])
    if shared.inventory(ROOT)!=native:raise RuntimeError('Production changed while snapshotting')
    write(study/'protocol.json',p);return p


def prepare_case(study, method, p):
    import yaml
    if method not in METHODS:raise ValueError('Unknown method')
    case=Path(study)/'cases'/method
    if (case/'manifest.json').exists():
        manifest=read(case/'manifest.json');shared.verify_files(case/'source',manifest['source_hashes'])
        if manifest['protocol_id']!=digest(p):raise ValueError('Case protocol mismatch')
        return case
    if case.exists():raise ValueError('Partial case snapshot; use a fresh study')
    src=case/'source';shutil.copytree(Path(study)/'native',src)
    for file in (Path(study)/'framework').glob('*.py'):shutil.copy2(file,src/file.name)
    entry=src/'entry.py';body=entry.read_text()
    anchor='        export_boundary(runpath, case, p, manifest, payload, until)'
    if body.count(anchor)!=1:raise ValueError('Review native commit progress hook')
    body=body.replace(anchor,anchor+'\n        runtime.committed(payload, until)',1)
    anchor="        with lease('validation'): return original_validation(*args, **kwargs)"
    if body.count(anchor)!=1:raise ValueError('Review native validation progress hook')
    body=body.replace(anchor,"        runtime.validation_start()\n        with lease('validation'): result = original_validation(*args, **kwargs)\n        runtime.validation_end(result)\n        return result",1)
    entry.write_text(body)
    cfg=copy.deepcopy(p['config']);cfg['evaluation']['checkpoint']=str(case/'train/models/best_model.pkl')
    (src/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    write(src/'screen_config.json',p['method_configs'][method])
    for name,code in [('models/Unicorn.py','from lab_runtime import install_model\ninstall_model(Unicorn)'),
                      ('runner_unicorn.py','from lab_runtime import install_runner\ninstall_runner(Runner)'),
                      ('env/matsc.py','from lab_runtime import install_env\ninstall_env(MATSC_Env)')]:
        file=src/name;file.write_text(file.read_text()+'\n'+code+'\n')
    file=src/'evaluator_rl.py';body=file.read_text();anchor="if __name__ == '__main__':"
    addition='\nfrom lab_runtime import install_evaluator\ninstall_evaluator(Evaluator)\n\n'
    file.write_text(body.replace(anchor,addition+anchor,1) if anchor in body else body+addition)
    if method=='a':
        file=src/'parameters.py';file.write_text(file.read_text()+
            '\n# A: discount measured on a five-second execution clock.\nNETWORK_PARAMS.GAMMA = NETWORK_PARAMS.GAMMA ** (5. / 15.)\n')
        file=src/'runner_unicorn.py';body=file.read_text()
        if body.count('gamma * 0.95')!=1:raise ValueError('Review native scalar GAE anchor')
        file.write_text(body.replace('gamma * 0.95','gamma * (0.95 ** (5. / 15.))'))
    if p['smoke']:
        file=src/'parameters.py';body=file.read_text()
        if body.count('MAX_SUMO_STEP       = 3600')!=1:raise ValueError('Review smoke horizon anchor')
        file.write_text(body.replace('MAX_SUMO_STEP       = 3600','MAX_SUMO_STEP       = 150'))
    write(case/'settings.json',cfg)
    write(case/'manifest.json',dict(method=method,protocol_id=digest(p),
          source_hashes={str(f.relative_to(src)):sha(f) for f in src.rglob('*') if f.is_file()}))
    return case


def environment(study,case,p):
    env=shared.environment(study,case,p)
    env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               UNICORN_SCREEN_METHOD=case.name)
    return env

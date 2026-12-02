"""Isolated study setup; reuse audited native-training infrastructure read-only."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
ENGINE=ROOT/'tests/disppo_lab'
spec=importlib.util.spec_from_file_location('shared_lab_utilities',ENGINE/'lab_common.py')
shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared)
read,write,sha,digest=shared.read,shared.write,shared.sha,shared.digest
METHODS=('unicorn','head_only','critic_world','critic_transport','critic_successor','actor_context')
COPIES={'lab_common.py':ENGINE/'lab_common.py','engine_runtime.py':ENGINE/'lab_runtime.py',
        'engine_method.py':ENGINE/'lab_method.py','engine_traffic.py':ENGINE/'lab_traffic.py',
        'lab_resources.py':ENGINE/'lab_resources.py','entry.py':ENGINE/'entry.py',
        'evaluate_entry.py':ENGINE/'evaluate_entry.py',
        'world_measurements.py':ROOT/'tests/traffic_phase_branches/measurements.py'}
OWN=('lab_method.py','lab_runtime.py','lab_traffic.py','world_aux.py')


def prepare(study,device='cuda',budget=2500,seed=0,smoke=False,reference=None):
    study=Path(study).resolve()
    if not study.is_relative_to(HERE/'results'):raise ValueError('Study must be under this framework/results')
    if (study/'protocol.json').exists():
        p=read(study/'protocol.json')
        if (p['device'],p['budget'],p['seed'],p['smoke'])!=(device,budget,seed,smoke):raise ValueError('Frozen protocol mismatch')
        shared.verify_files(study/'native',p['native_hashes']);shared.verify_files(study/'framework',p['core_hashes'])
        if {n:sha(HERE/n) for n in OWN}!=p['own_hashes']:raise ValueError('Implementation changed; use a new study')
        return p
    study.mkdir(parents=True,exist_ok=True)
    if any(f.name!='prepare.lock' for f in study.iterdir()):raise ValueError('Use an empty study')
    reference=Path(reference).resolve() if reference else None
    if reference:
        rp=read(reference/'protocol.json')
        if rp['device']!=device or rp['seed']!=seed or rp['budget']!=budget or rp['smoke']:raise ValueError('Reference protocol mismatch')
        native=reference/'native';hashes=rp['native_hashes'];shared.verify_files(native,hashes)
        cfg=copy.deepcopy(rp['config'])
    else:
        native=ROOT;hashes=shared.inventory(ROOT)
        import yaml
        cfg=yaml.safe_load((ROOT/'config.yaml').read_text())
    cfg=copy.deepcopy(cfg);cfg.update(max_episodes=budget,ppo_variant='unicorn')
    cfg['training']['seed']=seed
    if cfg['training']['mode']!='single' or cfg['aes'] or cfg['advanced_vae'] or cfg['clipping']!='fixed_clipping':raise ValueError('Review native compatibility')
    if cfg['early_stopping']['enabled']:raise ValueError('Fixed-budget study requires native early stopping disabled')
    if not smoke and cfg['training']['networks'][0]['workers']!=6:raise ValueError('Preserve six formal Workers')
    if smoke:
        cfg['training']['networks'][0]['workers']=2
        cfg['validation'].update(interval=2,num_seeds=1,seeds=[2000],max_steps=600)
        cfg['evaluation'].update(seeds=[1000],max_steps=600)
        cfg['checkpoints'].update(interval=2,keep=2)
    for name in hashes:
        out=study/'native'/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(native/name,out)
    framework=study/'framework';framework.mkdir()
    for name,path in COPIES.items():shutil.copy2(path,framework/name)
    for name in OWN:shutil.copy2(HERE/name,framework/name)
    p=dict(version='traffic_world_rebuild_v1',device=device,budget=budget,seed=seed,smoke=smoke,
        config=cfg,native_hashes=hashes,core_hashes={f.name:sha(f) for f in framework.glob('*.py')},
        own_hashes={n:sha(HERE/n) for n in OWN},reference_study=str(reference) if reference else None,
        methods=METHODS,resources=dict(sampling_groups=2,update_groups=1,validation_groups=1),cost_window=2 if smoke else 8,
        world=dict(channels=['native_reward_div100','next_approach_stock','arrivals','discharge','teleport_exit',
                            'next_queue','next_receiving_free','next_pending','next_outstanding','yellow_fraction'],
                   gradient_cap=.05,conservation_weight=.1,ema_decay=.99,context_bound=.1,initialization_seed=72619),
        limits=['Small smoke checks verify code and mechanism, not traffic superiority.',
                'Borrowed world prediction / successor-feature ideas, not full DreamerV3 or TD-JEPA.',
                'No clustering, router, expert mixture or frozen action-probability intervention.'])
    write(study/'protocol.json',p);return p


def case(study,method,p):
    if method not in METHODS:raise ValueError(method)
    case=Path(study)/'cases'/method
    if (case/'manifest.json').exists():
        m=read(case/'manifest.json');shared.verify_files(case/'source',m['source_hashes'])
        if m['protocol_id']!=digest(p):raise ValueError('Case mismatch')
        return case
    if case.exists():raise ValueError('Partial case; preserve it and use a fresh study')
    src=case/'source';shutil.copytree(Path(study)/'native',src)
    for f in (Path(study)/'framework').glob('*.py'):shutil.copy2(f,src/f.name)
    (src/'lab_plugin.py').write_text(f"from lab_method import WorldMethod\nclass Method(WorldMethod):\n    name = {method!r}\n    SPEC = dict(name={method!r}, mechanism='traffic world reconstruction v1')\n")
    cfg=copy.deepcopy(p['config']);cfg['evaluation']['checkpoint']=str(case/'train/models/best_model.pkl')
    import yaml
    (src/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    for filename,addition in [('models/Unicorn.py','from lab_runtime import install_model\ninstall_model(Unicorn)'),
                              ('runner_unicorn.py','from lab_runtime import install_runner\ninstall_runner(Runner)')]:
        path=src/filename;path.write_text(path.read_text()+'\n'+addition+'\n')
    path=src/'evaluator_rl.py';text=path.read_text();addition='\nfrom lab_runtime import install_evaluator\ninstall_evaluator(Evaluator)\n\n'
    anchor="if __name__ == '__main__':"
    path.write_text(text.replace(anchor,addition+anchor,1) if anchor in text else text+addition)
    if p['smoke']:
        path=src/'parameters.py';text=path.read_text()
        if text.count('MAX_SUMO_STEP       = 3600')!=1:raise ValueError('Review smoke horizon')
        path.write_text(text.replace('MAX_SUMO_STEP       = 3600','MAX_SUMO_STEP       = 150'))
    write(case/'settings.json',cfg)
    files={str(f.relative_to(src)):sha(f) for f in src.rglob('*') if f.is_file()}
    write(case/'manifest.json',dict(method=method,protocol_id=digest(p),source_hashes=files))
    return case


def environment(study,case,p):
    env=shared.environment(study,case,p)
    env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    return env

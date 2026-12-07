"""New owned study; read-only reuse of archived old B/native lifecycle."""
import copy,importlib.util,json,os,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
ENGINE=ROOT/'tests/disppo_lab';SUITE=ROOT/'tests/traffic_suite'
REFERENCE=SUITE/'results/screen_v1'
spec=importlib.util.spec_from_file_location('b_service_shared',ENGINE/'lab_common.py')
shared=importlib.util.module_from_spec(spec);spec.loader.exec_module(shared)
read,write,sha,digest=shared.read,shared.write,shared.sha,shared.digest
METHODS=('b_service',)
SERVICE=dict(saturation=.5,footprint=7.5,arrival_samples=40,arrival_window=240.,exit_window=30.,
             residual_bound=.5,initialization_seed=90131,context_dim=12)

def select_methods(methods):
    if list(methods)!=['b_service']:raise ValueError('This independent study implements b_service only; old B remains unchanged')
    return list(methods)

def progress_text(name,state):
    value=f"[{name}] {state.get('phase','starting')} update={state.get('computed_updates',0)}/{state.get('until','?')} committed={state.get('committed_updates',0)}"
    for key in ('reward','best_att'):
        if state.get(key) is not None:value+=f' {key}={state[key]:.3f}'
    if 'seconds' in state:value+=f" elapsed={state['seconds']:.0f}s"
    return value

def protocol_fields(cfg):
    value=copy.deepcopy(cfg);value.pop('max_episodes',None)
    value['evaluation'].pop('checkpoint',None)
    return value


def prepare(study,device='cuda',budget=2500,seed=0,smoke=False):
    import yaml
    study=Path(study).resolve()
    if not study.is_relative_to(HERE/'results') or study==HERE/'results':raise ValueError('Use --study in tests/b_service_lab/results')
    if (study/'protocol.json').exists():
        p=read(study/'protocol.json')
        if (p['device'],p['budget'],p['seed'],p['smoke'])!=(device,budget,seed,smoke):raise ValueError('Frozen device/budget/seed/smoke mismatch')
        shared.verify_files(study/'native',p['native_hashes']);shared.verify_files(study/'framework',p['core_hashes']);return p
    if not (REFERENCE/'protocol.json').exists():raise ValueError('Missing archived old B study; no automatic new baseline training')
    ref=read(REFERENCE/'protocol.json')
    shared.verify_files(REFERENCE/'native',ref['native_hashes']);shared.verify_files(REFERENCE/'framework',ref['core_hashes'])
    cfg=copy.deepcopy(ref['config'])
    current=yaml.safe_load((ROOT/'config.yaml').read_text())
    if protocol_fields(current)!=protocol_fields(cfg):raise ValueError('Current formal protocol differs from reference baseline; review before reusing results')
    if seed!=cfg['training']['seed']:raise ValueError('Keep matched baseline training seed; use an explicitly designed independent-seed study otherwise')
    study.mkdir(parents=True,exist_ok=True)
    if any(f.name!='prepare.lock' for f in study.iterdir()):raise ValueError('Partial study; choose new output')
    cfg['max_episodes']=budget
    if smoke:
        cfg['training']['networks'][0]['workers']=2;cfg['validation'].update(interval=2,num_seeds=1,seeds=[2000],max_steps=150)
        cfg['evaluation'].update(seeds=[1000],max_steps=150);cfg['checkpoints'].update(interval=1,keep=2)
    shutil.copytree(REFERENCE/'native',study/'native');framework=study/'framework';framework.mkdir()
    for f in (REFERENCE/'framework').glob('*.py'):
        name='legacy_'+f.name if f.name in ('features.py','methods.py') else f.name
        shutil.copy2(f,framework/name)
    for name in ('service.py','features.py','methods.py'):shutil.copy2(HERE/name,framework/name)
    shutil.copy2(SUITE/'run.py',framework/'run_launcher.py');shutil.copy2(ENGINE/'evaluate.py',framework/'evaluation_launcher.py')
    runtime=framework/'lab_runtime.py';body=runtime.read_text()
    start=body.index("                    layer=network.actor_network.policy_layer[0];k=CFG['context_dim']")
    end=body.index('\n            finally:',start)
    body=body[:start]+"                    METHOD.stats['context_path']=METHOD.path_stats(network)"+body[end:]
    runtime.write_text(body)
    p=dict(version='b_service_v1',device=device,budget=budget,seed=seed,smoke=smoke,config=cfg,
        native_hashes=ref['native_hashes'],core_hashes={f.name:sha(f) for f in framework.glob('*.py')},
        reference=dict(study=str(REFERENCE),protocol_id=digest(ref),baseline='unicorn',old_b='b'),service=SERVICE,
        resources=dict(sample=2,gpu=1,validation=1),selection=ref['selection'],
        method_configs={'b_service':{**copy.deepcopy(ref['method_configs']['b']),'method':'b_service','context_dim':12,'service':SERVICE}})
    write(study/'protocol.json',p);return p

def prepare_case(study,method,p):
    import yaml
    if method!='b_service':raise ValueError('Unknown new method')
    study=Path(study);case=study/'cases'/method
    if (case/'manifest.json').exists():
        m=read(case/'manifest.json');shared.verify_files(case/'source',m['source_hashes'])
        if m['protocol_id']!=digest(p):raise ValueError('Case protocol mismatch')
        return case
    if case.exists():raise ValueError('Partial case snapshot')
    src=case/'source';shutil.copytree(study/'native',src)
    for f in (study/'framework').glob('*.py'):shutil.copy2(f,src/f.name)
    entry=src/'entry.py';body=entry.read_text();anchor='        export_boundary(runpath, case, p, manifest, payload, until)'
    if body.count(anchor)!=1:raise ValueError('Commit hook changed')
    body=body.replace(anchor,anchor+'\n        runtime.committed(payload, until)',1)
    anchor="        with lease('validation'): return original_validation(*args, **kwargs)"
    if body.count(anchor)!=1:raise ValueError('Validation hook changed')
    entry.write_text(body.replace(anchor,"        runtime.validation_start()\n        with lease('validation'): result = original_validation(*args, **kwargs)\n        runtime.validation_end(result)\n        return result",1))
    cfg=copy.deepcopy(p['config']);cfg['evaluation']['checkpoint']=str(case/'train/models/best_model.pkl')
    (src/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False));write(case/'settings.json',cfg);write(src/'screen_config.json',p['method_configs'][method])
    for file,code in [('models/Unicorn.py','from lab_runtime import install_model\ninstall_model(Unicorn)'),
        ('runner_unicorn.py','from lab_runtime import install_runner\ninstall_runner(Runner)'),('env/matsc.py','from lab_runtime import install_env\ninstall_env(MATSC_Env)')]:
        f=src/file;f.write_text(f.read_text()+'\n'+code+'\n')
    f=src/'evaluator_rl.py';body=f.read_text();anchor="if __name__ == '__main__':";addition='\nfrom lab_runtime import install_evaluator\ninstall_evaluator(Evaluator)\n\n'
    f.write_text(body.replace(anchor,addition+anchor,1) if anchor in body else body+addition)
    if p['smoke']:
        f=src/'parameters.py';body=f.read_text();anchor='MAX_SUMO_STEP       = 3600'
        if body.count(anchor)!=1:raise ValueError('Smoke horizon changed')
        f.write_text(body.replace(anchor,'MAX_SUMO_STEP       = 150'))
    write(case/'manifest.json',dict(method=method,protocol_id=digest(p),source_hashes={str(f.relative_to(src)):sha(f) for f in src.rglob('*') if f.is_file()}))
    return case

def environment(study,case,p):
    env=shared.environment(study,case,p)
    env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',UNICORN_SCREEN_METHOD='b_service')
    return env

def load_launcher(study,name):
    f=Path(study)/'framework'/name
    if not f.exists():f=SUITE/'run.py' if name=='run_launcher.py' else ENGINE/'evaluate.py'
    spec=importlib.util.spec_from_file_location('b_service_'+name.replace('.','_'),f)
    m=importlib.util.module_from_spec(spec)
    # The old evaluator imports lab_common. Only environment is replaced after load.
    import sys
    sys.path.insert(0,str(ENGINE))
    try:spec.loader.exec_module(m)
    finally:sys.path.remove(str(ENGINE))
    return m

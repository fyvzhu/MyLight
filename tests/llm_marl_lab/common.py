"""Frozen protocols and reused lifecycle utilities for six traffic adaptations."""
import copy
import importlib.util
import os
from pathlib import Path
import shutil
from contextlib import contextmanager
import fcntl
import uuid

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('MARL_PROJECT_ROOT',str(next(p for p in HERE.parents if (p/'driver_unicorn.py').exists()))))
SHARED=ROOT/'tests/marl_transfer'


def shared_module(name,filename):
    path=HERE/('_shared_'+filename)
    if not path.exists():path=SHARED/filename
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


_base=shared_module('_llm_lifecycle','common.py')
for _name in ('read','write','sha','digest','append_jsonl','rollback_jsonl','save_torch',
              'seed_all','capture_rng','restore_rng','verify_files','lease','Replay','selection_score'):
    globals()[_name]=getattr(_base,_name)

METHODS=('sable','maicc','mosdt','cgrpa','dof','magpie')
VERSION='traffic_llm_mechanisms_v2_aligned_evaluation'
OFFLINE=('maicc','dof')
DEFAULT_BASELINE=ROOT/'tests/traffic_suite/results/screen_v1'
DEFAULT_DATASET=HERE/'results/offline_v1'
DEFAULTS=dict(hidden_dim=64,native_hidden_dim=256,seed=0,lr=3e-4,
    actor_lr=1e-4,critic_lr=2e-4,gamma=.95,gae_lambda=.95,grad_clip=10.,
    clip_ratio=.2,ppo_epochs=6,entropy_coef=.002,prediction_coef=.0002,
    kl_coef=.0002,contrastive_coef=.00001,chunk_length=16,batch_size=2,offline_updates_per_round=6,
    memory_capacity=512,sequence_length=16,embedding_updates=100,
    diffusion_steps=8,diffusion_horizon=4,target_return=None,target_return_quantile=.9,guidance_scale=1.2,
    preference_mix=.25,counterfactual_coef=.1,teacher_probe_every=100)


def validate_methods(names):
    if (not isinstance(names,(list,tuple)) or not 1<=len(names)<=4 or
        len(set(names))!=len(names) or any(m not in METHODS for m in names)):
        raise ValueError('Select 1–4 distinct methods: '+' '.join(METHODS))
    return list(names)


def discount_factors(dt,terminated,gamma):
    import numpy as np
    return gamma**(np.asarray(dt)/15.)*(1-np.asarray(terminated,dtype=float))


def is_selection_round(number,p):
    return _base.is_selection_round(number,p)


@contextmanager
def engine_lease(case):
    """Mutation owner holds the lock, even if its launcher disappears.

    Worker I/O leases additionally protect against orphaned SUMO workers. A new
    generation invalidates not-yet-started stale jobs without killing processes.
    """
    case=Path(case);case.mkdir(parents=True,exist_ok=True)
    with (case/'case.lock').open('a+') as owner,(case/'worker_io.lock').open('a+') as io:
        try:
            fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fcntl.flock(io,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Case engine or its surviving Workers are still active: '+str(case))
        generation=uuid.uuid4().hex
        write(case/'worker_generation.json',{'generation':generation})
        fcntl.flock(io,fcntl.LOCK_SH)
        yield generation


def validate_dataset_manifest(data,p):
    train=data.get('train_seeds',[]);holdout=data.get('holdout_seeds',[])
    forbidden=set(p['config']['validation']['seeds'])|set(p['config']['evaluation']['seeds'])
    if not train or not holdout or len(set(train+holdout))!=len(train+holdout):
        raise ValueError('Dataset requires distinct train and heldout traffic seeds')
    if forbidden.intersection(train+holdout):raise ValueError('Dataset leaks validation/evaluation seeds')
    if bool(data.get('smoke'))!=bool(p.get('smoke')):raise ValueError('Smoke/formal dataset mismatch')
    if data.get('network')!='grid_network_5_5':raise ValueError('Dataset network mismatch')
    if data.get('horizon')!=(600 if p.get('smoke') else 3600):raise ValueError('Dataset horizon mismatch')


def dataset_fingerprint(directory):
    directory=Path(directory);manifest=read(directory/'manifest.json')
    verify_files(directory,manifest['files'])
    return digest(manifest)


def make_learner(method,spec,config,device='cpu'):
    if method=='sable':
        from sable import Learner
    elif method in OFFLINE:
        from offline import MAICCLearner,DoFLearner
        Learner={'maicc':MAICCLearner,'dof':DoFLearner}[method]
    elif method in ('mosdt','cgrpa','magpie'):
        from online import MOSDTLearner,CGRPALearner,MAGPIELearner
        Learner={'mosdt':MOSDTLearner,'cgrpa':CGRPALearner,'magpie':MAGPIELearner}[method]
    else:raise ValueError(method)
    return Learner(spec,config,device)


def prepare(study,baseline=DEFAULT_BASELINE,seed=0,device='cuda',smoke=False,
            dataset=None,options=None):
    study=Path(study).resolve();baseline=Path(baseline).resolve();options=options or {}
    if options.get('deterministic_eval',False):
        raise ValueError('Official aligned validation requires a categorical Actor policy; '
                         'deterministic_eval cannot be enabled in this study')
    dataset=str(Path(dataset).resolve()) if dataset else None
    if not study.is_relative_to(ROOT/'tests/llm_marl_lab/results'):
        raise ValueError('Study must stay inside tests/llm_marl_lab/results')
    requested=dict(baseline_study=str(baseline),seed=seed,device=device,smoke=smoke,
                   dataset_path=dataset,overrides=options)
    if (study/'protocol.json').exists():
        p=read(study/'protocol.json')
        if p.get('version')!=VERSION:
            raise ValueError('Legacy frozen protocol: retain this study unchanged; use a new --study '
                             'for the audited CPU validation and strict ATT selection contract')
        if any(p[k]!=v for k,v in requested.items()):
            raise ValueError('Frozen protocol mismatch (device/seed/dataset/options); use the same command or a new study')
        verify_files(study/'native',p['native_hashes']);verify_files(study/'framework',p['framework_hashes'])
        if dataset and dataset_fingerprint(dataset)!=p['dataset_id']:raise ValueError('Frozen dataset changed')
        return p
    base=read(baseline/'protocol.json')
    if base.get('smoke'):raise ValueError('Formal baseline provenance required; never register a smoke baseline')
    if not (baseline/'cases/unicorn/manifest.json').exists():raise ValueError('Reused Unicorn baseline case missing')
    verify_files(baseline/'native',base['native_hashes'])
    cfg=copy.deepcopy(base['config'])
    if cfg['training']['seed']!=seed:raise ValueError('Training seed differs from the registered baseline')
    if cfg['training']['mode']!='single' or cfg['training']['networks']!=[{'name':'grid_network_5_5','workers':6}]:
        raise ValueError('Initial adaptation is registered for Grid5x5/six Workers only')
    if cfg.get('sumo',{}).get('backend')!='libsumo':raise ValueError('Process-isolated libsumo is required')
    compatible=_base.baseline_compatibility(cfg,base)
    cfg['ppo_variant']='unicorn';cfg['advanced_vae']=False;cfg['aes']=False
    config={**DEFAULTS,**options,'seed':seed}
    if smoke:
        cfg['training']['networks'][0]['workers']=2
        cfg['validation'].update(interval=2,num_seeds=1,seeds=[2000],max_steps=600)
        cfg['evaluation'].update(seeds=[1000],max_steps=600)
        cfg['checkpoints'].update(interval=1,keep=2)
        config.update(hidden_dim=16,native_hidden_dim=32,ppo_epochs=1,batch_size=1,
                      offline_updates_per_round=1,embedding_updates=1,sequence_length=4,
                      memory_capacity=32,diffusion_steps=3,diffusion_horizon=2,chunk_length=8)
    data_id=None
    if dataset:
        data=read(Path(dataset)/'manifest.json')
        validate_dataset_manifest(data,dict(config=cfg,smoke=smoke))
        if data.get('native_hashes')!=base['native_hashes']:raise ValueError('Dataset native source differs from baseline')
        data_id=dataset_fingerprint(dataset)
    if study.exists() and any(f.name!='prepare.lock' for f in study.iterdir()):
        raise ValueError('Partial study directory; choose a new --study')
    study.mkdir(parents=True,exist_ok=True);shutil.copytree(baseline/'native',study/'native')
    framework=study/'framework';framework.mkdir()
    for file in HERE.glob('*.py'):
        if not file.name.startswith('test_'):shutil.copy2(file,framework/file.name)
    # Reuse existing audited infrastructure, freeze it with this experiment.
    for name in ('common.py','traffic_env.py','worker.py','analyze.py'):
        shutil.copy2(SHARED/name,framework/('_shared_'+name))
    p=dict(version=VERSION,**requested,config=cfg,learner_config=config,
        dataset_id=data_id,baseline_case=str(baseline/'cases/unicorn'),baseline_compatibility=compatible,
        native_hashes=base['native_hashes'],framework_hashes={f.name:sha(f) for f in framework.glob('*.py')},
        training_seconds=600 if smoke else 3600,worker_count=2 if smoke else 6,
        selection='Mean ATT over all frozen native validation seeds; no test-based selection.',
        evaluation_contract=dict(validation_device='cpu',actor_policy='seeded categorical',
                                 selection_cadence='native interval or frozen max_episodes'),
        limitations=['Traffic adaptations, not exact source benchmark reproductions.',
          'Offline rounds are optimization budgets; account for shared dataset collection separately.',
          'Sable executes centrally. MAICC initial test is fixed-road traffic-pattern learning.',
          'Native adapters and their auxiliary mechanisms may alter optimization relative to baseline.',
          'One training seed and smoke checks do not establish effectiveness.'])
    write(study/'protocol.json',p);return p


def child_environment(study,case,p):
    env=_base.child_environment(study,case,p)
    # Runtime imports must resolve frozen framework before native files.
    env['PYTHONPATH']=os.pathsep.join([str(Path(study)/'framework'),str(Path(study)/'native')])
    return env

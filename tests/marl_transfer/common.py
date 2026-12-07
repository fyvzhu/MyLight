"""Frozen inputs and complete experiment state; never writes the linked baseline."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
from contextlib import contextmanager
import time
import fcntl

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('MARL_PROJECT_ROOT',str(next((p for p in HERE.parents if (p/'driver_unicorn.py').exists()),HERE.parents[1]))))
METHODS=('ddfg','spectra','s2q','dmcg','acac','trama')
VERSION='traffic_marl_transfer_v2_aligned_evaluation'
DEFAULT_BASELINE=ROOT/'tests/traffic_suite/results/screen_v1'
DEFAULTS=dict(hidden_dim=64,lr=3e-4,gamma=.95,grad_clip=10.,target_interval=50,
              td_lambda=.8,batch_size=2,replay_capacity=128,updates_per_round=6,
              epsilon_start=1.,epsilon_end=.05,epsilon_rounds=300,
              maxsum_iterations=5,factor_rank=4,max_factors=25,ppo_epochs=4,
              entropy_coef=.002,clip_ratio=.2,gae_lambda=.95)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()
def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('w') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)


def append_jsonl(path,row):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush()


def rollback_jsonl(path,committed):
    path=Path(path)
    if not path.exists():return
    rows=[]
    for line in path.read_text().splitlines():
        try:row=json.loads(line)
        except json.JSONDecodeError:continue
        if row.get('round',0)<=committed:rows.append(row)
    temporary=path.with_name(path.name+'.rollback')
    with temporary.open('w') as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(temporary,path)


def save_torch(path,state):
    import torch
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def capture_rng():
    import numpy as np
    import torch
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'].cpu())
    if state.get('cuda') is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


class Replay:
    def __init__(self,capacity):self.capacity=capacity;self.episodes=[];self.inserted=0
    def add(self,episode):
        self.episodes.append(episode);self.inserted+=1
        if len(self.episodes)>self.capacity:self.episodes.pop(0)
    def sample(self,count):return random.sample(self.episodes,min(count,len(self.episodes)))
    def state_dict(self):return dict(capacity=self.capacity,episodes=self.episodes,inserted=self.inserted)
    def load_state_dict(self,state):
        if self.capacity!=state['capacity']:raise ValueError('Replay capacity changed')
        self.episodes=state['episodes'];self.inserted=state['inserted']


def baseline_compatibility(config,baseline):
    mismatches=[]
    for key in ('training','validation','evaluation'):
        left=copy.deepcopy(config[key]);right=copy.deepcopy(baseline['config'][key])
        if key=='evaluation':left.pop('checkpoint',None);right.pop('checkpoint',None)
        if left!=right:mismatches.append(key)
    return dict(compatible=not mismatches,mismatches=mismatches,
                note='Reference only: no baseline training. Matching rounds equal six full worker episodes, not equal gradient steps.')


def is_selection_round(number,p):
    """Official cadence plus the frozen full budget, not temporary --until."""
    cfg=p['config']
    return number%cfg['validation']['interval']==0 or number==cfg.get('max_episodes')


def selection_score(report,p):
    """Same single-network seed/order/valid-trip/mean-ATT contract as training.py."""
    import math
    networks=[item['name'] for item in p['config']['training']['networks']]
    if len(networks)!=1 or report.get('network')!=networks[0]:
        raise ValueError('Validation report does not cover the configured training network')
    rows=report['episodes'];seeds=p['config']['validation']['seeds']
    if not rows or [r['seed'] for r in rows]!=seeds:
        raise ValueError('Validation report seeds do not match the fixed validation seeds')
    for row in rows:
        count,att=row.get('completed_vehicles'),row.get('ATT')
        if (type(count) is not int or count<=0 or type(att) not in (int,float)
                or not math.isfinite(att) or att<=0):return None
    return sum(r['ATT'] for r in rows)/len(rows)


def validate_methods(names):
    if not 1<=len(names)<=4 or len(set(names))!=len(names) or any(n not in METHODS for n in names):
        raise ValueError('Select 1–4 distinct methods: '+' '.join(METHODS))
    return names


def verify_files(root,hashes):
    for name,expected in hashes.items():
        if sha(Path(root)/name)!=expected:raise ValueError('Frozen source changed: '+str(Path(root)/name))


def prepare(study,baseline,seed,device,smoke=False,options=None):
    study=Path(study).resolve();baseline=Path(baseline).resolve();options=options or {}
    if not study.is_relative_to(ROOT/'tests/marl_transfer/results'):
        raise ValueError('Study must be inside tests/marl_transfer/results')
    if (study/'protocol.json').exists():
        p=read(study/'protocol.json')
        if p.get('version')!=VERSION:
            raise ValueError('Legacy frozen evaluation protocol: use a new --study for aligned training; '
                             'evaluate.py --aligned can re-evaluate existing checkpoints without retraining')
        if (p['baseline_study'],p['seed'],p['device'],p['smoke'],p['overrides'])!=(str(baseline),seed,device,smoke,options):
            raise ValueError('Frozen protocol mismatch; use a new --study')
        verify_files(study/'native',p['native_hashes']);verify_files(study/'framework',p['framework_hashes'])
        return p
    base=read(baseline/'protocol.json')
    if base.get('smoke'):raise ValueError('A smoke baseline cannot back a formal study')
    if not (baseline/'cases/unicorn/manifest.json').exists():raise ValueError('Baseline Unicorn case not found')
    verify_files(baseline/'native',base['native_hashes'])
    cfg=copy.deepcopy(base['config']);cfg['training']['seed']=seed
    if cfg.get('sumo',{}).get('backend')!='libsumo':
        raise ValueError('This isolated process adapter requires libsumo; shared fixed TraCI ports are not supported')
    if cfg['training']['mode']!='single' or len(cfg['training']['networks'])!=1:
        raise ValueError('Initial transfer supports one road network; mixed-road replay requires a separate protocol')
    if cfg['training']['networks'][0]['name']!='grid_network_5_5':
        raise ValueError('Only the audited Grid5x5 traffic adaptation is registered')
    compatible=baseline_compatibility(cfg,base)
    if not compatible['compatible']:raise ValueError('Baseline protocol mismatch: '+str(compatible))
    cfg['ppo_variant']='unicorn';cfg['advanced_vae']=False;cfg['aes']=False
    if smoke:
        cfg['training']['networks'][0]['workers']=2
        cfg['validation'].update(interval=2,num_seeds=1,seeds=[2000],max_steps=600)
        cfg['evaluation'].update(seeds=[1000],max_steps=600)
        cfg['checkpoints'].update(interval=1,keep=2)
    if study.exists() and any(f.name!='prepare.lock' for f in study.iterdir()):
        raise ValueError('Unrecognized partial study; use a new study')
    study.mkdir(parents=True,exist_ok=True)
    shutil.copytree(baseline/'native',study/'native')
    framework=study/'framework';framework.mkdir()
    for path in HERE.glob('*.py'):shutil.copy2(path,framework/path.name)
    learner_config={**DEFAULTS,**options,'seed':seed}
    if smoke:learner_config.update(hidden_dim=16,updates_per_round=1,batch_size=1,target_interval=2,ppo_epochs=1,replay_capacity=8)
    p=dict(version=VERSION,baseline_study=str(baseline),baseline_case=str(baseline/'cases/unicorn'),
           seed=seed,device=device,smoke=smoke,overrides=options,config=cfg,
           learner_config=learner_config,native_hashes=base['native_hashes'],
           framework_hashes={f.name:sha(f) for f in framework.glob('*.py')},
           baseline_compatibility=compatible,training_seconds=600 if smoke else 3600,
           worker_count=cfg['training']['networks'][0]['workers'],
           interpretation='One round = one full SUMO episode per Worker, six formally. Off-policy update count is logged separately.',
           selection='Mean completed-trip ATT over all frozen validation seeds, finite positive ATT and completed trips required in every seed.',
           evaluation_contract=dict(validation_device='cpu',selection_cadence='native interval or frozen max_episodes',
                                    actor_policy='seeded categorical',q_policy='native greedy, no added softmax'),
           limitations=['Traffic adaptations, not exact original benchmark reproductions.',
                        'DDFG/DMCG use run-time neighbor coordination; ACAC changes timing/action space.',
                        'Short checks verify execution and recovery, not superiority.'])
    write(study/'protocol.json',p);return p


def child_environment(study,case,p):
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
             PYTHONPATH=os.pathsep.join([str(Path(study)/'framework'),str(Path(study)/'native')]),
             MARL_PROJECT_ROOT=str(ROOT),MARL_NATIVE_ROOT=str(Path(study)/'native'),
             UNICORN_SETTINGS_JSON=json.dumps(p['config']),
             SUMO_HOME=str(ROOT.parent/'software/sumo-1.16.0'),
             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    env['PATH']=env['SUMO_HOME']+'/bin'+os.pathsep+env['PATH']
    env.pop('RAY_ADDRESS',None)
    if p['device']=='cpu':env['CUDA_VISIBLE_DEVICES']=''
    return env


@contextmanager
def lease(study,kind,slots=1):
    """Study-local leases; never changes another running experiment's scheduler."""
    root=Path(study)/'resource_locks';root.mkdir(exist_ok=True)
    handles=[(root/f'{kind}_{i}.lock').open('a+') for i in range(slots)]
    held=None
    try:
        while held is None:
            for handle in handles:
                try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                held=handle;break
            if held is None:time.sleep(.2)
        yield
    finally:
        if held is not None:fcntl.flock(held,fcntl.LOCK_UN)
        for handle in handles:handle.close()


def make_learner(method,spec,config,device='cpu'):
    if method=='spectra':
        from spectra import Learner
    elif method in ('ddfg','dmcg'):
        from graph_learners import DDFGLearner,DMCGLearner
        Learner={'ddfg':DDFGLearner,'dmcg':DMCGLearner}[method]
    elif method in ('s2q','trama'):
        from candidate_learners import S2QLearner,TRAMALearner
        Learner={'s2q':S2QLearner,'trama':TRAMALearner}[method]
    elif method=='acac':
        from async_learner import ACACLearner as Learner
    else:raise ValueError(method)
    return Learner(spec,config,device)

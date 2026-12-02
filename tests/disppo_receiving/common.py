"""Frozen files, private processes and contracts for the receiving-Critic pilot."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'driver_unicorn.py').exists() and (p/'.venv/bin/python').exists())
METHODS=('r0','r1','r2')
VERSION='receiving_critic_paired_fork_v1'
PARENT=ROOT/'train_outputs/Unicorn/Unicorn_20261127_144326_423813/models/checkpoints/checkpoint_00002500.pkl'
UNICORN=ROOT/'train_outputs/Unicorn/Unicorn_20261126_170219_933188/models/best_model.pkl'


def read(p):return json.loads(Path(p).read_text())


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb')as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()


def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w')as f:
        json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)


def inventory(base):
    base=Path(base);files=list(base.glob('*.py'))+[base/'config.yaml']
    for folder in ('env','models'):
        files+=list((base/folder).rglob('*.py'))
    files+=list((base/'maps').glob('*.py'))
    files += [p for p in (base/'maps/grid_network_5_5').iterdir()
              if p.is_file()and p.suffix in ('.py','.xml','.sumocfg','.json')]
    return {str(p.relative_to(base)):sha(p)for p in sorted(set(files))}


def scripts():return {p.name:sha(p)for p in sorted(HERE.glob('*.py'))}


def prepare(study,device='cuda',smoke=False):
    import yaml
    study=Path(study).resolve()
    if not study.is_relative_to(ROOT/'tests/disppo_receiving/results'):
        raise ValueError('Study must be a new subdirectory in tests/disppo_receiving/results/')
    if (study/'protocol.json').exists():
        p=verify(study)
        if p['device']!=device or p['smoke']!=smoke:raise ValueError('Frozen device/smoke changed')
        return p
    if study.exists()and any(f.name!='operation.lock'for f in study.iterdir()):
        raise ValueError('Unrecognized partial study; use a new --study')
    study.mkdir(parents=True,exist_ok=True);before=inventory(ROOT)
    src=study/'source'
    for rel in before:
        dest=src/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/rel,dest)
    tc=study/'test_code';tc.mkdir()
    for name in scripts():shutil.copy2(HERE/name,tc/name)
    shutil.copy2(HERE/'features.py',src/'receiving_features.py')
    shutil.copy2(HERE/'adapter.py',src/'receiving_adapter.py')
    model=src/'models/Unicorn.py';text=model.read_text()
    (src/'models/Unicorn_native.py').write_text(text)
    anchor='        self.critic_optimizer = optim.Adam(self.critic_network.parameters(), lr=self.critic_lr)\n\n    def reset_optimizer'
    if text.count(anchor)!=1:raise ValueError('Review native optimizer attachment point')
    model.write_text(text.replace(anchor,anchor.replace('\n\n    def reset_optimizer',
        '\n        from receiving_adapter import attach\n        attach(self)\n\n    def reset_optimizer')))
    runner=src/'runner_unicorn.py'
    runner.write_text(runner.read_text()+ '\nfrom receiving_adapter import install_runner\ninstall_runner(Runner)\n')
    if smoke:
        f=src/'parameters.py';s=f.read_text();anchor='MAX_SUMO_STEP       = 3600'
        if s.count(anchor)!=1:raise ValueError('Review smoke horizon constant')
        f.write_text(s.replace(anchor,'MAX_SUMO_STEP       = 150'))
    original=yaml.safe_load((ROOT/'train_outputs/Unicorn/Unicorn_20261127_144326_423813/config.yaml').read_text())['settings']
    cfg=copy.deepcopy(original)
    cfg.update(output_ild=False,aes=False,advanced_vae=False,ppo_variant='disppo',clipping='fixed_clipping',max_episodes=300)
    cfg['training']={'mode':'single','seed':0,'networks':[{'name':'grid_network_5_5','workers':2 if smoke else 6}]}
    cfg['validation'].update(interval=1 if smoke else 25,num_seeds=1 if smoke else 5,
        seeds=[21001]if smoke else list(range(21001,21006)),max_steps=600 if smoke else 3600)
    cfg['checkpoints']={'interval':1 if smoke else 25,'keep':2};cfg['early_stopping']['enabled']=False
    # Parent/native training draws SUMO seeds only in [0,100000). These evaluation
    # seeds are outside that pool, including during the original 2500 updates.
    dev=[660001]if smoke else list(range(660001,660006));policies=[21]if smoke else[21,121,221]
    holdout=list(range(760001,760011))
    reserved=sorted(set(list(range(1000,2000,100))+dev+holdout+list(range(73001,73011))+list(range(74001,74011))))
    cfg['evaluation'].update(checkpoint=None,seeds=reserved,policy_seed=21,max_steps=600 if smoke else 3600)
    inputs=study/'inputs';inputs.mkdir()
    for name,path in [('parent',PARENT),('unicorn',UNICORN)]:
        shutil.copy2(path,inputs/f'{name}.pkl')
        if sha(inputs/f'{name}.pkl')!=sha(path):raise ValueError('Input changed during copy')
    p=dict(version=VERSION,device=device,smoke=smoke,config=cfg,methods=list(METHODS),
        parent=str(PARENT),parent_sha256=sha(PARENT),unicorn_sha256=sha(UNICORN),parent_updates=2500,
        branch_cap=300,default_until=100,development_seeds=dev,policy_seeds=policies,
        final_holdout_seeds=holdout,production_before=before,source_hashes=inventory(src),scripts=scripts(),
        feature=dict(base=8,lags=[1,2,4,8],dimension=40,entry_rear_metres=7.5,jam_footprint_metres=7.5),
        design='R0 native DisPPO; R1 current receiving features; R2 current+causal history. Same dormant head in all arms; zero output initialization.',
        recovery='Fork full original update2500 model/Adam/root RNG/Worker RNG; new branch selection history. This is a new experiment, not native-contract resume.',
        selection='Minimum validation ATT within branch; only predeclared validation seeds; best_att primary, final secondary.',
        gates=dict(att_improvement_over_r0=.01,all_unfinished_increase=0.,pending_increase=0.,completion_decrease=0.),
        launcher_sha256=sha(ROOT/'tests/disppo_suite/suite_common.py'),
        limits=['One trained parent seed, continuation pilot only; not independent from-scratch evidence.',
                'Unicorn is a frozen historical reference with no extra continuation budget.',
                'Receiving storage/entry tail are physical proxies, not counterfactual flow capacity or causal spillback labels.',
                'Five development traffic seeds: worst20 is one traffic seed; policy repeats are not independent demand scenarios.'])
    if inventory(ROOT)!=before:raise RuntimeError('Production changed during snapshot')
    write(study/'protocol.json',p);return p


def verify(study):
    study=Path(study);p=read(study/'protocol.json')
    if p['version']!=VERSION or p['scripts']!=scripts():raise ValueError('Test implementation changed; use a new study')
    if inventory(study/'source')!=p['source_hashes']:raise ValueError('Frozen source changed')
    if sha(ROOT/'tests/disppo_suite/suite_common.py')!=p['launcher_sha256']:raise ValueError('Process launcher changed')
    for name,expected in [('parent',p['parent_sha256']),('unicorn',p['unicorn_sha256'])]:
        if sha(study/'inputs'/f'{name}.pkl')!=expected:raise ValueError('Frozen input changed')
    for name,expected in p['scripts'].items():
        if sha(study/'test_code'/name)!=expected:raise ValueError('Archived test code changed')
    return p


def environment(study,p,method,cpu=False):
    env={**os.environ,'PYTHONPATH':str(Path(study)/'source'),'PYTHONDONTWRITEBYTECODE':'1',
         'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','OMP_WAIT_POLICY':'PASSIVE',
         'SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0'),'UNICORN_SETTINGS_JSON':json.dumps(p['config']),
         'UNICORN_RECEIVING_ARM':method}
    for k in ('RAY_ADDRESS','UNICORN_EXPERIMENT_CASE'):env.pop(k,None)
    if cpu or p['device']=='cpu':env['CUDA_VISIBLE_DEVICES']=''
    return env


def launch(study,p,script,args,method='r0',cpu=False,log=None):
    # Reuse only the audited heartbeat/process launcher, never its training coordinator.
    import importlib.util
    helper=ROOT/'tests/disppo_suite/suite_common.py'
    spec=importlib.util.spec_from_file_location('_receiving_launcher',helper);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.stream_process([sys.executable,'-B','-u',str(Path(study)/'test_code'/script),*map(str,args)],
        cwd=Path(study)/'source',env=environment(study,p,method,cpu),
        log=log or Path(study)/(script+'.log'))

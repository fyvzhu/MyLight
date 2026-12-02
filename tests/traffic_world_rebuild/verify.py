"""Check native isolation and exact CPU continuation, without simulation."""
import argparse
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
from pathlib import Path
import numpy as np
import torch
from common import HERE,read,write


def equal(a,b,path='root'):
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and torch.equal(a,b),path
    elif isinstance(a,np.ndarray):
        assert isinstance(b,np.ndarray) and np.array_equal(a,b),path
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:equal(a[k],b[k],path+'/'+str(k))
    elif isinstance(a,(list,tuple)):
        assert type(a)==type(b) and len(a)==len(b),path
        for k,(x,y) in enumerate(zip(a,b)):equal(x,y,path+'/'+str(k))
    else:assert a==b,path


def load(study,method,n):
    return torch.load(study/'cases'/method/'stages'/str(n)/'full.pkl',map_location='cpu',weights_only=False)


def execute(study,direct=None,until=3,native=None,ray=None):
    assert read(study/'protocol.json')['smoke'],'This check expects smoke studies'
    baseline=load(study,'unicorn',2);head=load(study,'head_only',2)
    equal(baseline['model_state_dict'],{k:head['model_state_dict'][k] for k in baseline['model_state_dict']},'native weights')
    for key in ('optimizers','rng','workers'):
        equal(baseline['training_state'][key],head['training_state'][key],'head_only/'+key)
    report=dict(head_only_native_weights_exact=True,head_only_native_optimizers_exact=True,
                head_only_root_and_worker_rng_exact=True,methods={})
    if native:
        original=load(native,'unicorn',2)
        equal(baseline['model_state_dict'],original['model_state_dict'],'unmodified native PPO weights')
        for key in ('optimizers','rng','workers'):
            equal(baseline['training_state'][key],original['training_state'][key],'unmodified native PPO/'+key)
        report['unmodified_native_PPO_weights_optimizers_rng_exact']=True
    for method in read(study/'protocol.json')['methods']:
        folder=study/'cases'/method
        if not (folder/'stages/2/complete.json').exists():continue
        rows=[__import__('json').loads(s) for s in (folder/'training.jsonl').read_text().splitlines() if s]
        row=next(r for r in rows if r['completed_updates']==2)
        mechanism=row['mechanism']
        for key,value in mechanism.items():
            if key.endswith('_aux_ratio_max'):assert 0<=value<=.050001,(method,key,value)
        initial=load(study,method,2)
        learned=sum(v.numel() for k,v in initial['model_state_dict'].items()
                    if k.startswith(('world.critic_head.','world.actor_head.','world.projector.')))
        trace=folder/'traces/update_00000001_worker_0.npz'
        with np.load(trace) as actual,np.load(study/'cases/unicorn/traces/update_00000001_worker_0.npz') as expected:
            for j in range(10):equal(actual[f'buffer_{j}'],expected[f'buffer_{j}'],method+'/initial rollout')
        report['methods'][method]=dict(completed_updates=2,initial_native_buffers_exact=True,
                                      learned_head_parameters=learned,mechanism=mechanism)
    assert report['methods']['actor_context']['mechanism']['actor_context_relative_norm']>0
    if direct:
        report['continuation']={}
        for method in ('critic_successor','actor_context'):
            resumed=load(study,method,until);continuous=load(direct,method,until)
            equal(resumed['model_state_dict'],continuous['model_state_dict'],method+'/model including EMA')
            for key in ('optimizers','rng','workers','lab'):
                equal(resumed['training_state'][key],continuous['training_state'][key],method+'/'+key)
            report['continuation'][method]=dict(completed_updates=until,weights_and_ema_exact=True,
                native_and_private_optimizers_exact=True,root_and_worker_rng_exact=True)
    if ray:
        actual=load(ray,'critic_successor',2);local=load(study,'critic_successor',2)
        equal(actual['model_state_dict'],local['model_state_dict'],'real Ray/model including EMA')
        for key in ('optimizers','rng','workers','lab'):
            equal(actual['training_state'][key],local['training_state'][key],'real Ray/'+key)
        report['real_Ray_matches_local_weights_optimizers_rng']=True
    write(study/'correctness.json',report)
    print('PASS:',study/'correctness.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=HERE/'results/check_v3')
    parser.add_argument('--direct',type=Path);parser.add_argument('--until',type=int,default=3)
    parser.add_argument('--native',type=Path)
    parser.add_argument('--ray',type=Path)
    a=parser.parse_args();execute(a.study.resolve(),a.direct.resolve() if a.direct else None,a.until,
                                 a.native.resolve() if a.native else None,a.ray.resolve() if a.ray else None)

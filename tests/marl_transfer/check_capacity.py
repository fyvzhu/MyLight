"""One full-shape synthetic update, not a traffic-performance experiment."""
import argparse
import gc
import time
from pathlib import Path
import numpy as np
import torch
from common import DEFAULTS,HERE,METHODS,make_learner,seed_all,write


def episode(learner,method,steps,seed):
    rng=np.random.RandomState(seed);n,m,a=25,12,5
    phase=np.zeros((n,a,m),np.float32)
    for i in range(a):phase[:,i,[i%12,(i+6)%12]]=1.
    adjacency=np.zeros((n,n),np.float32)
    for i in range(n):
        for j in (i-5,i+5,i-1,i+1):
            if 0<=j<n and (abs(j-i)==5 or j//5==i//5):adjacency[i,j]=1.
    valid=np.ones((n,a),bool);move_valid=np.ones((n,m),bool)
    if method=='acac':phase=np.repeat(phase,3,axis=1);valid=np.repeat(valid,3,axis=1)
    remaining=np.zeros(n);held=np.full(n,-1,np.int64);elapsed=np.zeros(n);memory=None
    ep=dict(frames=[],actions=[],rewards=[],dt=[],terminated=[],infos=[],events=[])
    for t in range(steps+1):
        context=np.zeros((n,4),np.float32);context[:,3]=1.
        if method=='acac':
            context=np.stack((elapsed/60,remaining/60,np.full(n,t*5/3600),remaining<=0),-1).astype('float32')
        frame=dict(obs=rng.rand(n,m,8).astype('float32'),phase=phase,valid=valid,
                   move_valid=move_valid,adj=adjacency,context=context)
        ep['frames'].append(frame)
        if t==steps:break
        actions,memory,info=learner.act(frame,memory,0. if method=='acac' else .1)
        event=context[:,3]>.5
        if method=='acac':
            changed=event & (held>=0) & (actions//3!=held//3)
            remaining[event]=np.array([10,15,20])[actions[event]%3]+changed[event]*5
            held=np.where(event,actions,held);remaining=np.maximum(0,remaining-5);elapsed+=5
        ep['actions'].append(actions);ep['infos'].append(info);ep['events'].append(event)
        ep['rewards'].append(-rng.rand(n).astype('float32')*(1/3 if method=='acac' else 1))
        ep['dt'].append(5. if method=='acac' else 15.);ep['terminated'].append(False)
    for key in ('actions','rewards','events','dt','terminated'):ep[key]=np.asarray(ep[key])
    return ep


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS))
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--output',type=Path,default=HERE/'results/capacity.json')
    args=parser.parse_args();torch.set_num_threads(1)
    if not args.output.resolve().is_relative_to(HERE/'results'):
        raise ValueError('Capacity output must stay inside tests/marl_transfer/results')
    if args.device=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        # Bound our process to8GiB to leave the ongoing experiments headroom.
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(.1,8*1024**3/total))
    results={}
    for method in args.methods:
        seed_all(0);start=time.monotonic()
        if args.device=='cuda':torch.cuda.reset_peak_memory_stats()
        config={**DEFAULTS,'seed':0}
        spec=dict(n_agents=25,n_movements=12,n_actions=15 if method=='acac' else 5,feature_dim=8,hidden_dim=64)
        learner=make_learner(method,spec,config,args.device)
        steps=720 if method=='acac' else 240;batch=6 if method=='acac' else 2
        episodes=[]
        for i in range(batch):
            episodes.append(episode(learner,method,steps,i+100))
            print(f'[Capacity progress] {method} synthetic rollout {i+1}/{batch}',flush=True)
        metrics=learner.learn(episodes)
        if not all(np.isfinite(v) for v in metrics.values() if np.isscalar(v)):raise FloatingPointError(method)
        results[method]=dict(steps=steps,batch_episodes=batch,hidden_dim=64,
            seconds=time.monotonic()-start,metrics=metrics,
            peak_gpu_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2 if args.device=='cuda' else None)
        print('[Capacity] '+method+' '+str(results[method]),flush=True)
        del episodes,learner;gc.collect()
        if args.device=='cuda':torch.cuda.empty_cache()
    write(args.output,dict(device=args.device,results=results,
          limitation='Synthetic single-update capacity only; does not verify traffic efficacy or long-run learning stability.'))


if __name__=='__main__':main()

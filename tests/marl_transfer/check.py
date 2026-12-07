"""Repeatable isolated verification. Never starts a formal run or a baseline."""
import argparse
import copy
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from common import HERE,ROOT,METHODS,write


def assert_same(left,right,path='state'):
    if isinstance(left,torch.Tensor):
        if not torch.equal(left.cpu(),right.cpu()):raise AssertionError(path)
    elif isinstance(left,np.ndarray):
        if not np.array_equal(left,right):raise AssertionError(path)
    elif isinstance(left,dict):
        if left.keys()!=right.keys():raise AssertionError(path+' keys')
        for key in left:assert_same(left[key],right[key],path+'/'+str(key))
    elif isinstance(left,(list,tuple)):
        if len(left)!=len(right):raise AssertionError(path+' length')
        for i,(a,b) in enumerate(zip(left,right)):assert_same(a,b,path+'/'+str(i))
    elif left!=right:raise AssertionError(f'{path}: {left!r} != {right!r}')


def checked(command,log,env=None):
    print('[Check] '+' '.join(map(str,command)),flush=True)
    with log.open('w') as output:
        result=subprocess.run(list(map(str,command)),cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,env=env)
    tail=log.read_text().splitlines()[-12:]
    print('\n'.join(tail),flush=True)
    if result.returncode:raise RuntimeError(f'Check failed: {log}')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/verification_v1')
    parser.add_argument('--sumo',action='store_true')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(HERE/'results'):raise ValueError('Check output must stay in results')
    if out.exists():raise ValueError('Use a new check output directory')
    out.mkdir(parents=True)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    if args.sumo:env['MARL_TEST_SUMO']='1'
    checked([sys.executable,'-B','-m','unittest','discover','-s',HERE,'-p','test_*.py'],out/'unit.log',env)
    if not args.sumo:return
    # Same immutable implementation, same episode/seed schedule; different staging.
    for study,targets in [('resumed',[1,2]),('continuous',[2])]:
        for target in targets:
            for batch in [METHODS[:4],METHODS[4:]]:
                checked([sys.executable,'-B','-u',HERE/'run.py','--study',out/study,
                         '--methods',*batch,'--until',target,'--smoke','--device',args.device,
                         '--parallel','2'],out/f'{study}_{target}_{batch[0]}.log',env)
    results={}
    for method in METHODS:
        left=torch.load(out/'resumed/cases'/method/'checkpoints/latest.pt',map_location='cpu')
        right=torch.load(out/'continuous/cases'/method/'checkpoints/latest.pt',map_location='cpu')
        assert_same(left['learner'],right['learner'],method+'/learner')
        assert_same(left['worker_rng'],right['worker_rng'],method+'/traffic_rng')
        assert_same(left['rng'],right['rng'],method+'/training_rng')
        assert_same(left['counters'],right['counters'],method+'/counters')
        assert_same(left['validation_history'],right['validation_history'],method+'/selection_history')
        assert_same(left['best_state'],right['best_state'],method+'/best_state')
        for key in ('capacity','inserted'):
            assert_same(left['replay'][key],right['replay'][key],method+'/replay/'+key)
        assert_same(len(left['replay']['episodes']),len(right['replay']['episodes']),method+'/replay/length')
        for i,(ep1,ep2) in enumerate(zip(left['replay']['episodes'],right['replay']['episodes'])):
            assert_same({k:v for k,v in ep1.items() if k!='summary'},
                        {k:v for k,v in ep2.items() if k!='summary'},f'{method}/replay/{i}')
        results[method]='Exact training/replay/RNG/selection/best-state equality: split1+1 vs continuous2. Off-cadence endpoint is diagnostic-only. GPU equality is local-stack specific.'
    for batch in [METHODS[:4],METHODS[4:]]:
        checked([sys.executable,'-B','-u',HERE/'evaluate.py','--study',out/'resumed',
                 '--methods',*batch,'--until','2','--endpoint','best'],out/f'evaluate_{batch[0]}.log',env)
    checked([sys.executable,'-B',HERE/'analyze.py','--study',out/'resumed','--until','2'],out/'analysis.log',env)
    write(out/'checks.json',dict(results=results,device=args.device,
          limitations=['Reduced dimensions/two Workers/600s verify correctness, not formal300-round traffic performance.',
                       'Formal N25/H64/six Workers/full3600s require separate capacity checks.']))
    print('[Checks passed] '+str(out/'checks.json'),flush=True)


if __name__=='__main__':main()

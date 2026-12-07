"""Isolated numerical, SUMO, restore and evaluation checks. No formal training."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from common import HERE,ROOT,METHODS,write,read


def equal(left,right,path='state'):
    import torch
    if torch.is_tensor(left):
        if not torch.equal(left.cpu(),right.cpu()):raise AssertionError(path)
    elif isinstance(left,np.ndarray):
        if not np.array_equal(left,right):raise AssertionError(path)
    elif isinstance(left,dict):
        if left.keys()!=right.keys():raise AssertionError(path+' keys')
        for k in left:equal(left[k],right[k],path+'/'+str(k))
    elif isinstance(left,(tuple,list)):
        if len(left)!=len(right):raise AssertionError(path+' length')
        for i,(a,b) in enumerate(zip(left,right)):equal(a,b,path+'/'+str(i))
    elif left!=right:raise AssertionError(path+': '+repr(left)+' != '+repr(right))


def checked(command,log):
    print('[Check] '+' '.join(map(str,command)),flush=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with log.open('w') as output:
        result=subprocess.run(list(map(str,command)),cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,env=env)
    print('\n'.join(log.read_text().splitlines()[-10:]),flush=True)
    if result.returncode:raise RuntimeError('Check failed: '+str(log))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'results/verification_v1')
    parser.add_argument('--sumo',action='store_true')
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(HERE/'results') or out.exists():raise ValueError('Use a NEW output directory inside results')
    out.mkdir(parents=True)
    checked([sys.executable,'-B','-m','unittest','discover','-s',HERE,'-p','test_*.py'],out/'unit.log')
    if not args.sumo:return
    dataset=out/'dataset'
    checked([sys.executable,'-B','-u',HERE/'collect_data.py','--output',dataset,'--episodes','8','--smoke'],out/'dataset.log')
    for name,targets in [('resumed',[1,3]),('continuous',[3])]:
        for target in targets:
            for methods in [METHODS[:4],METHODS[4:]]:
                checked([sys.executable,'-B','-u',HERE/'run.py','--study',out/name,'--dataset',dataset,
                    '--methods',*methods,'--until',target,'--device','cpu','--smoke','--parallel','2'],
                    out/f'{name}_{target}_{methods[0]}.log')
    import torch
    results={}
    left=read(out/'resumed/protocol.json');right=read(out/'continuous/protocol.json')
    if left['framework_hashes']!=right['framework_hashes']:
        raise AssertionError('Framework changed during verification; compare fresh studies after source is stable')
    for method in METHODS:
        a=torch.load(out/'resumed/cases'/method/'checkpoints/latest.pt',map_location='cpu',weights_only=False)
        b=torch.load(out/'continuous/cases'/method/'checkpoints/latest.pt',map_location='cpu',weights_only=False)
        equal(a['learner'],b['learner'],method+'/learner')
        equal(a['rng'],b['rng'],method+'/global_rng');equal(a['worker_rng'],b['worker_rng'],method+'/traffic_rng')
        equal(a['validation_history'],b['validation_history'],method+'/selection_history')
        for key in ('worker_episodes','sumo_seconds','gradient_updates'):
            equal(a['counters'][key],b['counters'][key],method+'/'+key)
        results[method]='Exact learner/optimizer/private RNG/global RNG/traffic RNG equality: split1+2 vs continuous3.'
    checked([sys.executable,'-B','-u',HERE/'evaluate.py','--study',out/'resumed','--until','3','--endpoint','final'],out/'evaluation.log')
    checked([sys.executable,'-B',HERE/'analyze.py','--study',out/'resumed','--until','3'],out/'analysis.log')
    write(out/'checks.json',dict(device='cpu',results=results,
        limitations=['Two Workers, 600s and small networks test execution, not formal traffic performance.',
          'Off-cadence endpoints add diagnostics only; selection histories were identical, diagnostic budgets can differ.',
          'Actual SIGINT recovery is tested separately by check_interrupt.py.']))
    print('[Checks passed] '+str(out/'checks.json'),flush=True)


if __name__=='__main__':main()

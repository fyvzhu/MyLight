"""Select 1--4 reconstructions; resume official PPO to a cumulative boundary."""
import argparse
import concurrent.futures
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from common import HERE,ROOT,ENGINE,METHODS,prepare,case,environment,read,write,sha


def execute(study,methods,until,device='cuda',budget=2500,seed=0,smoke=False,local=False,reference=None,parallel=1):
    methods=[m.lower() for m in methods]
    if not 1<=len(methods)<=4 or len(set(methods))!=len(methods) or any(m not in METHODS for m in methods):raise ValueError('Select 1--4 unique registered methods')
    if local and (not smoke or device!='cpu'):raise ValueError('Local transport is CPU smoke correctness only')
    if not 0<until<=budget:raise ValueError('until must fit frozen budget')
    study=Path(study).resolve();study.mkdir(parents=True,exist_ok=True)
    with (study/'prepare.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=prepare(study,device,budget,seed,smoke,reference)
        selected=[]
        for method in methods:
            if method=='unicorn' and p['reference_study']:
                original=Path(p['reference_study'])/'cases/unicorn'
                marker=original/'stages'/str(until)/'complete.json'
                if not marker.exists():raise ValueError('Reference baseline has not reached this stage; continue it in the original disppo_lab study first')
                write(study/'baseline_reference.json',dict(case=str(original),until=until,marker_sha256=sha(marker)))
                print('[Reused baseline]',original,'until',until,flush=True)
            else:selected.append(case(study,method,p))
    def launch(folder):
        with (folder/'case.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            env=environment(study,folder,p)
            if p['reference_study']:env['UNICORN_WORLD_REFERENCE']=p['reference_study']
            cmd=[sys.executable,'-B','-u',str(folder/'source/entry.py'),'--until',str(until)]
            if local:cmd.append('--local-check')
            with (folder/'console.log').open('a') as log:
                process=subprocess.Popen(cmd,cwd=folder/'source',env=env,stdout=log,stderr=subprocess.STDOUT)
                print('[Started]',folder.name,'pid',process.pid,'until',until,flush=True)
                while True:
                    try:code=process.wait(timeout=30);break
                    except subprocess.TimeoutExpired:print('[Running]',folder.name,'see',folder/'console.log',flush=True)
                if code:
                    print('\n'.join((folder/'console.log').read_text().splitlines()[-28:]),flush=True)
                    raise RuntimeError(f'{folder.name} failed: {code}')
            print('[Stage complete]',folder.name,until,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(parallel,len(selected)) or 1) as pool:
        jobs=[pool.submit(launch,c) for c in selected]
        for job in concurrent.futures.as_completed(jobs):job.result()
    return p


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=HERE/'results/screen_v1')
    parser.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS[2:]))
    parser.add_argument('--until',type=int,default=300);parser.add_argument('--budget',type=int,default=2500)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda');parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--reference',type=Path);parser.add_argument('--no-reference',action='store_true')
    parser.add_argument('--parallel',type=int,choices=range(1,5),default=1)
    parser.add_argument('--smoke',action='store_true');parser.add_argument('--local-check',action='store_true')
    a=parser.parse_args()
    reference=a.reference
    auto=ENGINE/'results/screen_v2'
    if reference is None and not a.no_reference and not a.smoke and (auto/'protocol.json').exists():
        p=read(auto/'protocol.json')
        if (p['device'],p['seed'],p['budget'])==(a.device,a.seed,a.budget):reference=auto
    if reference is not None and a.smoke:parser.error('Smoke uses its own matched baseline, no reference')
    execute(a.study,a.methods,a.until,a.device,a.budget,a.seed,a.smoke,a.local_check,reference,a.parallel)


if __name__=='__main__':main()

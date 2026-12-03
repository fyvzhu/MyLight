"""Run 1--4 selected MPA methods to a cumulative, recoverable native boundary."""
import argparse
import concurrent.futures
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from common import HERE,ENGINE,METHODS,REBUILD_METHODS,prepare,case,environment,read,write,sha


def validate(methods,parallel):
    if isinstance(methods,str):raise ValueError('methods must be a list')
    methods=[m.lower() for m in methods]
    if not 1<=len(methods)<=4 or len(set(methods))!=len(methods):raise ValueError('Select 1--4 unique methods')
    if not 1<=parallel<=4:raise ValueError('parallel must be 1--4')
    if any(not (HERE/'plugins'/f'{m}.py').is_file() or not m.replace('_','').isalnum() for m in methods):raise ValueError('Unknown method')
    return methods


def execute(study,methods,until,device='cuda',budget=2500,seed=0,reference=None,parallel=1,smoke=False,local=False,profile=None):
    methods=validate(methods,parallel)
    if not 0<until<=budget:raise ValueError('Require 0 < until <= frozen budget')
    if local and (not smoke or device!='cpu'):raise ValueError('Local transport is CPU smoke only')
    study=Path(study).resolve()
    if not study.is_relative_to(HERE/'results'):raise ValueError('Study must be inside tests/mpa_lab/results')
    study.mkdir(parents=True,exist_ok=True)
    with (study/'prepare.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);p=prepare(study,device,budget,seed,smoke,reference,profile)
        wrong=REBUILD_METHODS if p.get('profile','legacy')=='legacy' else ('phase_pool','movement_attn','mpa')
        if any(m in wrong for m in methods):raise ValueError('Method does not belong to the frozen profile')
        selected=[]
        for name in methods:
            if name=='unicorn' and p['reference_study']:
                original=Path(p['reference_study'])/'cases/unicorn';marker=original/'stages'/str(until)/'complete.json'
                if not marker.exists():raise ValueError('Continue the reference Unicorn to this boundary in its original framework first')
                write(study/'baseline_reference.json',dict(case=str(original),until=until,marker_sha256=sha(marker)))
                print('[Reused baseline]',original,'until',until,flush=True)
            else:selected.append(case(study,name,p))
    stop=threading.Event()
    def launch(folder):
        with (folder/'case.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            command=[sys.executable,'-B','-u',str(folder/'source/entry.py'),'--until',str(until)]
            if local:command.append('--local-check')
            with (folder/'console.log').open('a') as log:
                child=subprocess.Popen(command,cwd=folder/'source',env=environment(study,folder,p),
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                print('[Started]',folder.name,'pid',child.pid,'until',until,flush=True)
                interrupted=None;notice=time.monotonic()
                try:
                    while child.poll() is None:
                        if stop.is_set() and interrupted is None:
                            child.send_signal(signal.SIGINT);interrupted=time.monotonic()
                        if interrupted is not None and time.monotonic()-interrupted>45:os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=1)
                        except subprocess.TimeoutExpired:
                            if time.monotonic()-notice>30:
                                print('[Running]',folder.name,'see',folder/'console.log',flush=True);notice=time.monotonic()
                except BaseException:
                    stop.set();child.send_signal(signal.SIGINT);child.wait();raise
                if child.returncode:
                    stop.set();tail='\n'.join((folder/'console.log').read_text().splitlines()[-25:])
                    raise RuntimeError(f'{folder.name} failed {child.returncode}\n{tail}')
            print('[Stage complete]',folder.name,until,flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(parallel,len(selected)) or 1) as pool:
        jobs=[pool.submit(launch,f) for f in selected]
        try:
            for job in concurrent.futures.as_completed(jobs):job.result()
        except BaseException:stop.set();raise
    return p


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=HERE/'results/screen_v2')
    parser.add_argument('--methods',nargs='+',type=str.lower)
    parser.add_argument('--until',type=int,default=300);parser.add_argument('--budget',type=int,default=2500)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda');parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--parallel',type=int,choices=range(1,5),default=1)
    parser.add_argument('--profile',choices=['legacy','traffic_v3'],help='Inferred from existing study; new default is legacy')
    group=parser.add_mutually_exclusive_group();group.add_argument('--reference',type=Path);group.add_argument('--no-reference',action='store_true')
    parser.add_argument('--smoke',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--local-check',action='store_true',help=argparse.SUPPRESS)
    a=parser.parse_args();reference=a.reference;auto=ENGINE/'results/screen_v2'
    if reference is None and not a.no_reference and not a.smoke and (auto/'protocol.json').exists():
        old=read(auto/'protocol.json')
        if (old['device'],old['seed'],old['budget'])==(a.device,a.seed,a.budget):reference=auto
    inferred=read(a.study/'protocol.json').get('profile','legacy') if (a.study/'protocol.json').exists() else a.profile or 'legacy'
    methods=a.methods or list(REBUILD_METHODS if inferred=='traffic_v3' else METHODS)
    execute(a.study,methods,a.until,a.device,a.budget,a.seed,reference,a.parallel,a.smoke,a.local_check,a.profile)

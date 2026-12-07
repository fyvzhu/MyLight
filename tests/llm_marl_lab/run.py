"""Launch any 1–4 candidates; identical command resumes its complete state."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from common import HERE,DEFAULT_BASELINE,DEFAULT_DATASET,OFFLINE,validate_methods,prepare,child_environment,read


def execute(args):
    methods=validate_methods(args.methods)
    if args.until<1:raise ValueError('--until must be positive')
    if args.serial_workers and not args.smoke:raise ValueError('Serial Workers are only for smoke checks')
    dataset=args.dataset
    if dataset is None and (DEFAULT_DATASET/'manifest.json').exists():dataset=DEFAULT_DATASET
    if any(m in OFFLINE for m in methods) and dataset is None:
        raise ValueError('MAICC/DoF require a shared dataset: run collect_data.py first, then pass --dataset')
    study=args.study.resolve()
    if not study.is_relative_to(HERE/'results'):raise ValueError('Study must stay inside tests/llm_marl_lab/results')
    study.mkdir(parents=True,exist_ok=True)
    options=read(args.options_file) if args.options_file else {}
    if not isinstance(options,dict):raise ValueError('--options-file must contain one JSON object')
    for key in ('offline_updates_per_round','batch_size','embedding_updates'):
        value=getattr(args,key,None)
        if value is not None:
            if value<1:raise ValueError(key+' must be positive')
            options[key]=value
    with (study/'prepare.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=prepare(study,args.baseline_study,args.seed,args.device,args.smoke,dataset,options)
    stop=threading.Event()
    def run(method):
        if stop.is_set():return
        case=study/'cases'/method;case.mkdir(parents=True,exist_ok=True)
        with (case/'launcher.lock').open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError(method+' is already running in this study')
            command=[sys.executable,'-B','-u',str(study/'framework/engine.py'),
                     '--study',str(study),'--method',method,'--until',str(args.until)]
            if args.serial_workers:command.append('--serial-workers')
            child=None;reader=None;started=time.monotonic()
            with (case/'console.log').open('a',buffering=1) as log:
                try:
                    child=subprocess.Popen(command,cwd=study/'framework',env=child_environment(study,case,p),
                        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
                    print(f'[Started] {method} pid={child.pid} target={args.until} log={case}/console.log',flush=True)
                    def forward():
                        for line in child.stdout:
                            log.write(line)
                            if line.startswith(('[Round]','[Resume]','[Checkpoint]','[Validation','[Stage','[Interrupt','[Metrics]')) or 'Traceback' in line or 'Error:' in line:
                                print(f'[{method}] {line.rstrip()}',flush=True)
                    reader=threading.Thread(target=forward,daemon=True);reader.start()
                    notice=0.;interrupted=None
                    while child.poll() is None:
                        now=time.monotonic()
                        if stop.is_set() and interrupted is None:child.send_signal(signal.SIGINT);interrupted=now
                        if now-notice>=10:
                            state=read(case/'progress.json') if (case/'progress.json').exists() else {}
                            message=f'[{method}] {state.get("phase","initializing")} round={state.get("round",0)}/{args.until} committed={state.get("committed_round",0)} elapsed={now-started:.0f}s'
                            workers=[]
                            for path in sorted(case.glob('worker_*_progress.json')):
                                row=read(path)
                                if row['round']==state.get('round'):workers.append(f'W{row["worker"]}:{row["sim_seconds"]}/{row["horizon"]}s')
                            print(message+(' | '+' '.join(workers) if workers else ''),flush=True);notice=now
                        time.sleep(.2)
                    reader.join(timeout=10)
                    if child.returncode not in (0,130):
                        tail='\n'.join((case/'console.log').read_text().splitlines()[-35:])
                        raise RuntimeError(f'{method} exited {child.returncode}\n{tail}')
                finally:
                    if child is not None and child.poll() is None:
                        child.send_signal(signal.SIGINT)
                        try:child.wait(timeout=600)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid,signal.SIGKILL);child.wait() # only our new process group
                    if reader is not None:reader.join(timeout=10)
    pool=ThreadPoolExecutor(max_workers=min(args.parallel,len(methods)));futures=[]
    try:
        for method in methods:futures.append(pool.submit(run,method))
        for future in as_completed(futures):future.result()
    except BaseException:
        stop.set()
        for future in futures:future.cancel()
        raise
    finally:pool.shutdown(wait=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=HERE/'results/screen_v1')
    parser.add_argument('--baseline-study',type=Path,default=DEFAULT_BASELINE)
    parser.add_argument('--dataset',type=Path)
    parser.add_argument('--options-file',type=Path,help='Frozen JSON learner options; use a new study for a new mechanism/control')
    parser.add_argument('--methods',nargs='+',type=str.lower,required=True)
    parser.add_argument('--until',type=int,default=300)
    parser.add_argument('--parallel',type=int,choices=range(1,5),default=1)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    for name in ('offline-updates-per-round','batch-size','embedding-updates'):parser.add_argument('--'+name,type=int)
    parser.add_argument('--smoke',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--serial-workers',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    try:execute(args)
    except KeyboardInterrupt:
        print('[Interrupted] Repeat the same command to resume from committed.json.',flush=True);raise SystemExit(130)
    except ValueError as error:parser.error(str(error))

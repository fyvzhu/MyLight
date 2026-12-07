"""Launch 1–4 independent transfer methods; same command resumes complete states."""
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
from common import HERE,DEFAULT_BASELINE,validate_methods,prepare,child_environment,read,write


def execute(args):
    methods=validate_methods(args.methods)
    if args.until<=0:raise ValueError('until must be positive')
    if args.serial_workers and not args.smoke:raise ValueError('Serial worker check is smoke-only; formal sampling preserves six worker processes')
    study=args.study.resolve()
    if not study.is_relative_to(HERE/'results'):raise ValueError('Study must be inside tests/marl_transfer/results')
    study.mkdir(parents=True,exist_ok=True)
    options={}
    for key in ('updates_per_round','replay_capacity','batch_size','epsilon_rounds'):
        value=getattr(args,key,None)
        if value is not None:
            if value<1:raise ValueError(key+' must be positive')
            options[key]=value
    with (study/'prepare.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=prepare(study,args.baseline_study,args.seed,args.device,args.smoke,options)
    stop=threading.Event()
    def run(method):
        if stop.is_set():return
        case=study/'cases'/method;case.mkdir(parents=True,exist_ok=True)
        with (case/'case.lock').open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError(method+' is already running')
            command=[sys.executable,'-B','-u',str(study/'framework/engine.py'),
                     '--study',str(study),'--method',method,'--until',str(args.until)]
            if args.serial_workers:command.append('--serial-workers')
            env=child_environment(study,case,p)
            child=None;reader=None;started=time.monotonic()
            with (case/'console.log').open('a',buffering=1) as log:
                try:
                    child=subprocess.Popen(command,cwd=study/'framework',env=env,stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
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
                        if stop.is_set() and interrupted is None:
                            child.send_signal(signal.SIGINT);interrupted=now
                        # A first Ctrl+C lets an owned round finish and commit.
                        if interrupted is not None and now-interrupted>600:
                            os.killpg(child.pid,signal.SIGTERM)
                        if now-notice>=10:
                            state=read(case/'progress.json') if (case/'progress.json').exists() else {}
                            text=f'[{method}] {state.get("phase","initializing")} round={state.get("round",0)}/{args.until} committed={state.get("committed_round",0)} elapsed={now-started:.0f}s'
                            rows=[]
                            for path in sorted(case.glob('worker_*_progress.json')):
                                item=read(path)
                                if item['round']==state.get('round'):
                                    rows.append(f'W{item["worker"]}:{item["sim_seconds"]}/{item["horizon"]}s')
                            if rows:text+=' | '+' '.join(rows)
                            print(text,flush=True);notice=now
                        time.sleep(.2)
                    reader.join(timeout=10)
                    if child.returncode not in (0,130):
                        tail='\n'.join((case/'console.log').read_text().splitlines()[-30:])
                        raise RuntimeError(f'{method} exited {child.returncode}\n{tail}')
                finally:
                    if child is not None and child.poll() is None:
                        child.send_signal(signal.SIGINT)
                        try:child.wait(timeout=600)
                        except subprocess.TimeoutExpired:
                            # Only the process group created by this launcher.
                            os.killpg(child.pid,signal.SIGKILL);child.wait()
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
    parser.add_argument('--methods',nargs='+',type=str.lower,required=True)
    parser.add_argument('--until',type=int,default=300)
    parser.add_argument('--parallel',type=int,choices=range(1,5),default=1)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    for name in ('updates-per-round','replay-capacity','batch-size','epsilon-rounds'):parser.add_argument('--'+name,type=int)
    parser.add_argument('--smoke',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--serial-workers',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    try:execute(args)
    except KeyboardInterrupt:
        print('[Interrupted] Repeat the same command to resume; committed.json records the recovery boundary.',flush=True)
        raise SystemExit(130)
    except ValueError as error:parser.error(str(error))

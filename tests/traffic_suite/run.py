"""Launch/resume 1–4 frozen A–F cases with live progress and owned cleanup."""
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
from common import HERE,ROOT,select_methods,prepare,prepare_case,environment,read,write,progress_text


def execute(args):
    methods=select_methods(args.methods)
    if not 1<=args.parallel<=4:raise ValueError('parallel must be 1–4')
    if not 0<args.until<=args.budget:raise ValueError('Require 0 < until <= frozen budget')
    if args.local_check and (not args.smoke or args.device!='cpu'):raise ValueError('Local transport is CPU smoke only')
    study=args.study.resolve()
    if not study.is_relative_to(HERE/'results'):raise ValueError('Use --study inside tests/traffic_suite/results')
    study.mkdir(parents=True,exist_ok=True)
    with (study/'prepare.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=prepare(study,args.device,args.budget,args.seed,args.smoke)
        cases=[prepare_case(study,name,p) for name in methods]
    stop=threading.Event()
    def run(case):
        if stop.is_set():return
        with (case/'case.lock').open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError(f'{case.name} is already running; do not launch it twice')
            env=environment(study,case,p);env['UNICORN_SCREEN_UNTIL']=str(args.until)
            command=[sys.executable,'-B','-u',str(case/'source/entry.py'),'--until',str(args.until)]
            if args.local_check:command+=['--local-check']
            with (case/'console.log').open('a',buffering=1) as log:
                child=reader=None;reader_started=False
                try:
                    child=subprocess.Popen(command,cwd=case/'source',env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                        text=True,bufsize=1,start_new_session=True)
                    print(f'[Started] {case.name} pid={child.pid} target={args.until}; log={case}/console.log',flush=True)
                    def forward():
                        for line in child.stdout:
                            log.write(line)
                            if any(key in line for key in ('[Screen ','[Validation progress]','[Validation]','[Stage]','[Cached]','[Resource]','Traceback','Error:')):
                                print(f'[{case.name}] {line.rstrip()}',flush=True)
                    reader=threading.Thread(target=forward,daemon=True);reader.start();reader_started=True
                    notice=launch_started=time.monotonic();interrupted=None
                    while child.poll() is None:
                        if stop.is_set() and interrupted is None:
                            child.send_signal(signal.SIGINT);interrupted=time.monotonic()
                        if interrupted is not None and time.monotonic()-interrupted>45:
                            sig=signal.SIGKILL if time.monotonic()-interrupted>55 else signal.SIGTERM
                            try:os.killpg(child.pid,sig)
                            except ProcessLookupError:pass
                        if time.monotonic()-notice>=10:
                            path=case/'progress.json'
                            state=read(path) if path.exists() else dict(phase='initializing',until=args.until)
                            state['seconds']=time.monotonic()-launch_started
                            text=progress_text(case.name,state)
                            worker=case/'worker_0_progress.json'
                            if worker.exists():
                                item=read(worker)
                                if item['update']>state.get('computed_updates',0):
                                    text+=f" | Worker0 sampling update={item['update']} sim={item['simulation_seconds']:.0f}s"
                            print(text,flush=True);notice=time.monotonic()
                        time.sleep(.2)
                finally:
                    if child is not None and child.poll() is None:
                        child.send_signal(signal.SIGINT)
                        try:child.wait(timeout=45)
                        except subprocess.TimeoutExpired:
                            try:os.killpg(child.pid,signal.SIGTERM)
                            except ProcessLookupError:pass
                            try:child.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                try:os.killpg(child.pid,signal.SIGKILL)
                                except ProcessLookupError:pass
                    if child is not None:child.wait()
                    if reader_started:reader.join(timeout=10)
                if child.returncode:
                    stop.set();tail='\n'.join((case/'console.log').read_text().splitlines()[-28:])
                    raise RuntimeError(f'{case.name} exited {child.returncode}\n{tail}')
            state=read(case/'progress.json') if (case/'progress.json').exists() else {}
            write(case/'progress.json',{**state,'phase':'stage_complete','until':args.until,
                'computed_updates':args.until,'committed_updates':args.until})
            (case/'worker_0_progress.json').unlink(missing_ok=True)
            print(f'[Stage complete] {case.name} {args.until}',flush=True)
    pool=ThreadPoolExecutor(max_workers=min(args.parallel,len(cases)))
    futures=[]
    try:
        for case in cases:futures.append(pool.submit(run,case))
        for future in as_completed(futures):future.result()
    except BaseException:
        stop.set()
        for future in futures:future.cancel()
        raise
    finally:pool.shutdown(wait=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=HERE/'results/screen_v1')
    parser.add_argument('--methods',nargs='+',type=str.lower,required=True)
    parser.add_argument('--until',type=int,default=300)
    parser.add_argument('--budget',type=int,default=2500)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--parallel',type=int,choices=range(1,5),default=2)
    parser.add_argument('--smoke',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--local-check',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    try:execute(args)
    except ValueError as error:parser.error(str(error))
    except KeyboardInterrupt:
        print('[Interrupted] 本次子进程已退出；重复原命令从最近已提交检查点恢复。',flush=True)
        raise SystemExit(130)


if __name__=='__main__':main()

"""Three sequential paired branches, endpoint evaluation and fixed-gate report."""
import argparse
import fcntl
from pathlib import Path
from common import HERE,ROOT,METHODS,prepare,launch,read,sha,digest


def execute(study,until=100,device='cuda',smoke=False,local=False,skip_evaluation=False):
    study=Path(study).resolve()
    if not study.is_relative_to(ROOT/'tests/disppo_receiving/results'):raise ValueError('Study must be inside this test/results/')
    study.mkdir(parents=True,exist_ok=True)
    with(study/'operation.lock').open('w')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=prepare(study,device,smoke)
        if not 0<until<=p['branch_cap']or(not smoke and until%25):raise ValueError('until must be 25..300 in multiples of25')
        for method in METHODS:
            marker=study/'cases'/method/'stages'/str(until)/'complete.json'
            if marker.exists():
                done=read(marker)
                if done['identity']!=digest(p)or any(sha(marker.parent/k)!=v for k,v in done['endpoint_hashes'].items()):
                    raise ValueError('Cached endpoint integrity failure')
                print('[Cached branch]',method,until,flush=True);continue
            args=['--study',study,'--method',method,'--until',until]
            if local:args+=['--local-check']
            launch(study,p,'entry.py',args,method=method,log=study/'cases'/method/'console.log')
        if not skip_evaluation:
            launch(study,p,'evaluate.py',['--study',study,'--until',until],cpu=True,log=study/'evaluations'/str(until)/'console.log')
            from analyze import execute as analyze
            analyze(study,until,['best_att','final'])
        return p


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--study',type=Path,default=HERE/'results/pilot_v1')
    a.add_argument('--until',type=int,default=100);a.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    a.add_argument('--skip-evaluation',action='store_true');a.add_argument('--smoke',action='store_true',help=argparse.SUPPRESS)
    args=a.parse_args();execute(args.study,args.until,args.device,args.smoke,False,args.skip_evaluation)

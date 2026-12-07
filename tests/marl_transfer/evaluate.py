"""Evaluate each method's own frozen matched-budget endpoint; never trains Unicorn."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
from common import HERE,METHODS,read,child_environment


def child(args):
    import torch
    from common import make_learner,digest
    from worker import evaluate_model
    torch.set_num_threads(1)
    p=read(args.study/'protocol.json');case=args.study/'cases'/args.method
    path=case/'stages'/str(args.until)/(args.endpoint+'.pt')
    state=torch.load(path,map_location='cpu')
    if state['method']!=args.method or state['protocol_id']!=digest(p):raise ValueError('Endpoint protocol mismatch')
    learner=make_learner(args.method,state['spec'],p['learner_config'],args.device or p['device'])
    learner.load_state_dict(state['learner'])
    return evaluate_model(learner,args.method,state['spec'],p,case/'evaluation'/str(args.until)/args.endpoint,stage='evaluation')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=HERE/'results/screen_v1')
    parser.add_argument('--methods',nargs='+',choices=METHODS)
    parser.add_argument('--until',type=int,default=300);parser.add_argument('--endpoint',choices=('best','final'),default='best')
    parser.add_argument('--device',choices=('cpu','cuda'))
    parser.add_argument('--aligned',action='store_true',help='Re-evaluate legacy frozen checkpoints with current corrected protocol; preserve original outputs')
    parser.add_argument('--method',choices=METHODS,help=argparse.SUPPRESS)
    args=parser.parse_args();args.study=args.study.resolve()
    if args.aligned:
        from reevaluate import execute
        return execute(args)
    if args.method:return child(args)
    p=read(args.study/'protocol.json')
    methods=args.methods or [m for m in METHODS if (args.study/'cases'/m).exists()]
    for method in methods:
        case=args.study/'cases'/method
        with (case/'case.lock').open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError(method+' is training; evaluate after its stage completes')
            command=[sys.executable,'-B','-u',str(args.study/'framework/evaluate.py'),'--study',str(args.study),
                     '--until',str(args.until),'--endpoint',args.endpoint,'--method',method]
            if args.device:command+=['--device',args.device]
            effective={**p,'device':args.device or p['device']}
            subprocess.run(command,env=child_environment(args.study,case,effective),cwd=args.study/'framework',check=True)


if __name__=='__main__':main()

"""Read-only checkpoint re-evaluation using frozen models and the corrected protocol.

Does not upgrade frozen training code or retrospectively reselect best_model.
The current evaluator and original frozen model/environment hashes are recorded.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def child(args):
    # Import learners/environment from their own immutable training snapshot.
    # common must not have been imported before setting these paths.
    sys.path[:0]=[str(args.study/'framework'),str(args.study/'native')]
    import torch
    from common import read,verify_files,digest,make_learner,write,sha
    torch.set_num_threads(1)
    p=read(args.study/'protocol.json')
    verify_files(args.study/'framework',p['framework_hashes'])
    verify_files(args.study/'native',p['native_hashes'])
    case=args.study/'cases'/args.method
    checkpoint=case/'stages'/str(args.until)/(args.endpoint+'.pt')
    state=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if state['method']!=args.method or state['protocol_id']!=digest(p):
        raise ValueError('Endpoint protocol mismatch')
    learner=make_learner(args.method,state['spec'],p['learner_config'],args.device or p['device'])
    learner.load_state_dict(state['learner'])
    if p['learner_config'].get('deterministic_eval',False):
        raise ValueError('This checkpoint explicitly requested deterministic Actor evaluation; '
                         'cannot relabel it as an aligned probabilistic study')
    if args.method=='acac':
        class SamplingActor:
            def __getattr__(self,name):return getattr(learner,name)
            def act(self,frame,memory=None,epsilon=0.,evaluate=True):
                # Old ACAC evaluate=True used argmax; its collection path already
                # implements exactly the categorical law with legal macro masks.
                return learner.act(frame,memory,epsilon=0.,evaluate=False)
        policy=SamplingActor()
    else:policy=learner
    path=HERE/'worker.py'
    spec=importlib.util.spec_from_file_location('_aligned_checkpoint_evaluator',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    output=case/'evaluation_aligned'/str(args.until)/args.endpoint
    report=module.evaluate_model(policy,args.method,state['spec'],p,output,'evaluation')
    report.update(checkpoint_sha256=sha(checkpoint),checkpoint_round=state['round'],
        frozen_protocol_sha256=digest(p),evaluator_sha256=sha(path),
        frozen_framework_hashes=p['framework_hashes'],
        selection_origin='Original exported checkpoint retained; no retrospective best-model reselection.',
        reevaluation_only=True)
    write(output/'data/metrics.json',report)
    print('[Aligned re-evaluation] '+str(output/'data/metrics.json'),flush=True)


def execute(args):
    args.study=args.study.resolve()
    p=json.loads((args.study/'protocol.json').read_text())
    registered=('sable','maicc','mosdt','cgrpa','dof','magpie') if 'dataset_path' in p else (
        'ddfg','spectra','s2q','dmcg','acac','trama')
    methods=args.methods or [m for m in registered if (args.study/'cases'/m).is_dir()]
    if not methods or len(set(methods))!=len(methods) or any(m not in registered for m in methods):
        raise ValueError('Choose distinct existing methods from '+', '.join(registered))
    for method in methods:
        case=args.study/'cases'/method
        with (case/'case.lock').open('a+') as owner,(case/'worker_io.lock').open('a+') as io:
            try:
                fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                fcntl.flock(io,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError(method+' is active; evaluate after it finishes')
            env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',
                MARL_PROJECT_ROOT=str(ROOT),MARL_NATIVE_ROOT=str(args.study/'native'),
                UNICORN_SETTINGS_JSON=json.dumps(p['config']),
                SUMO_HOME=str(ROOT.parent/'software/sumo-1.16.0'),
                OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            env['PATH']=env['SUMO_HOME']+'/bin'+os.pathsep+env['PATH']
            if (args.device or p['device'])=='cpu':env['CUDA_VISIBLE_DEVICES']=''
            env.pop('RAY_ADDRESS',None)
            command=[sys.executable,'-B','-u',str(HERE/'reevaluate.py'),'--study',str(args.study),
                '--until',str(args.until),'--endpoint',args.endpoint,'--child',method]
            if args.device:command+=['--device',args.device]
            subprocess.run(command,cwd=args.study/'framework',env=env,check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--methods',nargs='+')
    parser.add_argument('--until',type=int,required=True)
    parser.add_argument('--endpoint',choices=('best','final'),default='best')
    parser.add_argument('--device',choices=('cpu','cuda'))
    parser.add_argument('--child',dest='method',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.method:child(args)
    else:execute(args)

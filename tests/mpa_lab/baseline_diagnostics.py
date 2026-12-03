"""Optional zero-update replay: add physical telemetry to the reused best baseline."""
import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
from common import HERE,prepare,case,environment,read,write,sha


def execute(study,until,dry_run=False):
    study=study.resolve();p=read(study/'protocol.json')
    if not p['reference_study']:raise ValueError('Only needed for a reused baseline')
    prepare(study,p['device'],p['budget'],p['seed'],p['smoke'],p['reference_study'])
    reference=Path(p['reference_study'])/'cases/unicorn'
    stage=reference/'stages'/str(until);complete=read(stage/'complete.json')
    checkpoint=stage/'best_att.pkl'
    if sha(checkpoint)!=complete['checkpoint_hashes']['best_att.pkl']:raise ValueError('Baseline checkpoint changed')
    original=read(reference/'train/validation'/f"update_{complete['best_update']:08d}"/'data/metrics.json')
    if p['config']['validation']!=read(Path(p['reference_study'])/'protocol.json')['config']['validation']:
        raise ValueError('Baseline validation settings differ')
    with (study/'prepare.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);folder=case(study,'unicorn',p)
    output=study/'baseline_diagnostics'/str(until)/'best_att'
    cmd=[sys.executable,'-B','-u',str(folder/'source/validation_runner.py'),
        '--algorithm','Unicorn','--checkpoint',str(checkpoint),'--output',str(output)]
    marker=dict(checkpoint_sha256=sha(checkpoint),best_update=complete['best_update'],
        ppo_updates=0,optimizer_steps=0,device='cpu',until=until)
    if dry_run:
        print('Zero-update validation replay plan:',cmd)
        print('The original 300-round baseline is reused. No simulation or training started.');return
    output.parent.mkdir(parents=True,exist_ok=True)
    with (study/'baseline_diagnostics.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (output/'complete.json').exists():
            if read(output/'complete.json')!=marker:raise ValueError('Replay cache differs')
            print('[Cached]',output);return
        if output.exists():raise ValueError('Partial replay exists; preserve/rename it before retrying: '+str(output))
        env=environment(study,folder,p);env['CUDA_VISIBLE_DEVICES']=''
        with output.with_suffix('.log').open('w') as log:
            child=subprocess.Popen(cmd,cwd=folder/'source',env=env,stdout=log,stderr=subprocess.STDOUT)
            while True:
                try:code=child.wait(timeout=30);break
                except subprocess.TimeoutExpired:print('[Replaying baseline; 0 PPO]',output,flush=True)
        if code:raise RuntimeError('Replay failed; see '+str(output.with_suffix('.log')))
        actual=read(output/'data/metrics.json')
        if actual['episodes']!=original['episodes']:
            write(output/'mismatch.json',dict(original=original,actual=actual))
            raise ValueError('Replay differs from original validation; do not combine physical metrics')
        write(output/'complete.json',marker);print('[Replayed]',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=HERE/'results/screen_v2')
    parser.add_argument('--until',type=int,default=300)
    parser.add_argument('--dry-run',action='store_true')
    a=parser.parse_args();execute(a.study,a.until,a.dry_run)

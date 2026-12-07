"""600-second frozen validation checks; no PPO and no checkpoint selection."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
from common import read,write,environment


def execute(study,output,until=2):
    study=Path(study).resolve();output=Path(output).resolve();p=read(study/'protocol.json')
    if not p['smoke']:raise ValueError('Use a completed smoke study for this correctness check')
    if output.exists():raise ValueError('Use a fresh output')
    output.mkdir(parents=True);checks={}
    for case in sorted((study/'cases').iterdir()):
        checkpoint=case/'stages'/str(until)/'final.pkl'
        if not checkpoint.exists():continue
        env=environment(study,case,p);settings=json.loads(env['UNICORN_SETTINGS_JSON'])
        settings['validation']['max_steps']=600
        env['UNICORN_SETTINGS_JSON']=json.dumps(settings);env['CUDA_VISIBLE_DEVICES']=''
        command=[sys.executable,'-B','-u',str(case/'source/validation_runner.py'),
            '--output',str(output/case.name),'--algorithm','Unicorn','--checkpoint',str(checkpoint)]
        with (output/(case.name+'.log')).open('w') as stream:
            result=subprocess.run(command,cwd=case/'source',env=env,stdout=stream,stderr=subprocess.STDOUT,timeout=120)
        if result.returncode:raise RuntimeError((output/(case.name+'.log')).read_text()[-5000:])
        data=read(output/case.name/'data/metrics.json')
        if not all(row['completed_vehicles']>0 and row['ATT'] is not None and math.isfinite(row['ATT']) and row['ATT']>0 for row in data['episodes']):
            raise AssertionError('No valid completed-trip metrics: '+case.name)
        checks[case.name]=dict(completed=[row['completed_vehicles'] for row in data['episodes']],valid_ATT=True)
        print('[600s inference passed]',case.name,flush=True)
    if not checks:raise ValueError('No stage checkpoints found')
    write(output/'checks.json',dict(status='passed',methods=checks,ppo_updates=0,
        validation_horizon_seconds=600,checkpoint_selection_changed=False,
        limits='Short inference correctness only. Training is just two smoke updates; do not compare efficacy.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--until',type=int,default=2)
    args=parser.parse_args();execute(args.study,args.output,args.until)

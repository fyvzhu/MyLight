"""A few isolated real GPU/SUMO rounds, resume parity and frozen evaluation.

No training artifacts survive the temporary workspace; only small reports/logs.
The copied formal source contains no tests directory.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch
import yaml
from support import copy_source,map_hashes
from test_aes_integration import equal

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'tests/production_aes_checks'

PROBE='''
import argparse
import tempfile
from pathlib import Path
import ray
import training
import driver_unicorn as driver
p=argparse.ArgumentParser();p.add_argument('--resume-run');p.add_argument('--stop-after',type=int)
args=p.parse_args()
class Boundary(Exception):pass
original=training.commit
def commit(run,payload):
    original(run,payload)
    if args.stop_after==payload['completed_updates']:raise Boundary()
training.commit=commit
old_init=ray.init
with tempfile.TemporaryDirectory(prefix='uaes-smoke-ray-') as runtime:
    ray.init=lambda **kw:old_init(**{**kw,'address':'local','num_cpus':6,
        'object_store_memory':1024**3,'include_dashboard':False,'_temp_dir':runtime})
    try:
        training.train('Unicorn',driver.Unicorn,driver.Runner,driver.get_global_train_buffer,
            driver.calculate_gradients_ma_ppo,driver.write_to_Tensorboard,args.resume_run)
    except Boundary:print('[Probe] paused after committed boundary',flush=True)
'''


def invoke(source,args,label,timeout=300,cpu=False):
    env={**os.environ,'PYTHONPATH':str(source),'PYTHONDONTWRITEBYTECODE':'1',
        'OMP_NUM_THREADS':'14','MKL_NUM_THREADS':'14','OMP_WAIT_POLICY':'PASSIVE',
        'SUMO_HOME':os.environ.get('SUMO_HOME') or str(ROOT.parent/'software/sumo-1.16.0')}
    env.pop('UNICORN_SETTINGS_JSON',None);env.pop('RAY_ADDRESS',None)
    if cpu:env['CUDA_VISIBLE_DEVICES']=''
    start=time.monotonic()
    with (OUT/f'{label}.log').open('w') as log:
        p=subprocess.run([sys.executable,'-B','-u',*args],cwd=source,env=env,
                         stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
    if p.returncode:raise AssertionError((OUT/f'{label}.log').read_text()[-7000:])
    print('[PASS]',label,f'{time.monotonic()-start:.1f}s',flush=True)
    return time.monotonic()-start


def configure(source,enabled,rounds,seconds=3600):
    cfg=yaml.safe_load((source/'config.yaml').read_text())
    cfg['aes']=enabled;cfg['ppo_variant']='disppo';cfg['clipping']='kl2clip';cfg['max_episodes']=rounds
    cfg['training']['seed']=47;cfg['early_stopping']['enabled']=False
    cfg['checkpoints'].update(interval=1,keep=2)
    cfg['validation'].update(interval=1,num_seeds=1,seeds=[21001],max_steps=600)
    cfg['evaluation'].update(seeds=[51001],max_steps=600)
    (source/'config.yaml').write_text(yaml.safe_dump(cfg))
    if seconds!=3600:
        path=source/'parameters.py';path.write_text(path.read_text().replace('MAX_SUMO_STEP       = 3600',f'MAX_SUMO_STEP       = {seconds}'))
    (source/'probe_aes.py').write_text(PROBE)


def checkpoint(run,idx):return torch.load(run/f'models/checkpoints/checkpoint_{idx:08d}.pkl',map_location='cpu')


def main():
    OUT.mkdir(exist_ok=True);started=time.monotonic();result={}
    with tempfile.TemporaryDirectory(prefix='unicorn-aes-real-') as tmp:
        source=copy_source(Path(tmp)/'source');configure(source,True,2)
        assert not (source/'tests').exists();before=map_hashes(source)
        result['continuous_seconds']=invoke(source,['probe_aes.py'],'enabled_continuous',timeout=360)
        continuous=next((source/'train_outputs/Unicorn').iterdir());expected=checkpoint(continuous,2)
        assert expected['training_state']['aes']['step']==12
        assert len(expected['training_state']['workers'])==6
        assert 'aes' in expected['training_state']['contract']
        assert expected['ppo']['variant']=='disppo' and expected['clipping']=='kl2clip'
        result['paused_seconds']=invoke(source,['probe_aes.py','--stop-after','1'],'enabled_pause',timeout=240)
        paused=sorted((source/'train_outputs/Unicorn').iterdir())[-1];first=checkpoint(paused,1)
        assert first['training_state']['aes']['step']==6
        assert first['training_state']['selection']['training_status']=='running'
        result['resumed_seconds']=invoke(source,['probe_aes.py','--resume-run',str(paused)],'enabled_resume',timeout=240)
        actual=checkpoint(paused,2)
        # Different run paths may appear in diagnostics, but all authoritative
        # numerical model/optimizer/root+worker RNG and scheduler states match.
        equal(expected['model_state_dict'],actual['model_state_dict'])
        for key in ('optimizers','rng','workers','aes','contract'):
            equal(expected['training_state'][key],actual['training_state'][key])
        assert expected['training_state']['selection']['history']==actual['training_state']['selection']['history']
        diagnostics=[json.loads(x) for x in (paused/'aes.jsonl').read_text().splitlines()]
        assert [x['completed_updates'] for x in diagnostics]==[1,2]
        assert all(x['ActorSteps']==6*x['completed_updates'] for x in diagnostics)
        result.update(real_GPU=True,workers=6,simulation_seconds_per_worker=3600,updates_per_run=2,
            actor_critic_epochs=6,disppo_kl2clip_aes=True,exact_continuous_resume=True,
            diagnostics=diagnostics)
        cfg=yaml.safe_load((source/'config.yaml').read_text())
        cfg['aes']=False
        cfg['evaluation']['checkpoint']=str(paused/'models/best_model.pkl')
        (source/'config.yaml').write_text(yaml.safe_dump(cfg))
        result['evaluation_seconds']=invoke(source,['evaluator_rl.py'],'enabled_model_evaluation_with_aes_off',cpu=True,timeout=120)
        evaluated=next((source/'evaluate_outputs/Unicorn').iterdir())
        metrics=json.loads((evaluated/'data/metrics.json').read_text())
        assert len(metrics['episodes'])==1
        result['evaluation_with_aes_disabled']=True
        configure(source,False,1,seconds=120)
        result['disabled_seconds']=invoke(source,['probe_aes.py'],'disabled_short',timeout=180)
        disabled=sorted((source/'train_outputs/Unicorn').iterdir())[-1];off=checkpoint(disabled,1)
        assert 'aes' not in off and 'aes' not in off['training_state'] and 'aes' not in off['training_state']['contract']
        assert not (disabled/'aes.jsonl').exists()
        result['disabled_has_no_aes_state_or_diagnostics']=True
        assert before==map_hashes(source);result['maps_unchanged']=True
        result['formal_source_without_tests']=True
        # No models are retained; traffic metrics here verify evaluation works,
        # not that two training updates improve the policy.
    result['elapsed_seconds']=time.monotonic()-started
    (OUT/'runtime.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()

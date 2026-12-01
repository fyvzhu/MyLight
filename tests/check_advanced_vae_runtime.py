"""Short real SUMO checks on source copies containing NO tests directory."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import torch
import yaml
from support import copy_source,map_hashes
from test_advanced_vae_integration import equal

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'tests/advanced_vae_checks'
PROBE='''
import argparse,tempfile
import ray,training,driver_unicorn as driver
p=argparse.ArgumentParser();p.add_argument('--resume-run');p.add_argument('--stop-after',type=int);a=p.parse_args()
class Boundary(Exception):pass
old=training.commit
def commit(run,payload):
 old(run,payload)
 if payload['completed_updates']==a.stop_after:raise Boundary()
training.commit=commit
init=ray.init
with tempfile.TemporaryDirectory(prefix='adv-smoke-ray-') as temp:
 ray.init=lambda **kw:init(**{**kw,'address':'local','include_dashboard':False,'object_store_memory':512*1024**2,'_temp_dir':temp})
 try:training.train('Unicorn',driver.Unicorn,driver.Runner,driver.get_global_train_buffer,driver.calculate_gradients_ma_ppo,driver.write_to_Tensorboard,a.resume_run)
 except Boundary:print('Paused at committed boundary',flush=True)
'''


def configure(source,enabled,rounds,combo=False,seconds=600,joint=False):
    cfg=yaml.safe_load((source/'config.yaml').read_text())
    cfg['aes']=combo;cfg['ppo_variant']='disppo' if combo else 'unicorn'
    cfg['clipping']='kl2clip' if combo else 'fixed_clipping';cfg['max_episodes']=rounds
    cfg['advanced_vae']=enabled
    cfg['training']={'mode':'joint' if joint else 'single','seed':47,
        'networks':[{'name':'grid_network_4_4','workers':1},{'name':'arterial_network_4_4','workers':1}] if joint else [{'name':'grid_network_5_5','workers':6}]}
    cfg['early_stopping']['enabled']=False
    cfg['checkpoints'].update(interval=1,keep=2)
    cfg['validation'].update(interval=1,num_seeds=1,seeds=[21001],max_steps=600)
    cfg['evaluation'].update(seeds=[56001],max_steps=600,checkpoint=None,network='grid_network_5_5')
    (source/'config.yaml').write_text(yaml.safe_dump(cfg))
    text=(source/'parameters.py').read_text()
    text=text.replace('MAX_SUMO_STEP       = 3600',f'MAX_SUMO_STEP       = {seconds}')
    (source/'parameters.py').write_text(text)
    (source/'probe_advanced.py').write_text(PROBE)


def invoke(source,args,label,timeout=420):
    env={**os.environ,'PYTHONPATH':str(source),'PYTHONDONTWRITEBYTECODE':'1',
        'OMP_NUM_THREADS':'14','MKL_NUM_THREADS':'14','OMP_WAIT_POLICY':'PASSIVE',
        'SUMO_HOME':os.environ.get('SUMO_HOME') or str(ROOT.parent/'software/sumo-1.16.0')}
    env.pop('UNICORN_SETTINGS_JSON',None);env.pop('RAY_ADDRESS',None)
    with (OUT/f'{label}.log').open('w') as log:
        r=subprocess.run([sys.executable,'-B','-u',*args],cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
    if r.returncode:raise AssertionError((OUT/f'{label}.log').read_text()[-10000:])
    print('[PASS]',label,flush=True)


def latest(source):return sorted((source/'train_outputs/Unicorn').iterdir())[-1]
def checkpoint(run,i):return torch.load(run/f'models/checkpoints/checkpoint_{i:08d}.pkl',map_location='cpu')


def main():
    OUT.mkdir(exist_ok=True);result={};start=time.time()
    with tempfile.TemporaryDirectory(prefix='unicorn-advanced-real-') as tmp:
        source=copy_source(Path(tmp)/'source');assert not (source/'tests').exists()
        before=map_hashes(source);configure(source,True,2)
        invoke(source,['probe_advanced.py'],'on_continuous')
        continuous=latest(source);expected=checkpoint(continuous,2)
        assert expected['training_state']['advanced_vae']['completed_updates']==2
        invoke(source,['probe_advanced.py','--stop-after','1'],'on_pause')
        paused=latest(source)
        with (paused/'advanced_vae.jsonl').open('a') as f:f.write(json.dumps({'completed_updates':999})+'\n')
        invoke(source,['probe_advanced.py','--resume-run',str(paused)],'on_resume')
        actual=checkpoint(paused,2)
        equal(expected['model_state_dict'],actual['model_state_dict'])
        for key in ['optimizers','rng','workers','advanced_vae','contract']:
            equal(expected['training_state'][key],actual['training_state'][key])
        equal(expected['training_state']['selection'],actual['training_state']['selection'])
        assert (continuous/'advanced_vae.jsonl').read_text()==(paused/'advanced_vae.jsonl').read_text()
        result['real_six_worker_continuous_resume_exact']=True
        result['uncommitted_diagnostic_rows_trimmed']=True
        cfg=yaml.safe_load((source/'config.yaml').read_text());cfg['advanced_vae']=False
        cfg['evaluation']['checkpoint']=str(paused/'models/best_model.pkl')
        (source/'config.yaml').write_text(yaml.safe_dump(cfg))
        invoke(source,['evaluator_rl.py'],'evaluate_with_switch_off')
        result['frozen_policy_evaluation_without_auxiliary_module']=True
        configure(source,False,1)
        invoke(source,['probe_advanced.py'],'off_current')
        disabled=checkpoint(latest(source),1)
        assert 'advanced_vae' not in disabled and 'advanced_vae' not in disabled['training_state']
        assert 'advanced_vae' not in disabled['training_state']['contract']
        result['disabled_has_no_advanced_module_state']=True
        configure(source,True,1,combo=True,seconds=600)
        invoke(source,['probe_advanced.py'],'on_disppo_kl2clip_aes')
        combo=checkpoint(latest(source),1)
        assert combo['ppo']['variant']=='disppo' and combo['clipping']=='kl2clip'
        assert combo['training_state']['aes']['step']==6
        assert combo['training_state']['advanced_vae']['actor_steps']==6
        result['advanced_vae_disppo_kl2clip_aes_real_round']=True
        joint=copy_source(Path(tmp)/'joint');configure(joint,True,1,joint=True)
        invoke(joint,['probe_advanced.py'],'on_joint_two_networks')
        saved=checkpoint(latest(joint),1);assert saved['scenarios']['mode']=='joint'
        assert saved['training_state']['advanced_vae']['completed_updates']==1
        result['joint_two_networks_real_round']=True
        full=copy_source(Path(tmp)/'full');configure(full,True,1,seconds=3600)
        invoke(full,['probe_advanced.py'],'on_full_3600')
        diag=json.loads((latest(full)/'advanced_vae.jsonl').read_text().splitlines()[-1])
        assert diag['actor/td_pairs']==35700
        result['six_worker_full_3600_round']=True
        assert before==map_hashes(source)
        result['source_maps_unchanged']=True
    result.update(no_tests_in_formal_source=True,new_dependencies=[],performance_claim=False,wall_seconds=time.time()-start)
    (OUT/'runtime.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()

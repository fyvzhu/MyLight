"""Short real SUMO/GPU checks in temporary source trees, never formal outputs."""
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
from test_aes_integration import equal

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'tests/production_joint_checks'
OFFICIAL=['cologne_network_8','ingolstadt_network_21','arterial_network_4_4',
          'grid_network_4_4','shaoxing_network_7','shenzhen_network_29']
PROBE='''
import argparse,tempfile
import ray,training,driver_unicorn as d
p=argparse.ArgumentParser();p.add_argument('--resume-run');p.add_argument('--stop-after',type=int)
a=p.parse_args()
class Boundary(Exception):pass
original=training.commit
def commit(run,payload):
    original(run,payload)
    if a.stop_after==payload['completed_updates']:raise Boundary()
training.commit=commit
old=ray.init
with tempfile.TemporaryDirectory(prefix='ujoint-ray-') as runtime:
    ray.init=lambda **kw:old(**{**kw,'address':'local','num_cpus':kw.get('num_cpus',6),'object_store_memory':1024**3,
        'include_dashboard':False,'_temp_dir':runtime})
    try:training.train('Unicorn',d.Unicorn,d.Runner,d.get_global_train_buffer,
        d.calculate_gradients_ma_ppo,d.write_to_Tensorboard,a.resume_run)
    except Boundary:print('[Probe] committed pause',flush=True)
'''


def invoke(source,args,label,timeout=360,expected=0,cpu=False):
    env={**os.environ,'PYTHONPATH':str(source),'PYTHONDONTWRITEBYTECODE':'1',
        'OMP_NUM_THREADS':'14','MKL_NUM_THREADS':'14','OMP_WAIT_POLICY':'PASSIVE',
        'SUMO_HOME':os.environ.get('SUMO_HOME') or str(ROOT.parent/'software/sumo-1.16.0')}
    env.pop('UNICORN_SETTINGS_JSON',None);env.pop('RAY_ADDRESS',None)
    if cpu:env['CUDA_VISIBLE_DEVICES']=''
    start=time.monotonic()
    with (OUT/f'{label}.log').open('w') as log:
        p=subprocess.run([sys.executable,'-B','-u',*args],cwd=source,env=env,
                         stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
    text=(OUT/f'{label}.log').read_text()
    assert (p.returncode==0) if expected==0 else (p.returncode!=0),text[-6000:]
    print('[PASS]',label,f'{time.monotonic()-start:.1f}s',flush=True)
    return text


def configure(source,selected,rounds=2,seconds=120,variant='disppo',aes=False,clip='fixed_clipping',legacy=False):
    cfg=yaml.safe_load((source/'config.yaml').read_text())
    cfg['max_episodes']=rounds;cfg['ppo_variant']=variant;cfg['aes']=aes;cfg['clipping']=clip
    cfg['training']=({'network':selected[0]['name'],'seed':59} if legacy else
        {'mode':'single' if len(selected)==1 else 'joint','seed':59,'networks':selected})
    cfg['early_stopping']['enabled']=False;cfg['checkpoints'].update(interval=1,keep=2)
    cfg['validation'].update(interval=1,num_seeds=1,seeds=[21001],max_steps=600)
    cfg['evaluation'].update(network='grid_network_5_5',seeds=[51001],max_steps=600)
    (source/'config.yaml').write_text(yaml.safe_dump(cfg))
    path=source/'parameters.py';path.write_text(path.read_text().replace('MAX_SUMO_STEP       = 3600',f'MAX_SUMO_STEP       = {seconds}'))
    (source/'probe_joint.py').write_text(PROBE)


def latest(source):return sorted((source/'train_outputs/Unicorn').iterdir())[-1]
def checkpoint(run,index):return torch.load(run/f'models/checkpoints/checkpoint_{index:08d}.pkl',map_location='cpu')
def exact_state(a,b):
    equal(a['model_state_dict'],b['model_state_dict'])
    for key in ('optimizers','rng','workers','contract','summary_window','selection'):
        equal(a['training_state'][key],b['training_state'][key])
    if 'aes' in a['training_state']:equal(a['training_state']['aes'],b['training_state']['aes'])


def main():
    started=time.monotonic();OUT.mkdir(exist_ok=True);report={}
    with tempfile.TemporaryDirectory(prefix='unicorn-joint-real-') as tmp:
        tmp=Path(tmp)
        single=copy_source(tmp/'single')
        selected=[{'name':'grid_network_5_5','workers':6}]
        configure(single,selected)
        maps_before=map_hashes(single)
        invoke(single,['probe_joint.py'],'single_continuous')
        full=latest(single);expected1=checkpoint(full,1);expected2=checkpoint(full,2)
        invoke(single,['probe_joint.py','--stop-after','1'],'single_new_pause')
        run=latest(single);actual1=checkpoint(run,1);exact_state(expected1,actual1)
        invoke(single,['probe_joint.py','--resume-run',str(run)],'single_resume')
        exact_state(expected2,checkpoint(run,2))
        assert maps_before==map_hashes(single)
        report['single_six_worker_gpu_continuous_resume_exact']=True
        joint=copy_source(tmp/'joint')
        selected=[{'name':'grid_network_5_5','workers':2},{'name':'grid_network_4_4','workers':1}]
        configure(joint,selected,aes=True,clip='kl2clip')
        maps_before=map_hashes(joint)
        invoke(joint,['probe_joint.py'],'joint_continuous')
        continuous=latest(joint);expected=checkpoint(continuous,2)
        invoke(joint,['probe_joint.py','--stop-after','1'],'joint_pause')
        paused=latest(joint)
        invoke(joint,['probe_joint.py','--resume-run',str(paused)],'joint_resume')
        actual=checkpoint(paused,2);exact_state(expected,actual)
        assert actual['schema']['input_dim']==[36,8] and actual['schema']['max_phases']==8
        assert actual['scenarios']['layout']['total_agents']==66
        assert [w['network'] for w in actual['training_state']['workers']]==['grid_network_5_5','grid_network_5_5','grid_network_4_4']
        assert actual['training_state']['aes']['step']==12
        selection=json.loads((paused/'validation/selection.json').read_text())
        for row in selection['history']:
            assert set(row['report']['networks'])=={'grid_network_5_5','grid_network_4_4'}
            values=[r['aggregate']['ATT']['mean'] for r in row['report']['networks'].values()]
            assert row['report']['aggregate']['ATT']['mean']==sum(values)/2
        report['joint_variable_workers_disppo_kl2clip_aes_resume_exact']=True
        report['all_training_networks_validated_macro_att']=True
        cfg=yaml.safe_load((joint/'config.yaml').read_text())
        cfg['aes']=False;cfg['training']={'mode':'single','seed':59,'networks':[{'name':'grid_network_5_5','workers':6}]}
        cfg['evaluation']['checkpoint']=str(paused/'models/best_model.pkl')
        (joint/'config.yaml').write_text(yaml.safe_dump(cfg))
        invoke(joint,['evaluator_rl.py'],'joint_evaluate_with_single_settings',cpu=True)
        eval_run=next((joint/'evaluate_outputs/Unicorn').iterdir())
        result=json.loads((eval_run/'data/metrics.json').read_text());assert result['episodes'][0]['completed_vehicles']>0
        assert yaml.safe_load((eval_run/'config.yaml').read_text())['model_source']['schema']['input_dim']==[36,8]
        report['joint_model_evaluates_with_single_mode_and_aes_off']=True
        cfg['training']={'mode':'joint','seed':59,'networks':[{'name':'grid_network_5_5','workers':1},{'name':'grid_network_4_4','workers':2}]}
        cfg['aes']=True;(joint/'config.yaml').write_text(yaml.safe_dump(cfg))
        text=invoke(joint,['probe_joint.py','--resume-run',str(paused)],'joint_changed_allocation_rejected',expected=1)
        assert 'frozen checkpoint configuration' in text
        assert maps_before==map_hashes(joint)
        six=copy_source(tmp/'six')
        configure(six,[{'name':n,'workers':1} for n in OFFICIAL],rounds=1,seconds=3600,variant='unicorn')
        maps_before=map_hashes(six)
        invoke(six,['probe_joint.py'],'official_six_full_round',timeout=600)
        run=latest(six);saved=checkpoint(run,1)
        assert saved['scenarios']['layout']['total_agents']==97
        assert saved['schema']['input_dim']==[36,8] and saved['schema']['max_phases']==8
        assert [w['network'] for w in saved['training_state']['workers']]==OFFICIAL
        assert 'reference' not in saved['training_state']['selection']
        assert len(saved['training_state']['selection']['history'][0]['report']['networks'])==6
        cfg=yaml.safe_load((six/'config.yaml').read_text())
        # Evaluate a committed weight snapshot even when strict best eligibility fails.
        cfg['evaluation']['checkpoint']=str(run/'models/checkpoints/checkpoint_00000001.pkl')
        (six/'config.yaml').write_text(yaml.safe_dump(cfg))
        invoke(six,['evaluator_rl.py'],'official_six_unseen_grid5x5',cpu=True)
        evaluated=next((six/'evaluate_outputs/Unicorn').iterdir())
        metrics=json.loads((evaluated/'data/metrics.json').read_text());assert metrics['network']=='grid_network_5_5'
        assert metrics['episodes'][0]['completed_vehicles']>0
        assert maps_before==map_hashes(six)
        report['official_six_full_3600s_gpu_round_and_six_network_validation']=True
        report['unseen_grid5x5_evaluation_with_saved_padding']=True
        report['all_original_maps_unchanged']=True
        report['formal_sources_contain_no_tests']=not (six/'tests').exists()
    report.update(elapsed_seconds=time.monotonic()-started,models_retained=False,
                  scope='Few updates check correctness and compatibility, not trained policy superiority.')
    (OUT/'runtime.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()

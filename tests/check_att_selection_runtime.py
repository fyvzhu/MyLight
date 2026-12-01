"""Few-round real SUMO checks, in disposable source trees without tests imports.

Controlled validation scores exercise winner/tie/invalid paths only; they are
explicit fault injections, not measurements of trained traffic performance.
Each probe owns an isolated Ray head and never stops other Ray sessions.
"""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch
import yaml

from support import ROOT, copy_source, map_hashes
from test_aes_integration import equal

OUT = ROOT / 'tests/att_selection_checks'
PROBE = '''
import argparse, importlib, json, tempfile
import ray, training
p=argparse.ArgumentParser()
p.add_argument('--algorithm',default='Unicorn')
p.add_argument('--resume-run')
p.add_argument('--stop-after',type=int)
p.add_argument('--controlled',choices=['ranking','invalid'])
a=p.parse_args()
driver=importlib.import_module('driver_unicorn' if a.algorithm=='Unicorn' else 'driver_heterolight')
class Boundary(Exception):pass
commit=training.commit
def pause(run,payload):
    commit(run,payload)
    if payload['completed_updates']==a.stop_after:raise Boundary()
training.commit=pause
if a.controlled:
    validate=training.run_validation
    def controlled(run,name,algorithm,checkpoint):
        report=validate(run,name,algorithm,checkpoint)
        update=int(name.removeprefix('update_'))
        # Force ATT and queue to disagree, followed by an ATT tie.
        att=200. if update==1 else 100.
        for row in report['episodes']:
            row['ATT']=att
            row['Queue Length']=float(4-update)
            if a.controlled=='invalid':row['completed_vehicles']=0
        report['aggregate']['ATT']['mean']=att
        report['aggregate']['Queue Length']['mean']=float(4-update)
        path=run.root/'validation'/name/'data/metrics.json'
        path.write_text(json.dumps(report,allow_nan=False))
        return report
    training.run_validation=controlled
init=ray.init
with tempfile.TemporaryDirectory(prefix='att-ray-') as runtime:
    ray.init=lambda **kw:init(**{**kw,'address':'local','include_dashboard':False,
        'object_store_memory':512*1024**2,'_temp_dir':runtime})
    try:
        training.train(a.algorithm,driver.Unicorn if a.algorithm=='Unicorn' else driver.HeteroLight,
            driver.Runner,driver.get_global_train_buffer,driver.calculate_gradients_ma_ppo,
            driver.write_to_Tensorboard,a.resume_run)
    except Boundary:print('[Probe] committed pause',flush=True)
'''


def configure(source, workers=6, rounds=2, joint=False, combo=False, early=False):
    cfg = yaml.safe_load((source/'config.yaml').read_text())
    cfg['max_episodes'] = rounds
    cfg['training'] = {'mode':'joint' if joint else 'single','seed':59,
        'networks':([{'name':'grid_network_5_5','workers':1},
                     {'name':'arterial_network_4_4','workers':1}] if joint else
                    [{'name':'grid_network_5_5','workers':workers}])}
    cfg['ppo_variant'] = 'disppo' if combo else 'unicorn'
    cfg['clipping'] = 'kl2clip' if combo else 'fixed_clipping'
    cfg['advanced_vae'] = combo
    cfg['aes'] = combo
    cfg['validation'].update(interval=1,num_seeds=2,seeds=[21001,21002],max_steps=600)
    cfg['evaluation'].update(seeds=[51001],max_steps=600)
    cfg['checkpoints'].update(interval=1,keep=3)
    cfg['early_stopping'].update(enabled=early,min_updates=0,patience=1,
                                min_relative_improvement=.999999)
    (source/'config.yaml').write_text(yaml.safe_dump(cfg))
    p = source/'parameters.py'
    text = p.read_text()
    assert text.count('MAX_SUMO_STEP       = 3600') == 1
    p.write_text(text.replace('MAX_SUMO_STEP       = 3600','MAX_SUMO_STEP       = 120'))
    (source/'probe_att.py').write_text(PROBE)
    assert not (source/'tests').exists()


def invoke(source, args, label, success=True):
    env = {**os.environ,'PYTHONPATH':str(source),'PYTHONDONTWRITEBYTECODE':'1',
        'OMP_NUM_THREADS':'14','MKL_NUM_THREADS':'14','OMP_WAIT_POLICY':'PASSIVE',
        'SUMO_HOME':os.environ.get('SUMO_HOME') or str(ROOT.parent/'software/sumo-1.16.0')}
    for name in ('UNICORN_SETTINGS_JSON','RAY_ADDRESS','CUDA_VISIBLE_DEVICES'):
        env.pop(name,None)
    start=time.monotonic()
    with (OUT/f'{label}.log').open('w') as log:
        result=subprocess.run([sys.executable,'-B','-u',*args],cwd=source,env=env,
                              stdout=log,stderr=subprocess.STDOUT,timeout=300)
    output=(OUT/f'{label}.log').read_text()
    assert (result.returncode==0)==success,output[-9000:]
    print('[PASS]',label,f'{time.monotonic()-start:.1f}s',flush=True)
    return output


def latest(source, algorithm='Unicorn'):
    return sorted((source/'train_outputs'/algorithm).iterdir())[-1]


def checkpoint(run, update):
    return torch.load(run/f'models/checkpoints/checkpoint_{update:08d}.pkl',map_location='cpu')


def check_selected(run):
    selection=json.loads((run/'validation/selection.json').read_text())
    assert selection['metric']=='ATT' and selection['rule']=='trex_inspired_validation_att_v1'
    assert 'reference' not in selection and 'min_completion_ratio' not in selection
    assert not (run/'validation/reference').exists()
    scores=[(r['score'],r['completed_updates']) for r in selection['history'] if r['valid']]
    assert scores,selection
    assert (selection['best_score'],selection['best_update'])==min(scores)
    best=torch.load(run/'models/best_model.pkl',map_location='cpu')
    equal(best['model_state_dict'],checkpoint(run,selection['best_update'])['model_state_dict'])
    assert best['completed_updates']==selection['best_update']
    assert best['selection']['score']==selection['best_score']
    assert best['selection']['metric']=='ATT'
    return selection


def main():
    started=time.monotonic();OUT.mkdir(exist_ok=True);checks={}
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    with tempfile.TemporaryDirectory(prefix='unicorn-att-check-') as folder:
        folder=Path(folder)
        source=copy_source(folder/'single');configure(source)
        before=map_hashes(source)
        invoke(source,['probe_att.py'],'single_continuous')
        continuous=latest(source);expected=checkpoint(continuous,2)
        check_selected(continuous)
        invoke(source,['probe_att.py','--stop-after','1'],'single_pause')
        resumed=latest(source)
        invoke(source,['probe_att.py','--resume-run',str(resumed)],'single_resume')
        actual=checkpoint(resumed,2)
        equal(expected['model_state_dict'],actual['model_state_dict'])
        for key in ('optimizers','rng','workers','contract','summary_window','selection'):
            equal(expected['training_state'][key],actual['training_state'][key])
        check_selected(resumed)
        checks['six_worker_real_training_selection_and_resume_exact']=True
        a=EventAccumulator(str(resumed/'tensorboard'),size_guidance={'scalars':0});a.Reload()
        for tag in ('Validation/ATT','Validation/Queue Length','Validation/Trip Completion Rate','Validation/Valid'):
            assert len(a.Scalars(tag))==2,(tag,a.Tags())
        assert 'Validation/Eligible' not in a.Tags()['scalars']
        checks['tensorboard_att_queue_flow_and_validity']=True
        cfg=yaml.safe_load((source/'config.yaml').read_text())
        cfg['evaluation']['checkpoint']=str(resumed/'models/best_model.pkl')
        (source/'config.yaml').write_text(yaml.safe_dump(cfg))
        invoke(source,['evaluator_rl.py'],'selected_model_evaluation')
        eval_run=next((source/'evaluate_outputs/Unicorn').iterdir())
        report=json.loads((eval_run/'data/metrics.json').read_text())
        assert report['episodes'][0]['completed_vehicles']>0
        checks['selected_frozen_model_evaluates']=True
        # Reject an old contract before any sampling/resume mutation occurs.
        path=resumed/'models/checkpoints/checkpoint_00000002.pkl'
        altered=copy.deepcopy(actual);altered['training_state']['contract'].pop('selection_rule')
        torch.save(altered,path)
        text=invoke(source,['probe_att.py','--resume-run',str(resumed)],'old_selection_contract_rejected',success=False)
        assert 'frozen checkpoint configuration' in text
        checks['old_training_contract_rejected_without_migration']=True
        assert before==map_hashes(source)
        joint=copy_source(folder/'joint');configure(joint,rounds=1,joint=True,combo=True)
        invoke(joint,['probe_att.py'],'joint_all_modules')
        run=latest(joint);selection=check_selected(run);saved=checkpoint(run,1)
        leaves=selection['history'][0]['report']['networks']
        assert set(leaves)=={'grid_network_5_5','arterial_network_4_4'}
        means=[sum(r['ATT'] for r in leaf['episodes'])/2 for leaf in leaves.values()]
        assert selection['best_score']==sum(means)/2
        assert saved['training_state']['aes']['step']==6
        assert saved['training_state']['advanced_vae']['actor_steps']==6
        assert saved['ppo']['variant']=='disppo' and saved['clipping']=='kl2clip'
        checks['joint_macro_att_disppo_kl2clip_aes_advanced_vae']=True
        controlled=copy_source(folder/'controlled');configure(controlled,workers=1,rounds=3)
        invoke(controlled,['probe_att.py','--controlled','ranking'],'att_ranking_and_tie')
        selection=check_selected(latest(controlled))
        assert selection['best_update']==2
        assert [r['new_best'] for r in selection['history']]==[True,True,False]
        checks['controlled_att_beats_queue_and_ties_keep_earlier_weights']=True
        cfg=yaml.safe_load((controlled/'config.yaml').read_text())
        cfg['early_stopping']['enabled']=True
        (controlled/'config.yaml').write_text(yaml.safe_dump(cfg))
        invoke(controlled,['probe_att.py','--algorithm','HeteroLight'],'heterolight_att_early_stop')
        selection=check_selected(latest(controlled,'HeteroLight'))
        assert selection['training_status']=='early_stopped' and selection['stopped_update']==2
        checks['heterolight_shared_att_and_early_stopping']=True
        invoke(controlled,['probe_att.py','--controlled','invalid'],'empty_trip_fault')
        run=latest(controlled);selection=json.loads((run/'validation/selection.json').read_text())
        assert selection['stop_reason']=='no_valid_model'
        assert selection['stopped_update']==3 and not (run/'models/best_model.pkl').exists()
        assert selection['early_stopping']['bad_validations']==0
        checks['controlled_empty_trips_never_win_or_false_early_stop']=True
        checks['source_maps_unchanged']=before==map_hashes(source)
        checks['formal_source_runs_without_tests']=not (joint/'tests').exists()
    checks.update(new_dependencies=[],models_retained=False,wall_seconds=time.monotonic()-started,
                  scope='Correctness smoke tests only; controlled scores are not traffic performance evidence.')
    (OUT/'runtime.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__':main()

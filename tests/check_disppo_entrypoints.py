"""Run real Ray/SUMO/GPU/recovery in a disposable source tree WITHOUT tests."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch
import yaml
from support import copy_source, map_hashes
from test_disppo_integration import equal, OUT

ROOT=Path(__file__).resolve().parents[1]


def main():
    OUT.mkdir(exist_ok=True)
    results={}
    with tempfile.TemporaryDirectory(prefix='disppo-entry-') as temp:
        source=copy_source(Path(temp)/'source')
        assert not (source/'tests').exists()
        assert not (source/'参考代码').exists()
        # Only the disposable source copy has shorter rollouts/two workers.
        path=source/'parameters.py'
        text=path.read_text()
        text=text.replace('MAX_SUMO_STEP       = 3600','MAX_SUMO_STEP       = 60')
        text=text.replace('USE_GPU             = True','USE_GPU             = False')
        text=text.replace('NUM_GPU             = 1','NUM_GPU             = 0')
        text=text.replace('SUMMARY_WINDOW      = 30','SUMMARY_WINDOW      = 1')
        path.write_text(text)
        cfg=yaml.safe_load((source/'config.yaml').read_text())
        cfg['training']['networks'][0]['workers']=2
        cfg['max_episodes']=2
        cfg['ppo_variant']='disppo'
        cfg['checkpoints'].update(interval=1,keep=2)
        cfg['validation'].update(interval=2,num_seeds=1,seeds=[21001],max_steps=600)
        cfg['evaluation'].update(seeds=[1000],max_steps=600)
        cfg['early_stopping']['enabled']=False

        def configure(config): (source/'config.yaml').write_text(yaml.safe_dump(config))
        def invoke(args,name,cuda=False,success=True):
            env={**os.environ,'PYTHONPATH':str(source),'PYTHONDONTWRITEBYTECODE':'1',
                 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                 'SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0'),
                 'TMPDIR':str(Path(temp)/'runtime')}
            Path(env['TMPDIR']).mkdir(exist_ok=True)
            env.pop('UNICORN_SETTINGS_JSON',None)
            if cuda:env.pop('CUDA_VISIBLE_DEVICES',None)
            else:env['CUDA_VISIBLE_DEVICES']=''
            process=subprocess.run([sys.executable,'-B','-u',*args],cwd=source,env=env,
                                   stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
            (OUT/f'{name}.log').write_text(process.stdout)
            if success and process.returncode:raise AssertionError(process.stdout[-9000:])
            return process
        def latest():return sorted((source/'train_outputs/Unicorn').iterdir())[-1]
        def checkpoint(run):return sorted((run/'models/checkpoints').glob('*.pkl'))[-1]

        before=map_hashes(source)
        configure(cfg)
        p=invoke(['driver_unicorn.py'],'disppo_train')
        assert p.stdout.count('[Training] completed update')==2
        direct=latest()
        direct_saved=torch.load(checkpoint(direct),map_location='cpu')
        assert direct_saved['ppo']['variant']=='disppo'
        assert direct_saved['ppo']['value_head']=='phase_sum_zero_mean_offsets'
        assert direct_saved['advantage_normalization']=='centered_std_v1'
        assert len(direct_saved['training_state']['workers'])==2
        assert (direct/'models/best_model.pkl').exists()
        results['disppo_ray_training']={'workers':2,'updates':2,'train_seconds_per_episode':60,
            'validation_seconds':600,'best_model_created':True,'checkpoint_variant':'disppo'}
        print('PASS DisPPO real sampling, update, validation and best_model',flush=True)

        # A committed boundary followed by deliberate test-only interruption.
        (source/'stop_probe.py').write_text('''
import training,driver_unicorn
original=training.commit
def interrupted(run,payload):
    original(run,payload)
    if payload['completed_updates']==1:
        raise SystemExit(86)
training.commit=interrupted
driver_unicorn.main()
''')
        stopped=invoke(['stop_probe.py'],'disppo_interrupted',success=False)
        assert stopped.returncode==86, stopped.stdout[-4000:]
        interrupted=latest()
        assert torch.load(checkpoint(interrupted),map_location='cpu')['completed_updates']==1
        resumed=invoke(['driver_unicorn.py','--resume-run',str(interrupted)],'disppo_resumed')
        assert resumed.stdout.count('[Training] completed update')==1
        recovered=torch.load(checkpoint(interrupted),map_location='cpu')
        equal(direct_saved['model_state_dict'],recovered['model_state_dict'])
        equal(direct_saved['training_state']['optimizers'],recovered['training_state']['optimizers'])
        equal(direct_saved['training_state']['workers'],recovered['training_state']['workers'])
        equal(direct_saved['training_state']['rng'],recovered['training_state']['rng'])
        results['recovery']={'interrupted_at':1,'resumed_through':2,'model_weights_exact':True,
            'both_optimizer_states_exact':True,'root_and_worker_rng_exact':True}
        print('PASS resumed DisPPO matches uninterrupted training exactly',flush=True)

        # Final evaluation must use checkpoint metadata, even after YAML switches.
        cfg['ppo_variant']='unicorn'
        cfg['disppo']['num_quantiles']=9
        cfg['evaluation']['checkpoint']=str(direct/'models/best_model.pkl')
        configure(cfg)
        invoke(['evaluator_rl.py'],'disppo_evaluation_after_switch')
        evaluation=sorted((source/'evaluate_outputs/Unicorn').iterdir())[-1]
        actual=yaml.safe_load((evaluation/'config.yaml').read_text())
        assert actual['model_source']['ppo']['variant']=='disppo'
        assert actual['model_source']['ppo']['disppo']['num_quantiles']==17
        report=json.loads((evaluation/'data/metrics.json').read_text())
        assert len(report['episodes'])==1 and report['episodes'][0]['simulation_seconds']==600
        assert len(list((evaluation/'data').glob('*.csv')))>=2
        results['disppo_evaluation']={'yaml_variant':'unicorn','loaded_variant':'disppo',
            'saved_quantiles':17,'csv_and_metrics_json':True}
        changed=invoke(['driver_unicorn.py','--resume-run',str(interrupted)],'reject_changed_variant',success=False)
        assert changed.returncode!=0 and 'frozen checkpoint configuration' in changed.stdout
        print('PASS automatic saved architecture and frozen resume guard',flush=True)

        # Original branch still trains and can be evaluated with YAML=disppo.
        cfg['max_episodes']=1
        configure(cfg)
        invoke(['driver_unicorn.py'],'unicorn_train')
        base=latest()
        assert torch.load(checkpoint(base),map_location='cpu')['ppo']['variant']=='unicorn'
        cfg['ppo_variant']='disppo'
        cfg['evaluation']['checkpoint']=str(base/'models/best_model.pkl')
        configure(cfg)
        invoke(['evaluator_rl.py'],'unicorn_evaluation_after_switch')
        evaluation=sorted((source/'evaluate_outputs/Unicorn').iterdir())[-1]
        assert yaml.safe_load((evaluation/'config.yaml').read_text())['model_source']['ppo']['variant']=='unicorn'
        results['unicorn_entrypoints']={'train_and_validation':True,'evaluation_with_yaml_disppo':True}
        print('PASS original Unicorn train/validate/evaluate entry points',flush=True)

        # Actual GPU training, configurable head/loss, full-TV policy buffer.
        text=path.read_text().replace('USE_GPU             = False','USE_GPU             = True')
        text=text.replace('NUM_GPU             = 0','NUM_GPU             = 1')
        path.write_text(text)
        cfg['clipping']='dppo_full_tv'
        cfg['disppo'].update(huber_kappa=.5,value_clip=.2,gae_lambda=.8)
        configure(cfg)
        invoke(['driver_unicorn.py'],'disppo_gpu_full_tv',cuda=True)
        gpu_run=latest()
        gpu_saved=torch.load(checkpoint(gpu_run),map_location='cpu')
        assert gpu_saved['ppo']['disppo']==cfg['disppo']
        assert gpu_saved['clipping']=='dppo_full_tv'
        results['gpu_disppo']={'real_gpu_update':True,'clipping':'dppo_full_tv','num_quantiles':9,
            'huber_kappa':.5,'value_clip':.2,'gae_lambda':.8,'validation_and_save':True}
        print('PASS real GPU DisPPO with configurable head, clipped value loss and full-TV',flush=True)

        assert before==map_hashes(source)
        results['source_isolation']={'no_tests_directory':True,'no_reference_repository':True,
            'maps_unchanged':True,'temporary_models_and_simulations_removed_on_exit':True}
    (OUT/'entrypoints.json').write_text(json.dumps(results,indent=2))
    print('ALL ENTRYPOINT CHECKS PASSED',flush=True)


if __name__=='__main__':main()

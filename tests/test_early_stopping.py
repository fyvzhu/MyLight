"""Early-stop state machine and real SUMO/PPO entry-point regressions."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import torch
import yaml
from support import ROOT, copy_source, command, map_hashes
from test_training_selection import configure, assert_nested_equal
import test_config
sys.path.insert(0, str(ROOT))
from early_stopping import initial_state, observe_validation


def options(**changes):
    return {'enabled': True, 'min_updates': 1000, 'patience': 3,
            'min_relative_improvement': 0.01} | changes


def short_training(source, enabled=True, gpu=False):
    configure(source, rounds=4, interval=1, workers=2)
    path=source/'config.yaml'
    cfg=yaml.safe_load(path.read_text())
    # High threshold forces a plateau in short tests. All actual SUMO ATT
    # scores remain positive; production keeps its 1% threshold and warm-up.
    cfg['early_stopping']=options(enabled=enabled,min_updates=1,patience=2,
                                  min_relative_improvement=0.999999)
    path.write_text(yaml.safe_dump(cfg))
    if gpu:
        p=source/'parameters.py'
        p.write_text(p.read_text().replace('USE_GPU             = False','USE_GPU             = True')
                     .replace('NUM_GPU             = 0','NUM_GPU             = 1'))


def last_checkpoint(run):
    path=sorted((run/'models/checkpoints').glob('*.pkl'))[-1]
    return torch.load(path,map_location='cpu')


class EarlyStoppingUnitTests(unittest.TestCase):
    def test_no_count_until_after_warmup_then_stop_exactly_at_patience(self):
        cfg=options(); state=initial_state()
        for step in [200,400,600,800,1000]:
            self.assertFalse(observe_validation(state,step,1.0,1.0,cfg))
            self.assertEqual(state['bad_validations'],0)
        for step,expected in [(1200,False),(1400,False),(1600,True)]:
            self.assertEqual(observe_validation(state,step,1.0,1.0,cfg),expected)
        self.assertEqual(state['bad_validations'],3)
        before=dict(state)
        self.assertTrue(observe_validation(state,1800,.5,.5,cfg))
        self.assertEqual(state,before)

    def test_small_improvements_accumulate_from_progress_anchor(self):
        cfg=options(min_updates=0)
        state=initial_state()
        self.assertFalse(observe_validation(state,200,1.0,1.0,cfg))
        self.assertFalse(observe_validation(state,400,.995,.995,cfg))
        self.assertEqual(state['anchor_score'],1.0)
        self.assertEqual(state['bad_validations'],1)
        self.assertFalse(observe_validation(state,600,.991,.991,cfg))
        self.assertEqual(state['bad_validations'],2)
        self.assertFalse(observe_validation(state,800,.99,.99,cfg))
        self.assertEqual(state['bad_validations'],0)
        self.assertEqual(state['anchor_score'],.99)

    def test_no_valid_model_does_not_trigger_early_stop(self):
        cfg=options(min_updates=0,patience=1)
        state=initial_state()
        for step in range(1,10):
            self.assertFalse(observe_validation(state,step,None,None,cfg))
        self.assertFalse(state['monitoring'])
        self.assertEqual(state['bad_validations'],0)
        observe_validation(state,10,1,1,cfg)
        self.assertTrue(observe_validation(state,11,None,1,cfg))

    def test_disabled_never_stops(self):
        cfg=options(enabled=False,min_updates=0,patience=1)
        state=initial_state()
        for step in range(1,8):
            self.assertFalse(observe_validation(state,step,1,1,cfg))
        self.assertEqual(state['bad_validations'],0)
        self.assertIsNone(state['anchor_score'])

    def test_strict_improvement_at_zero_threshold(self):
        cfg=options(min_updates=0,patience=1,min_relative_improvement=0)
        state=initial_state()
        observe_validation(state,1,1,1,cfg)
        self.assertFalse(observe_validation(state,2,.999999,.999999,cfg))
        self.assertFalse(observe_validation(state,3,0,0,cfg))
        self.assertTrue(observe_validation(state,4,0,0,cfg))

    def test_checkpoint_roundtrip_does_not_reset_patience(self):
        cfg=options(min_updates=0,patience=2)
        state=initial_state()
        observe_validation(state,1,1,1,cfg)
        observe_validation(state,2,1,1,cfg)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'checkpoint.pkl'
            torch.save({'early_stopping':state},path)
            recovered=torch.load(path)['early_stopping']
        self.assertTrue(observe_validation(recovered,3,1,1,cfg))
        self.assertEqual(recovered['bad_validations'],2)

    def test_validation_cannot_be_consumed_twice(self):
        state=initial_state()
        observe_validation(state,1,1,1,options())
        with self.assertRaises(ValueError):observe_validation(state,1,1,1,options())

    def test_strict_config_values_and_no_missing_fallback(self):
        reader=test_config.ConfigTests()
        base={'max_episodes':2000,'sumo':{'backend':'libsumo'}}
        for enabled in [True,False]:
            result=reader.read_settings(base | {'early_stopping':options(enabled=enabled)})
            self.assertEqual(result.returncode,0,result.stderr)
        for key,values in {'enabled':[1,'true',None], 'min_updates':[-1,True,1.5],
                           'patience':[0,True,1.5],
                           'min_relative_improvement':[-.01,1,True,float('inf'),float('nan')]}.items():
            for value in values:
                with self.subTest(key=key,value=value):
                    result=reader.read_settings(base | {'early_stopping':options(**{key:value})})
                    self.assertNotEqual(result.returncode,0)
                    self.assertIn('ValueError',result.stderr)
        for value in [None,{'enabled':True},{}]:
            result=reader.read_settings(base | {'early_stopping':value})
            self.assertNotEqual(result.returncode,0)


class EarlyStoppingIntegrationTests(unittest.TestCase):
    def test_switch_on_off_both_algorithms_and_identical_prefix_training(self):
        with tempfile.TemporaryDirectory(prefix='uearly-switch-') as tmp:
            for algorithm,driver in [('Unicorn','driver_unicorn.py'),('HeteroLight','driver_heterolight.py')]:
                runs={}
                for enabled in [True,False]:
                    source=copy_source(Path(tmp)/f'{algorithm}_{enabled}')
                    short_training(source,enabled)
                    before=map_hashes(source)
                    output=command(source,[driver],timeout=240,extra_env={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
                    run=next((source/'train_outputs'/algorithm).iterdir())
                    saved=last_checkpoint(run); selection=saved['training_state']['selection']
                    self.assertTrue((run/'models/best_model.pkl').is_file())
                    self.assertEqual(len(list((run/'models/checkpoints').glob('*.pkl'))),2)
                    self.assertEqual(before,map_hashes(source))
                    scores=[(r['score'],r['completed_updates']) for r in selection['history'] if r['valid']]
                    self.assertTrue(all(q>0 for q,_ in scores))
                    self.assertEqual((selection['best_score'],selection['best_update']),min(scores))
                    report=json.loads((run/'validation/selection.json').read_text())
                    self.assertEqual(report['early_stopping'],selection['early_stopping'])
                    if enabled:
                        self.assertEqual(saved['completed_updates'],3)
                        self.assertEqual(saved['training_state']['summary_window'],[])
                        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
                        events=EventAccumulator(str(run/'tensorboard'));events.Reload()
                        self.assertEqual(events.Scalars('Perf/Episode Reward')[-1].step,3)
                        self.assertEqual(selection['training_status'],'early_stopped')
                        self.assertEqual(selection['early_stopping']['bad_validations'],2)
                        self.assertIn('[Early stopping] update=3',output)
                        original=(run/'models/checkpoints/checkpoint_00000003.pkl').read_bytes()
                        resumed=command(source,[driver,'--resume-run',str(run)],timeout=60,
                                        extra_env={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
                        self.assertIn('already finished',resumed)
                        self.assertNotIn('[Training] completed update',resumed)
                        self.assertEqual(original,(run/'models/checkpoints/checkpoint_00000003.pkl').read_bytes())
                    else:
                        self.assertEqual(saved['completed_updates'],4)
                        self.assertEqual(selection['training_status'],'budget_exhausted')
                        self.assertEqual(selection['stop_reason'],'max_episodes')
                        self.assertEqual(selection['early_stopping']['bad_validations'],0)
                        self.assertNotIn('[Early stopping]',output)
                    runs[enabled]=torch.load(run/'models/checkpoints/checkpoint_00000003.pkl',map_location='cpu')
                assert_nested_equal(self,runs[True]['model_state_dict'],runs[False]['model_state_dict'])
                for key in ['optimizers','rng','workers']:
                    assert_nested_equal(self,runs[True]['training_state'][key],runs[False]['training_state'][key])

    def test_interruption_restores_counter_and_stops_at_same_update(self):
        with tempfile.TemporaryDirectory(prefix='uearly-resume-') as tmp:
            sources={name:copy_source(Path(tmp)/name) for name in ['full','resume']}
            for source in sources.values():short_training(source)
            cpu={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
            command(sources['full'],['driver_unicorn.py'],timeout=240,extra_env=cpu)
            source=sources['resume']
            log=Path(tmp)/'attempt.log'
            env={**os.environ,**cpu,'PYTHONPATH':str(source),'CUDA_VISIBLE_DEVICES':'',
                 'PYTHONDONTWRITEBYTECODE':'1','SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0')}
            with log.open('w') as stream:
                process=subprocess.Popen([sys.executable,'-B','-u','driver_unicorn.py'],cwd=source,
                                         env=env,stdout=stream,stderr=subprocess.STDOUT)
                try:
                    deadline=time.monotonic()+150
                    while time.monotonic()<deadline:
                        if '[Checkpoint] committed update=2' in log.read_text():break
                        if process.poll() is not None:self.fail(log.read_text()[-7000:])
                        time.sleep(.05)
                    else:self.fail('Checkpoint 2 was not reached')
                    process.send_signal(signal.SIGINT)
                    process.wait(timeout=45)
                finally:
                    if process.poll() is None:process.kill();process.wait()
            run=next((source/'train_outputs/Unicorn').iterdir())
            before=last_checkpoint(run)
            self.assertEqual(before['completed_updates'],2)
            self.assertEqual(before['training_state']['selection']['early_stopping']['bad_validations'],1)
            command(source,['driver_unicorn.py','--resume-run',str(run)],timeout=180,extra_env=cpu)
            resumed=last_checkpoint(run)
            full=last_checkpoint(next((sources['full']/'train_outputs/Unicorn').iterdir()))
            self.assertEqual(resumed['completed_updates'],3)
            assert_nested_equal(self,full['model_state_dict'],resumed['model_state_dict'])
            for key in ['optimizers','rng','workers','summary_window']:
                assert_nested_equal(self,full['training_state'][key],resumed['training_state'][key])
            a,b=full['training_state']['selection'],resumed['training_state']['selection']
            self.assertEqual(a['early_stopping'],b['early_stopping'])
            self.assertEqual(a['training_status'],b['training_status'])
            self.assertEqual([r['score'] for r in a['history']],[r['score'] for r in b['history']])
            self.assertEqual(len(b['history']),3)

    def test_no_valid_model_reaches_budget_without_false_convergence(self):
        with tempfile.TemporaryDirectory(prefix='uearly-ineligible-') as tmp:
            source=copy_source(Path(tmp)/'source')
            short_training(source)
            path=source/'config.yaml';cfg=yaml.safe_load(path.read_text())
            cfg['max_episodes']=3; cfg['early_stopping'].update(min_updates=0,patience=1)
            path.write_text(yaml.safe_dump(cfg))
            # Controlled validation outcome to exercise the orchestration failure
            # path; real SUMO collection and PPO updates still execute normally.
            (source/'ineligible_probe.py').write_text("""
import training
import driver_heterolight
training.validation_score=lambda *args: (None,'injected invalid ATT for lifecycle test')
driver_heterolight.main()
""")
            command(source,['ineligible_probe.py'],timeout=180,
                    extra_env={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
            run=next((source/'train_outputs/HeteroLight').iterdir())
            checkpoint=last_checkpoint(run);selection=checkpoint['training_state']['selection']
            self.assertEqual(checkpoint['completed_updates'],3)
            self.assertEqual(selection['training_status'],'budget_exhausted')
            self.assertEqual(selection['stop_reason'],'no_valid_model')
            self.assertEqual(selection['early_stopping']['bad_validations'],0)
            self.assertFalse(selection['early_stopping']['stopped'])
            self.assertFalse((run/'models/best_model.pkl').exists())
            self.assertEqual(json.loads((run/'validation/selection.json').read_text())['status'],'no_valid_model')

    def test_gpu_training_early_stop(self):
        with tempfile.TemporaryDirectory(prefix='uearly-gpu-') as tmp:
            source=copy_source(Path(tmp)/'source')
            short_training(source,gpu=True)
            path=source/'config.yaml';cfg=yaml.safe_load(path.read_text())
            cfg['early_stopping']['patience']=1
            path.write_text(yaml.safe_dump(cfg))
            output=command(source,['driver_unicorn.py'],gpu=True,timeout=180,
                           extra_env={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
            run=next((source/'train_outputs/Unicorn').iterdir())
            checkpoint=last_checkpoint(run)
            self.assertEqual(checkpoint['completed_updates'],2)
            self.assertTrue(checkpoint['training_state']['rng']['cuda'])
            self.assertEqual(checkpoint['training_state']['selection']['training_status'],'early_stopped')
            self.assertIn('[Early stopping] update=2',output)


if __name__=='__main__':unittest.main(verbosity=2)

"""Training selection and recovery regressions; artifacts are temporary."""
import ast
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np
import torch
import yaml
from support import ROOT, BASELINE, copy_source, command, map_hashes, unicorn_baseline_ast
sys.path.insert(0, str(ROOT))
from training import validation_score, commit
from model_io import capture_rng, restore_rng, weights_snapshot, load_weights
from run_paths import RunPaths


def configure(source, rounds=3, interval=1, workers=2):
    cfg = yaml.safe_load((source / 'config.yaml').read_text())
    cfg['max_episodes'] = rounds
    if 'networks' in cfg['training']:
        cfg['training']['networks'][0]['workers'] = workers
    cfg['checkpoints']['interval'] = 1
    cfg['validation'].update(interval=interval, num_seeds=2, seeds=[21001,21002], max_steps=600)
    cfg['evaluation'].update(seeds=[1000,1100], max_steps=600)
    (source/'config.yaml').write_text(yaml.safe_dump(cfg))
    path = source/'parameters.py'
    text = path.read_text()
    text = text.replace('MAX_SUMO_STEP       = 3600','MAX_SUMO_STEP       = 60')
    text = text.replace('USE_GPU             = True','USE_GPU             = False')
    text = text.replace('NUM_GPU             = 1','NUM_GPU             = 0')
    text = text.replace('SUMMARY_WINDOW      = 30','SUMMARY_WINDOW      = 2')
    path.write_text(text)


def assert_nested_equal(test, a, b, path="state"):
    if isinstance(a, torch.Tensor):
        test.assertTrue(torch.equal(a,b), f'{path}: Tensor differs (max {torch.max(torch.abs(a-b))})')
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a,b)
    elif isinstance(a, dict):
        test.assertEqual(set(a),set(b))
        for k in a:assert_nested_equal(test,a[k],b[k],f"{path}.{k}")
    elif isinstance(a, (list,tuple)):
        test.assertEqual(len(a),len(b))
        for i,(x,y) in enumerate(zip(a,b)):assert_nested_equal(test,x,y,f"{path}[{i}]")
    else:test.assertEqual(a,b,path)


class SelectionUnitTests(unittest.TestCase):
    def test_critic_and_return_math_unchanged(self):
        for file in ['driver_unicorn.py','driver_heterolight.py','runner_unicorn.py','runner_heterolight.py']:
            before = subprocess.check_output(['git','show',f'c2b9aef:{file}'],cwd=ROOT,text=True)
            after = (ROOT/file).read_text()
            if file.startswith('driver'):
                def critic(text):
                    update=next(n for n in unicorn_baseline_ast(text).body if isinstance(n,ast.FunctionDef)
                                and n.name=='calculate_gradients_ma_ppo')
                    return ast.dump([n for n in update.body if isinstance(n,ast.For)][-1])
                self.assertEqual(critic(before),critic(after),file)
            else:
                def returns(text):
                    function=next(n for n in ast.walk(unicorn_baseline_ast(text)) if isinstance(n,ast.FunctionDef)
                                  and n.name=='calculate_advantage_values')
                    return [ast.dump(n) for n in ast.walk(function) if isinstance(n,ast.Assign)
                            and any(isinstance(t,ast.Name) and t.id in
                                    ('gamma','reward_plus','target_values','deltas','advantage_values') for t in n.targets)]
                self.assertEqual(returns(before),returns(after),file)

    def test_att_means_each_seed_equally_without_queue_or_pressure_gate(self):
        candidate={'network':'grid','episodes':[
            {'seed':1,'ATT':300.,'completed_vehicles':1,'Queue Length':100.,'Trip Completion Rate':.001},
            {'seed':2,'ATT':500.,'completed_vehicles':999,'Queue Length':1.,'Trip Completion Rate':100.}],
            'aggregate':{'ATT':{'mean':0.}}}
        # Recompute from all fixed seeds; do not use vehicle weighting or an
        # untrusted aggregate. Queue and completion flow do not rank candidates.
        self.assertEqual(validation_score(candidate,[1,2],['grid']),(400.,None))
        candidate['episodes'][0].update(ATT=200.,**{'Queue Length':200.,'Trip Completion Rate':.0001})
        self.assertEqual(validation_score(candidate,[1,2],['grid']),(350.,None))

    def test_empty_invalid_or_incomplete_att_cannot_win(self):
        import copy
        valid={'network':'grid','episodes':[{'seed':1,'ATT':300.,'completed_vehicles':10},
                                           {'seed':2,'ATT':400.,'completed_vehicles':10}]}
        for changes in [{'completed_vehicles':0},{'ATT':None},{'ATT':float('nan')},
                        {'ATT':float('inf')},{'ATT':-1.},{'ATT':0.},{'ATT':True}]:
            with self.subTest(changes=changes):
                report=copy.deepcopy(valid);report['episodes'][0].update(changes)
                score,reason=validation_score(report,[1,2],['grid'])
                self.assertIsNone(score);self.assertIn('[1]',reason)
        with self.assertRaises(ValueError):validation_score(valid,[1],['grid'])
        with self.assertRaises(ValueError):validation_score(valid,[1,2],['other'])
        with self.assertRaises(ValueError):validation_score(valid,[1,2],['grid','other'])

    def test_rng_and_checkpoint_rotation(self):
        rng=capture_rng()
        expected=(torch.rand(4),np.random.rand(4))
        restore_rng(rng)
        self.assertTrue(torch.equal(expected[0],torch.rand(4)))
        np.testing.assert_array_equal(expected[1],np.random.rand(4))
        with tempfile.TemporaryDirectory() as tmp:
            run=RunPaths(Path(tmp),'train','Unicorn')
            selection={'history':[],'best_score':None,'best_update':None,'best_weights':None}
            for step in [0,100,200,300]:
                commit(run,{'completed_updates':step,'training_state':{'selection':selection}})
            self.assertEqual([p.name for p in sorted((run.model/'checkpoints').glob('*.pkl'))],
                             ['checkpoint_00000200.pkl','checkpoint_00000300.pkl'])
            self.assertEqual(json.loads((run.root/'validation/selection.json').read_text())['status'],'no_valid_model')

    def test_failed_save_keeps_previous_checkpoints_and_old_best(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp:
            run=RunPaths(Path(tmp),'train','Unicorn')
            selection={'history':[],'best_score':1.0,'best_update':100,
                       'best_weights':{'chosen_at':100}}
            for step in [100,200]:
                commit(run,{'completed_updates':step,'training_state':{'selection':selection}})
            with patch('model_io.torch.save',side_effect=OSError('test disk write failure')):
                with self.assertRaises(OSError):
                    commit(run,{'completed_updates':300,'training_state':{'selection':selection}})
            self.assertEqual(len(list((run.model/'checkpoints').glob('*.pkl'))),2)
            commit(run,{'completed_updates':300,'training_state':{'selection':selection}})
            self.assertFalse((run.model/'checkpoints/checkpoint_00000100.pkl').exists())
            self.assertEqual(torch.load(run.model/'best_model.pkl')['chosen_at'],100)
            self.assertFalse(list(run.model.rglob('*.tmp')))

    def test_dimension_guard_allows_different_agent_count(self):
        from types import SimpleNamespace
        env=SimpleNamespace(tls_obs_space=[12,8],tls_int_attr_space=55,tls_max_phase_dim=5,net_file_name='source')
        from models.Unicorn import Unicorn
        model=Unicorn([12,8],2,55,1e-4,2e-4,ppo_variant='unicorn')
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'best.pkl'
            torch.save(weights_snapshot(model,env,'Unicorn',1),path)
            env.tls_agent_space=256
            load_weights(path,model,env,'Unicorn','cpu')
            env.tls_obs_space=[36,8]
            with self.assertRaisesRegex(ValueError,'schema'):load_weights(path,model,env,'Unicorn','cpu')


class ValidationConfigRuntimeTests(unittest.TestCase):
    def test_yaml_settings_reach_real_training_validation_and_best_model(self):
        # Exercise the production entrypoints, actual Ray sampling, SUMO and PPO.
        # Only training duration/device are shortened in a disposable source copy.
        out = ROOT/'tests/att_selection_checks'
        out.mkdir(exist_ok=True)
        results = []
        cases = [
            ('unicorn', 'Unicorn', 'driver_unicorn.py', 'unicorn', 3, 2, [23001, 23002], 321, 600),
            ('disppo', 'Unicorn', 'driver_unicorn.py', 'disppo', 1, 2, list(range(23101, 23111)), 654, 615),
            ('heterolight', 'HeteroLight', 'driver_heterolight.py', 'unicorn', 1, 1, [23201], 987, 600),
        ]
        with tempfile.TemporaryDirectory(prefix='validation-config-') as directory:
            source = copy_source(Path(directory)/'source')
            original = yaml.safe_load((source/'config.yaml').read_text())
            path = source/'parameters.py'
            text = path.read_text()
            for before, after in {
                'MAX_SUMO_STEP       = 3600': 'MAX_SUMO_STEP       = 60',
                'USE_GPU             = True': 'USE_GPU             = False',
                'NUM_GPU             = 1': 'NUM_GPU             = 0',
                "'OMP_NUM_THREADS': '14'": "'OMP_NUM_THREADS': '1'",
                "'MKL_NUM_THREADS': '14'": "'MKL_NUM_THREADS': '1'",
            }.items():
                self.assertEqual(text.count(before), 1, before)
                text = text.replace(before, after)
            path.write_text(text)
            (source/'validation_config_probe.py').write_text('''
import ray, runpy, sys, tempfile
init = ray.init
with tempfile.TemporaryDirectory(prefix='validation-ray-') as runtime:
    ray.init = lambda **kw: init(**{**kw, 'address': 'local', 'include_dashboard': False,
        'object_store_memory': 512 * 1024**2, '_temp_dir': runtime})
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name='__main__')
''')
            before_maps = map_hashes(source)
            for label, algorithm, driver, variant, rounds, interval, seeds, policy, seconds in cases:
                with self.subTest(label=label):
                    import copy
                    cfg = copy.deepcopy(original)
                    cfg.update(max_episodes=rounds, ppo_variant=variant,
                               clipping='fixed_clipping', advanced_vae=False, aes=False)
                    cfg['training']['networks'] = [{'name': 'grid_network_5_5', 'workers': 1}]
                    cfg['training']['mode'] = 'single'
                    cfg['validation'].update(interval=interval, num_seeds=len(seeds), seeds=seeds,
                                             policy_seed=policy, max_steps=seconds)
                    cfg['evaluation'].update(seeds=[91001], checkpoint=None)
                    cfg['checkpoints'].update(interval=1, keep=2)
                    cfg['early_stopping']['enabled'] = False
                    (source/'config.yaml').write_text(yaml.safe_dump(cfg))
                    print(f'[Validation config test] {label}: {rounds} updates, '
                          f'{len(seeds)} validation seeds, policy={policy}, seconds={seconds}', flush=True)
                    output = command(source, ['validation_config_probe.py', driver], timeout=300,
                                     extra_env={'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                                                'OPENBLAS_NUM_THREADS': '1'})
                    (out/f'validation_config_{label}.log').write_text(output)
                    self.assertEqual(output.count('[Training] completed update'), rounds)
                    self.assertIn(f'num_seeds={len(seeds)} seeds={seeds} policy_seed={policy} '
                                  f'interval={interval} max_steps={seconds}', output)
                    run = sorted((source/'train_outputs'/algorithm).iterdir())[-1]
                    saved_cfg = yaml.safe_load((run/'config.yaml').read_text())
                    self.assertEqual(saved_cfg['settings']['validation'], cfg['validation'])
                    self.assertEqual(saved_cfg['validation']['NUM_SEEDS'], len(seeds))
                    selection = json.loads((run/'validation/selection.json').read_text())
                    updates = [u for u in range(1, rounds+1) if u % interval == 0 or u == rounds]
                    self.assertEqual([r['completed_updates'] for r in selection['history']], updates)
                    self.assertEqual(output.count('[Validation progress]'), len(seeds)*len(updates))
                    for update in updates:
                        report = json.loads((run/f'validation/update_{update:08d}/data/metrics.json').read_text())
                        self.assertEqual(report['num_seeds'], len(seeds))
                        self.assertEqual(report['seeds'], seeds)
                        self.assertEqual(report['policy_seed'], policy)
                        self.assertEqual(report['max_steps'], seconds)
                        self.assertEqual([r['seed'] for r in report['episodes']], seeds)
                        self.assertEqual([r['simulation_seconds'] for r in report['episodes']],
                                         [seconds]*len(seeds))
                        expected = sum(r['ATT'] for r in report['episodes']) / len(seeds)
                        record = next(r for r in selection['history'] if r['completed_updates'] == update)
                        self.assertTrue(record['valid'], record['reason'])
                        self.assertEqual(record['score'], expected)
                    best = torch.load(run/'models/best_model.pkl', map_location='cpu')
                    expected = min((r['score'], r['completed_updates']) for r in selection['history'])
                    self.assertEqual((selection['best_score'], best['completed_updates']), expected)
                    self.assertEqual(best['validation_seeds'], seeds)
                    self.assertEqual(best['selection']['num_seeds'], len(seeds))
                    self.assertEqual(best['selection']['policy_seed'], policy)
                    self.assertEqual(best['selection']['max_steps'], seconds)
                    if algorithm == 'Unicorn':
                        self.assertEqual(best['ppo']['variant'], variant)
                    checkpoint = sorted((run/'models/checkpoints').glob('*.pkl'))[-1]
                    state = torch.load(checkpoint, map_location='cpu')
                    self.assertEqual(state['training_state']['contract']['validation']['NUM_SEEDS'], len(seeds))
                    # Changing the validation plan cannot silently resume an old run.
                    cfg['validation']['policy_seed'] += 1
                    (source/'config.yaml').write_text(yaml.safe_dump(cfg))
                    with self.assertRaisesRegex(AssertionError, 'frozen checkpoint configuration'):
                        command(source, ['validation_config_probe.py', driver, '--resume-run', str(run)],
                                timeout=45, extra_env={'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
                                                       'OPENBLAS_NUM_THREADS': '1'})
                    results.append({'method': label, 'updates': rounds, 'validation_updates': updates,
                                    'num_seeds': len(seeds), 'seeds': seeds, 'policy_seed': policy,
                                    'max_steps': seconds, 'best_update': best['completed_updates'],
                                    'best_score': best['selection']['score'], 'status': 'passed'})
                    print(f'[Validation config test] {label}: passed', flush=True)
            self.assertEqual(before_maps, map_hashes(source))
        (out/'validation_config_runtime.json').write_text(json.dumps({
            'status': 'passed', 'cases': results, 'new_dependencies': [],
            'scope': 'Short real CPU/Ray/SUMO/PPO correctness checks; not performance evaluation.',
            'source_maps_unchanged': True, 'models_retained': False}, indent=2)+'\n')


class RealTrainingTests(unittest.TestCase):
    def test_both_drivers_validate_select_and_evaluate(self):
        with tempfile.TemporaryDirectory(prefix='uselect-') as tmp:
            source=copy_source(Path(tmp)/'source')
            configure(source)
            before=map_hashes(source)
            for algorithm,driver in [('Unicorn','driver_unicorn.py'),('HeteroLight','driver_heterolight.py')]:
                output=command(source,[driver],timeout=300,extra_env={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
                self.assertIn('completed update 3/3',output)
                run=next((source/'train_outputs'/algorithm).iterdir())
                models=run/'models'
                self.assertFalse((run/'model').exists())
                paths=sorted((models/'checkpoints').glob('*.pkl'))
                self.assertEqual([p.name for p in paths],['checkpoint_00000002.pkl','checkpoint_00000003.pkl'])
                saved=torch.load(paths[-1],map_location='cpu')
                selected=json.loads((run/'validation/selection.json').read_text())
                self.assertEqual(len(selected['history']),3)
                eligible=[(r['score'],r['completed_updates']) for r in selected['history'] if r['valid']]
                self.assertEqual((selected['best_score'],selected['best_update']),min(eligible))
                self.assertEqual([r['completed_updates'] for r in selected['history']],[1,2,3])
                self.assertEqual(len(saved['training_state']['workers']),2)
                for worker in saved['training_state']['workers']:
                    self.assertNotIn(worker['sumo_seed'],[21001,21002,1000,1100])
                self.assertTrue((models/'best_model.pkl').is_file(),selected)
                best=torch.load(models/'best_model.pkl',map_location='cpu')
                self.assertEqual(best['completed_updates'],selected['best_update'])
                winner=next(r for r in selected['history'] if r['completed_updates']==selected['best_update'])
                self.assertEqual(best['selection']['score'],winner['score'])
                # Candidate score belongs to these exact weights (sha includes selection-free envelope).
                # Check actual candidate tensors against the saved boundary at each retained update.
                if any(p.name==f"checkpoint_{best['completed_updates']:08d}.pkl" for p in paths):
                    boundary=torch.load(models/'checkpoints'/f"checkpoint_{best['completed_updates']:08d}.pkl",map_location='cpu')
                    assert_nested_equal(self,best['model_state_dict'],boundary['model_state_dict'])
                cfg=yaml.safe_load((source/'config.yaml').read_text())
                cfg['evaluation'].update(algorithm=algorithm,checkpoint=str(models/'best_model.pkl'))
                (source/'config.yaml').write_text(yaml.safe_dump(cfg))
                command(source,['evaluator_rl.py'],timeout=120,extra_env={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
                evaluation=next((source/'evaluate_outputs'/algorithm).iterdir())
                result=json.loads((evaluation/'data/metrics.json').read_text())
                self.assertEqual(len(result['episodes']),2)
                if algorithm=='Unicorn':
                    cfg['evaluation']['network']='arterial_network_4_4'
                    (source/'config.yaml').write_text(yaml.safe_dump(cfg))
                    command(source,['evaluator_rl.py'],timeout=120,extra_env={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
                    target=sorted((source/'evaluate_outputs'/algorithm).iterdir())[-1]
                    result=json.loads((target/'data/metrics.json').read_text())
                    self.assertEqual(result['network'],'arterial_network_4_4')
                    import hashlib
                    self.assertEqual(yaml.safe_load((target/'config.yaml').read_text())['checkpoint']['sha256'],
                                     hashlib.sha256((models/'best_model.pkl').read_bytes()).hexdigest())
                # Recovery after completion is a no-op, with no new run and no repeated updates.
                recovered=command(source,[driver,'--resume-run',str(run)],timeout=120,
                                  extra_env={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
                self.assertNotIn('[Training] completed update',recovered)
                self.assertEqual(len(list((source/'train_outputs'/algorithm).iterdir())),1)
            self.assertEqual(before,map_hashes(source))

    def test_running_workers_and_validation_use_frozen_settings(self):
        with tempfile.TemporaryDirectory(prefix='ufrozen-') as tmp:
            source=copy_source(Path(tmp)/'source')
            configure(source,rounds=1,workers=1)
            (source/'frozen_probe.py').write_text("""
import yaml
from pathlib import Path
import driver_heterolight
# The parent has already loaded the training configuration. Simulate editing
# config.yaml while training is running; children must use the parent's snapshot.
p=Path('config.yaml'); cfg=yaml.safe_load(p.read_text())
cfg['training']['networks'][0]['name']='grid_network_4_4'
cfg['validation']['seeds']=[22001]
cfg['validation']['num_seeds']=1
cfg['validation']['max_steps']=60
p.write_text(yaml.safe_dump(cfg))
driver_heterolight.main()
""")
            command(source,['frozen_probe.py'],timeout=180,extra_env={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
            run=next((source/'train_outputs/HeteroLight').iterdir())
            report=json.loads((run/'validation/update_00000001/data/metrics.json').read_text())
            self.assertEqual(report['network'],'grid_network_5_5')
            self.assertEqual(report['seeds'],[21001,21002])
            self.assertEqual(report['max_steps'],600)
            cp=torch.load(run/'models/checkpoints/checkpoint_00000001.pkl',map_location='cpu')
            self.assertEqual(cp['schema']['input_dim'],[12,8])
            self.assertEqual(yaml.safe_load((run/'config.yaml').read_text())['settings']['training']['networks'][0]['name'],'grid_network_5_5')

    def test_interrupted_recovery_matches_uninterrupted_training(self):
        with tempfile.TemporaryDirectory(prefix='uresume-') as tmp:
            full=copy_source(Path(tmp)/'full')
            resumed=copy_source(Path(tmp)/'resumed')
            for source in (full,resumed):configure(source,rounds=3,interval=2,workers=2)
            command(full,['driver_unicorn.py'],timeout=300,extra_env={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(resumed),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
                 'SUMO_HOME':str(ROOT.parent/'software/sumo-1.16.0'),'PYTHONDONTWRITEBYTECODE':'1'}
            log=Path(tmp)/'interrupted.log'
            with log.open('w') as stream:
                proc=subprocess.Popen([sys.executable,'-B','-u','driver_unicorn.py'],cwd=resumed,env=env,stdout=stream,stderr=subprocess.STDOUT)
                try:
                    deadline=time.monotonic()+150
                    while time.monotonic()<deadline:
                        if '[Checkpoint] committed update=1' in log.read_text():break
                        if proc.poll() is not None:self.fail(log.read_text()[-7000:])
                        time.sleep(.05)
                    else:self.fail('Did not reach first checkpoint')
                    proc.send_signal(signal.SIGINT)
                    proc.wait(timeout=45)
                finally:
                    if proc.poll() is None:proc.kill();proc.wait()
            run=next((resumed/'train_outputs/Unicorn').iterdir())
            command(resumed,['driver_unicorn.py','--resume-run',str(run)],timeout=300,
                    extra_env={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
            uninterrupted=next((full/'train_outputs/Unicorn').iterdir())
            a=torch.load(uninterrupted/'models/checkpoints/checkpoint_00000003.pkl',map_location='cpu')
            b=torch.load(run/'models/checkpoints/checkpoint_00000003.pkl',map_location='cpu')
            assert_nested_equal(self,a['model_state_dict'],b['model_state_dict'])
            for key in ['optimizers','rng','workers','summary_window']:
                assert_nested_equal(self,a['training_state'][key],b['training_state'][key])
            sa,sb=a['training_state']['selection'],b['training_state']['selection']
            self.assertEqual(sa['best_update'],sb['best_update'])
            self.assertEqual([r['score'] for r in sa['history']],[r['score'] for r in sb['history']])
            self.assertEqual([r['completed_updates'] for r in sb['history']],[2,3])

    def test_validation_does_not_change_training_trajectory(self):
        with tempfile.TemporaryDirectory(prefix='uisolation-') as tmp:
            runs=[]
            for name,interval in [('frequent',1),('final_only',2)]:
                source=copy_source(Path(tmp)/name)
                configure(source,rounds=2,interval=interval,workers=1)
                command(source,['driver_heterolight.py'],timeout=300,
                        extra_env={'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
                run=next((source/'train_outputs/HeteroLight').iterdir())
                runs.append(torch.load(run/'models/checkpoints/checkpoint_00000002.pkl',map_location='cpu'))
            assert_nested_equal(self,runs[0]['model_state_dict'],runs[1]['model_state_dict'])
            for key in ['optimizers','rng','workers']:
                assert_nested_equal(self,runs[0]['training_state'][key],runs[1]['training_state'][key])


if __name__=='__main__':unittest.main(verbosity=2)
